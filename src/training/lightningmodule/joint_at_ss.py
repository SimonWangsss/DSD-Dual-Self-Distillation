from typing import Dict, Tuple
import torch
import torch.nn.functional as F
from .base_lightningmodule import BaseLightningModule
from src.evaluation.metrics import compute_ca_sdri_batch

class JointATSSLightning(BaseLightningModule):
    """
    BaseLightningModule 会自动:
      - self.model = JointAtSS(...)
      - self.loss_func = 分离损失（snr_masked.get_loss_func）
      - self.optimizer = AdamW(params=self.model.parameters())
    本类额外:
      - BCE（AT 分类损失）：由 loss_tag 配置初始化
      - 可选加载 ckpt：separator_ckpt / tagger_ckpt
    """
    def __init__(self,
                 model: Dict,
                 loss: Dict,
                 optimizer: Dict,
                 loss_tag: Dict,                  # 额外的 AT BCE
                 separator_ckpt: str = None,
                 tagger_ckpt: str = None,
                 w_sep: float = 1.0,
                 w_tag: float = 1.0,
                 is_validation: bool = True,
                 metric: Dict = None):
        super().__init__(model=model, loss=loss, optimizer=optimizer, is_validation=is_validation, metric=metric)

        # 额外初始化 AT 的 BCE
        from src.utils import initialize_config
        self.loss_tag_func = initialize_config(loss_tag)

        # 可选加载 ckpt（兼容 Lightning ckpt 或权重字典）
        if separator_ckpt:
            self._load_ckpt(separator_ckpt, self.model.separator)
        if tagger_ckpt:
            self._load_ckpt(tagger_ckpt, self.model.tagger)

        self.w_sep = float(w_sep)
        self.w_tag = float(w_tag)

    def _load_ckpt(self, path: str, mdl: torch.nn.Module):
        ck = torch.load(path, map_location='cpu')
        sd = ck.get('state_dict', ck)
        # 去前缀
        tgt = mdl.state_dict()
        if set(sd.keys()) != set(tgt.keys()):
            one_key = next(iter(tgt))
            prefix = next(k for k in sd if k.endswith(one_key))[:-len(one_key)]
            sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        mdl.load_state_dict(sd, strict=False)

    def _compute_kd_and_feat(self, tagger_out: Dict[str, torch.Tensor], y_clip: torch.Tensor):
        """
        复用 AudioTagging 中的自蒸馏逻辑：
        - KD: aux_logits vs teacher_soft(sigmoid(final_logits/T))
        - Feat: aux_feats vs teacher_feat (MSE)
        - Aux CE: aux_logits vs y_clip
        由 tagger(M2dAt) 中的 temperature/alpha_kd/beta_feat/gamma_aux 控制权重
        """
        # 若 tagger 没有自蒸馏开关或必要字段，返回 0
        if not isinstance(tagger_out, dict):
            zero = torch.zeros(1, device=y_clip.device)
            return zero, zero, zero

        model_tagger = self.model.tagger  # M2dAt
        T = getattr(model_tagger, 'temperature', 1.0)
        alpha_kd = getattr(model_tagger, 'alpha_kd', 0.0)
        beta_feat = getattr(model_tagger, 'beta_feat', 0.0)
        gamma_aux = getattr(model_tagger, 'gamma_aux', 0.0)

        # teacher
        if 'logits' not in tagger_out:
            zero = torch.zeros(1, device=y_clip.device)
            return zero, zero, zero
        final_logits = tagger_out['logits'].detach()
        teacher_soft = torch.sigmoid(final_logits / T)

        # KD
        kd_loss = torch.zeros(1, device=y_clip.device)
        if alpha_kd > 0 and 'aux_logits' in tagger_out and len(tagger_out['aux_logits']) > 0:
            kd_losses = [F.binary_cross_entropy_with_logits(lg / T, teacher_soft) for lg in tagger_out['aux_logits'].values()]
            kd_loss = sum(kd_losses) / len(kd_losses) * (T * T)

        # Feat
        feat_loss = torch.zeros(1, device=y_clip.device)
        if beta_feat > 0 and 'aux_feats' in tagger_out and 'teacher_feat' in tagger_out:
            t_feat = tagger_out['teacher_feat'].detach()
            f_losses = [F.mse_loss(f, t_feat) for f in tagger_out['aux_feats'].values()]
            if f_losses:
                feat_loss = sum(f_losses) / len(f_losses)

        # Aux CE
        aux_ce = torch.zeros(1, device=y_clip.device)
        if gamma_aux > 0 and 'aux_logits' in tagger_out and len(tagger_out['aux_logits']) > 0:
            ce_losses = [F.binary_cross_entropy_with_logits(lg, y_clip) for lg in tagger_out['aux_logits'].values()]
            aux_ce = sum(ce_losses) / len(ce_losses)

        # 加权（保持与 AudioTagging 一致）
        return kd_loss * alpha_kd, feat_loss * beta_feat, aux_ce * gamma_aux

    def _forward_and_losses(self, batch: Dict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B = batch['mixture'].size(0)
        mixture = batch['mixture']
        y_true_concat = batch.get('label_vector', None)
        ref = batch.get('dry_sources', None)             # [B, S, 1, T] or None

        # 当跳过 SS 时，不把标签传入 model，避免路径/统计差异
        out_inputs = {'mixture': mixture}
        if not getattr(self.model, 'skip_separator', False):
            out_inputs['y_true_concat'] = y_true_concat

        out = self.model(out_inputs)
        pred = out.get('waveform', None)                 # 可能为 None（skip SS）
        p_tag = out['p_tag']                             # [B, C]
        tagger_out = out.get('tagger_out', {})

        # 维度检查
        if y_true_concat is not None:
            S = (ref.size(1) if ref is not None else 3)  # 兜底 S，避免错误报错
            C = p_tag.size(1)
            assert y_true_concat.size(1) == S * C, f"label_vector 维度应为 S*C，got {y_true_concat.size(1)}"
            y_clip = y_true_concat.view(B, S, C).max(dim=1).values
        else:
            y_clip = torch.zeros_like(p_tag)

        # L_tag（主 AT）
        L_tag = self.loss_tag_func({'probabilities': p_tag}, {'probabilities': y_clip})['loss']

        # 自蒸馏三项
        L_kd, L_feat, L_aux_ce = self._compute_kd_and_feat(tagger_out, y_clip)

        # L_sep（若 skip 或无 ref 则为 0；若冻结 SS，则不参与反传）
        if pred is None or ref is None:
            L_sep = torch.zeros(1, device=p_tag.device)
        else:
            sep_output_for_loss = {'waveform': pred}
            if out.get('source_mask') is not None:
                sep_output_for_loss['source_mask'] = out['source_mask']
            L_sep = self.loss_func(sep_output_for_loss, {'waveform': ref})['loss']
            if getattr(self.model, 'skip_separator', False) or getattr(self.model, 'freeze_separator', False):
                L_sep = L_sep.detach()

        return pred, {'L_sep': L_sep, 'L_tag': L_tag, 'L_kd': L_kd, 'L_feat': L_feat, 'L_aux_ce': L_aux_ce}, out

    # ------- 训练 ------- #
    def training_step_processing(self, batch: Dict, batch_idx: int):
        B = batch['mixture'].size(0)
        pred, losses, _ = self._forward_and_losses(batch)
        # 总损失：联合 + 自蒸馏（KD/Feat/Aux 已在各自超参中加权）
        loss = self.w_sep * losses['L_sep'] + self.w_tag * losses['L_tag'] + losses['L_kd'] + losses['L_feat'] + losses['L_aux_ce']
        return B, {
            'loss': loss,
            'L_sep': losses['L_sep'].detach(),
            'L_tag': losses['L_tag'].detach(),
            'L_kd': losses['L_kd'].detach(),
            'L_feat': losses['L_feat'].detach(),
            'L_aux_ce': losses['L_aux_ce'].detach(),
        }

    def training_step(self, batch, batch_idx):
        # 前向: 得到 tagger 输出 output_tag, 以及分离输出/损失
        output_tag = self.model.tagger({'waveform': batch['mixture']})

        # 确保对 tagger 使用完整的 output_dict 计算分类主损（与 sd 一致）
        # 假设标签张量是 batch['label_vector'] 或 batch['label']（保持你原先逻辑）
        y_tag = batch['label_vector'] if 'label_vector' in batch else batch['label']  # 维持原逻辑
        tag_loss_dict = self.loss_tag(output_tag, {'label': y_tag.float()})
        L_tag_main = tag_loss_dict['loss'] if isinstance(tag_loss_dict, dict) else tag_loss_dict

        # 若你在本 Lightning 中实现了 KD/feat（与 sd 同步），这里也可按 sd 的 AudioTagging 写法叠加；
        # 否则保持你原 joint 的写法（很多项目把 KD 放在模型/损失内部，避免重复）。
        # ...existing code 组合总损失 L = w_tag * L_tag_main + w_sep * L_sep ...
        # total_loss = ...
        # self.log(...) 保持不变
        # return total_loss

        # ...existing code...

    # ------- 验证 ------- #
    def validation_step_processing(self, batch: Dict, batch_idx: int):
        B = batch['mixture'].size(0)
        pred, losses, _ = self._forward_and_losses(batch)

        # 指标：CA-SDRi（仅当有参考与预测时计算）
        ca = torch.tensor(0.0, device=losses['L_tag'].device)
        if pred is not None and batch.get('dry_sources', None) is not None:
            ref = batch['dry_sources'].squeeze(2)                 # [B, S, T]
            pred3 = pred.squeeze(2)                               # [B, S, T]
            mix_mono = batch['mixture'][:, 0, :] if batch['mixture'].dim()==3 else batch['mixture']
            pm = (ref.abs().sum(dim=-1) > 0)                      # [B, S]
            ca = compute_ca_sdri_batch(pred3, ref, mix_mono, pm, sdr_type='si_sdr', reduction='mean').mean()

        loss = self.w_sep * losses['L_sep'] + self.w_tag * losses['L_tag'] + losses['L_kd'] + losses['L_feat'] + losses['L_aux_ce']
        return B, {
            'loss': loss.detach(),
            'L_sep': losses['L_sep'].detach(),
            'L_tag': losses['L_tag'].detach(),
            'L_kd': losses['L_kd'].detach(),
            'L_feat': losses['L_feat'].detach(),
            'L_aux_ce': losses['L_aux_ce'].detach(),
            'CA-SDRi': ca.detach()
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # 每步结束，同步 EMA 老师参数与 BN 缓冲（代理到 tagger）
        if hasattr(self.model, 'ema_update'):
            self.model.ema_update()