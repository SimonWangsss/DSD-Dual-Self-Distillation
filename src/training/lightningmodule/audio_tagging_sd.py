from .base_lightningmodule import BaseLightningModule
from typing import Dict, Any
import torch

class AudioTagging(BaseLightningModule):
    def _compute_kd_and_feat(self, output_dict, target_probs):
        # 若模型未启用自蒸馏
        if 'aux_logits' not in output_dict:
            return torch.zeros(1, device=target_probs.device), torch.zeros(1, device=target_probs.device)
        model = self.model  # M2dAt
        T = getattr(model, 'temperature', 1.0)
        alpha_kd = getattr(model, 'alpha_kd', 0.0)
        beta_feat = getattr(model, 'beta_feat', 0.0)
        if alpha_kd <= 0 and beta_feat <= 0:
            return torch.zeros(1, device=target_probs.device), torch.zeros(1, device=target_probs.device)

        final_logits = output_dict['logits'].detach()
        teacher_soft = torch.sigmoid(final_logits / T)

        kd_losses = []
        for k, aux_logit in output_dict['aux_logits'].items():
            kd_l = torch.nn.functional.binary_cross_entropy_with_logits(aux_logit / T, teacher_soft)
            kd_losses.append(kd_l)
        kd_loss = sum(kd_losses) / len(kd_losses) * (T * T) if kd_losses else torch.zeros(1, device=target_probs.device)

        feat_loss = torch.zeros(1, device=target_probs.device)
        if beta_feat > 0 and 'aux_feats' in output_dict:
            t_feat = output_dict['teacher_feat'].detach()
            f_losses = [torch.nn.functional.mse_loss(f, t_feat) for f in output_dict['aux_feats'].values()]
            if f_losses:
                feat_loss = sum(f_losses) / len(f_losses)

        # 返回加权前（主调度在外部）
        return kd_loss * alpha_kd, feat_loss * beta_feat

    def training_step_processing(self, batch_data_dict, batch_idx):
        batchsize = batch_data_dict['mixture'].shape[0]
        input_dict = {'waveform': batch_data_dict['mixture']}
        output_dict = self.model(input_dict)
        targets = batch_data_dict['label_vector']  # [B,C]

        # 主头：若你未来改成 logits BCE，可直接：main_loss = BCEWithLogitsLoss(output_dict['logits'], targets)
        main_loss_dict = self.loss_func({'probabilities': output_dict['probabilities']},
                                        {'probabilities': targets})
        main_loss = main_loss_dict['loss'] if isinstance(main_loss_dict, dict) else main_loss_dict

        # KD + (可选特征)
        kd_loss_w, feat_loss_w = self._compute_kd_and_feat(output_dict, targets)

        # ===== 新增：aux heads 标签监督 =====
        aux_ce = torch.zeros(1, device=targets.device)
        if 'aux_logits' in output_dict and len(output_dict['aux_logits']) > 0 and getattr(self.model, 'gamma_aux', 0.0) > 0:
            ce_losses = []
            for name, lg in output_dict['aux_logits'].items():
                ce_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(lg, targets))
            aux_ce = sum(ce_losses) / len(ce_losses)
            aux_ce_w = aux_ce * self.model.gamma_aux
        else:
            aux_ce_w = torch.zeros(1, device=targets.device)

        total_loss = main_loss + aux_ce_w + kd_loss_w + feat_loss_w

        loss_dict = {
            'loss': total_loss,
            'loss_main': main_loss.detach(),
            'loss_aux_ce': aux_ce.detach(),
            'loss_kd': kd_loss_w.detach(),
            'loss_feat': feat_loss_w.detach()
        }
        return batchsize, loss_dict

    def load_state_dict(self, state_dict, strict=True):#5.8添加函数
        # 跳过缺失 key，并把返回值（missing/unexpected keys）返回给 Lightning
        return super().load_state_dict(state_dict, strict=False)
    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:#5.8添加函数
        # 删除 optimizer 和 lr_scheduler 的状态，让 Trainer 只恢复模型参数
        checkpoint.pop('optimizer_states', None)
        checkpoint.pop('lr_schedulers',    None)
        
    def validation_step_processing(self, batch_data_dict, batch_idx):
        batchsize = batch_data_dict['mixture'].shape[0]
        input_dict = {'waveform': batch_data_dict['mixture']}
        output_dict = self.model(input_dict)
        targets = batch_data_dict['label_vector']

        # 主损失（与训练一致）
        main_loss_dict = self.loss_func({'probabilities': output_dict['probabilities']},
                                        {'probabilities': targets})
        main_loss = main_loss_dict['loss'] if isinstance(main_loss_dict, dict) else main_loss_dict

        # KD / 特征蒸馏（与训练一致）
        kd_loss_w, feat_loss_w = self._compute_kd_and_feat(output_dict, targets)

        # 验证阶段也计算 aux_ce
        aux_ce = torch.zeros(1, device=targets.device)
        if 'aux_logits' in output_dict and len(output_dict['aux_logits']) > 0 and getattr(self.model, 'gamma_aux', 0.0) > 0:
            ce_losses = [torch.nn.functional.binary_cross_entropy_with_logits(lg, targets)
                         for lg in output_dict['aux_logits'].values()]
            aux_ce = sum(ce_losses) / len(ce_losses)
            aux_ce_w = aux_ce * self.model.gamma_aux
        else:
            aux_ce_w = torch.zeros(1, device=targets.device)

        total_loss = main_loss + aux_ce_w + kd_loss_w + feat_loss_w

        loss_dict = {
            'loss': total_loss.item(),        # total loss（已记录）
            'loss_main': main_loss.item(),
            'loss_aux_ce': aux_ce.item(),     # 现在会出现在 TensorBoard
            'loss_kd': kd_loss_w.item(),
            'loss_feat': feat_loss_w.item()
        }
        if self.metric_func:
            metric = self.metric_func(output_dict, {'probabilities': targets})
            for k, v in metric.items():
                loss_dict[k] = v.mean().item()
        return batchsize, loss_dict


