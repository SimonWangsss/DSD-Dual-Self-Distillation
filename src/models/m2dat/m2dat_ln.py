from . portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools

import logging
logger = logging.getLogger(__name__)

class M2dAt(PortableM2D):
    def __init__(self,
                 weight_file,
                 num_classes,
                 finetuning_layers='head',
                 ref_channel=None,
                 self_distill=False,              # 新增: 是否启用自蒸馏
                 distill_blocks="9,10",          # 逗号分隔的 0-based block indices
                 temperature=2.0,
                 alpha_kd=0.3,
                 beta_feat=0.0,
                 gamma_aux=0.3,                  # 新增：aux 分支标签监督系数
                 head_norm_type: str = 'bn'      # 新增：'bn' 或 'layernorm'
                 ):
        super().__init__(weight_file, num_classes=num_classes, freeze_embed=False, flat_features=None)

        self.finetuning_layers = finetuning_layers
        self.num_classes = num_classes
        self.ref_channel = ref_channel
        self.self_distill = self_distill
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.beta_feat = beta_feat
        self.gamma_aux = gamma_aux

        # 仅用于 baseline：切换最终 head 归一化为 LayerNorm（默认仍是 BN）
        self.head_norm_type = head_norm_type.lower().strip()
        if self.head_norm_type in ('ln', 'layernorm'):
            # 将最终 head 的归一化替换为 LayerNorm
            feature_d = self.cfg.feature_d
            self.head_norm = nn.LayerNorm(feature_d)

        modules = [self.backbone.cls_token, self.backbone.pos_embed, self.backbone.patch_embed,
                   self.backbone.pos_drop, self.backbone.patch_drop, self.backbone.norm_pre]  # 0-5
        for block in self.backbone.blocks: modules.append(block)  # 6-17
        modules.extend([self.backbone.norm, self.backbone.fc_norm, self.backbone.head_drop])  # 18-20
        modules.extend([self.head_norm, self.head])  # 21-22
        self.md = modules

        finetuning_modules_idx = {'head': 21, 'backbone_out': 18, 'all': 0}
        for i in range(1, len(self.backbone.blocks) + 1):
            finetuning_modules_idx[f'{i}_blocks'] = 17 - i + 1
        self.finetuning_modules_idx = finetuning_modules_idx
        if self.finetuning_layers in finetuning_modules_idx.keys():
            modules_idx = finetuning_modules_idx[self.finetuning_layers]
            for i, module in enumerate(modules):
                self._set_requires_grad(module, i >= modules_idx)
        else:
            raise NotImplementedError(f"finetuning_layers mode '{self.finetuning_layers}' has not been implemented")

        # ===== 自蒸馏辅助头 =====
        if self.self_distill:
            raw_indices = [s.strip() for s in distill_blocks.split(',') if s.strip() != '']
            self.distill_block_indices = sorted({int(x) for x in raw_indices})
            self.distill_block_indices = [i for i in self.distill_block_indices if 0 <= i < len(self.backbone.blocks)]
            self.aux_heads = torch.nn.ModuleDict()
            self.aux_norms = torch.nn.ModuleDict()
            d_model = self.backbone.pos_embed.shape[-1]
            for b in self.distill_block_indices:
                name = f"b{b}"
                self.aux_norms[name] = torch.nn.LayerNorm(d_model, eps=1e-6)
                self.aux_heads[name] = torch.nn.Linear(d_model, self.num_classes)
                trunc_normal_(self.aux_heads[name].weight, std=2e-5)

    def _set_requires_grad(self, model, requiregrad):
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            for param in model.parameters():
                param.requires_grad = requiregrad

    def _aggregate_feat(self, x_block_out):
        # x_block_out: [B, 1+Npatch, D]; 使用 patch 均值（不含 cls）与最终 head 方式一致（后续再 BN）
        return x_block_out[:, 1:, :].mean(1)  # [B, D]

    def _apply_head_norm(self, feat_vec: torch.Tensor) -> torch.Tensor:
        """
        feat_vec: [B, D]
        - BatchNorm1d: 使用 [B, D, 1] 形式再 squeeze 回来
        - LayerNorm: 直接作用在 [B, D]
        """
        if isinstance(self.head_norm, nn.BatchNorm1d):
            return self.head_norm(feat_vec.unsqueeze(-1)).squeeze(-1)
        else:
            return self.head_norm(feat_vec)

    # copy from PortableM2D, change input output to dict
    # def forward(self, batch_audio, average_per_time_frame=False):
    def forward(self, input_dict):
        if not self.self_distill:
            batch_audio = input_dict['waveform']
            if batch_audio.dim() == 3 and batch_audio.size(1) > 1:
                if self.ref_channel is None:
                    raise RuntimeError("ref_channel 未设置，但输入是多通道音频。")
                batch_audio = batch_audio[:, self.ref_channel, :]

            x_time = self.encode(batch_audio, average_per_time_frame=False)  # [B,T,D]
            x = x_time.mean(1)                 # [B, D]
            x = self._apply_head_norm(x)       # 替换原来的 self.head_norm(x.unsqueeze(-1)).squeeze(-1)
            logits = self.head(x)
            probabilities = torch.sigmoid(logits)
            output_dict = {'logits': logits, 'probabilities': probabilities}
            return output_dict

        batch_audio = input_dict['waveform']
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None
            batch_audio = batch_audio[:, self.ref_channel, :]

        x_spec = self.to_log_mel_spec(batch_audio)
        x_spec = self.normalize_batch(x_spec)

        x = self.backbone.patch_embed(x_spec)
        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            # 简单裁剪时间维
            pos_embed = pos_embed[:, :x.shape[1], :]
        x = x + pos_embed
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        aux_logits, aux_feats = {}, {}
        for bi, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if bi in getattr(self, 'distill_block_indices', []):
                feat_block = self._aggregate_feat(x)          # [B,D]
                normed = self.aux_norms[f"b{bi}"](feat_block)
                logit_i = self.aux_heads[f"b{bi}"](normed)
                aux_logits[f"b{bi}"] = logit_i
                aux_feats[f"b{bi}"] = feat_block

        x = self.backbone.norm(x)
        final_feat = self._aggregate_feat(x)
        final_bn = self.head_norm(final_feat.unsqueeze(-1)).squeeze(-1)
        final_logits = self.head(final_bn)
        probs = torch.sigmoid(final_logits)

        return {
            'probabilities': probs,
            'logits': final_logits,
            'aux_logits': aux_logits,
            'teacher_feat': final_feat,
            'aux_feats': aux_feats
        }

    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        # prob_vector [bs, nclasses]
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
    
        # Get the top probabilities and their indices
        for i in range(batch_size):
            probs = prob_vector[i]
            selected_indices = (probs >= pthre).nonzero(as_tuple=True)[0]
    
            if len(selected_indices) < nevent_range[0]: # Select at least nevent_range[0] with highest probability
                top_indices = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else: # Select at most nevent_range[1] from those exceeding threshold
                top_indices = selected_indices[torch.argsort(probs[selected_indices], descending=True)[:nevent_range[1]]]
            onehots[i, top_indices] = 1.
        return onehots

    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        if input_dict['waveform'].dim() == 3: # [bs, nch, wlen]
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output_dict = self.forward(input_dict)
        output_dict['multihot_vector'] = self._get_top_prob(output_dict['probabilities'], pthre, nevent_range)
        return output_dict



