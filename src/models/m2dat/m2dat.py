from .portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn.functional as F
import itertools
import copy
import torch.nn as nn

import logging
logger = logging.getLogger(__name__)

class M2dAt(PortableM2D):
    # __init__ 完全保持 m2dat_sd.py 的原样，只添加必要的初始化
    def __init__(self,
                 weight_file,
                 num_classes,
                 finetuning_layers='head',
                 ref_channel=None,
                 self_distill=False,
                 distill_blocks="2,5,8",
                 temperature=2.0,
                 alpha_kd=0.3,
                 alpha_self_kd=0.0,
                 beta_feat=0.0,
                 gamma_aux=0.3,
                 kd_target='prob',
                 use_teacher_ema=True,
                 ema_decay=0.999,
                 aug_mode='student'  # <--- [新增] 增强模式: 'student', 'teacher', 'both', 'none'
                 ):
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.finetuning_layers = finetuning_layers
        self.num_classes = num_classes
        self.ref_channel = ref_channel

        self.self_distill = self_distill
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.alpha_self_kd = alpha_self_kd
        self.beta_feat = beta_feat
        self.gamma_aux = gamma_aux
        
        self.use_teacher_ema = use_teacher_ema
        self.ema_decay = ema_decay
        self.aug_mode = aug_mode  # <--- [新增] 保存参数

        self.head = torch.nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)

        modules = [self.backbone.cls_token, self.backbone.pos_embed, self.backbone.patch_embed,
                   self.backbone.pos_drop, self.backbone.patch_drop, self.backbone.norm_pre]
        for block in self.backbone.blocks: modules.append(block)
        modules.extend([self.backbone.norm, self.backbone.fc_norm, self.backbone.head_drop])
        modules.extend([self.head_norm, self.head])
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

        if self.self_distill:
            raw_indices = [s.strip() for s in str(distill_blocks).split(',') if s.strip() != '']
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
        
        # 构建 EMA 教师
        if self.use_teacher_ema:
            self._build_ema_teacher()

    def _build_ema_teacher(self):
        self.teacher_ema = copy.deepcopy(self).eval()
        for p in self.teacher_ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def ema_update(self):
        # 【修改前】
        # if not (getattr(self, 'self_distill', False) and hasattr(self, 'teacher_ema')):
        
        # 【修改后】只要有 teacher_ema 就更新
        if not hasattr(self, 'teacher_ema'):
            return
        m = float(getattr(self, 'ema_decay', 0.999))
        t_params = dict(self.teacher_ema.named_parameters())
        for n, p_s in self.named_parameters():
            p_t = t_params.get(n, None)
            if p_t is None: continue
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        t_bufs = dict(self.teacher_ema.named_buffers())
        for n, b_s in self.named_buffers():
            b_t = t_bufs.get(n, None)
            if b_t is None: continue
            if torch.is_floating_point(b_t):
                b_t.data.mul_(m).add_(b_s.data, alpha=1.0 - m)
            else:
                b_t.data.copy_(b_s.data)

    def _set_requires_grad(self, model, requiregrad):
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            for param in model.parameters():
                param.requires_grad = requiregrad

    def _aggregate_feat(self, x_block_out):
        return x_block_out[:, 1:, :].mean(1)

    # 核心修改：基于 m2dat_sd.py 的 forward，插入 SpecAugment
    def forward(self, input_dict):
        # 1. 获取音频数据
        if 'mixture' in input_dict:
            batch_audio = input_dict['mixture']
        elif 'waveform' in input_dict:
            batch_audio = input_dict['waveform']
        else:
             batch_audio = input_dict.get('waveform')

        # 2. 通道处理
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None
            batch_audio = batch_audio[:, self.ref_channel, :]
        
        # 3. 生成梅尔谱图 (基础视图)
        x_spec = self.to_log_mel_spec(batch_audio)
        x_spec = self.normalize_batch(x_spec)

        # 4. 数据增强逻辑 (根据 aug_mode 分配)
        spec_augment = input_dict.get('spec_augment_module', None)
        
        # 默认输入为干净谱图
        x_student_input = x_spec
        x_teacher_input = x_spec

        if self.training and spec_augment is not None and not isinstance(spec_augment, torch.nn.Identity):
            # 模式 A: Student 掩码 (Baseline)
            if self.aug_mode in ['student', 'both']:
                x_student_input = spec_augment(x_spec)
            
            # 模式 B: Teacher 掩码 (Reverse / Both)
            if self.aug_mode in ['teacher', 'both']:
                # 注意：如果是 'both'，这里再次调用 spec_augment(x_spec) 会生成一个【不同】的随机掩码
                # 这符合对比学习的逻辑（两个不同的增强视图）
                x_teacher_input = spec_augment(x_spec)

        # 5. 学生模型前向传播 (使用 x_student_input)
        x = self.backbone.patch_embed(x_student_input) # <--- 修改这里
        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            pos_embed = pos_embed[:, :x.shape[1], :]
        x = x + pos_embed
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        aux_logits, aux_feats = {}, {}
        for bi, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if self.self_distill and bi in getattr(self, 'distill_block_indices', []):
                feat_block = self._aggregate_feat(x)
                normed = self.aux_norms[f"b{bi}"](feat_block)
                logit_i = self.aux_heads[f"b{bi}"](normed)
                aux_logits[f"b{bi}"] = logit_i
                aux_feats[f"b{bi}"] = feat_block

        x = self.backbone.norm(x)
        final_feat = self._aggregate_feat(x)
        final_bn = self.head_norm(final_feat.unsqueeze(-1)).squeeze(-1)
        final_logits = self.head(final_bn)
        probs = torch.sigmoid(final_logits)

        output = {
            'probabilities': probs,
            'logits': final_logits,
            'aux_logits': aux_logits,
            'teacher_feat': final_feat,
            'aux_feats': aux_feats
        }

        # 6. 教师模型前向传播 (使用 x_teacher_input)
        if self.use_teacher_ema and self.training:
            with torch.no_grad():
                # 传入决定好的 teacher input
                t_logits = self.teacher_forward_manual(x_teacher_input) # <--- 修改这里
            output['teacher_logits'] = t_logits

        return output

    # 新增：教师模型的手动前向传播
    # 逻辑与学生模型完全一致，只是作用于 self.teacher_ema
    @torch.no_grad()
    def teacher_forward_manual(self, x_spec):
        # 使用 teacher_ema 的组件
        backbone = self.teacher_ema.backbone
        
        x = backbone.patch_embed(x_spec)
        pos_embed = backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            pos_embed = pos_embed[:, :x.shape[1], :]
        x = x + pos_embed
        cls_token = backbone.cls_token + backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        # 手动遍历 blocks
        for blk in backbone.blocks:
            x = blk(x)
        
        x = backbone.norm(x)
        feat = x[:, 1:, :].mean(1) # aggregate feat
        
        # 使用 teacher_ema 的 head
        feat_bn = self.teacher_ema.head_norm(feat.unsqueeze(-1)).squeeze(-1)
        logits = self.teacher_ema.head(feat_bn)
        return logits

    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
        for i in range(batch_size):
            probs = prob_vector[i]
            selected_indices = (probs >= pthre).nonzero(as_tuple=True)[0]
            if len(selected_indices) < nevent_range[0]:
                top_indices = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else:
                top_indices = selected_indices[torch.argsort(probs[selected_indices], descending=True)[:nevent_range[1]]]
            onehots[i, top_indices] = 1.
        return onehots

    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output_dict = self.forward(input_dict)
        output_dict['multihot_vector'] = self._get_top_prob(output_dict['probabilities'], pthre, nevent_range)
        return output_dict

