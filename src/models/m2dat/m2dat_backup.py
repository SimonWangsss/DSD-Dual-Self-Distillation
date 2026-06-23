from . portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn.functional as F
import itertools
import torch.nn as nn

import logging
logger = logging.getLogger(__name__)


import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
from .portable_m2d import PortableM2D

logger = logging.getLogger(__name__)

# === 1. 定义 DualAdapter ===
class DualAdapter(nn.Module):
    def __init__(self, feature_d, adapter_dim):
        super().__init__()
        # 支路 1: 下采样 -> 激活 -> 上采样
        self.branch1 = nn.Sequential(
            nn.Linear(feature_d, adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(adapter_dim, feature_d, bias=False),
        )
        # 支路 2: 同样结构（你也可以改成上采样→激活→下采样）
        self.branch2 = nn.Sequential(
            nn.Linear(feature_d, adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(adapter_dim, feature_d, bias=False),
        )

    def forward(self, x):
        return self.branch1(x) + self.branch2(x)


# === 2. 定义一个简单的 LoRA 层 ===
class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=4, alpha=1.0, bias=True):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 原始权重
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        # LoRA 权重
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.randn(out_features, r) * 0.02)

        # 冻结原始权重，只训练 LoRA 部分
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def forward(self, x):
        # 原始线性
        result = F.linear(x, self.weight, self.bias)
        # LoRA 分支
        lora_out = F.linear(x, self.lora_A.t(), None)    # [B*, r]
        lora_out = F.linear(lora_out, self.lora_B, None) # [B*, out_features]
        return result + self.scaling * lora_out


# === 3. 修改后的 M2dAt 类 ===
class M2dAt(PortableM2D):
    def __init__(
        self,
        weight_file,
        num_classes,
        finetuning_layers='head',     # 'head','backbone_out','all','1_blocks'...,'adapter','lora'
        adapter_dim=None,              # DualAdapter 的瓶颈维度
        lora_r=4,                      # LoRA 的秩
        lora_alpha=1.0,                # LoRA 的缩放系数
        ref_channel=None
    ):
        # 1. 父类初始化（构建 backbone + 默认 head_norm）
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.num_classes = num_classes
        self.ref_channel = ref_channel
        self.finetuning_layers = finetuning_layers

        # 2. 重建分类头
        self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)

        # 3. DualAdapter 与 LoRA 容器
        self.adapters = nn.ModuleList()
        self.loras    = nn.ModuleDict()

        # 3.1 如果选 adapter 模式，则为每个 Transformer block 创建 DualAdapter
        if adapter_dim is not None and finetuning_layers == 'adapter':
            for _ in self.backbone.blocks:
                self.adapters.append(DualAdapter(self.cfg.feature_d, adapter_dim))
            logger.info(f"[M2dAt] DualAdapter x{len(self.adapters)} created with dim={adapter_dim}")

        # 3.2 如果选 lora 模式，则为 head 和每个 block.attn.proj 创建 LoRALinear
        if finetuning_layers == 'lora':
            # head 上的 LoRA
            self.loras['head'] = LoRALinear(self.cfg.feature_d, self.num_classes, r=lora_r, alpha=lora_alpha, bias=True)
            # backbone 每个 block.attn.proj 上的 LoRA
            for idx, blk in enumerate(self.backbone.blocks):
                proj = blk.attn.proj
                self.loras[f'proj{idx}'] = LoRALinear(proj.in_features, proj.out_features, r=lora_r, alpha=lora_alpha, bias=True)
            logger.info(f"[M2dAt] LoRA modules created: head + {len(self.backbone.blocks)} proj")

        # 4. 把所有子模块按顺序收集到一个列表中，便于统一冻结/解冻
        modules = [
            self.backbone.cls_token,
            self.backbone.pos_embed,
            self.backbone.patch_embed,
            self.backbone.pos_drop,
            self.backbone.patch_drop,
            self.backbone.norm_pre,
        ]
        # 若有 adapters，就在每个 block 后插入 adapter
        if self.adapters:
            for blk, adapter in zip(self.backbone.blocks, self.adapters):
                modules.append(blk)
                modules.append(adapter)
        else:
            modules.extend(self.backbone.blocks)
        modules += [self.backbone.norm]
        if hasattr(self.backbone, 'fc_norm'): modules.append(self.backbone.fc_norm)
        if hasattr(self.backbone, 'head_drop'): modules.append(self.backbone.head_drop)
        modules.extend([self.head_norm, self.head])
        self._modules_list = modules

        # 5. 冻结所有参数
        for module in self._modules_list:
            self._set_requires_grad(module, False)
        # 5.1 冻结 DualAdapter 原始权重
        for adapter in self.adapters:
            self._set_requires_grad(adapter, False)
        # 5.2 冻结 LoRA 原始权重（本身在 LoRALinear 中已置 False）

        # 6. 根据 finetuning_layers 解冻对应部分
        if finetuning_layers == 'adapter' and self.adapters:
            # 仅解冻 DualAdapter + head
            for adapter in self.adapters:
                self._set_requires_grad(adapter, True)
            self._set_requires_grad(self.head, True)
            logger.info("[M2dAt] Fine-tuning mode: adapter only. Adapters + head unfrozen.")

        elif finetuning_layers == 'lora' and self.loras:
            # 仅解冻 LoRA + head
            for lora in self.loras.values():
                self._set_requires_grad(lora, True)
            self._set_requires_grad(self.head, True)
            logger.info("[M2dAt] Fine-tuning mode: lora only. LoRA modules + head unfrozen.")

        else:
            # 原有的 head / block-based / all 微调逻辑……
            finetuning_modules_idx = {
                'head': len(self._modules_list) - 2,
                'backbone_out': len(self._modules_list) - 4,
                'all': 0,
            }
            n_blocks = len(self.backbone.blocks)
            for i in range(1, n_blocks + 1):
                # 如果有 adapter，则每个 blk 占 2 个槽，否则一一对应
                stride = 2 if self.adapters else 1
                finetuning_modules_idx[f'{i}_blocks'] = 6 + (i - 1) * stride
            if self.finetuning_layers not in finetuning_modules_idx:
                raise NotImplementedError(f"Unknown finetuning_layers '{self.finetuning_layers}'")
            start_idx = finetuning_modules_idx[self.finetuning_layers]
            for idx, module in enumerate(self._modules_list):
                if idx >= start_idx:
                    self._set_requires_grad(module, True)
            logger.info(f"[M2dAt] Fine-tuning mode: {self.finetuning_layers}, modules >= {start_idx} unfrozen.")

    def _set_requires_grad(self, model, requiregrad):
        """Helper: 为 module 或 parameter 批量设置 requires_grad"""
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            for p in model.parameters():
                p.requires_grad = requiregrad

    def forward(self, input_dict):
        """前向：插入 adapter / LoRA 时要在对应位置加上残差"""
        waveform = input_dict['waveform']
        if waveform.dim() == 3:
            assert self.ref_channel is not None
            waveform = waveform[:, self.ref_channel, :]

        # 1. Mel-spectrogram + 归一化 + patch_embed
        x = self.to_log_mel_spec(waveform)
        x = self.normalize_batch(x)
        x = self.backbone.patch_embed(x)

        # 2. 加位置编码 + cls token
        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            fb, dims = self.backbone.grid_size()[0], pos_embed.shape[-1]
            frames = x.shape[1] // fb
            pos_embed = pos_embed.reshape(1, fb, -1, dims)[:, :, :frames, :].reshape(1, fb*frames, dims)
        x = x + pos_embed
        cls = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls.expand(x.size(0), -1, -1), x), dim=1)

        # 3. 逐层 block，并在需要时加 adapter 或 LoRA
        for idx, blk in enumerate(self.backbone.blocks):
            x = blk(x)

            # adapter 模式：加 DualAdapter
            if self.finetuning_layers == 'adapter':
                x = x + self.adapters[idx](x[:,0,:]).unsqueeze(1)  # 只对 cls token 分支 or 整个序列视情况

            # lora 模式：加 LoRA 在 attn.proj 输出上
            elif self.finetuning_layers == 'lora':
                name = f'proj{idx}'
                lora = self.loras.get(name, None)
                if lora is not None:
                    B, N, D = x.shape
                    flat = x.reshape(-1, D)
                    lora_out = lora(flat).reshape(B, N, D)
                    x = x + lora_out

        x = self.backbone.norm(x)
        cls_feat = x[:, 0]  # 拿 cls token 特征

        # 4. head + 可选 LoRA on head
        logits = self.head(cls_feat)
        if self.finetuning_layers == 'lora' and 'head' in self.loras:
            logits = logits + self.loras['head'](cls_feat)

        return {'probabilities': torch.sigmoid(logits)}

    # 保留原有的多标签后处理与 predict 方法……
    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
        for i in range(batch_size):
            probs = prob_vector[i]
            sel = (probs >= pthre).nonzero(as_tuple=True)[0]
            if len(sel) < nevent_range[0]:
                topk = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else:
                topk = sel[torch.argsort(probs[sel], descending=True)[:nevent_range[1]]]
            onehots[i, topk] = 1.
        return onehots

    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        out = self.forward(input_dict)
        out['multihot_vector'] = self._get_top_prob(out['probabilities'], pthre, nevent_range)
        return out



# class DualAdapter(nn.Module):
#     def __init__(self, feature_d, adapter_dim):
#         super().__init__()
#         # 支路 1: 下采样 -> 激活 -> 上采样
#         self.branch1 = nn.Sequential(
#             nn.Linear(feature_d, adapter_dim, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(adapter_dim, feature_d, bias=False),
#         )
#         # 支路 2: 上采样 -> 激活 -> 下采样
#         self.branch2 = nn.Sequential(
#             nn.Linear(feature_d, adapter_dim, bias=False),  # 先降维
#             nn.ReLU(inplace=True),
#             nn.Linear(adapter_dim, feature_d, bias=False),  # 再升维
#         )

#     def forward(self, x):
#         # 并联：两个支路计算后相加，形成残差
#         return self.branch1(x) + self.branch2(x)

# class M2dAt(PortableM2D):
#     def __init__(
#             self,
#             weight_file,
#             num_classes,
#             finetuning_layers='head',  # 'head','backbone_out','all','1_blocks'...,'adapter'
#             adapter_dim=None,
#             ref_channel=None):
#         # 1. 父类初始化（构建 backbone + 默认 head）
#         super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
#         self.num_classes = num_classes
#         self.ref_channel = ref_channel
#         self.finetuning_layers = finetuning_layers
#         self.adapter_dim = adapter_dim

#         # 2. 重建分类头
#         self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
#         trunc_normal_(self.head.weight, std=2e-5)

#         # 3. 定义 Adapter（可选）
#         self.adapters = nn.ModuleList()
#         if adapter_dim is not None:
#             for _ in self.backbone.blocks:
#                 self.adapters.append(DualAdapter(self.cfg.feature_d, adapter_dim))
#             logger.info(f"DualAdapter modules created with dim={adapter_dim}")

#         # 4. 收集模块顺序
#         modules = [
#             self.backbone.cls_token,
#             self.backbone.pos_embed,
#             self.backbone.patch_embed,
#             self.backbone.pos_drop,
#             self.backbone.patch_drop,
#             self.backbone.norm_pre,
#         ]
#         # 如果有 adapters，则 interleave blocks and adapters
#         if self.adapters:
#             for blk, adapter in zip(self.backbone.blocks, self.adapters):
#                 modules.append(blk)
#                 modules.append(adapter)
#         else:
#             # 解冻所有 adapters，以便在 block-based 模式下同时微调 adapter
#             for adapter in self.adapters:
#                 self._set_requires_grad(adapter, True)
#             # 原有微调逻辑
#             modules.extend(list(self.backbone.blocks))
#         modules += [self.backbone.norm]
#         if hasattr(self.backbone, 'fc_norm'):
#             modules.append(self.backbone.fc_norm)
#         if hasattr(self.backbone, 'head_drop'):
#             modules.append(self.backbone.head_drop)
#         modules.append(self.head_norm)
#         modules.append(self.head)
#         self._modules_list = modules

#         # 5. 冻结或解冻参数
#         # 5.1 冻结所有
#         for module in self._modules_list:
#             self._set_requires_grad(module, False)
#         # 5.2 根据策略解冻
#         if self.finetuning_layers == 'adapter' and self.adapters:
#             # 仅解冻 adapters 和 head
#             for adapter in self.adapters:
#                 self._set_requires_grad(adapter, True)
#             self._set_requires_grad(self.head, True)
#             logger.info("Fine-tuning mode: adapter only. Adapters + head unfrozen.")
#         else:
#             # 原有微调逻辑
#             # 构建映射
#             finetuning_modules_idx = {
#                 'head': len(self._modules_list) - 2,
#                 'backbone_out': len(self._modules_list) - 4,
#                 'all': 0
#             }
#             n_blocks = len(self.backbone.blocks)
#             for i in range(1, n_blocks + 1):
#                 # 如果有 adapters，blocks 和 adapters 交错，每对占2个位置
#                 finetuning_modules_idx[f'{i}_blocks'] = (
#                     6 + (i - 1) * (2 if self.adapters else 1)
#                 )
#             if self.finetuning_layers not in finetuning_modules_idx:
#                 raise NotImplementedError(f"Unknown finetuning_layers '{self.finetuning_layers}'")
#             start_idx = finetuning_modules_idx[self.finetuning_layers]
#             for idx, module in enumerate(self._modules_list):
#                 if idx >= start_idx:
#                     self._set_requires_grad(module, True)
#             logger.info(f"Fine-tuning mode: {self.finetuning_layers}, modules >= {start_idx} are unfrozen.")

#     def _set_requires_grad(self, model, requiregrad):
#         """
#         Helper to set requires_grad for a module or Parameter.
#         """
#         if isinstance(model, torch.nn.parameter.Parameter):
#             model.requires_grad = requiregrad
#         else:
#             for param in model.parameters():
#                 param.requires_grad = requiregrad

#     def forward(self, input_dict):
#         batch_audio = input_dict['waveform']
#         if batch_audio.dim() == 3:
#             assert self.ref_channel is not None
#             batch_audio = batch_audio[:, self.ref_channel, :]

#         # 提取特征：log-mel -> norm -> patch_embed
#         x = self.to_log_mel_spec(batch_audio)
#         x = self.normalize_batch(x)
#         x = self.backbone.patch_embed(x)

#         # 添加 position embedding
#         pos_embed = self.backbone.pos_embed[:, 1:, :]
#         if x.shape[1] < pos_embed.shape[1]:
#             fbins = self.backbone.grid_size()[0]
#             frames = x.shape[1] // fbins
#             dims = pos_embed.shape[-1]
#             pos_embed = pos_embed.reshape(1, fbins, -1, dims)[:, :, :frames, :].reshape(1, fbins*frames, dims)
#         x = x + pos_embed
#         cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
#         x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

#         # 逐层执行 block (及 adapter)
#         if self.adapters:
#             for blk, adapter in zip(self.backbone.blocks, self.adapters):
#                 x = blk(x)
#                 x = x + adapter(x)
#         else:
#             for blk in self.backbone.blocks:
#                 x = blk(x)

#         x = self.backbone.norm(x)
#         cls_feat = x[:, 0]
#         logits = self.head(cls_feat)
#         return {'probabilities': torch.sigmoid(logits)}

#     # === 合并进来的多标签后处理方法 ===
#     def _get_top_prob(self, prob_vector, pthre, nevent_range):
#         """
#         将概率向量转为多热标签:
#         - prob_vector: [batch_size, num_classes]
#         - pthre: 概率阈值
#         - nevent_range: [min_events, max_events]
#         """
#         batch_size, n_classes = prob_vector.shape
#         onehots = torch.zeros_like(prob_vector)
#         for i in range(batch_size):
#             probs = prob_vector[i]
#             selected = (probs >= pthre).nonzero(as_tuple=True)[0]
#             if len(selected) < nevent_range[0]:
#                 topk = torch.argsort(probs, descending=True)[:nevent_range[0]]
#             else:
#                 topk = selected[torch.argsort(probs[selected], descending=True)[:nevent_range[1]]]
#             onehots[i, topk] = 1.
#         return onehots

#     def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
#         """
#         推理并生成概率 + 多热标签输出
#         """
#         if input_dict['waveform'].dim() == 3:
#             input_dict['waveform'] = input_dict['waveform'][:, 0, :]
#         output = self.forward(input_dict)
#         output['multihot_vector'] = self._get_top_prob(
#             output['probabilities'], pthre, nevent_range)
#         return output





# class M2dAt(PortableM2D):
#     def __init__(
#             self,
#             weight_file,
#             num_classes,
#             finetuning_layers='head',  # 'head','backbone_out','all','1_blocks'...,'adapter'
#             adapter_dim=None,
#             ref_channel=None):
#         # 1. 父类初始化（构建 backbone + 默认 head）
#         super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
#         self.num_classes = num_classes
#         self.ref_channel = ref_channel
#         self.finetuning_layers = finetuning_layers
#         self.adapter_dim = adapter_dim

#         # 2. 重建分类头
#         self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
#         trunc_normal_(self.head.weight, std=2e-5)

#         # 3. 定义 Adapter（可选）
#         self.adapters = nn.ModuleList()
#         if self.adapter_dim is not None:
#             for _ in self.backbone.blocks:
#                 down = nn.Linear(self.cfg.feature_d, self.adapter_dim, bias=False)
#                 up = nn.Linear(self.adapter_dim, self.cfg.feature_d, bias=False)
#                 act = nn.ReLU(inplace=True)
#                 self.adapters.append(nn.Sequential(down, act, up))
#             logger.info(f"Adapter modules created with dim={self.adapter_dim}")

#         # 4. 收集模块顺序
#         modules = [
#             self.backbone.cls_token,
#             self.backbone.pos_embed,
#             self.backbone.patch_embed,
#             self.backbone.pos_drop,
#             self.backbone.patch_drop,
#             self.backbone.norm_pre,
#         ]
#         # 如果有 adapters，则 interleave blocks and adapters
#         if self.adapters:
#             for blk, adapter in zip(self.backbone.blocks, self.adapters):
#                 modules.append(blk)
#                 modules.append(adapter)
#         else:
#             modules.extend(list(self.backbone.blocks))
#         modules += [self.backbone.norm]
#         if hasattr(self.backbone, 'fc_norm'):
#             modules.append(self.backbone.fc_norm)
#         if hasattr(self.backbone, 'head_drop'):
#             modules.append(self.backbone.head_drop)
#         modules.append(self.head_norm)
#         modules.append(self.head)
#         self._modules_list = modules

#         # 5. 冻结或解冻参数
#         # 5.1 冻结所有
#         for module in self._modules_list:
#             self._set_requires_grad(module, False)
#         # 5.2 根据策略解冻
#         if self.finetuning_layers == 'adapter' and self.adapters:
#             # 仅解冻 adapters 和 head
#             for adapter in self.adapters:
#                 self._set_requires_grad(adapter, True)
#             self._set_requires_grad(self.head, True)
#             logger.info("Fine-tuning mode: adapter only. Adapters + head unfrozen.")
#         else:
#             # 原有微调逻辑
#             # 构建映射
#             finetuning_modules_idx = {
#                 'head': len(self._modules_list) - 2,
#                 'backbone_out': len(self._modules_list) - 4,
#                 'all': 0
#             }
#             n_blocks = len(self.backbone.blocks)
#             for i in range(1, n_blocks + 1):
#                 # 如果有 adapters，blocks 和 adapters 交错，每对占2个位置
#                 finetuning_modules_idx[f'{i}_blocks'] = (
#                     6 + (i - 1) * (2 if self.adapters else 1)
#                 )
#             if self.finetuning_layers not in finetuning_modules_idx:
#                 raise NotImplementedError(f"Unknown finetuning_layers '{self.finetuning_layers}'")
#             start_idx = finetuning_modules_idx[self.finetuning_layers]
#             for idx, module in enumerate(self._modules_list):
#                 if idx >= start_idx:
#                     self._set_requires_grad(module, True)
#             logger.info(f"Fine-tuning mode: {self.finetuning_layers}, modules >= {start_idx} are unfrozen.")

#     def _set_requires_grad(self, model, requiregrad):
#         """
#         Helper to set requires_grad for a module or Parameter.
#         """
#         if isinstance(model, torch.nn.parameter.Parameter):
#             model.requires_grad = requiregrad
#         else:
#             for param in model.parameters():
#                 param.requires_grad = requiregrad

#     def forward(self, input_dict):
#         batch_audio = input_dict['waveform']
#         if batch_audio.dim() == 3:
#             assert self.ref_channel is not None
#             batch_audio = batch_audio[:, self.ref_channel, :]

#         # 提取特征：log-mel -> norm -> patch_embed
#         x = self.to_log_mel_spec(batch_audio)
#         x = self.normalize_batch(x)
#         x = self.backbone.patch_embed(x)

#         # 添加 position embedding
#         pos_embed = self.backbone.pos_embed[:, 1:, :]
#         if x.shape[1] < pos_embed.shape[1]:
#             fbins = self.backbone.grid_size()[0]
#             frames = x.shape[1] // fbins
#             dims = pos_embed.shape[-1]
#             pos_embed = pos_embed.reshape(1, fbins, -1, dims)[:, :, :frames, :].reshape(1, fbins*frames, dims)
#         x = x + pos_embed
#         cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
#         x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

#         # 逐层执行 block (及 adapter)
#         if self.adapters:
#             for blk, adapter in zip(self.backbone.blocks, self.adapters):
#                 x = blk(x)
#                 x = x + adapter(x)
#         else:
#             for blk in self.backbone.blocks:
#                 x = blk(x)

#         x = self.backbone.norm(x)
#         cls_feat = x[:, 0]
#         logits = self.head(cls_feat)
#         return {'probabilities': torch.sigmoid(logits)}

#     # === 合并进来的多标签后处理方法 ===
#     def _get_top_prob(self, prob_vector, pthre, nevent_range):
#         """
#         将概率向量转为多热标签:
#         - prob_vector: [batch_size, num_classes]
#         - pthre: 概率阈值
#         - nevent_range: [min_events, max_events]
#         """
#         batch_size, n_classes = prob_vector.shape
#         onehots = torch.zeros_like(prob_vector)
#         for i in range(batch_size):
#             probs = prob_vector[i]
#             selected = (probs >= pthre).nonzero(as_tuple=True)[0]
#             if len(selected) < nevent_range[0]:
#                 topk = torch.argsort(probs, descending=True)[:nevent_range[0]]
#             else:
#                 topk = selected[torch.argsort(probs[selected], descending=True)[:nevent_range[1]]]
#             onehots[i, topk] = 1.
#         return onehots

#     def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
#         """
#         推理并生成概率 + 多热标签输出
#         """
#         if input_dict['waveform'].dim() == 3:
#             input_dict['waveform'] = input_dict['waveform'][:, 0, :]
#         output = self.forward(input_dict)
#         output['multihot_vector'] = self._get_top_prob(
#             output['probabilities'], pthre, nevent_range)
#         return output


# class M2dAt(PortableM2D):
#     def __init__(self,
#                  weight_file,
#                  num_classes,
#                  finetuning_layers='head', # head, backbone_out, 1_blocks, 2_blocks, ..., 15_blocks, all
#                  ref_channel=None,
#                  ):
#         super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
#         self.finetuning_layers = finetuning_layers
#         self.num_classes = num_classes
#         self.ref_channel = ref_channel

#         self.head = torch.nn.Linear(self.cfg.feature_d, self.num_classes)
        
#         trunc_normal_(self.head.weight, std=2e-5)
        
#         modules = [self.backbone.cls_token, self.backbone.pos_embed, self.backbone.patch_embed, self.backbone.pos_drop, self.backbone.patch_drop, self.backbone.norm_pre] # 0-5
#         for block in self.backbone.blocks: modules.append(block) # 6-17
#         modules.extend([self.backbone.norm, self.backbone.fc_norm, self.backbone.head_drop]) # 18-20
#         modules.extend([self.head_norm, self.head]) # 21-22
#         self.md = modules

#         finetuning_modules_idx = {
#             'head': 21, # modules ~18 is frozen
#             'backbone_out': 18,
#             'all': 0,
#         }
#         for i in range(1, len(self.backbone.blocks) + 1):
#             finetuning_modules_idx[f'{i}_blocks'] = 17 - i + 1
#         self.finetuning_modules_idx = finetuning_modules_idx
#         if self.finetuning_layers in finetuning_modules_idx.keys():
#             logger.info(f'finetuning: {self.finetuning_layers}')
#             modules_idx = finetuning_modules_idx[self.finetuning_layers]
#             for i, module in enumerate(modules):
#                 self._set_requires_grad(module, i >= modules_idx) # from modules_idx, set requires grad == True
#         else:
#             raise NotImplementedError(f"finetuning_layers mode '{self.finetuning_layers}' has not been implemented")
    
    
#     def _set_requires_grad(self, model, requiregrad):
#         if isinstance(model, torch.nn.parameter.Parameter): model.requires_grad = requiregrad
#         else:
#             for param in model.parameters(): param.requires_grad = requiregrad

    
#     # copy from PortableM2D, change input output to dict
#     # def forward(self, batch_audio, average_per_time_frame=False):
#     def forward(self, input_dict):
#         batch_audio = input_dict['waveform'] # [bs, wlen] or [bs, nch, wlen]
#         if batch_audio.dim() == 3:
#             assert self.ref_channel is not None
#             batch_audio = batch_audio[:, self.ref_channel, :] # [bs, wlen]
#         x = self.encode(batch_audio, average_per_time_frame=False)
#         x = x.mean(1)  # B, D
#         x = self.head_norm(x.unsqueeze(-1)).squeeze(-1)
#         x = self.head(x)
        
#         x = torch.sigmoid(x)

#         output_dict = {'probabilities': x}
#         return output_dict

#     def _get_top_prob(self, prob_vector, pthre, nevent_range):
#         # prob_vector [bs, nclasses]
#         batch_size, n_classes = prob_vector.shape
#         onehots = torch.zeros_like(prob_vector)
    
#         # Get the top probabilities and their indices
#         for i in range(batch_size):
#             probs = prob_vector[i]
#             selected_indices = (probs >= pthre).nonzero(as_tuple=True)[0]
    
#             if len(selected_indices) < nevent_range[0]: # Select at least nevent_range[0] with highest probability
#                 top_indices = torch.argsort(probs, descending=True)[:nevent_range[0]]
#             else: # Select at most nevent_range[1] from those exceeding threshold
#                 top_indices = selected_indices[torch.argsort(probs[selected_indices], descending=True)[:nevent_range[1]]]
#             onehots[i, top_indices] = 1.
#         return onehots

#     def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]): # remove the above function later
#         if input_dict['waveform'].dim() == 3: # [bs, nch, wlen]
#             input_dict['waveform'] = input_dict['waveform'][:, 0, :]
#         output_dict = self.forward(input_dict)
#         output_dict['multihot_vector'] = self._get_top_prob(output_dict['probabilities'], pthre, nevent_range)
#         return output_dict



