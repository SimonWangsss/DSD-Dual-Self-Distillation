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



class DualAdapter(nn.Module):
    def __init__(self, feature_d, adapter_dim):
        super().__init__()
        # 支路 1: 下采样 -> 激活 -> 上采样
        print("feature_d:",feature_d)
        self.branch1 = nn.Sequential(
            nn.Linear(feature_d, feature_d // adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_d // adapter_dim, feature_d, bias=False),
        )
        # 支路 2: 上采样 -> 激活 -> 下采样
        self.branch2 = nn.Sequential(
            nn.Linear(feature_d, feature_d * adapter_dim, bias=False),  # 先降维
            nn.ReLU(inplace=True),
            nn.Linear(feature_d * adapter_dim, feature_d, bias=False),  # 再升维
        )

    def forward(self, x):
        # 并联：两个支路计算后相加，形成残差
        return self.branch1(x) + self.branch2(x)


class M2dAt(PortableM2D):
    def __init__(
            self,
            weight_file,
            num_classes,
            finetuning_layers='head',  # 'head','backbone_out','all','1_blocks'...,'adapter','k_firstk'
            adapter_dim=None,
            ref_channel=None):
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.num_classes = num_classes
        self.ref_channel = ref_channel
        self.finetuning_layers = finetuning_layers
        self.adapter_dim = adapter_dim

        # === 重建 head ===
        self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)

        # === 定义 adapters（可选） ===
        self.adapters = nn.ModuleList()
        if adapter_dim is not None:
            for _ in self.backbone.blocks:
                self.adapters.append(DualAdapter(self.cfg.feature_d, adapter_dim))
            logger.info(f"DualAdapter modules created with dim={adapter_dim}")

        # === 收集模块顺序 ===
        modules = [
            self.backbone.cls_token,
            self.backbone.pos_embed,
            self.backbone.patch_embed,
            self.backbone.pos_drop,
            self.backbone.patch_drop,
            self.backbone.norm_pre,
        ]
        if self.adapters:
            for blk, adapter in zip(self.backbone.blocks, self.adapters):
                modules.append(blk)
                modules.append(adapter)
        else:
            for blk in self.backbone.blocks:
                modules.append(blk)
        modules += [self.backbone.norm]
        if hasattr(self.backbone, 'fc_norm'):
            modules.append(self.backbone.fc_norm)
        if hasattr(self.backbone, 'head_drop'):
            modules.append(self.backbone.head_drop)
        modules.append(self.head_norm)
        modules.append(self.head)
        self._modules_list = modules

        # === Step 1: 默认冻结所有参数 ===
        for module in self._modules_list:
            self._set_requires_grad(module, False)

        # === Step 2: 根据策略解冻 ===
        n_blocks = len(self.backbone.blocks)
        block_span = 2 if self.adapters else 1
        block_start = 6  # backbone.blocks 在 _modules_list 的起始位置

        if self.finetuning_layers == 'adapter' and self.adapters:
            # 仅解冻 adapters 和 head
            for idx, adapter in enumerate(self.adapters):
                self._set_requires_grad(adapter, True, name=f"adapter_{idx+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning mode: adapter only. Adapters + head unfrozen.")

        else:
            # 原有映射
            finetuning_modules_idx = {
                'head': len(self._modules_list) - 2,
                'backbone_out': len(self._modules_list) - 4,
                'all': 0
            }
            for i in range(1, n_blocks + 1):
                finetuning_modules_idx[f'{i}_blocks'] = block_start + (i - 1) * block_span

            # === 新增: k_firstk 模式 ===
            if self.finetuning_layers.endswith('_firstk'):
                try:
                    k = int(self.finetuning_layers.split('_')[0])
                except Exception:
                    raise ValueError(f"Invalid finetuning_layers format: {self.finetuning_layers}, "
                                     f"should be like '2_firstk'")

                k = min(k, n_blocks)
                for i in range(k):
                    target_idx = block_start + i * block_span
                    self._set_requires_grad(self._modules_list[target_idx], True, name=f"block_{i+1}")
                # head 通常要解冻
                self._set_requires_grad(self.head, True, name="head")
                logger.info(f"Fine-tuning mode: first {k} blocks + head unfrozen.")

            else:
                # 原有逻辑: 从 start_idx 往后全部解冻
                if self.finetuning_layers not in finetuning_modules_idx:
                    raise NotImplementedError(f"Unknown finetuning_layers '{self.finetuning_layers}'")
                start_idx = finetuning_modules_idx[self.finetuning_layers]
                for idx, module in enumerate(self._modules_list):
                    if idx >= start_idx:
                        block_idx = (idx - block_start) // block_span + 1
                        self._set_requires_grad(module, True, name=f"block_{block_idx}")
                logger.info(f"Fine-tuning mode: {self.finetuning_layers}, modules >= {start_idx} are unfrozen.")

    def _set_requires_grad(self, model, requiregrad, name=None):
        """Helper: 为 module 或 parameter 批量设置 requires_grad"""
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            num_params = sum(p.numel() for p in model.parameters())
            for p in model.parameters():
                p.requires_grad = requiregrad
            # 打印更详细的日志
            if requiregrad:
                module_name = model.__class__.__name__
                tag = f"{name} | " if name else ""
                print(f"解冻模块: {tag}{module_name} (参数数量: {num_params:,})")
    def forward(self, input_dict):
        batch_audio = input_dict['waveform']
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None
            batch_audio = batch_audio[:, self.ref_channel, :]

        # 提取特征：log-mel -> norm -> patch_embed
        x = self.to_log_mel_spec(batch_audio)
        x = self.normalize_batch(x)
        x = self.backbone.patch_embed(x)

        # 添加 position embedding
        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            fbins = self.backbone.grid_size()[0]
            frames = x.shape[1] // fbins
            dims = pos_embed.shape[-1]
            pos_embed = pos_embed.reshape(1, fbins, -1, dims)[:, :, :frames, :].reshape(1, fbins*frames, dims)
        x = x + pos_embed
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        # 逐层执行 block (及 adapter)
        if self.adapters:
            for blk, adapter in zip(self.backbone.blocks, self.adapters):
                x = blk(x)
                x = x + adapter(x)
        else:
            for blk in self.backbone.blocks:
                x = blk(x)

        x = self.backbone.norm(x)
        cls_feat = x[:, 0]
        logits = self.head(cls_feat)
        return {'probabilities': torch.sigmoid(logits)}

    # === 合并进来的多标签后处理方法 ===
    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        """
        将概率向量转为多热标签:
        - prob_vector: [batch_size, num_classes]
        - pthre: 概率阈值
        - nevent_range: [min_events, max_events]
        """
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
        for i in range(batch_size):
            probs = prob_vector[i]
            selected = (probs >= pthre).nonzero(as_tuple=True)[0]
            if len(selected) < nevent_range[0]:
                topk = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else:
                topk = selected[torch.argsort(probs[selected], descending=True)[:nevent_range[1]]]
            onehots[i, topk] = 1.
        return onehots

    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        """
        推理并生成概率 + 多热标签输出
        """
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output = self.forward(input_dict)
        output['multihot_vector'] = self._get_top_prob(
            output['probabilities'], pthre, nevent_range)
        return output