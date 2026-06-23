from .portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn as nn
import logging
from timm.models.vision_transformer import Block

logger = logging.getLogger(__name__)


# ============================================================
# 1. DualAdapter 定义
# ============================================================
class DualAdapter(nn.Module):
    """
    双支路 Adapter：一个降维-升维，一个升维-降维。
    """
    def __init__(self, feature_d, adapter_dim):
        super().__init__()
        # self.branch1 = nn.Sequential(
        #     nn.Linear(feature_d, feature_d // adapter_dim, bias=False),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(feature_d // adapter_dim, feature_d, bias=False),
        # )
        self.branch2 = nn.Sequential(
            nn.Linear(feature_d, feature_d * adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_d * adapter_dim, feature_d, bias=False),
        )

    def forward(self, x):
        return self.branch2(x)
        # return self.branch1(x)
        # return self.branch1(x) + self.branch2(x)


# ============================================================
# 2. ParallelAdapterBlock 定义
# ============================================================
class ParallelAdapterBlock(Block):
    """
    Transformer Block + Adapter 并行结构
    (Adapter 与 FFN 共享同一输入，输出并联后残差相加)
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, adapter=None, **kwargs):
        super().__init__(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, **kwargs)
        self.adapter = adapter

    def forward(self, x):
        # === Self-Attention 段 ===
        x = x + self.attn(self.norm1(x))

        # === FFN + Adapter 并行段 ===
        y = self.norm2(x)
        if self.adapter is not None:
            mlp_out = self.mlp(y)
            ada_out = self.adapter(y)
            x = x + mlp_out + ada_out
        else:
            x = x + self.mlp(y)
        return x


# ============================================================
# 3. M2dAt 主体
# ============================================================
class M2dAt(PortableM2D):
    def __init__(
            self,
            weight_file,
            num_classes,
            finetuning_layers='head',   # 'head','adapter','all','1_blocks','adapter_last2','adapter_first2'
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

        # === 替换 backbone.blocks 为 ParallelAdapterBlock ===
        new_blocks = nn.ModuleList()
        for i, blk in enumerate(self.backbone.blocks):
            adapter = DualAdapter(self.cfg.feature_d, adapter_dim) if adapter_dim else None
            new_blk = ParallelAdapterBlock(
                dim=blk.norm1.normalized_shape[0],
                num_heads=blk.attn.num_heads,
                mlp_ratio=blk.mlp.fc1.out_features / blk.mlp.fc1.in_features,
                adapter=adapter
            )
            # 拷贝原 block 权重
            new_blk.load_state_dict(blk.state_dict(), strict=False)
            new_blocks.append(new_blk)
        self.backbone.blocks = new_blocks

        logger.info(f"Backbone replaced with ParallelAdapterBlock (adapter_dim={adapter_dim})")

        # === 收集模块顺序（用于冻结控制） ===
        modules = [
            self.backbone.cls_token,
            self.backbone.pos_embed,
            self.backbone.patch_embed,
            self.backbone.pos_drop,
            self.backbone.patch_drop,
            self.backbone.norm_pre,
        ]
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

        # === Step 2: 解冻策略 ===
        n_blocks = len(self.backbone.blocks)
        block_start = 6

        # ----------------------------------------------------
        # 模式1：只训练 Adapter + Head
        # ----------------------------------------------------
        if self.finetuning_layers == 'adapter':
            for idx, blk in enumerate(self.backbone.blocks):
                if hasattr(blk, 'adapter') and blk.adapter is not None:
                    self._set_requires_grad(blk.adapter, True, name=f"adapter_{idx+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning mode: adapter only (ParallelAdapterBlock内部).")

        # ----------------------------------------------------
        # 模式2：训练所有 Adapter + 最后2层 Backbone + Head
        # ----------------------------------------------------
        elif self.finetuning_layers == 'adapter_last2':
            for idx, blk in enumerate(self.backbone.blocks):
                if hasattr(blk, 'adapter') and blk.adapter is not None:
                    self._set_requires_grad(blk.adapter, True, name=f"adapter_{idx+1}")
            for i in range(n_blocks - 2, n_blocks):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning mode: all adapters + last 2 backbone blocks + head unfrozen.")

        # ----------------------------------------------------
        # 模式3：训练所有 Adapter + 前2层 Backbone + Head ✅（新增）
        # ----------------------------------------------------
        elif self.finetuning_layers == 'adapter_first2':
            for idx, blk in enumerate(self.backbone.blocks):
                if hasattr(blk, 'adapter') and blk.adapter is not None:
                    self._set_requires_grad(blk.adapter, True, name=f"adapter_{idx+1}")
            for i in range(0, min(2, n_blocks)):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning mode: all adapters + first 2 backbone blocks + head unfrozen.")

        # ----------------------------------------------------
        # 模式4：head / all / n_blocks / k_firstk 通用逻辑
        # ----------------------------------------------------
        else:
            finetuning_modules_idx = {'head': len(self._modules_list) - 2, 'all': 0}
            for i in range(1, n_blocks + 1):
                finetuning_modules_idx[f'{i}_blocks'] = block_start + (i - 1)

            if self.finetuning_layers.endswith('_firstk'):
                try:
                    k = int(self.finetuning_layers.split('_')[0])
                except Exception:
                    raise ValueError(f"Invalid finetuning_layers format: {self.finetuning_layers}")
                k = min(k, n_blocks)
                for i in range(k):
                    self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
                self._set_requires_grad(self.head, True, name="head")
                logger.info(f"Fine-tuning mode: first {k} blocks + head unfrozen.")
            else:
                if self.finetuning_layers not in finetuning_modules_idx:
                    raise NotImplementedError(f"Unknown finetuning_layers '{self.finetuning_layers}'")
                start_idx = finetuning_modules_idx[self.finetuning_layers]
                for idx, module in enumerate(self._modules_list):
                    if idx >= start_idx:
                        self._set_requires_grad(module, True)
                logger.info(f"Fine-tuning mode: {self.finetuning_layers} 解冻完成.")

    # ============================================================
    # 工具函数
    # ============================================================
    def _set_requires_grad(self, model, requiregrad, name=None):
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            num_params = sum(p.numel() for p in model.parameters())
            for p in model.parameters():
                p.requires_grad = requiregrad
            if requiregrad:
                tag = f"{name} | " if name else ""
                print(f"解冻模块: {tag}{model.__class__.__name__} (参数数量: {num_params:,})")

    # ============================================================
    # 前向计算
    # ============================================================
    def forward(self, input_dict):
        batch_audio = input_dict['waveform']
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None
            batch_audio = batch_audio[:, self.ref_channel, :]

        x = self.to_log_mel_spec(batch_audio)
        x = self.normalize_batch(x)
        x = self.backbone.patch_embed(x)

        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            fbins = self.backbone.grid_size()[0]
            frames = x.shape[1] // fbins
            dims = pos_embed.shape[-1]
            pos_embed = pos_embed.reshape(1, fbins, -1, dims)[:, :, :frames, :].reshape(1, fbins*frames, dims)
        x = x + pos_embed
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        for blk in self.backbone.blocks:
            x = blk(x)

        x = self.backbone.norm(x)
        cls_feat = x[:, 0]
        logits = self.head(cls_feat)
        return {'probabilities': torch.sigmoid(logits)}

    # ============================================================
    # 预测与后处理
    # ============================================================
    def _get_top_prob(self, prob_vector, pthre, nevent_range):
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
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output = self.forward(input_dict)
        output['multihot_vector'] = self._get_top_prob(
            output['probabilities'], pthre, nevent_range)
        return output
