import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.layers import trunc_normal_
from .portable_m2d import PortableM2D
import logging

logger = logging.getLogger(__name__)


# ========== LoRA 线性层 ==========
class LoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, r=8, lora_alpha=16, lora_dropout=0.0):
        super().__init__(in_features, out_features, bias=False)
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()
        if r > 0:
            self.lora_A = nn.Linear(in_features, r, bias=False)
            self.lora_B = nn.Linear(r, out_features, bias=False)
            self.scaling = lora_alpha / r
            self.weight.requires_grad = False
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        else:
            self.lora_A = None
            self.lora_B = None
            self.scaling = 1

    def forward(self, x):
        result = F.linear(x, self.weight)
        if self.r > 0:
            result += self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return result


# ========== DualAdapter ==========
class DualAdapter(nn.Module):
    def __init__(self, feature_d, adapter_dim):
        super().__init__()
        print("feature_d:", feature_d)
        self.branch1 = nn.Sequential(
            nn.Linear(feature_d, feature_d // adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_d // adapter_dim, feature_d, bias=False),
        )
        self.branch2 = nn.Sequential(
            nn.Linear(feature_d, feature_d * adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_d * adapter_dim, feature_d, bias=False),
        )

    def forward(self, x):
        return self.branch1(x) + self.branch2(x)


# ========== M2dAt 主体 ==========
class M2dAt(PortableM2D):
    def __init__(
        self,
        weight_file,
        num_classes,
        finetuning_layers='head',  # 支持: head / adapter / all / i_blocks / k_firstk / lora_only
        adapter_dim=None,
        ref_channel=None,
        lora_config=None,
    ):
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.num_classes = num_classes
        self.ref_channel = ref_channel
        self.finetuning_layers = finetuning_layers
        self.adapter_dim = adapter_dim
        self.lora_config = lora_config or {}

        # === Head ===
        self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)

        # === Adapters ===
        self.adapters = nn.ModuleList()
        if adapter_dim is not None:
            for _ in self.backbone.blocks:
                self.adapters.append(DualAdapter(self.cfg.feature_d, adapter_dim))
            logger.info(f"DualAdapter modules created with dim={adapter_dim}")

        # === LoRA 注入 ===
        if self.lora_config.get("enable", False):
            self._inject_lora_into_backbone()

        # === 构建模块列表 ===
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

        # === Step 1: 冻结全部 ===
        for module in self._modules_list:
            self._set_requires_grad(module, False)

        # === Step 2: 应用解冻策略 ===
        self._apply_finetuning_policy()

        # === Step 3: 打印参数统计 ===
        self._print_trainable_ratio()

    # -------------------------------------------------------------
    #  LoRA 注入
    # -------------------------------------------------------------
    def _inject_lora_into_backbone(self):
        target_blocks = self.lora_config.get("target_blocks", [])
        r = self.lora_config.get("r", 8)
        alpha = self.lora_config.get("alpha", 16)
        dropout = self.lora_config.get("dropout", 0.0)

        for i, blk in enumerate(self.backbone.blocks):
            if i in target_blocks:
                if hasattr(blk, "attn") and hasattr(blk.attn, "qkv"):
                    blk.attn.qkv = LoRALinear(
                        blk.attn.qkv.in_features, blk.attn.qkv.out_features,
                        r=r, lora_alpha=alpha, lora_dropout=dropout
                    )
                    print(f"🔹 LoRA injected into block {i} attn.qkv")
                if hasattr(blk, "mlp") and hasattr(blk.mlp, "fc1"):
                    blk.mlp.fc1 = LoRALinear(
                        blk.mlp.fc1.in_features, blk.mlp.fc1.out_features,
                        r=r, lora_alpha=alpha, lora_dropout=dropout
                    )
                    print(f"🔹 LoRA injected into block {i} mlp.fc1")
        logger.info(f"LoRA enabled on blocks {target_blocks}")

    # -------------------------------------------------------------
    #  解冻策略逻辑
    # -------------------------------------------------------------
    def _apply_finetuning_policy(self):
        n_blocks = len(self.backbone.blocks)
        block_span = 2 if self.adapters else 1
        block_start = 6

        # 全部冻结
        for module in self._modules_list:
            self._set_requires_grad(module, False)

        # LoRA 参数解冻
        if self.lora_config.get("enable", False):
            for n, p in self.named_parameters():
                if "lora_" in n:
                    p.requires_grad = True
                    print(f"解冻 LoRA 参数: {n} ({p.numel():,} params)")

        # === 建立 finetuning 索引 ===
        finetuning_modules_idx = {
            'head': len(self._modules_list) - 2,
            'backbone_out': len(self._modules_list) - 4,
            'all': 0
        }
        for i in range(1, n_blocks + 1):
            finetuning_modules_idx[f'{i}_blocks'] = block_start + (i - 1) * block_span

        # === 不同策略 ===
        if self.finetuning_layers == "adapter" and self.adapters:
            for idx, adapter in enumerate(self.adapters):
                self._set_requires_grad(adapter, True, name=f"adapter_{idx+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning: adapter + head")

        elif self.finetuning_layers.endswith("_firstk"):
            k = int(self.finetuning_layers.split("_")[0])
            for i in range(k):
                target_idx = block_start + i * block_span
                self._set_requires_grad(self._modules_list[target_idx], True, name=f"block_{i+1}")
            self._set_requires_grad(self.head, True, name="head")
            logger.info(f"Fine-tuning: first {k} blocks + head")

        elif self.finetuning_layers in finetuning_modules_idx:
            start_idx = finetuning_modules_idx[self.finetuning_layers]
            for idx, module in enumerate(self._modules_list):
                if idx >= start_idx:
                    block_idx = (idx - block_start) // block_span + 1
                    self._set_requires_grad(module, True, name=f"block_{block_idx}")
            logger.info(f"Fine-tuning mode: {self.finetuning_layers}, modules >= {start_idx} are unfrozen.")

        elif self.finetuning_layers == "all":
            for module in self._modules_list:
                self._set_requires_grad(module, True)
            logger.info("Fine-tuning: all parameters")

        elif self.finetuning_layers in ["none", "lora_only"]:
            logger.info("Fine-tuning: LoRA only, all base parameters frozen.")

        elif self.finetuning_layers == "head":
            self._set_requires_grad(self.head, True, name="head")
            logger.info("Fine-tuning: head only")

        else:
            raise NotImplementedError(f"Unknown finetuning_layers: {self.finetuning_layers}")

    # -------------------------------------------------------------
    # 工具函数
    # -------------------------------------------------------------
    def _set_requires_grad(self, model, requiregrad, name=None):
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            num_params = sum(p.numel() for p in model.parameters())
            for p in model.parameters():
                p.requires_grad = requiregrad
            if requiregrad:
                module_name = model.__class__.__name__
                tag = f"{name} | " if name else ""
                print(f"解冻模块: {tag}{module_name} (参数数量: {num_params:,})")

    def _print_trainable_ratio(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"✅ Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

    # -------------------------------------------------------------
    # 前向传播
    # -------------------------------------------------------------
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
