# m2dat_adapter_foa.py

from .portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn as nn
import logging
from timm.models.vision_transformer import Block

logger = logging.getLogger(__name__)


# ============================================================
# 1. DualAdapter 定义（支持可选的空间上下文 FiLM 调制）
# ============================================================
class DualAdapter(nn.Module):
    """
    双支路 Adapter：一个降维-升维（保留），另一路可按需扩展。
    可选：接收 c_spat（空间上下文），通过 FiLM(γ,β) 对输出进行逐通道调制。
    """
    def __init__(self, feature_d, adapter_dim, ctx_dim=None):  # [NEW] ctx_dim
        super().__init__()
        self.feature_d = feature_d
        self.branch1 = nn.Sequential(
            nn.Linear(feature_d, feature_d // adapter_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_d // adapter_dim, feature_d, bias=False),
        )
        # [NEW] 空间上下文 → FiLM(γ,β)
        self.ctx_dim = ctx_dim
        if ctx_dim is not None and ctx_dim > 0:
            self.ctx_proj = nn.Linear(ctx_dim, feature_d * 2, bias=True)
        else:
            self.ctx_proj = None

    def forward(self, x, c_spat=None):  # [CHANGED] 接收 c_spat
        out = self.branch1(x)  # (B, N, D)

        # [NEW] FiLM 风格注入：对 adapter 输出做逐通道缩放/偏置
        if (c_spat is not None) and (self.ctx_proj is not None):
            # 允许 c_spat 为 (B, D_c) 或 (B, 1, D_c)
            if c_spat.dim() == 2:
                ctx = self.ctx_proj(c_spat)               # (B, 2D)
                gamma, beta = torch.chunk(ctx, 2, dim=-1) # (B, D), (B, D)
                gamma = gamma.unsqueeze(1)                # (B, 1, D)
                beta  = beta.unsqueeze(1)
            else:
                ctx = self.ctx_proj(c_spat.squeeze(1))    # (B, 2D)
                gamma, beta = torch.chunk(ctx, 2, dim=-1)
                gamma = gamma.unsqueeze(1)
                beta  = beta.unsqueeze(1)
            out = out * torch.tanh(gamma) + beta          # 稳定的“先乘后加”
        return out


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

    def forward(self, x, c_spat=None):  # [CHANGED] 允许接受 c_spat，兼容不传
        # === Self-Attention 段 ===
        x = x + self.attn(self.norm1(x))

        # === FFN + Adapter 并行段 ===
        y = self.norm2(x)
        if self.adapter is not None:
            mlp_out = self.mlp(y)
            # [CHANGED] 将 c_spat 传入 Adapter；若为 None，退化为普通适配器
            ada_out = self.adapter(y, c_spat=c_spat)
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
            finetuning_layers='head',   # 'head','adapter','all','1_blocks','adapter_last2','adapter_first2','k_firstk','foa_adapter','foa_adapter_last2','foa_adapter_first2'
            adapter_dim=None,
            ref_channel=None,
            ctx_dim=None                # [NEW] 若提供，将启用 c_spat（空间上下文）FiLM 调制
        ):
        # 先用上游权重初始化（创建 backbone、head_norm 等）
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)

        self.num_classes = num_classes
        self.ref_channel = ref_channel
        self.finetuning_layers = finetuning_layers
        self.adapter_dim = adapter_dim
        self.ctx_dim = ctx_dim  # [NEW]

        # === 重建 head ===
        self.head = nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)

        # === 先构建（可选）FOA 上下文 MLP，便于纳入冻结控制 ===
        # [FIX] 提前创建 _ctx_mlp，避免后续无法解冻
        if self.ctx_dim is not None and self.ctx_dim > 0:
            self._ctx_mlp = nn.Sequential(
                nn.Linear(8, max(self.ctx_dim, 8), bias=True),  # 4 通道 * (mean,std) = 8
                nn.ReLU(inplace=True),
                nn.Linear(max(self.ctx_dim, 8), self.ctx_dim, bias=True)
            )
        else:
            self._ctx_mlp = None

        # === 替换 backbone.blocks 为 ParallelAdapterBlock（保留原权重） ===
        new_blocks = nn.ModuleList()
        for i, blk in enumerate(self.backbone.blocks):
            adapter = DualAdapter(self.cfg.feature_d, adapter_dim, ctx_dim=self.ctx_dim) if adapter_dim else None  # [CHANGED]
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

        logger.info(f"Backbone replaced with ParallelAdapterBlock (adapter_dim={adapter_dim}, ctx_dim={self.ctx_dim})")

        # === 收集模块顺序（用于冻结控制） ===
        modules = [
            self.backbone.cls_token,
            self.backbone.pos_embed,
            self.backbone.patch_embed,
            self.backbone.pos_drop,
            self.backbone.patch_drop if hasattr(self.backbone, 'patch_drop') else None,
            self.backbone.norm_pre if hasattr(self.backbone, 'norm_pre') else None,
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
        # [NEW] 把 _ctx_mlp 也纳入冻结控制（放在结尾，避免影响 block_start）
        if self._ctx_mlp is not None:
            modules.append(self._ctx_mlp)

        # 过滤 None
        self._modules_list = [m for m in modules if m is not None]

        # === Step 1: 默认冻结所有参数 ===
        for module in self._modules_list:
            self._set_requires_grad(module, False)  # [FIX] 该方法见下方新增

        # === Step 2: 解冻策略 ===
        n_blocks = len(self.backbone.blocks)
        block_start = 6  # 与 modules 中 backbone.blocks 起始索引对齐（上方统计顺序保持）

        def _unfreeze_adapters_and_head(include_ctx=False, note=""):
            # 解冻所有 Adapter、Head（可选解冻 FOA Context MLP）
            for idx, blk in enumerate(self.backbone.blocks):
                if hasattr(blk, 'adapter') and blk.adapter is not None:
                    self._set_requires_grad(blk.adapter, True, name=f"adapter_{idx+1}")
            if include_ctx and (self._ctx_mlp is not None):
                self._set_requires_grad(self._ctx_mlp, True, name="foa_ctx_mlp")
            self._set_requires_grad(self.head, True, name="head")
            logger.info(f"Fine-tuning mode: adapters + head{' + ctx' if include_ctx else ''} unfrozen. " + note)

        # 模式1：只训练 Adapter + Head
        if self.finetuning_layers == 'adapter':
            _unfreeze_adapters_and_head(include_ctx=False, note="(ParallelAdapterBlock内部)")

        # 模式1b：FOA-Adapter（Adapter + c_spat 生成网络 + Head）
        elif self.finetuning_layers == 'foa_adapter':
            _unfreeze_adapters_and_head(include_ctx=True, note="(FOA-aware Adapter)")

        # 模式2：训练所有 Adapter + 最后2层 Backbone + Head
        elif self.finetuning_layers == 'adapter_last2':
            _unfreeze_adapters_and_head(include_ctx=False)
            for i in range(n_blocks - 2, n_blocks):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            logger.info("Fine-tuning mode: all adapters + last 2 backbone blocks + head unfrozen.")

        # 模式2b：FOA-Adapter + 最后2层 Backbone
        elif self.finetuning_layers == 'foa_adapter_last2':
            _unfreeze_adapters_and_head(include_ctx=True)
            for i in range(n_blocks - 2, n_blocks):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            logger.info("Fine-tuning mode: foa_adapters + last 2 backbone blocks + head unfrozen.")

        # 模式3：训练所有 Adapter + 前2层 Backbone + Head
        elif self.finetuning_layers == 'adapter_first2':
            _unfreeze_adapters_and_head(include_ctx=False)
            for i in range(0, min(2, n_blocks)):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            logger.info("Fine-tuning mode: all adapters + first 2 backbone blocks + head unfrozen.")

        # 模式3b：FOA-Adapter + 前2层 Backbone
        elif self.finetuning_layers == 'foa_adapter_first2':
            _unfreeze_adapters_and_head(include_ctx=True)
            for i in range(0, min(2, n_blocks)):
                self._set_requires_grad(self.backbone.blocks[i], True, name=f"block_{i+1}")
            logger.info("Fine-tuning mode: foa_adapters + first 2 backbone blocks + head unfrozen.")

        # 通用逻辑：'head' / 'all' / '{i}_blocks' / '{k}_firstk'
        else:
            finetuning_modules_idx = {'head': len(self._modules_list) - (2 if self._ctx_mlp is None else 3), 'all': 0}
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
    # [FIX] 冻结/解冻工具函数 —— 之前报错的缺失方法
    # ============================================================
    def _set_requires_grad(self, module, requiregrad, name=None):
        """Freeze / unfreeze helper that also handles nn.Parameter."""
        if module is None:
            return

        # case 1: raw nn.Parameter (e.g., cls_token, pos_embed)
        if isinstance(module, torch.nn.parameter.Parameter):
            module.requires_grad = requiregrad
            if requiregrad:
                tag = f"{name} | " if name else ""
                print(f"解冻模块: {tag}Parameter (参数数量: {module.numel():,})")
            return

        # case 2: nn.Module (with .parameters())
        if hasattr(module, "parameters"):
            params = list(module.parameters())
            for p in params:
                p.requires_grad = requiregrad
            if requiregrad:
                n_params = sum(p.numel() for p in params)
                tag = f"{name} | " if name else ""
                print(f"解冻模块: {tag}{module.__class__.__name__} (参数数量: {n_params:,})")

    # ============================================================
    # 可选：从多通道波形生成简单的 c_spat
    # ============================================================
    def _build_spatial_context(self, batch_audio):
        """
        输入: batch_audio [B, C, T] (例如 FOA WXYZ 四通道)
        输出: c_spat [B, ctx_dim] 或 None
        这里用每通道 (mean,std) 的极简统计作为示例。
        """
        if (self._ctx_mlp is None) or (batch_audio is None) or (batch_audio.dim() != 3):
            return None
        B, C, T = batch_audio.shape
        if C < 1:
            return None
        mean = batch_audio.mean(dim=-1)                # (B, C)
        std = batch_audio.std(dim=-1, unbiased=False)  # (B, C)
        feat = torch.cat([mean, std], dim=-1)          # (B, 2C)
        # 若不是 4 通道，也可工作；Linear 输入 8 时，建议你按需改成 2*C
        if feat.shape[-1] != 8:
            proj = nn.Linear(feat.shape[-1], self.ctx_dim, bias=True).to(feat.device)
            return proj(feat)
        return self._ctx_mlp(feat)

    # ============================================================
    # 前向计算
    # ============================================================
    def forward(self, input_dict):
        """
        input_dict['waveform']:
          - [B, T] 单通道 或
          - [B, C, T] 多通道（如 FOA WXYZ）
        """
        batch_audio = input_dict['waveform']

        # [NEW] 若需要 c_spat，优先用多通道音频生成空间上下文
        c_spat = None
        if (self.ctx_dim is not None) and (self.ctx_dim > 0) and (batch_audio.dim() == 3):
            c_spat = self._build_spatial_context(batch_audio)  # (B, ctx_dim)

        # 模型的频谱前端仍使用指定 ref_channel 进入（保持你“输入保持原始”的约定）
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None, "多通道输入时需要指定 ref_channel（如 0/1/2/3）"
            batch_audio = batch_audio[:, self.ref_channel, :]  # [B, T]

        # === 前端：对数 Mel 频谱 ===
        x = self.to_log_mel_spec(batch_audio)    # [B, 1, F, T']
        x = self.normalize_batch(x)
        x = self.backbone.patch_embed(x)         # [B, N, D]

        # === 位置编码对齐 ===
        pos_embed = self.backbone.pos_embed[:, 1:, :]
        if x.shape[1] < pos_embed.shape[1]:
            fbins = self.backbone.grid_size()[0]
            frames = x.shape[1] // fbins
            dims = pos_embed.shape[-1]
            pos_embed = pos_embed.reshape(1, fbins, -1, dims)[:, :, :frames, :].reshape(1, fbins*frames, dims)
        x = x + pos_embed

        # === 拼接 cls token ===
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        x = torch.cat((cls_token.expand(x.size(0), -1, -1), x), dim=1)

        # === Transformer blocks（并行 Adapter 支持 c_spat） ===
        for blk in self.backbone.blocks:
            try:
                x = blk(x, c_spat=c_spat)
            except TypeError:
                x = blk(x)

        x = self.backbone.norm(x)

        # === 分类 head ===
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
