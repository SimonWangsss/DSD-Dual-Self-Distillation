import torch
import torch.nn as nn
from typing import Dict, Optional
from src.utils import initialize_config

class JointAtSS(nn.Module):
    """
    输入:
      - mixture: [B, Cin, T]
      - y_true_concat: [B, S*C]（可选，用于 ρ·y + (1-ρ)·p_tag 的 teacher-forcing）
    输出:
      - waveform: [B, S, 1, T]（分离波形）
      - p_tag: [B, C]（AT 概率）
      - label_vector_used: [B, S*C]（SS 实际使用的条件）
    """
    def __init__(self,
                 tagger: Dict,
                 separator: Dict,
                 num_classes: int,
                 nsources: int,
                 rho: float = 0.7,
                 detach_cond: bool = True,
                 ref_channel: int = 0,
                 freeze_tagger: bool = False,
                 freeze_separator: bool = False,
                 skip_separator: bool = False):   # <-- 新增
        super().__init__()
        self.tagger = initialize_config(tagger)
        self.separator = initialize_config(separator)

        self.C = int(num_classes)
        self.S = int(nsources)
        self.rho = float(rho)
        self.detach_cond = bool(detach_cond)
        self.ref_channel = int(ref_channel)

        # 冻结：仅当显式要求时才冻结；否则保留子模块内部(如 M2dAt)的微调设置
        if freeze_tagger:
            for p in self.tagger.parameters():
                p.requires_grad = False
        if freeze_separator:
            for p in self.separator.parameters():
                p.requires_grad = False
        self.skip_separator = bool(skip_separator)

    def _concat_to_clip(self, y_true_concat: torch.Tensor) -> torch.Tensor:
        # [B, S*C] -> [B, C]（任一源含该类即视为片段级正）
        B, SC = y_true_concat.shape
        assert SC == self.S * self.C, f"y_true_concat.shape[-1]={SC} 与 S*C={self.S*self.C} 不一致"
        y = y_true_concat.view(B, self.S, self.C).max(dim=1).values
        return y

    def forward(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mixture = input_dict['mixture']                  # [B, Cin, T]
        y_true_concat = input_dict.get('y_true_concat')  # [B, S*C] or None

        # 1) AT 前向（保留完整输出，供 SD 使用）
        tag_out = self.tagger({'waveform': mixture})     # 兼容 M2dAt / CNN
        if isinstance(tag_out, dict):
            p_tag = tag_out.get('probabilities', None)
            if p_tag is None:
                raise RuntimeError("tagger 输出需包含 'probabilities'")
        else:
            p_tag = tag_out
        assert p_tag.dim() == 2 and p_tag.size(1) == self.C, f"p_tag 需 [B,{self.C}]，got {tuple(p_tag.shape)}"

        # 2) 条件构造（ρ·y + (1-ρ)·p_tag[.detach]）
        if y_true_concat is not None:
            y_clip = self._concat_to_clip(y_true_concat)              # [B, C]
        else:
            y_clip = torch.zeros_like(p_tag)                          # 无标签时退化为全靠 p_tag
        p_used = p_tag.detach() if self.detach_cond else p_tag
        cond_base = self.rho * y_clip + (1.0 - self.rho) * p_used     # [B, C]
        label_vector = cond_base.repeat_interleave(self.S, dim=1)     # [B, S*C]

        # 3) SS 前向（可选跳过）
        if self.skip_separator:
            waveform = None
            source_mask = None
        else:
            sep_out = self.separator({'mixture': mixture, 'label_vector': label_vector})
            waveform = sep_out['waveform']                    # [B, S, 1, T]
            source_mask = sep_out.get('source_mask', None)    # [B, S] or [B, S, 1]

        return {
            'waveform': waveform,
            'source_mask': source_mask,
            'p_tag': p_tag,
            'label_vector_used': label_vector,
            'tagger_out': tag_out,          # 透传，供 Lightning 侧做 KD/特征蒸馏/aux CE
        }

    # ===== 代理 tagger 的自蒸馏超参，供回调/外部统一读写 =====
    @property
    def alpha_kd(self) -> float:
        return float(getattr(self.tagger, 'alpha_kd', 0.0))

    @alpha_kd.setter
    def alpha_kd(self, value: float) -> None:
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'alpha_kd'):
            self.tagger.alpha_kd = float(value)

    @property
    def gamma_aux(self) -> float:
        return float(getattr(self.tagger, 'gamma_aux', 0.0))

    @gamma_aux.setter
    def gamma_aux(self, value: float) -> None:
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'gamma_aux'):
            self.tagger.gamma_aux = float(value)

    @property
    def beta_feat(self) -> float:
        return float(getattr(self.tagger, 'beta_feat', 0.0))

    @beta_feat.setter
    def beta_feat(self, value: float) -> None:
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'beta_feat'):
            self.tagger.beta_feat = float(value)

    @property
    def temperature(self) -> float:
        return float(getattr(self.tagger, 'temperature', 1.0))

    @temperature.setter
    def temperature(self, value: float) -> None:
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'temperature'):
            self.tagger.temperature = float(value)

    @property
    def kd_target(self) -> str:
        return str(getattr(self.tagger, 'kd_target', 'prob'))

    @kd_target.setter
    def kd_target(self, value: str) -> None:
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'kd_target'):
            self.tagger.kd_target = str(value)

    @torch.no_grad()
    def ema_update(self) -> None:
        # 让 Lightning on_train_batch_end 调用，内部转发到 tagger 的 EMA（含 BN 缓冲）
        if hasattr(self, 'tagger') and hasattr(self.tagger, 'ema_update'):
            self.tagger.ema_update()