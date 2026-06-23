import torch
from typing import Optional, Literal

def _si_sdr_batch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    pred, target: [B, C, T] or [..., T]
    return: SI-SDR dB with shape [B, C]
    """
    assert pred.shape == target.shape and pred.dim() >= 2
    if pred.dim() == 2:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    dot = torch.sum(pred * target, dim=-1, keepdim=True)                 # [..., 1]
    target_energy = torch.sum(target ** 2, dim=-1, keepdim=True) + eps   # [..., 1]
    s_target = dot / target_energy * target                               # [..., T]
    e_noise = pred - s_target                                             # [..., T]
    ratio = (torch.sum(s_target ** 2, dim=-1) + eps) / (torch.sum(e_noise ** 2, dim=-1) + eps)
    return 10.0 * torch.log10(ratio + eps)                                # [...,] → [B,C]

def compute_ca_sdri_batch(
    pred_sources: torch.Tensor,                       # [B, C, T]
    ref_sources: torch.Tensor,                        # [B, C, T]
    mixture: torch.Tensor,                            # [B, T] 或 [B, 1, T]
    present_mask: Optional[torch.BoolTensor] = None,  # [B, C]
    *,
    sdr_type: Literal["si_sdr", "sdr"] = "si_sdr",
    reduction: Literal["mean", "none"] = "mean"
) -> torch.Tensor:
    """
    计算批量 CA-SDRi（类感知 SDR 改进）:
      SDRi_c = SDR(pred_c, ref_c) - SDR(mix, ref_c)
      CA-SDRi = present 类的均值
    """
    assert pred_sources.dim() == 3 and ref_sources.dim() == 3, f"pred/ref 需 [B,C,T], got {pred_sources.shape}/{ref_sources.shape}"
    assert pred_sources.shape == ref_sources.shape, f"pred {pred_sources.shape} != ref {ref_sources.shape}"
    B, C, T = ref_sources.shape
    if mixture.dim() == 3 and mixture.size(1) == 1:
        mixture = mixture[:, 0, :]
    assert mixture.dim() == 2 and mixture.shape == (B, T), f"mixture 需 [B,T], got {mixture.shape}"

    if present_mask is None:
        present_mask = (ref_sources.abs().sum(dim=-1) > 0)
    assert present_mask.shape == (B, C), f"present_mask 需 [B,C], got {present_mask.shape}"
    present_mask_f = present_mask.to(dtype=pred_sources.dtype)

    if sdr_type == "si_sdr":
        sdr_pred = _si_sdr_batch(pred_sources, ref_sources)  # [B,C]
        sdr_mix  = _si_sdr_batch(mixture.unsqueeze(1).expand(-1, C, -1), ref_sources)  # [B,C]
    else:
        raise NotImplementedError("sdr_type='sdr' 尚未实现，训练期建议用 'si_sdr'。")

    sdri = sdr_pred - sdr_mix
    if reduction == "none":
        return sdri
    denom = present_mask_f.sum(dim=1).clamp_min(1.0)          # [B]
    ca_sdri = (sdri * present_mask_f).sum(dim=1) / denom      # [B]
    return ca_sdri