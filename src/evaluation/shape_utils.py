import torch

def normalize_mixture(mixture: torch.Tensor) -> torch.Tensor:
    """
    mixture: [B,T] or [B,1,T] or [B,Cin,T]
    返回单通道: [B,T]（取第0通道）
    """
    if mixture.dim() == 2:
        return mixture
    if mixture.dim() == 3:
        return mixture[:, 0, :]
    raise AssertionError(f"mixture 期望 2/3 维, got {mixture.shape}")

def build_present_mask_from_labels(label_vector: torch.Tensor) -> torch.BoolTensor:
    assert label_vector.dim() == 2
    return (label_vector > 0.0)

def align_sources_to_num_classes(pred_sources: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    pred_sources: [B,K,T] → [B,C,T]
    - K == C: 原样
    - K <  C: 右侧补零
    - K >  C: 抛错（需先类指派或改分离头）
    """
    assert pred_sources.dim() == 3
    B, K, T = pred_sources.shape
    if K == num_classes:
        return pred_sources
    if K < num_classes:
        pad = pred_sources.new_zeros((B, num_classes - K, T))
        return torch.cat([pred_sources, pad], dim=1)
    raise AssertionError(f"分离输出通道数 {K} > 类数 {num_classes}，需先类指派或修改分离器输出。")