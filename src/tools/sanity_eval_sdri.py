import torch
from torch.utils.data import DataLoader
from typing import Dict, Any
from src.evaluation.metrics import compute_ca_sdri_batch

def _to_tensor_sources(x) -> torch.Tensor:
    """
    统一为 [B, C, T]
    支持:
      - Tensor: [B, C, T] / [B, T] / [B, C, 1, T] / [B, C, Cin, T]
      - list/tuple of Tensor: len=B, 每个 [C,T] 或 [T]
    """
    if isinstance(x, torch.Tensor):
        if x.dim() == 2:  # [B,T] → [B,1,T]
            return x.unsqueeze(1)
        if x.dim() == 3:  # [B,C,T]
            return x
        if x.dim() == 4:  # [B,C,Ch,T] → 取第0通道或 squeeze 单通道
            B, C, Ch, T = x.shape
            if Ch == 1:
                return x.squeeze(2)       # [B,C,T]
            else:
                return x[:, :, 0, :]      # 选 ref_channel=0 → [B,C,T]
        raise AssertionError(f"ref_sources Tensor 需 [B,C,T]/[B,T]/[B,C,1,T]/[B,C,Ch,T]，got {x.shape}")
    if isinstance(x, (list, tuple)):
        xs = []
        for xi in x:
            if isinstance(xi, torch.Tensor):
                if xi.dim() == 1:         # [T] → [1,T]
                    xi = xi.unsqueeze(0)
                elif xi.dim() == 3 and xi.size(1) == 1:  # [C,1,T] → [C,T]
                    xi = xi.squeeze(1)
            xs.append(xi)
        out = torch.stack(xs, dim=0)      # [B, C?, T]
        if out.dim() == 2:
            out = out.unsqueeze(1)
        if out.dim() == 4 and out.size(2) == 1:
            out = out.squeeze(2)
        return out
    raise AssertionError(f"无法解析参考源类型: {type(x)}")

def _pick(batch: Dict[str, Any], keys):
    for k in keys:
        if k in batch:
            return batch[k]
    return None

def main():
    # 1) 构造一个验证 DataLoader（按你项目实际 DatasetS5 路径调整）
    from src.datamodules.dataset.s5.dataset_s5 import DatasetS5
    ds = DatasetS5(
        config="data/dev_set/metadata/valid.json",
        n_sources=3,
        label_set="dcase2025t4",
        return_dry=True,
        label_vector_mode="multihot",
    )
    dl = DataLoader(ds, batch_size=4, num_workers=0, shuffle=False, collate_fn=getattr(ds, "collate_fn", None))

    # 2) 取一个 batch，解析字段
    batch = next(iter(dl))
    mix = _pick(batch, ["mixture", "mix", "mixture_waveform"])
    assert mix is not None, f"batch keys={list(batch.keys())} 未找到 mixture"
    if mix.dim() == 3:  # [B,Cin,T]
        mix_mono = mix[:, 0, :]
    elif mix.dim() == 2:
        mix_mono = mix
    else:
        raise AssertionError(f"mixture 需 [B,T] 或 [B,Cin,T]，got {mix.shape}")

    ref = _pick(batch, ["target_sources", "dry_sources", "sources", "source_waveforms"])
    assert ref is not None, f"batch keys={list(batch.keys())} 未找到 target_sources/dry_sources"
    ref = _to_tensor_sources(ref)  # [B,C,T]

    # 3) 用 convex blend 构造“优于混音”的预测: pred = α*ref + (1-α)*mixture_per_class
    #    这样每个类的干扰分量缩小到 (1-α) 倍，SI-SDRi > 0
    C = ref.size(1)
    mix_per_class = mix_mono.unsqueeze(1).expand(-1, C, -1)  # [B,C,T]
    alpha = 0.3  # 可取 0.2~0.5
    pred = alpha * ref + (1.0 - alpha) * mix_per_class

    # 4) present_mask 从 ref 推断
    pm = (ref.abs().sum(dim=-1) > 0)  # [B,C]

    # 5) 指标计算
    ca = compute_ca_sdri_batch(pred, ref, mix_mono, pm, sdr_type='si_sdr', reduction='mean')
    print("Batch CA-SDRi:", ca.tolist())
    print("Mean CA-SDRi:", float(ca.mean()))
    assert torch.isfinite(ca).all()
    assert ca.mean() > 0.0, "自检失败：按构造应优于混音，CA-SDRi 应为正。"

    print("mixture shape:", tuple(mix.shape))
    print("ref_sources raw shape:", tuple(_pick(batch, ["target_sources", "dry_sources", "sources", "source_waveforms"]).shape))
    print("ref_sources normalized shape:", tuple(ref.shape))

if __name__ == "__main__":
    main()