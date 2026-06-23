import argparse
import torch
import os

from src.models.m2dat.m2dat import M2dAt

def load_model(weight_file, ckpt_path, num_classes, ref_channel,
               finetuning_layers='head', self_distill=True,
               distill_blocks="9,10", temperature=1.5, alpha_kd=0.0,
               beta_feat=0.0, gamma_aux=0.0, device='cuda'):
    model = M2dAt(
        weight_file=weight_file,
        num_classes=num_classes,
        finetuning_layers=finetuning_layers,
        ref_channel=ref_channel,
        self_distill=self_distill,
        distill_blocks=distill_blocks,
        temperature=temperature,
        alpha_kd=alpha_kd,
        beta_feat=beta_feat,
        gamma_aux=gamma_aux
    )
    # 加载已训练 ckpt（Lightning state_dict）
    if ckpt_path and os.path.isfile(ckpt_path):
        sd_all = torch.load(ckpt_path, map_location='cpu')
        sd = sd_all.get('state_dict', sd_all)
        new_sd = {}
        for k, v in sd.items():
            # 去掉 LightningModule 前缀（常见有 'model.' 或更长）
            if k.startswith('model.'):
                new_sd[k[len('model.'):]] = v
            elif k.startswith('lightning_module.model.'):
                new_sd[k[len('lightning_module.model.'):]] = v
            else:
                new_sd[k] = v
        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        print(f'Loaded ckpt with missing={len(missing)}, unexpected={len(unexpected)}')
        if missing:
            print('  missing keys (first 10):', missing[:10])
        if unexpected:
            print('  unexpected keys (first 10):', unexpected[:10])

    model.eval().to(device)
    return model

@torch.no_grad()
def compute_metrics(a: torch.Tensor, b: torch.Tensor):
    # a, b: [B, C]
    mse = torch.mean((a - b) ** 2)
    x = a.reshape(-1).float()
    y = b.reshape(-1).float()
    x = x - x.mean()
    y = y - y.mean()
    denom = (x.norm() * y.norm() + 1e-8)
    pearson = (x * y).sum() / denom
    return mse.item(), pearson.item()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weight_file', type=str, required=True, help='预训练权重 .pth（与 yaml 相同）')
    p.add_argument('--ckpt', type=str, default='', help='已训练 Lightning ckpt 路径（可为空）')
    p.add_argument('--num_classes', type=int, default=18)
    p.add_argument('--ref_channel', type=int, default=0)
    p.add_argument('--finetuning_layers', type=str, default='head')
    p.add_argument('--distill_blocks', type=str, default='9,10')
    p.add_argument('--temperature', type=float, default=1.5)
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--sr', type=int, default=16000)
    args = p.parse_args()

    model = load_model(
        weight_file=args.weight_file,
        ckpt_path=args.ckpt,
        num_classes=args.num_classes,
        ref_channel=args.ref_channel,
        finetuning_layers=args.finetuning_layers,
        self_distill=True,                       # 重要：实例化为 True，这样有 aux 分支；之后可切换开关
        distill_blocks=args.distill_blocks,
        temperature=args.temperature,
        alpha_kd=0.0, beta_feat=0.0, gamma_aux=0.0,
        device=args.device
    )

    # 构造一批随机音频（同一批用于两条路径）
    T = int(args.seconds * args.sr)
    wav = torch.randn(args.batch, 1, T, device=args.device)  # [B,C,T]

    # 路径 A：base（无自蒸馏）
    model.self_distill = False
    out_base = model({'waveform': wav})
    logits_base = out_base['logits']  # [B, num_classes]

    # 路径 B：自蒸馏里的“教师”路径
    model.self_distill = True
    print('distill_block_ids:', model.distill_block_ids)
    print('aux_norms keys before forward:', list(model.aux_norms.keys()))
    out_sd = model({'waveform': wav})
    print('aux_norms keys after forward :', list(model.aux_norms.keys()))
    logits_teacher = out_sd['logits']  # [B, num_classes]

    mse, pcc = compute_metrics(logits_base, logits_teacher)
    print('Path consistency on same batch:')
    print(f'  MSE      : {mse:.6f}')
    print(f'  Pearson r: {pcc:.6f}')
    print(f'  base logits mean/std: {logits_base.mean().item():.4f} / {logits_base.std().item():.4f}')
    print(f'  sd   logits mean/std: {logits_teacher.mean().item():.4f} / {logits_teacher.std().item():.4f}')

if __name__ == '__main__':
    main()