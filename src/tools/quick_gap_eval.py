import argparse, os, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.datamodules.dataset.s5.dataset_s5 import DatasetS5
from src.models.joint.joint_at_ss import JointAtSS
from src.evaluation.metrics import compute_ca_sdri_batch
from src.utils import LABELS
import numpy as np

ALL_LABELS = LABELS['dcase2025t4']

def flexible_load(model: torch.nn.Module, ckpt_path: str):
    ck = torch.load(ckpt_path, map_location='cpu')
    state = ck.get('state_dict', ck)
    tgt = model.state_dict()
    new_state = {}
    for k in tgt:
        if k in state:
            new_state[k] = state[k]; continue
        cand = [sk for sk in state if sk.endswith(k)]
        if cand: new_state[k] = state[cand[0]]
    missing = set(tgt) - set(new_state)
    model.load_state_dict(new_state, strict=False)
    if missing:
        print(f"[WARN] missing {len(missing)} params (e.g. {list(missing)[:3]})")
    else:
        print(f"[INFO] Loaded all matching params from {os.path.basename(ckpt_path)}")

def build_models(args):
    tagger_cfg = {
        'module': 'src.models.m2dat.m2dat',
        'main': 'M2dAt',
        'args': {
            'weight_file': args.weight_file,
            'num_classes': 18,
            'finetuning_layers': 'head',
            'ref_channel': 0,
        }
    }
    separator_cfg = {
        'module': 'src.models.resunet2.resunet_mod',
        'main': 'ResUNet30',
        'args': {
            'input_channels': 4,
            'output_channels': 1,
            'target_sources_num': args.n_sources,
            'label_len': args.n_sources * 18,
        }
    }
    model = JointAtSS(
        tagger=tagger_cfg,
        separator=separator_cfg,
        num_classes=18,
        nsources=args.n_sources,
        rho=0.0,
        detach_cond=True,
        freeze_tagger=True,
        freeze_separator=True,
        condition_mode='onehot'
    )
    if args.tagger_ckpt: flexible_load(model.tagger, args.tagger_ckpt)
    if args.separator_ckpt: flexible_load(model.separator, args.separator_ckpt)
    model.eval()
    for p in model.parameters(): p.requires_grad = False
    return model

def compute_clip_labels(y_concat: torch.Tensor, S: int, C: int):
    return y_concat.view(y_concat.size(0), S, C).max(dim=1).values

def select_topk(p_tag: torch.Tensor, S: int):
    return torch.topk(p_tag, k=S, dim=1).indices  # [B,S]

def select_threshold_fill(p_tag: torch.Tensor, S: int, tau: float):
    """
    先按阈值 >= tau 取集合；若> S 截断最高 S；若 < S 补齐剩余最高概率未选类别；保证输出尺寸 [B,S]
    返回:
        sel_indices: [B,S]
        raw_sizes: 阈值阶段（未补齐/截断前）每样本原始选择数量（CPU list）
    """
    B, C = p_tag.shape
    sorted_idx = p_tag.argsort(dim=1, descending=True)
    out = []
    raw_sizes = []
    for b in range(B):
        probs = p_tag[b]
        # 阈值选择
        th_mask = torch.nonzero(probs >= tau, as_tuple=False).squeeze(1)
        # 排序这些
        if th_mask.numel() > 0:
            th_mask = th_mask[probs[th_mask].argsort(descending=True)]
        raw_sizes.append(int(th_mask.numel()))
        if th_mask.numel() >= S:
            sel = th_mask[:S]
        else:
            needed = S - th_mask.numel()
            # 在全局排序中补齐未出现的
            fill = []
            selected_set = set(th_mask.tolist())
            for idx in sorted_idx[b]:
                ii = int(idx)
                if ii not in selected_set:
                    fill.append(ii)
                if len(fill) == needed:
                    break
            if th_mask.numel() == 0:
                sel = torch.tensor(fill, device=p_tag.device)
            else:
                sel = torch.cat([th_mask, torch.tensor(fill, device=p_tag.device)])
        out.append(sel)
    return torch.stack(out, dim=0), raw_sizes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tagger_ckpt', required=True)
    ap.add_argument('--separator_ckpt', required=True)
    ap.add_argument('--weight_file', required=True)
    ap.add_argument('--val_config', default='data/dev_set/metadata/valid.json')
    ap.add_argument('--batchsize', type=int, default=8)
    ap.add_argument('--n_batches', type=int, default=-1, help='-1 处理全部')
    ap.add_argument('--n_sources', type=int, default=3)
    # 选择策略
    ap.add_argument('--selection', choices=['topk', 'thres_fill'], default='topk',
                    help='topk: 原始固定 Top-S; thres_fill: 先阈值再补齐/截断')
    ap.add_argument('--tau', type=float, default=0.3, help='thres_fill 模式阈值')
    ap.add_argument('--print_mismatch', type=int, default=0, help='打印前 N 个集合不完全命中的样本')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    ds = DatasetS5(
        config=args.val_config,
        n_sources=args.n_sources,
        label_set='dcase2025t4',
        return_dry=True,
        label_vector_mode='concat',
        checking=False
    )
    dl = DataLoader(ds, batch_size=args.batchsize, shuffle=False,
                    num_workers=0, collate_fn=getattr(ds, 'collate_fn', None))

    model = build_models(args).to(args.device)

    ca_pred_all, ca_oracle_all = [], []
    exact_flags = []
    full_cover_flags = []
    overfill_flags = []
    recall_list, prec_list, jacc_list = [], [], []
    raw_sizes = []              # <-- 新增：阈值阶段原始选中数量列表
    final_pred_sizes = []
    ltag_vals = []
    sample_mismatches = []
    taken = 0
    C = 18
    for batch in dl:
        if args.n_batches > 0 and taken >= args.n_batches: break
        taken += 1
        mix = batch['mixture'].to(args.device)
        y_concat = batch['label_vector'].to(args.device)
        ref = batch['dry_sources'].to(args.device).squeeze(2)
        labels_name = batch['label']
        B, S, T = ref.shape

        out = model({'mixture': mix, 'y_true_concat': None})
        pred_wav = out['waveform'].squeeze(2)
        p_tag = out['p_tag']

        # 选择标签索引
        if args.selection == 'topk':
            top_idx = select_topk(p_tag, S)
            raw_sizes.extend([S]*B)
            final_pred_sizes.extend([S]*B)
        else:
            top_idx, raw_sizes_batch = select_threshold_fill(p_tag, S, args.tau)
            raw_sizes.extend(raw_sizes_batch)
            final_pred_sizes.extend([S]*B)  # 输出已被补齐/截断为 S

        # 构造对齐参考
        ref_aligned = torch.zeros_like(pred_wav)
        pm = torch.zeros((B, S), dtype=torch.bool, device=pred_wav.device)
        mix_mono = mix[:,0,:] if mix.dim()==3 else mix
        for i in range(B):
            ref_map = {lb: wf for lb, wf in zip(labels_name[i], ref[i])}
            for j, idx in enumerate(top_idx[i]):
                name = ALL_LABELS[int(idx)]
                if name in ref_map and name != 'silence':
                    ref_aligned[i, j] = ref_map[name]
                    pm[i, j] = True

        ca_pred = compute_ca_sdri_batch(pred_wav, ref_aligned, mix_mono, pm,
                                        sdr_type='si_sdr', reduction='none')
        ca_pred_all.append(ca_pred.cpu())

        # 标签集合指标
        for i in range(B):
            gt_set = set(labels_name[i]) - {'silence'}
            pred_set = set(ALL_LABELS[int(k)] for k in top_idx[i].tolist()) - {'silence'}
            inter = gt_set & pred_set
            recall = len(inter) / max(1, len(gt_set))
            prec = len(inter) / max(1, len(pred_set))
            jacc = len(inter) / max(1, len(gt_set | pred_set))
            recall_list.append(recall)
            prec_list.append(prec)
            jacc_list.append(jacc)
            exact = (gt_set == pred_set)
            cover = (len(inter) == len(gt_set))  # 全部真实类均被覆盖
            overfill = len(pred_set) > len(gt_set)
            exact_flags.append(exact)
            full_cover_flags.append(cover)
            overfill_flags.append(overfill)
            if args.print_mismatch > 0 and not exact and len(sample_mismatches) < args.print_mismatch:
                sample_mismatches.append({
                    'gt': sorted(list(gt_set)),
                    'pred': sorted(list(pred_set)),
                    'recall': round(recall,3),
                    'precision': round(prec,3)
                })

        # BCE (clip-level)
        y_clip = compute_clip_labels(y_concat, S, C).float()
        ltag = F.binary_cross_entropy(p_tag.clamp(1e-7,1-1e-7), y_clip)
        ltag_vals.append(float(ltag.detach().cpu()))

        # oracle
        with torch.no_grad():
            out_oracle = model.separator({'mixture': mix, 'label_vector': y_concat})
            pred_oracle = out_oracle['waveform'].squeeze(2)
            pm_oracle = (ref.abs().sum(dim=-1) > 0)
            ca_oracle = compute_ca_sdri_batch(pred_oracle, ref, mix_mono, pm_oracle,
                                              sdr_type='si_sdr', reduction='none')
            ca_oracle_all.append(ca_oracle.cpu())

    if not ca_pred_all:
        print("No batches processed.")
        return

    ca_pred_cat = torch.cat(ca_pred_all)
    ca_oracle_cat = torch.cat(ca_oracle_all)
    mean_pred = float(ca_pred_cat.mean())
    mean_oracle = float(ca_oracle_cat.mean())
    delta = mean_oracle - mean_pred

    exact_acc = 100.0 * np.mean(exact_flags)
    full_cover = 100.0 * np.mean(full_cover_flags)   # 真实集合全部被命中比例
    overfill = 100.0 * np.mean(overfill_flags)
    recall_avg = np.mean(recall_list)
    prec_avg = np.mean(prec_list)
    jacc_avg = np.mean(jacc_list)
    ltag_mean = np.mean(ltag_vals)
    mean_raw_sel = np.mean(raw_sizes)
    mean_final_sel = np.mean(final_pred_sizes)

    print("===== Quick Gap Eval (Enhanced) =====")
    print(f"Batches / Samples        : {taken} / {taken*args.batchsize}")
    print(f"Selection mode           : {args.selection} (tau={args.tau if args.selection!='topk' else 'NA'})")
    print(f"Raw selected (pre fill)  : mean={mean_raw_sel:.2f}")
    print(f"Final selected (after fill/trunc) : mean={mean_final_sel:.2f}")
    print(f"CA-SDRi_pred (Top-S cond): {mean_pred:.3f} dB")
    print(f"CA-SDRi_oracle           : {mean_oracle:.3f} dB")
    print(f"Δ (oracle - pred)        : {delta:.3f} dB")
    print(f"Exact set accuracy       : {exact_acc:.2f}%")
    print(f"Full cover rate (all GT in pred set) : {full_cover:.2f}%")
    print(f"Over-fill (> |GT|) rate  : {overfill:.2f}%")
    print(f"Recall / Precision / Jaccard (set)   : {recall_avg:.3f} / {prec_avg:.3f} / {jacc_avg:.3f}")
    print(f"L_tag (BCE)              : {ltag_mean:.4f}")
    print("Hint: 先关注 full_cover 是否提升；exact 低可能是多预测导致。")
    if sample_mismatches:
        print("-- Examples (first mismatches) --")
        for sm in sample_mismatches:
            print(sm)

if __name__ == "__main__":
    main()