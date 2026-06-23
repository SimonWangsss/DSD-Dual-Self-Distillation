import argparse, yaml, torch
from statistics import mean, median
from torch.utils.data import DataLoader
from src.utils import LABELS, initialize_config
from src.training.lightningmodule.joint_at_ss import JointATSSLightning
from src.evaluation.metrics import compute_ca_sdri_batch

ALL_LABELS = LABELS['dcase2025t4']

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--data_config", required=True, help="如: src/evaluation/eval_configs/m2d_resunetk.yaml")
    ap.add_argument("-j", "--joint_config", required=True, help="如: config/joint/at_ss.yaml")
    ap.add_argument("-k", "--ckpt", required=True, help="联合 ckpt 路径")
    ap.add_argument("--batchsize", "-b", type=int, default=1)  # 默认 1，避免变长堆叠失败
    ap.add_argument("--topk", type=int, default=None, help="AT 取前K个标签; 默认=模型的 nsources")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 先加载联合模型，拿到 nsources 与 num_classes
    with open(args.joint_config) as f:
        cfg_joint = yaml.safe_load(f)
    lm_args = cfg_joint["lightning_module"]["args"]
    plm = JointATSSLightning.load_from_checkpoint(args.ckpt, strict=False, **lm_args).to(device).eval()
    S_pred = plm.model.S
    C = plm.model.C
    if args.topk is None:
        args.topk = S_pred

    # 数据集
    with open(args.data_config) as f:
        cfg_data = yaml.safe_load(f)
    ds = initialize_config(cfg_data["dataset"], reload=True)
    dl = DataLoader(ds, batch_size=args.batchsize, shuffle=False, collate_fn=ds.collate_fn, num_workers=max(1, args.batchsize*2))

    sdri_list = []
    acc_cnt, tot_cnt = 0, 0

    for batch in dl:
        mix = batch["mixture"].to(device)                     # [B,Cin,T]
        ref_full = batch["dry_sources"].to(device).squeeze(2) # [B,S_ref,T] 可能 S_ref!=S_pred
        gt_labels = batch["label"]                            # List[List[str]]

        out = plm.model({"mixture": mix, "y_true_concat": None})
        pred = out["waveform"].squeeze(2)                     # [B,S_pred,T]
        p_tag = out["p_tag"]                                  # [B,C]

        # 1) 准确率：集合完全相等（去掉 'silence'）
        topk_idx = torch.topk(p_tag, k=min(args.topk, C), dim=1).indices.cpu().tolist()
        for i, idxs in enumerate(topk_idx):
            pred_names = [ALL_LABELS[j] for j in idxs]
            pred_set = set(pred_names) - {'silence'}
            gt_set = set(gt_labels[i]) - {'silence'}
            acc_cnt += int(pred_set == gt_set)
            tot_cnt += 1

        # 2) CA‑SDRi：把参考 ref 按预测标签顺序对齐到 S_pred
        B = mix.size(0)
        T = mix.size(-1)
        ref_aligned = torch.zeros((B, S_pred, T), device=pred.device)
        pm = torch.zeros((B, S_pred), dtype=torch.bool, device=pred.device)

        for i in range(B):
            # 该样本的映射：标签名 -> 波形
            ref_map = {}
            for lb, wf in zip(gt_labels[i], ref_full[i]):
                ref_map[lb] = wf
            # 按预测标签顺序对齐
            for j, idx in enumerate(topk_idx[i][:S_pred]):
                name = ALL_LABELS[idx]
                if name in ref_map and name != 'silence':
                    ref_aligned[i, j] = ref_map[name]
                    pm[i, j] = True
                else:
                    # 不存在的标签 -> 静音（pm=False，不计入平均）
                    ref_aligned[i, j] = torch.zeros(T, device=pred.device)
                    pm[i, j] = False

        mix_mono = mix[:, 0, :] if mix.dim() == 3 else mix
        ca = compute_ca_sdri_batch(pred, ref_aligned, mix_mono, pm,
                                   sdr_type="si_sdr", reduction="none")  # Tensor[B]
        # 逐个标量加入，避免 list-of-lists
        for x in ca.detach().cpu().reshape(-1):
            sdri_list.append(float(x.item()))

    print(f"Joint CA-SDRi | mean={mean(sdri_list):.3f} dB | median={median(sdri_list):.3f} dB | n={len(sdri_list)}")
    print(f"Label prediction accuracy: {acc_cnt*100.0/tot_cnt:.2f}%")

if __name__ == "__main__":
    main()