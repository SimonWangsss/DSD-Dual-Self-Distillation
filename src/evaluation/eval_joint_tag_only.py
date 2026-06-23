import argparse, yaml, torch, numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.utils import LABELS, initialize_config, ca_metric
from src.training.lightningmodule.joint_at_ss import JointATSSLightning
from torchmetrics.functional import signal_noise_ratio as snr

ALL_LABELS = LABELS['dcase2025t4']
LB2IDX = {lb: i for i, lb in enumerate(ALL_LABELS)}

def _probs_to_labels(prob_row, pthre=0.5, nevent_range=(1,3)):
    """prob_row: 1D tensor[C] -> list[str]"""
    C = prob_row.numel()
    inds = (prob_row >= pthre).nonzero(as_tuple=True)[0].tolist()
    if len(inds) < nevent_range[0]:
        # 不足：补最大概率
        top1 = torch.argmax(prob_row).item()
        if top1 not in inds:
            inds.append(top1)
    if len(inds) > nevent_range[1]:
        inds = sorted(inds, key=lambda k: float(prob_row[k]), reverse=True)[:nevent_range[1]]
    return [ALL_LABELS[i] for i in inds]

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d","--data_config", required=True,
                    help="用 baseline 的数据集 yaml，如: src/evaluation/eval_configs/m2d_resunetk.yaml")
    ap.add_argument("-j","--joint_config", required=True,
                    help="联合训练 at_ss.yaml（只为拿 lightning_module args）")
    ap.add_argument("-k","--ckpt", required=True, help="联合 ckpt 路径")
    ap.add_argument("-b","--batchsize", type=int, default=8)
    ap.add_argument("--calc_ca_sdri", action="store_true",
                    help="可选：仍然尝试 CA-SDRi（会很低，仅参考）")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 数据集（与 baseline evaluate 相同）
    with open(args.data_config) as f:
        cfg_ds = yaml.safe_load(f)
    ds = initialize_config(cfg_ds['dataset'], reload=True)
    dl = DataLoader(ds, batch_size=args.batchsize, shuffle=False,
                    collate_fn=ds.collate_fn, num_workers=args.batchsize*2)
    sr = ds.sr

    # 2) 加载联合 LightningModule -> 取 tagger
    with open(args.joint_config) as f:
        cfg_joint = yaml.safe_load(f)
    lm_args = cfg_joint['lightning_module']['args']
    plm = JointATSSLightning.load_from_checkpoint(args.ckpt, strict=False, **lm_args)
    plm.eval().to(device)
    tagger = plm.model.tagger.eval().to(device)

    # 3) 预测 & 指标
    metrics = []
    acc_flags = []
    for batch in tqdm(dl):
        mix = batch['mixture'].to(device)  # [B,Cin,T]

        # ---------- 获取预测标签（鲁棒版本） ----------
        pthre = 0.5
        nevent_range = (1,3)
        pred_labels_batch = None

        if hasattr(tagger, "predict"):
            try:
                out_pred = tagger.predict({'waveform': mix},
                                          pthre=pthre, nevent_range=list(nevent_range))
                if isinstance(out_pred, dict) and 'label' in out_pred:
                    pred_labels_batch = out_pred['label']
                else:
                    # 没有 'label' 就尝试用 probabilities
                    probs = None
                    if isinstance(out_pred, dict):
                        for k in ['probabilities','clip_prob','probs']:
                            if k in out_pred:
                                probs = out_pred[k]
                                break
                    if probs is None:
                        raise KeyError("predict 输出缺少 'label' 和 概率(keys: probabilities/clip_prob/probs)")
                    if probs.dim()==1: probs = probs.unsqueeze(0)
                    pred_labels_batch = [_probs_to_labels(probs[i], pthre, nevent_range)
                                         for i in range(probs.size(0))]
            except Exception:
                # predict 存在但失败，回退到 forward
                pass

        if pred_labels_batch is None:
            # 回退：直接 forward
            fw = tagger({'waveform': mix})
            if isinstance(fw, dict):
                probs = fw.get('probabilities') or fw.get('clip_prob') or fw.get('probs')
            else:
                probs = fw
            if probs is None:
                raise RuntimeError("无法在 tagger forward 输出中找到概率 (probabilities / clip_prob / probs)")
            if probs.dim()==1: probs = probs.unsqueeze(0)
            pred_labels_batch = [_probs_to_labels(probs[i], pthre, nevent_range)
                                 for i in range(probs.size(0))]
        # ---------- 之后逻辑保持不变 ----------
        if args.calc_ca_sdri:
            max_s = getattr(ds, 'n_sources', getattr(plm.model, 'S', 3))
            norm_labels = []
            for lbs in pred_labels_batch:
                lbs2 = [lb for lb in lbs if lb != 'silence']
                if len(lbs2) > max_s: lbs2 = lbs2[:max_s]
                while len(lbs2) < max_s: lbs2.append('silence')
                norm_labels.append(lbs2)
        else:
            norm_labels = pred_labels_batch

        # 评估集真值
        ref_labels_batch = batch['label']
        ref_waveforms_batch = batch['dry_sources'][:, :, 0, :]  # [B,S,T]
        mixture_batch = batch['mixture'][:, 0, :]               # [B,T]

        # 标签准确率（集合比较，一致口径）
        for pred_lbs, ref_lbs in zip(pred_labels_batch, ref_labels_batch):
            acc_flags.append( (set(pred_lbs)-{'silence'}) == (set(ref_lbs)-{'silence'}) )

        # 可选 CA-SDRi（提醒：当前 ckpt 的分离源无类别语义，结果仅作占位）
        if args.calc_ca_sdri:
            # 用联合模型 forward 生成当前分离输出（仍然是“复制概率”条件）
            joint_out = plm.model({'mixture': mix[:len(norm_labels)], 'y_true_concat': None})
            sep_wave = joint_out['waveform'].cpu()[:, :, 0, :]  # [B,S,T]
            for pred_lbs, ref_lbs, ref_wf, est_wf, mix_wf in zip(
                norm_labels, ref_labels_batch, ref_waveforms_batch, sep_wave, mixture_batch):
                m = ca_metric(pred_lbs, est_wf, ref_lbs, ref_wf, mix_wf, snr)
                metrics.append(m)

    if args.calc_ca_sdri and metrics:
        print(f"CA-SDRi (non-class-conditioned ckpt,仅参考): {np.mean(metrics):.3f} dB")
    print(f"Label prediction accuracy: {np.sum(acc_flags)*100.0/len(acc_flags):.2f}%  (baseline 口径)")

if __name__ == "__main__":
    main()