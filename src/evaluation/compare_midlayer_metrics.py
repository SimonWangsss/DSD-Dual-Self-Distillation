import argparse
from pathlib import Path
import sys, os, math, csv, json
from collections import defaultdict, OrderedDict

import torch, torchaudio, torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# add project root
current_file = Path(__file__).resolve()
project_root = current_file.parents[2]
sys.path.append(str(project_root))

from src.training.lightningmodule.audio_tagging import AudioTagging

# ---------------- helpers ----------------
def load_waveform(path, target_sr):
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if wav.dim() == 2:
        wav = wav.unsqueeze(0)  # (1, C, L)
    return wav

def mel_from_waveform_local(waveform, cfg, device):
    # waveform: (1, C, L) or (B,C,L)
    if waveform.dim() == 3:
        wav = waveform[:,0,:].unsqueeze(1).to(device)  # (B,1,L)
    else:
        wav = waveform.unsqueeze(1).to(device)
    to_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg['sr'], n_fft=cfg['n_fft'], win_length=cfg.get('win_length', cfg['n_fft']),
        hop_length=cfg['hop_length'], n_mels=cfg['n_mels'],
        f_min=cfg['f_min'], f_max=cfg['f_max'], power=2.0
    ).to(device)
    mel = (to_mel(wav.squeeze(1)) + 1e-6).log()  # (B, n_mels, T)
    return mel  # (B,F,T)

# qkv -> attn reconstruct (same logic as earlier helper)
def reconstruct_attn_from_qkv(qkv_tensor, num_heads=None):
    # qkv_tensor: (B, N, 3*D)
    B, N, threeD = qkv_tensor.shape
    D = threeD // 3
    if num_heads is None:
        # find reasonable num_heads divisor
        num_heads = None
        for h in range(1, 65):
            if D % h == 0 and D//h <= 256:
                num_heads = h
        if num_heads is None:
            num_heads = 8
    head_dim = D // num_heads
    qkv = qkv_tensor.reshape(B, N, 3, num_heads, head_dim).transpose(2,0).transpose(2,3)
    # resulting shape manipulations: do safe reshape like previously
    try:
        qkv = qkv.reshape(3, B, num_heads, N, head_dim)
    except:
        qkv = qkv_tensor.reshape(B, N, 3, num_heads, head_dim).permute(2,0,3,1,4)
    q = qkv[0]  # (B, heads, N, head_dim)
    k = qkv[1]
    scale = 1.0 / math.sqrt(head_dim)
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(attn, dim=-1)  # (B, heads, N, N)
    return attn  # (B, heads, N, N)

# mask waveform by time region (approximate occlusion of patches by zeroing samples)
def mask_waveform_time(waveform, start_frame, end_frame, hop_length, n_fft, sr):
    # waveform: torch (1, C, L) or (B, C, L) (we use first batch)
    w = waveform.clone()
    start_sample = max(0, int(start_frame * hop_length))
    # include window length to cover frame
    end_sample = min(w.shape[-1], int(end_frame * hop_length + n_fft))
    w[..., start_sample:end_sample] = 0.0
    return w

# linear probe training wrapper
def train_linear_probe(X_train, y_train, X_val, y_val, C=1.0):
    clf = LogisticRegression(C=C, max_iter=3000, solver='lbfgs')
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_val)[:,1]
    return roc_auc_score(y_val, probs)

# ---------------- main pipeline ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt-a', required=True, help='path to baseline checkpoint')
    parser.add_argument('--ckpt-b', required=True, help='path to improved checkpoint')
    parser.add_argument('--yaml', required=True, help='model yaml config (same used at training)')
    parser.add_argument('--csv', required=True, help='csv file with columns: filepath,label (label 0/1)')
    parser.add_argument('--layers', default='3,6,9,11', help='comma separated layer indices to evaluate')
    parser.add_argument('--patch_h', type=int, default=16)
    parser.add_argument('--patch_w', type=int, default=16)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--sr', type=int, default=32000)
    parser.add_argument('--n_fft', type=int, default=1024)
    parser.add_argument('--hop_length', type=int, default=320)
    parser.add_argument('--n_mels', type=int, default=128)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--outdir', default='evaluation_out')
    parser.add_argument('--sample_limit', type=int, default=200, help='max samples to evaluate (for quick runs)')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # read csv list
    samples = []
    with open(args.csv, 'r') as f:
        rdr = csv.reader(f)
        for row in rdr:
            if not row: continue
            path = row[0].strip()
            lbl = int(row[1].strip()) if len(row) > 1 else 1
            samples.append((path, lbl))
    if args.sample_limit:
        samples = samples[:args.sample_limit]

    layer_indices = [int(x) for x in args.layers.split(',')]

    # load yaml config minimal for model init
    import yaml
    with open(args.yaml, 'r') as yf:
        cfg = yaml.safe_load(yf)
    lm_args = cfg['lightning_module']['args']

    device = torch.device(args.device)

    def load_pl(ckpt_path):
        pl = AudioTagging.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            model=lm_args['model'],
            loss=lm_args['loss'],
            optimizer=lm_args['optimizer'],
            is_validation=True,
            metric=None,
            strict=False
        )
        pl.eval().to(device)
        return pl

    print("Loading models...")
    pl_a = load_pl(args.ckpt_a)
    pl_b = load_pl(args.ckpt_b)
    models = {'A': pl_a.model, 'B': pl_b.model}

    # prepare storage
    feats = {'A': defaultdict(list), 'B': defaultdict(list)}  # layer -> list of CLS feature vectors
    labels = []
    attn_scores = {'A': defaultdict(list), 'B': defaultdict(list)}  # layer -> list of cls->patch vectors (torch)
    probs_orig = {'A': [], 'B': []}  # store original predicted prob (for occlusion baseline)
    cfg_audio = {'sr': args.sr, 'n_fft': args.n_fft, 'hop_length': args.hop_length, 'n_mels': args.n_mels, 'f_min': 50, 'f_max': 14000}

    # define hooks: capture CLS token and qkv-attn
    def make_cls_hook(layer_idx, storage):
        def hook(module, inp, out):
            # out expected (B, N, D)
            storage[layer_idx] = out.detach().cpu()[:,0,:]  # CLS token (B,D)
        return hook

    def make_qkv_hook(attn_module, name, global_attn_map):
        def hook(module, inp, out):
            # out: (B, N, 3*D)
            if not isinstance(out, torch.Tensor):
                return
            qkv = out.detach().cpu()
            try:
                attn = reconstruct_attn_from_qkv(qkv, num_heads=getattr(attn_module, 'num_heads', None))
                # attn_avg (B,N,N)
                attn_avg = attn.mean(dim=1)
                global_attn_map[name] = attn_avg  # keep last seen batch-level attn
            except Exception as e:
                # ignore
                return
        return hook

    # iterate samples
    print(f"Processing {len(samples)} samples ...")
    for idx, (wav_path, lbl) in enumerate(samples):
        if not Path(wav_path).exists():
            print("missing:", wav_path); continue
        labels.append(lbl)
        wav = load_waveform(wav_path, args.sr).to(device)  # (1,C,L)
        # per-model processing
        for key, model in models.items():
            model.eval()
            # prepare per-sample storage
            cls_store = {}
            attn_store = {}

            # register hooks on chosen layers
            hooks = []
            for L in layer_indices:
                blk = model.backbone.blocks[L]
                # CLS hook on block output
                hooks.append(blk.register_forward_hook(make_cls_hook(L, cls_store)))
                # qkv hook if exists
                if hasattr(blk, 'attn') and hasattr(blk.attn, 'qkv'):
                    hooks.append(blk.attn.qkv.register_forward_hook(make_qkv_hook(blk.attn, f"layer_{L}", attn_store)))

            # forward
            with torch.no_grad():
                out = model({'waveform': wav})
            # capture predicted probs and top class
            probs = out['probabilities'].detach().cpu().numpy()[0]
            # store orig prob of predicted class (per model)
            max_idx = int(probs.argmax())
            probs_orig[key].append(float(probs[max_idx]))

            # collect cls features
            for L in layer_indices:
                if L in cls_store:
                    feats[key][L].append(cls_store[L].squeeze(0).numpy())
                else:
                    # fallback: put zeros
                    D = model.backbone.blocks[layer_indices[0]].mlp.fc2.out_features if hasattr(model.backbone.blocks[layer_indices[0]].mlp, 'fc2') else 768
                    feats[key][L].append(np.zeros(D, dtype=np.float32))

            # collect attn cls->patch vector if present
            for L in layer_indices:
                k = f"layer_{L}"
                if k in attn_store:
                    # attn_store[k]: (B, N, N)
                    attn_v = attn_store[k][0]  # first batch; shape (N,N)
                    # cls->patch is row 0, excluding cls token at index 0
                    cls_to_patches = attn_v[0, 1:].numpy()  # (num_patches,)
                    attn_scores[key][L].append(cls_to_patches)
                else:
                    # placeholder zeros; will handle in occlusion
                    attn_scores[key][L].append(None)

            # remove hooks
            for h in hooks:
                try: h.remove()
                except: pass

        if (idx+1) % 10 == 0:
            print(f" processed {idx+1}/{len(samples)}")

    # convert lists -> arrays
    for key in ['A','B']:
        for L in layer_indices:
            feats[key][L] = np.vstack(feats[key][L])
            # attn_scores may have None, leave as list

    labels = np.array(labels)
    # ---------------- Linear-probe evaluation ----------------
    print("Running linear-probe evaluation ...")
    results_lp = {'A': {}, 'B': {}}
    for key in ['A','B']:
        for L in layer_indices:
            X = feats[key][L]
            y = labels
            # split
            X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
            try:
                auc = train_linear_probe(X_tr, y_tr, X_val, y_val, C=1.0)
            except Exception as e:
                print("linear probe failed:", e)
                auc = float('nan')
            results_lp[key][L] = auc
            print(f"{key} layer {L} AUC: {auc:.4f}")

    # plot linear-probe
    layers = layer_indices
    plt.figure(figsize=(8,4))
    plt.plot(layers, [results_lp['A'][L] for L in layers], marker='o', label='A (baseline)')
    plt.plot(layers, [results_lp['B'][L] for L in layers], marker='o', label='B (improved)')
    plt.xlabel('layer'); plt.ylabel('Linear-probe AUC'); plt.title('Linear-probe per layer')
    plt.legend(); plt.grid(True)
    plt.savefig(outdir / 'linear_probe_per_layer.png', dpi=200)
    plt.close()

    # save LP results
    with open(outdir / 'linear_probe_results.json', 'w') as f:
        json.dump(results_lp, f, indent=2)

    # ---------------- Occlusion Δprob ----------------
    print("Running occlusion experiments (approx by zeroing waveform time ranges) ...")
    deltas = {'A': defaultdict(list), 'B': defaultdict(list)}  # per layer list of deltas
    for s_idx, (wav_path, lbl) in enumerate(samples):
        wav = load_waveform(wav_path, args.sr).to(device)
        # compute mel shape to get T
        mel = mel_from_waveform_local(wav, cfg_audio, device)  # (B,F,T)
        Fm, Tframes = mel.shape[1], mel.shape[2]
        f_patches = Fm // args.patch_h
        t_patches = Tframes // args.patch_w
        num_patches = f_patches * t_patches

        for key, model in models.items():
            # original model output stored earlier: orig prob of predicted class
            orig_prob = probs_orig[key][s_idx]
            # for each layer, pick topk patches if attn available
            for L in layer_indices:
                att_list = attn_scores[key][L][s_idx]
                if att_list is None:
                    # fallback: treat as zero impact
                    deltas[key][L].append(0.0)
                    continue
                arr = np.array(att_list)
                # if length mismatch (patch count), try to trim/pad
                if arr.shape[0] != num_patches:
                    # attempt to crop or pad with zeros
                    if arr.shape[0] > num_patches:
                        arr = arr[:num_patches]
                    else:
                        tmp = np.zeros(num_patches, dtype=arr.dtype)
                        tmp[:arr.shape[0]] = arr
                        arr = tmp
                # topk patch indices
                k = min(args.topk, len(arr))
                topk_idx = arr.argsort()[-k:][::-1]
                # determine time range covering these patch columns
                cols = (topk_idx % t_patches)
                start_col = int(max(0, cols.min()))
                end_col = int(min(t_patches, cols.max()+1))
                start_frame = start_col * args.patch_w
                end_frame = end_col * args.patch_w
                # mask waveform time approx
                wav_masked = mask_waveform_time(wav, start_frame, end_frame, args.hop_length, args.n_fft, args.sr).to(device)
                # forward masked
                with torch.no_grad():
                    out_mask = model({'waveform': wav_masked})
                probs_mask = out_mask['probabilities'].detach().cpu().numpy()[0]
                # use same predicted class index as orig (previously stored as argmax)
                pred_idx = int(probs.argmax())  # careful: probs variable from last model loop; recompute
                # safer: recompute orig model prediction here
                with torch.no_grad():
                    out_orig = model({'waveform': wav})
                probs_orig_local = out_orig['probabilities'].detach().cpu().numpy()[0]
                target_idx = int(probs_orig_local.argmax())
                p_mask = float(probs_mask[target_idx])
                p_orig_local = float(probs_orig_local[target_idx])
                delta = max(0.0, p_orig_local - p_mask)
                deltas[key][L].append(delta)

    # aggregate occlusion results
    occl_means = {'A': {}, 'B': {}}
    occl_stds = {'A': {}, 'B': {}}
    for key in ['A','B']:
        for L in layer_indices:
            arr = np.array(deltas[key][L], dtype=np.float32)
            if arr.size == 0:
                occl_means[key][L] = float('nan')
                occl_stds[key][L] = float('nan')
            else:
                occl_means[key][L] = float(arr.mean())
                occl_stds[key][L] = float(arr.std())
            print(f"{key} layer {L} occlusion Δprob mean: {occl_means[key][L]:.4f} std: {occl_stds[key][L]:.4f}")

    # plot occlusion
    x = np.array(layers)
    plt.figure(figsize=(8,4))
    plt.bar(x - 0.15, [occl_means['A'][L] for L in layers], width=0.3, label='A')
    plt.bar(x + 0.15, [occl_means['B'][L] for L in layers], width=0.3, label='B')
    plt.xlabel('layer'); plt.ylabel('mean Δprob (top-k occlusion)'); plt.title('Occlusion Δprob per layer')
    plt.legend(); plt.grid(True)
    plt.savefig(outdir / 'occlusion_delta_per_layer.png', dpi=200)
    plt.close()

    # save occlusion csv
    csv_path = outdir / 'occlusion_per_sample.csv'
    with open(csv_path, 'w', newline='') as f:
        wr = csv.writer(f)
        header = ['sample', 'label']
        for key in ['A','B']:
            for L in layers:
                header.append(f'{key}_L{L}_delta')
        wr.writerow(header)
        for i, (p, lbl) in enumerate(samples):
            row = [p, lbl]
            for key in ['A','B']:
                for L in layers:
                    row.append(deltas[key][L][i] if i < len(deltas[key][L]) else '')
            wr.writerow(row)

    # save summary json
    summary = {'linear_probe': results_lp, 'occlusion_means': occl_means, 'occlusion_stds': occl_stds}
    with open(outdir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("Done. Outputs in", outdir)

if __name__ == '__main__':
    main()