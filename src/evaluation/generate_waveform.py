import random
import numpy as np
import yaml
import json
from tqdm import tqdm
import torch
from torchmetrics.functional import(
    scale_invariant_signal_noise_ratio as si_snr,
    signal_noise_ratio as snr)
import os, sys;
import argparse
import soundfile as sf

from torch.utils.data import DataLoader
from src.utils import LABELS, initialize_config, ca_metric, ignore_warnings
ignore_warnings()
from .evaluate import Evaluator
from src.datamodules.dataset.s5.dataset_s5_waveform import DatasetS5Waveform

all_labels = set(LABELS['dcase2025t4'])


def write_audio(outputdir, sr, batch_est_labels, batch_est_waveforms, batch_soundscape_names):
    for labels, waveforms, soundscape_name in zip(batch_est_labels, batch_est_waveforms, batch_soundscape_names):
        for label, waveform in zip(labels, waveforms):
            if label != 'silence':
                wavpath = os.path.join(outputdir, soundscape_name + '_' + label + '.wav')
                sf.write(wavpath, waveform.numpy(), sr)

def verify(soundscape_dir, output_dir):
    soundscapes = [f[:-4] for f in os.listdir(soundscape_dir) if f.endswith(".wav")]
    est_waveforms = [f[:-4] for f in os.listdir(output_dir) if f.endswith(".wav")]

    for soundscape in soundscapes:
        est_labels = [e[len(soundscape) + 1 :] for e in est_waveforms if e.startswith(soundscape)]
        assert est_labels, f'There is no estimate for "{soundscape}"'
        for e in est_labels:
            assert e in all_labels, f'"{e}" is not a valid label'

def generate_pink_noise(shape, device):
    """生成粉红噪声 (1/f noise)"""
    B, C, T = shape
    # 生成白噪声
    white = torch.randn(B, C, T, device=device)
    
    # FFT 变换到频域
    fft = torch.fft.rfft(white, dim=-1)
    
    # 生成频率轴 (避免除以0，加一个小epsilon)
    freqs = torch.fft.rfftfreq(T, d=1.0/32000.0, device=device) + 1e-5 
    
    # 1/f 能量谱 => 1/sqrt(f) 幅度谱
    scale = 1.0 / torch.sqrt(freqs)
    scale = scale.view(1, 1, -1)
    
    # 应用滤波器
    pink_fft = fft * scale
    
    # 逆变换回时域
    pink = torch.fft.irfft(pink_fft, n=T, dim=-1)
    
    # 归一化 (使其标准差为1，方便后续按SNR缩放)
    pink = pink / (pink.std() + 1e-8)
    return pink

def add_interference(waveform, interference, snr_db):
    """
    按指定 SNR 将干扰信号混合到目标波形中
    waveform: [B, C, T]
    interference: [B, C, T] (通常是归一化后的噪声)
    snr_db: float
    """
    if snr_db is None:
        return waveform
    
    # 计算信号功率 P_signal
    sig_power = waveform.pow(2).mean(dim=-1, keepdim=True)
    
    # 计算干扰功率 P_noise (假设输入已经归一化，这里重新计算以防万一)
    int_power = interference.pow(2).mean(dim=-1, keepdim=True) + 1e-8
    
    # 根据 SNR 计算目标干扰功率
    # SNR = 10 * log10(P_sig / P_target_noise)
    # => P_target_noise = P_sig / 10^(SNR/10)
    target_int_power = sig_power / (10 ** (snr_db / 10))
    
    # 计算缩放系数
    scale = torch.sqrt(target_int_power / int_power)
    
    # 混合
    return waveform + interference * scale

def apply_time_masking(waveform, mask_ratio, seed=None):
    """
    随机将 waveform 的一段或多段置零
    增加 seed 参数用于复现
    """
    if mask_ratio <= 0:
        return waveform
        
    B, C, T = waveform.shape
    total_mask_len = int(T * mask_ratio)
    
    # 【关键修改】如果有种子，临时设置随机种子
    if seed is not None:
        # 使用 CPU 生成器以确保跨设备一致性，或者直接用 torch.manual_seed
        # 这里为了简单，直接设置全局种子，生成完索引后再恢复（可选，但在评估脚本里不恢复也没事）
        torch.manual_seed(seed)
    
    masked_waveform = waveform.clone()
    
    # 生成随机起始点
    start_indices = torch.randint(0, T - total_mask_len, (B,), device=waveform.device)
    
    for i in range(B):
        start = start_indices[i]
        end = start + total_mask_len
        masked_waveform[i, :, start:end] = 0.0
        
    return masked_waveform

def main(args):
    sr = 32000
    # Create output dir
    submission_foldername = args.output_name
    output_dir = os.path.join(args.output_dir, submission_foldername, 'eval_out')
    
    if os.path.isdir(output_dir):
        print(f"Warning: {output_dir} exists, overwriting...")
    else:
        os.makedirs(output_dir)

    # Load dataset
    dataset = DatasetS5Waveform(
                 args.soundscape_dir,
                 oracle_target_dir=None,
                 estimate_target_dir=None,
                 n_sources=3,
                 label_set='dcase2025t4', 
                 label_vector_mode=None, 
                 sr=sr,
                )
    dataloader = DataLoader(dataset,
                            batch_size=args.batchsize,
                            shuffle=False,
                            collate_fn=dataset.collate_fn,
                            num_workers=args.batchsize)

    # Load models
    with open(args.config) as f: config = yaml.safe_load(f)
    model = initialize_config(config['model'], reload=True)
    model.eval(); model = model.to('cuda')

    # [Debug] 打印状态
    if args.snr is not None:
        # 原来写的是 PINK NOISE，建议改成 TIME MASKING
        print(f"\n!!! RUNNING ROBUSTNESS TEST WITH TIME MASKING (Ratio = {args.snr}) !!!\n")
    else:
        print("\nRunning standard evaluation (Clean).\n")

    # 用于只打印一次 Debug 信息
    debug_printed = False

    # 增加 enumerate 获取 batch_idx
    for batch_idx, batch in enumerate(tqdm(dataloader)):
        with torch.no_grad():
            mixture = batch['mixture'].to('cuda')
            
            if args.snr is not None:
                mask_ratio = float(args.snr)
                mask_ratio = max(0.0, min(0.9, mask_ratio))
                
                # 【关键修改】生成一个确定的种子
                # 比如用 42 + batch_idx，这样第0个batch永远用种子42，第1个永远用43...
                # 无论你跑 Baseline 还是 DSD，只要 batch 顺序一样，遮挡就一样
                deterministic_seed = 42 + batch_idx
                
                mixture = apply_time_masking(mixture, mask_ratio, seed=deterministic_seed)
                
                # [Debug] 打印一下确认
                if not debug_printed:
                    print(f"[DEBUG] Applied Time Masking with ratio: {mask_ratio}")
                    # 保存一个看看
                    debug_wav_path = os.path.join(output_dir, 'DEBUG_MASKED_INPUT.wav')
                    sf.write(debug_wav_path, mixture[0].cpu().numpy().T, sr)
                    debug_printed = True
            
            output = model.predict_label_separate(mixture)
            batch_est_labels = output['label'] 
            batch_est_waveforms = output['waveform'].cpu()[:, :, 0, :]
        write_audio(output_dir, sr, batch_est_labels, batch_est_waveforms, batch['soundscape_name'])

    verify(args.soundscape_dir, output_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--batchsize","-b", type=int, required=False, default=2)
    parser.add_argument("--config", "-c", type=str, required=True,)
    parser.add_argument("--soundscape_dir", type=str, required=True,)
    parser.add_argument("--output_dir", type=str, required=True,)
    parser.add_argument("--output_name", type=str, required=True,)
    
    # 接收 SNR 参数
    parser.add_argument("--snr", type=float, required=False, default=None, help="SNR in dB")

    args = parser.parse_args()
    print('START')
    main(args)

# python -m src.evaluation.generate_waveform -c src/evaluation/gen_wav_configs/m2d_resunetk.yaml --soundscape_dir data_/dev_set/test/soundscape --output_dir data_/dev_set/test  --output_name Nguyen_NTT_task4_1_out
