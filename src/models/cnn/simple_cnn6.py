# src/models/cnn/simple_cnn6.py
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

# 注意：你们的 portable_m2d 在 m2dat 目录下
from src.models.m2dat.portable_m2d import PortableM2D
import nnAudio.features  # 已在你们工程中使用

class SimpleCNN6(nn.Module):
    """
    6层CNN，前端有两种模式：
      - weight_file != None: 复用 PortableM2D 的前处理(对齐 m2d 的 Mel & normalize)
      - weight_file == None: 轻量前端（不构建 ViT 主干），自己用 nnAudio Mel + 固定 norm_stats

    输入:
      input_dict['waveform']: [B, T] 或 [B, C, T]（多通道时用 ref_channel 选一通道）
    输出:
      {'probabilities': [B, num_classes]}
    """
    def __init__(
        self,
        weight_file=None,
        num_classes=527,
        ref_channel=None,
        base_channels=64,
        # 仅在 weight_file == None 时生效的前端参数（默认对齐你们 32k 配置）
        sr=32000,
        n_mels=80,
        n_fft=800,
        hop_length=320,
        fmin=50,
        fmax=None,        # 默认 None 时按 sr/2
        norm_mean=-7.1,   # 与 m2d 默认一致
        norm_std=4.2
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ref_channel = ref_channel

        self._pm2d = None
        if weight_file is not None:
            # 路径1：严格对齐 m2d 的前处理（含 mean/std、Mel 参数）
            self._pm2d = PortableM2D(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
            self.to_log_mel_spec = self._pm2d.to_log_mel_spec
            self.normalize_batch = self._pm2d.normalize_batch
        else:
            # 路径2：轻量前端（不依赖 weight_file，不构建 ViT）
            self.sample_rate = int(sr)
            self.n_mels = int(n_mels)
            self.n_fft = int(n_fft)
            self.hop_length = int(hop_length)
            self.fmin = float(fmin)
            self.fmax = float(fmax) if fmax is not None else float(self.sample_rate / 2)

            # 与 portable_m2d.get_to_melspec 一致的 nnAudio MelSpectrogram 配置
            self.to_spec = nnAudio.features.MelSpectrogram(
                sr=self.sample_rate,
                n_fft=self.n_fft,
                win_length=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax,
                center=True,
                power=2,
                verbose=False,
            )

            # 与 m2d 默认一致的 norm stats（若将来想自定义，可从外部传入）
            self._norm_mean = float(norm_mean)
            self._norm_std = float(norm_std)

            def _to_log_mel_spec(batch_audio: torch.Tensor) -> torch.Tensor:
                # 输入 [B, T]，输出 [B, 1, F, T_frames]，与 PortableM2D 对齐
                x = self.to_spec(batch_audio)           # [B, F, T]
                x = (x + torch.finfo().eps).log()       # log-power
                x = x.unsqueeze(1)                      # -> [B, 1, F, T]
                return x

            def _normalize_batch(x: torch.Tensor) -> torch.Tensor:
                # 与 PortableM2D.normalize_batch 相同的线性归一化
                return (x - self._norm_mean) / self._norm_std

            self.to_log_mel_spec = _to_log_mel_spec
            self.normalize_batch = _normalize_batch

        # --------- 6 层 CNN 主体 ---------
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        def CBR(in_c, out_c, k=3, s=1, p=1):
            m = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )
            nn.init.kaiming_normal_(m[0].weight, mode="fan_out", nonlinearity="relu")
            return m

        self.block1 = nn.Sequential(CBR(1, c1), CBR(c1, c1), nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(CBR(c1, c2), CBR(c2, c2), nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(CBR(c2, c3), CBR(c3, c3), nn.MaxPool2d(2, 2))

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head_norm = nn.LayerNorm(c3)
        self.head = nn.Linear(c3, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def _pick_channel(self, waveform: torch.Tensor) -> torch.Tensor:
        # 支持 [B, T] 或 [B, C, T]
        if waveform.dim() == 3:
            assert self.ref_channel is not None, "输入是 [B,C,T] 时需要指定 ref_channel"
            waveform = waveform[:, self.ref_channel, :]
        return waveform

    def forward(self, input_dict):
        # wav = self._pick_channel(input_dict['waveform'])  # wav 可能在 cuda
        # if self._pm2d is None:
        #     # CNN 走 CPU Mel，避免 GPU 同时算两份 Mel
        #     wav_cpu = wav.detach().to("cpu")
        #     with torch.no_grad():             # Mel 本身不需要梯度
        #         x = self.to_log_mel_spec(wav_cpu)   # [B,1,F,T] on CPU
        #         x = self.normalize_batch(x)
        #     x = x.to(wav.device, non_blocking=True) # 回到 GPU 再进 CNN
        # else:
        #     # 有 weight_file 时，保持与 PortableM2D 一致（一般在 GPU）
        #     x = self.to_log_mel_spec(wav)
        #     x = self.normalize_batch(x)

        # 后面照旧：block1/2/3 + GAP + head
        wav = self._pick_channel(input_dict['waveform'])   # [B, T]

        # Mel + norm（来源取决于是否提供 weight_file）
        x = self.to_log_mel_spec(wav)                      # [B, 1, F, T]
        x = self.normalize_batch(x)


        # 6层 CNN
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # 池化 + 分类头
        x = self.gap(x).squeeze(-1).squeeze(-1)           # [B, c3]
        x = self.head_norm(x)
        logits = self.head(x)                              # [B, num_classes]
        return {'probabilities': torch.sigmoid(logits)}
    
    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        """
        推理并生成概率 + 多热标签输出
        """
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output = self.forward(input_dict)
        output['multihot_vector'] = self._get_top_prob(
            output['probabilities'], pthre, nevent_range)
        return output