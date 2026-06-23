import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

# 复用你工程里的 PortableM2D（确保路径一致）
from .portable_m2d import PortableM2D


class ConvBNReLU(nn.Module):
    """(Conv2d -> BN -> ReLU) 基本单元"""
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)

        nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SimpleCNN6(PortableM2D):
    """
    一个6层CNN的声学模型：
      - 继承 PortableM2D，直接复用 to_log_mel_spec / normalize_batch
      - 输入: input_dict = {'waveform': [B,T] 或 [B,C,T]}
      - 输出: {'probabilities': [B, num_classes]}  (sigmoid 后)
    """
    def __init__(self, weight_file=None, num_classes=527, ref_channel=None, base_channels=64):
        # 这里不依赖 backbone，父类仅用于声学预处理与配置
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.num_classes = num_classes
        self.ref_channel = ref_channel

        # 6 层卷积：通道逐步加深
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # 输入是 [B, 1, F, T]（mel 频谱），所以 in_channels=1
        self.block1 = nn.Sequential(
            ConvBNReLU(1, c1, k=3, s=1, p=1),   # conv1
            ConvBNReLU(c1, c1, k=3, s=1, p=1),  # conv2
            nn.MaxPool2d(kernel_size=2, stride=2)  # 降采样
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(c1, c2, k=3, s=1, p=1),  # conv3
            ConvBNReLU(c2, c2, k=3, s=1, p=1),  # conv4
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(c2, c3, k=3, s=1, p=1),  # conv5
            ConvBNReLU(c3, c3, k=3, s=1, p=1),  # conv6
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # 全局池化 + 线性分类头
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head_norm = nn.LayerNorm(c3)
        self.head = nn.Linear(c3, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def _pick_channel(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        输入:
          - [B, T] 或 [B, C, T]
        输出:
          - [B, T]，当输入为 [B, C, T] 时，按 ref_channel 选取通道
        """
        if waveform.dim() == 3:
            assert self.ref_channel is not None, "输入是 [B,C,T] 时需要指定 ref_channel"
            waveform = waveform[:, self.ref_channel, :]
        return waveform

    def forward(self, input_dict):
        """
        Returns:
            dict(probabilities=[B, num_classes])
        """
        waveform = input_dict['waveform']
        waveform = self._pick_channel(waveform)  # [B, T]

        # 1) 语音前处理：Mel、归一化（复用 PortableM2D）
        mel = self.to_log_mel_spec(waveform)     # [B, F, T]
        mel = self.normalize_batch(mel)          # [B, F, T]

        # 2) 给CNN加 channel 维度
        x = mel.unsqueeze(1)                     # [B, 1, F, T]

        # 3) 6层卷积（3个 block，每个 block 两层 conv + pool）
        x = self.block1(x)   # -> [B, c1, F/2, T/2]
        x = self.block2(x)   # -> [B, c2, F/4, T/4]
        x = self.block3(x)   # -> [B, c3, F/8, T/8]

        # 4) 全局池化 + head
        x = self.gap(x).squeeze(-1).squeeze(-1)  # [B, c3]
        x = self.head_norm(x)                    # [B, c3]
        logits = self.head(x)                    # [B, num_classes]

        return {'probabilities': torch.sigmoid(logits)}


if __name__ == "__main__":
    # 简单自测
    B, T = 2, 16000  # 例如16k采样率下1秒
    dummy = {'waveform': torch.randn(B, T)}

    model = SimpleCNN6(num_classes=527, ref_channel=None, base_channels=64)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print(out['probabilities'].shape)  # 期望: [2, 527]
