import torch
import torchaudio.transforms as T
from torch import nn # 确保导入 nn

# 这是一个示例的 SpecAugment 实现
class SpecAugment(torch.nn.Module):
    def __init__(self, freq_mask_param, time_mask_param):
        super().__init__()
        self.freq_masking = T.FrequencyMasking(freq_mask_param=freq_mask_param)
        self.time_masking = T.TimeMasking(time_mask_param=time_mask_param)

    def forward(self, spec):
        # 保持不变
        spec = self.freq_masking(spec)
        spec = self.time_masking(spec)
        return spec

def get_transforms(config, is_train):
    """
    根据配置返回数据增强的 transform 列表。
    修复：将所有 config.key 的访问方式改为 config['key']。
    """
    transforms_list = []

    # 1. Mel Spectrogram (假设所有视图都需要)
    transforms_list.append(
        T.MelSpectrogram(
            sample_rate=config['sr'],
            n_fft=config['n_fft'],
            win_length=config['win_length'],
            hop_length=config['hop_length'],
            n_mels=config['n_mels'],
            f_min=config['f_min'],
            f_max=config['f_max'],
        )
    )
    transforms_list.append(T.AmplitudeToDB())

    # 2. 仅在训练时添加随机增强 (SpecAugment)
    # 修复：使用 'in' 关键字检查字典中是否存在键
    if is_train and 'spec_augment' in config:
        spec_augment_config = config['spec_augment']
        transforms_list.append(
            SpecAugment(
                freq_mask_param=spec_augment_config['freq_mask_param'],
                time_mask_param=spec_augment_config['time_mask_param'],
            )
        )
    
    # 确保这里使用的是 nn.Sequential
    transform_chain = nn.Sequential(*transforms_list)
    
    return (transform_chain, None)
