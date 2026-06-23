"""
M2D + CRNN 融合模型
将M2D和CRNN进行特征融合，结合两种模型的优势
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
import sys
import os
import torchaudio

from .m2dat import M2dAt

# 导入CRNN模型
# 不需要使用DESED_task路径，因为我们已经有本地CRNN实现
from ..nnet.CRNN import CRNN

logger = logging.getLogger(__name__)


class M2DCRNNFusion(nn.Module):
    """
    M2D + CRNN 融合模型
    将M2D和CRNN作为特征提取器，并融合它们的特征用于声音事件检测
    """
    def __init__(
        self,
        weight_file,  # M2D模型权重文件路径
        num_classes=10,
        finetuning_layers='head',
        ref_channel=None,
        
        # M2D特定参数
        use_adapter=False,
        adapter_dim=None,
        
        # CRNN特定参数
        n_in_channel=1,
        attention=True,
        activation="glu",
        dropout=0.5,
        train_cnn=True,
        rnn_type="BGRU",
        n_RNN_cell=128,
        n_layers_RNN=2,
        dropout_recurrent=0,
        cnn_integration=False,
        cnn_filters=[16, 32, 64, 128],
        kernel_size=[(3, 3), (3, 3), (3, 3), (3, 3)],
        padding=[(1, 1), (1, 1), (1, 1), (1, 1)],
        pooling=[[2, 2], [2, 2], [1, 2], [1, 2]],
        
        # 融合相关参数
        fusion_mode="concat",  # concat, add, gating, attention
        fusion_dim=256,
        use_embeddings=False,
        
        # 其他参数
        freeze_m2d=False,
        freeze_crnn=False,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.fusion_mode = fusion_mode
        self.fusion_dim = fusion_dim
        self.use_embeddings = use_embeddings
        
        # 初始化M2D模型
        logger.info("初始化M2D模型...")
        self.m2d = M2dAt(
            weight_file=weight_file,
            num_classes=num_classes,
            finetuning_layers=finetuning_layers,
            ref_channel=ref_channel,
            use_embeddings=use_embeddings  # M2D内部是否使用嵌入融合
        )
        
        # 获取M2D特征维度
        self.m2d_feature_dim = self.m2d.cfg.feature_d
        logger.info(f"M2D特征维度: {self.m2d_feature_dim}")
        
        # 初始化CRNN模型
        logger.info("初始化CRNN模型...")
        self.crnn = CRNN(
            n_in_channel=n_in_channel,
            nclass=num_classes,
            attention=attention,
            activation=activation,
            dropout=dropout,
            train_cnn=train_cnn,
            rnn_type=rnn_type,
            n_RNN_cell=n_RNN_cell,
            n_layers_RNN=n_layers_RNN,
            dropout_recurrent=dropout_recurrent,
            cnn_integration=cnn_integration,
            kernel_size=kernel_size,
            padding=padding,
            nb_filters=cnn_filters,
            pooling=pooling
        )
        
        # CRNN特征维度
        self.crnn_feature_dim = n_RNN_cell * 2  # BiGRU输出维度
        logger.info(f"CRNN特征维度: {self.crnn_feature_dim}")
        
        # 融合层
        if fusion_mode == "concat":
            # 拼接后降维
            self.fusion_layer = nn.Sequential(
                nn.Linear(self.m2d_feature_dim + self.crnn_feature_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, num_classes)
            )
        elif fusion_mode == "add":
            # 先将两个特征映射到相同维度然后相加
            self.m2d_projection = nn.Linear(self.m2d_feature_dim, fusion_dim)
            self.crnn_projection = nn.Linear(self.crnn_feature_dim, fusion_dim)
            self.fusion_layer = nn.Sequential(
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, num_classes)
            )
        elif fusion_mode == "gating":
            # 门控融合
            self.m2d_projection = nn.Linear(self.m2d_feature_dim, fusion_dim)
            self.crnn_projection = nn.Linear(self.crnn_feature_dim, fusion_dim)
            self.gate = nn.Sequential(
                nn.Linear(self.m2d_feature_dim + self.crnn_feature_dim, fusion_dim),
                nn.Sigmoid()
            )
            self.fusion_layer = nn.Linear(fusion_dim, num_classes)
        elif fusion_mode == "attention":
            # 注意力融合
            self.m2d_projection = nn.Linear(self.m2d_feature_dim, fusion_dim)
            self.crnn_projection = nn.Linear(self.crnn_feature_dim, fusion_dim)
            self.attention = nn.Sequential(
                nn.Linear(fusion_dim * 2, 2),  # 2个头(M2D和CRNN)
                nn.Softmax(dim=-1)
            )
            self.fusion_layer = nn.Linear(fusion_dim, num_classes)
        else:
            raise ValueError(f"不支持的融合模式: {fusion_mode}")
        
        # 是否冻结模型
        if freeze_m2d:
            logger.info("冻结M2D模型...")
            for param in self.m2d.parameters():
                param.requires_grad = False
        
        if freeze_crnn:
            logger.info("冻结CRNN模型...")
            for param in self.crnn.parameters():
                param.requires_grad = False
        
        self.sigmoid = nn.Sigmoid()
    
    def _prepare_audio(self, waveform, sr=32000):
        """准备音频输入，处理采样率和格式"""
        # M2D期望的采样率
        m2d_sr = self.m2d.cfg.sample_rate
        
        # CRNN期望的采样率（通常为16kHz）
        crnn_sr = 16000
        
        # 如果需要重采样
        if sr != m2d_sr or sr != crnn_sr:
            logger.warning(f"输入采样率为{sr}Hz, 而M2D期望{m2d_sr}Hz, CRNN期望{crnn_sr}Hz")
            # 在实际应用中，可以在这里添加重采样逻辑
        
        return waveform
    
    def _extract_melspectrogram(self, waveform, sr=16000):
        """
        为CRNN提取Mel频谱图特征
        
        Args:
            waveform: 波形数据 [batch_size, audio_len]
            sr: 采样率，默认16kHz
            
        Returns:
            mel_spec: Mel频谱图 [batch_size, n_mels, time_steps]
        """
        # 创建Mel频谱图提取器
        mel_spec_extractor = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=2048,
            win_length=2048,
            hop_length=1024,
            n_mels=128,
            f_min=0,
            f_max=8000
        )
        amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)
        
        # 提取Mel频谱图
        mel_spec = mel_spec_extractor(waveform)
        mel_spec = amplitude_to_db(mel_spec)
        
        # 应用频谱增强（如果在训练模式）
        if self.training:
            time_mask = torchaudio.transforms.TimeMasking(time_mask_param=64)
            freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=24)
            
            # 应用时间和频率掩码
            mel_spec = time_mask(mel_spec)
            mel_spec = freq_mask(mel_spec)
        
        return mel_spec
    
    def forward(self, input_dict):
        """
        前向传播：融合M2D和CRNN特征
        
        Args:
            input_dict: 包含以下键值的字典
                - 'waveform': 波形数据 [batch_size, audio_len] 或 [batch_size, n_channels, audio_len]
                - 'mel_spec': Mel频谱图 [batch_size, n_mels, time_steps]（可选，如果未提供则从波形中提取）
                - 'embeddings': 可选的预训练嵌入 [batch_size, embedding_dim]
                
        Returns:
            output_dict: 包含以下键值的字典
                - 'probabilities': 概率输出 [batch_size, num_classes]
                - 'features': 融合特征 [batch_size, feature_dim]
                - 'strong_preds': 逐帧预测（来自CRNN）[batch_size, frames, num_classes]（如果CRNN可用）
                - 'weak_preds': 分类预测 [batch_size, num_classes]（如果CRNN可用）
        """
        batch_size = input_dict['waveform'].shape[0]
        
        # 1. 从M2D模型获取特征 - 直接使用encode方法
        waveform = input_dict['waveform']
        if waveform.dim() == 3:  # [batch_size, n_channels, audio_len]
            waveform = waveform[:, self.m2d.ref_channel, :]
        
        # 使用M2D的encode方法获取特征（这是从PortableM2D继承的方法）
        # encode返回的形状是 [batch_size, seq_len, feature_dim]
        m2d_features_seq = self.m2d.encode(waveform, average_per_time_frame=False)
        
        # 对序列特征进行全局池化，得到单一特征向量
        m2d_features = m2d_features_seq.mean(dim=1)  # [batch_size, feature_dim]
        
        # 应用头部规范化（与M2dAt中的处理一致）
        m2d_features = self.m2d.head_norm(m2d_features.unsqueeze(-1)).squeeze(-1)
        
        # 2. 从CRNN模型获取特征
        mel_spec = input_dict.get('mel_spec')
        if mel_spec is None:
            # 如果未提供Mel频谱图，使用波形提取
            # 这里使用M2D中的方法提取log-mel特征
            waveform_for_crnn = waveform
            # 转为单通道
            if waveform_for_crnn.dim() == 3:
                waveform_for_crnn = waveform_for_crnn[:, 0, :]
            
            # 重采样到CRNN期望的采样率（如果需要）
            if hasattr(self.m2d, 'cfg') and self.m2d.cfg.sample_rate != 16000:
                # 需要导入torchaudio进行重采样
                import torchaudio.functional as F
                waveform_for_crnn = F.resample(
                    waveform_for_crnn, 
                    orig_freq=self.m2d.cfg.sample_rate, 
                    new_freq=16000
                )
            
            # 提取log-mel特征
            mel_spec = self._extract_melspectrogram(waveform_for_crnn)
        
        # 通过CRNN的CNN部分获取特征
        x = mel_spec.unsqueeze(1)  # 添加通道维度 [B, 1, F, T]
        x = self.crnn.cnn(x)       # 获取CNN特征
        
        bs, chan, frames, freq = x.size()
        if freq != 1:
            x = x.permute(0, 2, 1, 3)
            x = x.contiguous().view(bs, frames, chan * freq)
        else:
            x = x.squeeze(-1)
            x = x.permute(0, 2, 1)  # [bs, frames, chan]
        
        # 通过RNN获取特征
        crnn_features_seq = self.crnn.rnn(x)  # [bs, frames, n_RNN_cell*2]
        
        # 对序列特征进行全局池化，得到单一特征向量
        crnn_features = crnn_features_seq.mean(dim=1)  # [bs, n_RNN_cell*2]
        
        # 3. 特征融合
        if self.fusion_mode == "concat":
            # 拼接特征
            fused_features = torch.cat([m2d_features, crnn_features], dim=-1)
            # 通过融合层
            logits = self.fusion_layer(fused_features)
            
        elif self.fusion_mode == "add":
            # 投影到相同维度并相加
            m2d_proj = self.m2d_projection(m2d_features)
            crnn_proj = self.crnn_projection(crnn_features)
            fused_features = m2d_proj + crnn_proj
            # 通过融合层
            logits = self.fusion_layer(fused_features)
            
        elif self.fusion_mode == "gating":
            # 计算门控权重
            m2d_proj = self.m2d_projection(m2d_features)
            crnn_proj = self.crnn_projection(crnn_features)
            gate_value = self.gate(torch.cat([m2d_features, crnn_features], dim=-1))
            # 门控融合
            fused_features = gate_value * m2d_proj + (1 - gate_value) * crnn_proj
            # 通过融合层
            logits = self.fusion_layer(fused_features)
            
        elif self.fusion_mode == "attention":
            # 投影到相同维度
            m2d_proj = self.m2d_projection(m2d_features)
            crnn_proj = self.crnn_projection(crnn_features)
            # 计算注意力权重
            combined = torch.cat([m2d_proj, crnn_proj], dim=-1)
            attention_weights = self.attention(combined)
            # 注意力融合
            fused_features = (
                attention_weights[:, 0:1] * m2d_proj + 
                attention_weights[:, 1:2] * crnn_proj
            )
            # 通过融合层
            logits = self.fusion_layer(fused_features)
        
        # 应用sigmoid激活函数
        probabilities = self.sigmoid(logits)
        
        # 4. 获取CRNN的最终输出
        # 完整运行CRNN以获取strong和weak预测
        # 这将重复一些计算，但能确保输出格式一致
        with torch.no_grad():  # 避免重复计算梯度
            crnn_strong, crnn_weak = self.crnn(mel_spec.detach())
        
        # 构建输出字典
        output_dict = {
            'probabilities': probabilities,
            'features': fused_features,
            'strong_preds': crnn_strong,  # CRNN的逐帧预测
            'weak_preds': crnn_weak       # CRNN的分类预测
        }
        
        return output_dict
    
    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        """
        模型推理：返回预测结果
        
        Args:
            input_dict: 输入字典
            pthre: 概率阈值
            nevent_range: 事件数量范围[最小值, 最大值]
            
        Returns:
            output_dict: 包含预测结果的字典
        """
        # 前向传播
        output_dict = self.forward(input_dict)
        
        # 使用M2D中的函数获取多热编码向量
        output_dict['multihot_vector'] = self._get_top_prob(
            output_dict['probabilities'], pthre, nevent_range
        )
        
        return output_dict
    
    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        """从概率向量中获取多热编码向量，与M2dAt中的同名方法相同"""
        # 复用M2dAt中的代码
        return self.m2d._get_top_prob(prob_vector, pthre, nevent_range)


# 辅助函数：创建融合模型
def create_fusion_model(config):
    """
    从配置创建融合模型
    
    Args:
        config: 配置字典，包含所有模型参数
        
    Returns:
        model: M2DCRNNFusion模型实例
    """
    model = M2DCRNNFusion(**config)
    return model
