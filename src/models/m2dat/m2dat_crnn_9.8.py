from . portable_m2d import PortableM2D
from timm.models.layers import trunc_normal_
import torch
import torch.nn.functional as F
import itertools

import logging
logger = logging.getLogger(__name__)

class M2dAt(PortableM2D):
    def __init__(self,
                 weight_file,
                 num_classes,
                 finetuning_layers='head',
                 ref_channel=None,
                 use_embeddings=False,          # 新增：是否使用特征融合
                 embedding_size=527,            # 新增：嵌入向量大小
                 embedding_type="global",       # 新增：嵌入类型
                 aggregation_type="global",     # 新增：融合方式
                 ):
        # 调用父类构造函数
        super().__init__(weight_file, num_classes=527, freeze_embed=False, flat_features=None)
        self.finetuning_layers = finetuning_layers
        self.num_classes = num_classes
        self.ref_channel = ref_channel
        
        # 新增：特征融合相关属性
        self.use_embeddings = use_embeddings
        self.embedding_type = embedding_type
        self.aggregation_type = aggregation_type
        
        # 创建分类头
        self.head = torch.nn.Linear(self.cfg.feature_d, self.num_classes)
        trunc_normal_(self.head.weight, std=2e-5)
        
        # 如果使用嵌入，创建融合层
        if self.use_embeddings:
            nb_in = self.cfg.feature_d  # 特征维度
            if self.aggregation_type == "global":
                self.shrink_emb = torch.nn.Sequential(
                    torch.nn.Linear(embedding_size, nb_in), 
                    torch.nn.LayerNorm(nb_in)
                )
                self.fusion_layer = torch.nn.Linear(2 * nb_in, nb_in)
            elif self.aggregation_type == "frame":
                # 帧级特征融合
                self.frame_embs_encoder = torch.nn.GRU(
                    batch_first=True,
                    input_size=embedding_size,
                    hidden_size=512,
                    bidirectional=True,
                )
                self.shrink_emb = torch.nn.Sequential(
                    torch.nn.Linear(2 * 512, nb_in),
                    torch.nn.LayerNorm(nb_in),
                )
                self.fusion_layer = torch.nn.Linear(2 * nb_in, nb_in)
            elif self.aggregation_type == "add":
                # 加性融合
                self.emb_projection = torch.nn.Linear(embedding_size, nb_in)
        
        # 设置微调层...（与原代码相同）
        modules = [self.backbone.cls_token, self.backbone.pos_embed, self.backbone.patch_embed, 
                   self.backbone.pos_drop, self.backbone.patch_drop, self.backbone.norm_pre]
        for block in self.backbone.blocks: 
            modules.append(block)
        modules.extend([self.backbone.norm, self.backbone.fc_norm, self.backbone.head_drop])
        modules.extend([self.head_norm, self.head])
        self.md = modules
        
        # 微调层设置...（与原代码相同）
        finetuning_modules_idx = {
            'head': 21,
            'backbone_out': 18,
            'all': 0,
        }
        for i in range(1, len(self.backbone.blocks) + 1):
            finetuning_modules_idx[f'{i}_blocks'] = 17 - i + 1
            
        self.finetuning_modules_idx = finetuning_modules_idx
        if self.finetuning_layers in finetuning_modules_idx.keys():
            logger.info(f'finetuning: {self.finetuning_layers}')
            modules_idx = finetuning_modules_idx[self.finetuning_layers]
            for i, module in enumerate(modules):
                self._set_requires_grad(module, i >= modules_idx)
        else:
            raise NotImplementedError(f"finetuning_layers mode '{self.finetuning_layers}' has not been implemented")
        
        # 如果使用特征融合，确保融合层是可训练的
        if self.use_embeddings:
            if hasattr(self, 'shrink_emb'):
                self._set_requires_grad(self.shrink_emb, True)
            if hasattr(self, 'fusion_layer'):
                self._set_requires_grad(self.fusion_layer, True)
            if hasattr(self, 'frame_embs_encoder'):
                self._set_requires_grad(self.frame_embs_encoder, True)
            if hasattr(self, 'emb_projection'):
                self._set_requires_grad(self.emb_projection, True)
    
    
    def _set_requires_grad(self, model, requiregrad):
        """Helper: 为 module 或 parameter 批量设置 requires_grad"""
        if isinstance(model, torch.nn.parameter.Parameter):
            model.requires_grad = requiregrad
        else:
            # 记录模块中可训练参数的数量
            num_params = sum(p.numel() for p in model.parameters())
            
            for p in model.parameters():
                p.requires_grad = requiregrad
            
            # 添加解冻模块的详细打印信息
            if requiregrad:
                module_name = model.__class__.__name__
                print(f"解冻模块: {module_name} (参数数量: {num_params:,})")
    
    # copy from PortableM2D, change input output to dict
    # def forward(self, batch_audio, average_per_time_frame=False):
    def forward(self, input_dict):
        batch_audio = input_dict['waveform']  # [bs, wlen] or [bs, nch, wlen]
        if batch_audio.dim() == 3:
            assert self.ref_channel is not None
            batch_audio = batch_audio[:, self.ref_channel, :]  # [bs, wlen]
        
        # 提取基础特征
        x = self.encode(batch_audio, average_per_time_frame=False)  # [bs, seq_len, dim]
        
        # 特征融合处理
        if self.use_embeddings and 'embeddings' in input_dict:
            embeddings = input_dict['embeddings']
            
            # 根据不同的融合类型处理
            if self.aggregation_type == "global":
                # 全局特征融合：对每个token使用相同的全局嵌入
                cls_token = x[:, 0]  # 取CLS token
                emb_proj = self.shrink_emb(embeddings)
                # 融合特征
                cls_token = self.fusion_layer(torch.cat([cls_token, emb_proj], dim=-1))
                x = torch.cat([cls_token.unsqueeze(1), x[:, 1:]], dim=1)
                
            elif self.aggregation_type == "frame":
                # 帧级特征融合：将时序嵌入与Transformer输出融合
                if embeddings.dim() == 2:  # [bs, dim]
                    # 如果是全局嵌入，先转换为帧级
                    last, _ = self.frame_embs_encoder(embeddings.unsqueeze(1).repeat(1, x.shape[1], 1))
                    emb_proj = self.shrink_emb(last)
                else:  # [bs, seq_len, dim]
                    # 已经是帧级嵌入
                    emb_proj = self.shrink_emb(embeddings)
                
                # 融合CLS token
                cls_token = x[:, 0]
                cls_token = self.fusion_layer(torch.cat([cls_token, emb_proj[:, 0]], dim=-1))
                x = torch.cat([cls_token.unsqueeze(1), x[:, 1:]], dim=1)
                
            elif self.aggregation_type == "add":
                # 加性融合：直接将投影后的嵌入加到CLS token上
                cls_token = x[:, 0]
                emb_proj = self.emb_projection(embeddings)
                cls_token = cls_token + emb_proj
                x = torch.cat([cls_token.unsqueeze(1), x[:, 1:]], dim=1)
        
        # 平均池化(去掉时间维度)
        x = x.mean(1)  # [bs, dim]
        
        # 规范化和分类
        x = self.head_norm(x.unsqueeze(-1)).squeeze(-1)
        x = self.head(x)
        x = torch.sigmoid(x)
        
        output_dict = {'probabilities': x}
        return output_dict

    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        # prob_vector [bs, nclasses]
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
    
        # Get the top probabilities and their indices
        for i in range(batch_size):
            probs = prob_vector[i]
            selected_indices = (probs >= pthre).nonzero(as_tuple=True)[0]
    
            if len(selected_indices) < nevent_range[0]: # Select at least nevent_range[0] with highest probability
                top_indices = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else: # Select at most nevent_range[1] from those exceeding threshold
                top_indices = selected_indices[torch.argsort(probs[selected_indices], descending=True)[:nevent_range[1]]]
            onehots[i, top_indices] = 1.
        return onehots

    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]): # remove the above function later
        if input_dict['waveform'].dim() == 3: # [bs, nch, wlen]
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output_dict = self.forward(input_dict)
        output_dict['multihot_vector'] = self._get_top_prob(output_dict['probabilities'], pthre, nevent_range)
        return output_dict



