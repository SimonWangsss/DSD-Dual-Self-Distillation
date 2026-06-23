from .base_lightningmodule import BaseLightningModule
from src.utils import initialize_config
import random
import torch
import torch.nn as nn

class JointTaggingSeparationLightning(BaseLightningModule):
    def __init__(self, model, loss, optimizer, lr_scheduler=None, sep_weight=1.0, is_validation=False, metric=None):
        # 分别初始化模型和loss
        model_dict = nn.ModuleDict({
            'tagging': initialize_config(model['tagging']),
            'separation': initialize_config(model['separation'])
        })
        loss_dict = {
            'tagging': initialize_config(loss['tagging']),
            'separation': initialize_config(loss['separation'])
        }
        super().__init__(model_dict, loss_dict, optimizer, lr_scheduler, is_validation, metric)
        self.save_hyperparameters(ignore=['model', 'loss', 'optimizer', 'lr_scheduler', 'metric'])
        self.sep_weight = sep_weight

        for name, m in self.model.items():
            n_trainable = sum(p.requires_grad for p in m.parameters())
            print(f'[DEBUG] {name} 可训练参数数量: {n_trainable}')

        if isinstance(self.model, dict):
            params = []
            for m in self.model.values():
                params += [p for p in m.parameters() if p.requires_grad]
            self.optimizer_config['args']['params'] = params
        else:
            self.optimizer_config['args']['params'] = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = initialize_config(self.optimizer_config)

    def _se_selection(self, batch_labels):
        # 选择非静音源
        return [
            random.choice([i for i in range(len(labels)) if labels[i] != 'silence'])
            for labels in batch_labels
        ]

    def training_step_processing(self, batch_data_dict, batch_idx):
        # 1. Audio Tagging
        tag_input = {'waveform': batch_data_dict['mixture']}
        tag_output = self.model['tagging'](tag_input)
        # 只取前18维作为tagging标签（假设每个样本的前18维是主源标签）
        tag_label = batch_data_dict['label_vector'][:, :18]
        tag_loss = self.loss_func['tagging'](tag_output, {'probabilities': tag_label})

        # 2. Separation (one-label-based)
        batchsize = batch_data_dict['mixture'].shape[0]
        nsources = batch_data_dict['dry_sources'].shape[1]

        batch_labels = batch_data_dict['label']
        batch_gt = batch_data_dict['dry_sources']  # [bs, nsources, 1 ch, wlen]
        batch_label_vector = batch_data_dict['label_vector']  # [bs, nsources x nclasses]
        batch_label_vector_stack = batch_label_vector.view(batchsize, nsources, batch_label_vector.shape[-1] // nsources)  # [bs, nsources, nclasses]

        selected_idx = self._se_selection(batch_labels)
        batch_gt_sel = torch.stack([batch_gt[i, se_idx, :, :] for i, se_idx in enumerate(selected_idx)], dim=0)  # [bs, 1 ch, wlen]
        batch_label_vector_sel = torch.stack([batch_label_vector_stack[i, se_idx, :] for i, se_idx in enumerate(selected_idx)], dim=0)  # [bs, nclasses]

        sep_input = {
            'mixture': batch_data_dict['mixture'],
            'label_vector': batch_data_dict['label_vector']  # shape: [batch, 54]
        }
        sep_output = self.model['separation'](sep_input)
        sep_loss = self.loss_func['separation'](sep_output, {'waveform': batch_gt_sel})

        # 3. 联合loss
        loss = tag_loss['loss'] + self.sep_weight * sep_loss['loss']
        loss_dict = {
            'loss': loss,
            'tag_loss': tag_loss['loss'],
            'sep_loss': sep_loss['loss'],
        }
        return batchsize, loss_dict

    def validation_step_processing(self, batch_data_dict, batch_idx):
        # 1. Audio Tagging
        tag_input = {'waveform': batch_data_dict['mixture']}
        tag_output = self.model['tagging'](tag_input)
        # 只取前18维作为tagging标签（假设每个样本的前18维是主源标签）
        tag_label = batch_data_dict['label_vector'][:, :18]
        tag_loss = self.loss_func['tagging'](tag_output, {'probabilities': tag_label})

        # 2. Separation (one-label-based)
        batchsize = batch_data_dict['mixture'].shape[0]
        nsources = batch_data_dict['dry_sources'].shape[1]

        batch_labels = batch_data_dict['label']
        batch_gt = batch_data_dict['dry_sources']
        batch_label_vector = batch_data_dict['label_vector']
        batch_label_vector_stack = batch_label_vector.view(batchsize, nsources, batch_label_vector.shape[-1] // nsources)

        selected_idx = self._se_selection(batch_labels)
        batch_gt_sel = torch.stack([batch_gt[i, se_idx, :, :] for i, se_idx in enumerate(selected_idx)], dim=0)
        batch_label_vector_sel = torch.stack([batch_label_vector_stack[i, se_idx, :] for i, se_idx in enumerate(selected_idx)], dim=0)

        sep_input = {
            'mixture': batch_data_dict['mixture'],
            'label_vector': batch_label_vector_sel
        }
        sep_output = self.model['separation'](sep_input)
        sep_loss = self.loss_func['separation'](sep_output, {'waveform': batch_gt_sel})

        loss = tag_loss['loss'] + self.sep_weight * sep_loss['loss']
        loss_dict = {
            'loss': loss,
            'tag_loss': tag_loss['loss'],
            'sep_loss': sep_loss['loss'],
        }
        return batchsize, loss_dict

    def on_fit_start(self):
        # 只在首次训练时加载
        ckpt_path = 'workspace/label/m2dat_head/checkpoints/epoch=4.ckpt'  # 你的m2d分支ckpt路径
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            # 只提取m2d分支参数（假设key前缀为'model.tagging.'）
            print(ckpt['state_dict'].keys())
            m2d_state = {k.replace('model.tagging.', ''): v for k, v in ckpt['state_dict'].items() if k.startswith('model.tagging.')}
            missing, unexpected = self.model['tagging'].load_state_dict(m2d_state, strict=False)
            print(f"[INFO] Loaded m2d weights from {ckpt_path}, missing: {missing}, unexpected: {unexpected}")
        except Exception as e:
            print(f"[WARN] Failed to load m2d weights from {ckpt_path}: {e}")