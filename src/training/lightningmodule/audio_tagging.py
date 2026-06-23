from .base_lightningmodule import BaseLightningModule
from typing import Dict, Any
import torch
from src.datamodules.collator import get_transforms, SpecAugment

class AudioTagging(BaseLightningModule):
    def __init__(self, model, loss, optimizer, is_validation, metric=None):
        # 关键：将 metric 参数传给父类，父类会处理 self.metric_func 和 self.validation_step 的绑定
        super().__init__(model, loss, optimizer, is_validation=is_validation, metric=metric)
        
        self.strong_transform = None
        self.spec_augment_module = None

    def _initialize_transforms(self):
        if self.strong_transform is None:
            transforms_config = self.trainer.datamodule.transforms_config
            # 提取 SpecAugment
            self.strong_transform, _ = get_transforms(transforms_config['strong'], is_train=True)
            self.strong_transform = self.strong_transform.to(self.device)

            for module in self.strong_transform:
                if isinstance(module, SpecAugment):
                    self.spec_augment_module = module
                    break
            
            if self.spec_augment_module is None:
                self.spec_augment_module = torch.nn.Identity()

    def _get_waveform_from_batch(self, batch: dict):
        # 兼容 mixture 和 waveform 键名
        if 'mixture' in batch:
            return batch['mixture']
        if 'waveform' in batch:
            return batch['waveform']
        raise KeyError(f"Cannot find 'mixture' or 'waveform' in batch. Available keys: {list(batch.keys())}")

    def training_step_processing(self, batch_data_dict, batch_idx):
        self._initialize_transforms()
        
        # 获取原始多通道音频
        waveform = self._get_waveform_from_batch(batch_data_dict)
        batchsize = waveform.shape[0]

        # 组装输入：原始音频 + 增强模块
        input_dict = {
            'waveform': waveform, 
            'spec_augment_module': self.spec_augment_module
        }
        output_dict = self.model(input_dict)
        
        targets = batch_data_dict['label_vector'].float()

        # --- 1. Main Loss (BCE) ---
        main_loss_dict = self.loss_func(output_dict, {'label': targets})
        main_loss = main_loss_dict['loss'] if isinstance(main_loss_dict, dict) else main_loss_dict

        # --- 2. Aux Deep Supervision (BCE vs GT) ---
        aux_ce = torch.zeros(1, device=targets.device)
        if 'aux_logits' in output_dict and output_dict['aux_logits'] and getattr(self.model, 'gamma_aux', 0.0) > 0:
            ce_losses = [torch.nn.functional.binary_cross_entropy_with_logits(lg, targets)
                         for lg in output_dict['aux_logits'].values()]
            aux_ce = sum(ce_losses) / len(ce_losses)
            aux_ce_w = aux_ce * self.model.gamma_aux
        else:
            aux_ce_w = torch.zeros(1, device=targets.device)
        
        # --- 3. Distillation Losses (EMA & Self) & Feature Loss ---
        # 统一在这里计算，返回加权后的 loss
        kd_teacher_w, kd_self_w, feat_loss_w = self._compute_kd_and_feat(output_dict, targets)

        # --- Total Loss ---
        total_loss = main_loss + aux_ce_w + kd_teacher_w + kd_self_w + feat_loss_w

        # --- Logging Info ---
        has_t = 1.0 if 'teacher_logits' in output_dict else 0.0
        num_aux = float(len(output_dict.get('aux_logits', {}))) if isinstance(output_dict.get('aux_logits', {}), dict) else 0.0
        
        # 辅助函数：确保返回 Tensor (且已 detach)
        def safe_tensor_detach(val, device):
            if isinstance(val, torch.Tensor):
                return val.detach()
            # 如果是 float/int，转为 Tensor
            return torch.tensor(float(val), device=device)

        device = targets.device

        # 计算比例用于监控
        total_loss_val = total_loss.detach() if isinstance(total_loss, torch.Tensor) else torch.tensor(total_loss, device=device)
        kd_teacher_val = safe_tensor_detach(kd_teacher_w, device)
        kd_self_val = safe_tensor_detach(kd_self_w, device)

        kd_teacher_ratio = (kd_teacher_val / (total_loss_val + 1e-8)) 
        kd_self_ratio = (kd_self_val / (total_loss_val + 1e-8))
        
        alpha_kd_now = float(getattr(self.model, 'alpha_kd', 0.0))
        alpha_self_kd_now = float(getattr(self.model, 'alpha_self_kd', 0.0))

        loss_dict = {
            'loss': total_loss, # loss 必须保留梯度，不能 detach
            'loss_main': safe_tensor_detach(main_loss, device),
            'loss_aux_ce': safe_tensor_detach(aux_ce, device),
            'loss_kd_teacher': kd_teacher_val,
            'loss_kd_self': kd_self_val,
            'loss_feat': safe_tensor_detach(feat_loss_w, device),
            'loss_kd_ratio': kd_teacher_ratio,
            'loss_self_kd_ratio': kd_self_ratio,
            'has_teacher': torch.tensor(has_t, device=device),
            'num_aux': torch.tensor(num_aux, device=device),
            'alpha_kd': torch.tensor(alpha_kd_now, device=device),
            'alpha_self_kd': torch.tensor(alpha_self_kd_now, device=device),
        }
        return batchsize, loss_dict

    def validation_step_processing(self, batch_data_dict, batch_idx):
        waveform = self._get_waveform_from_batch(batch_data_dict)
        batchsize = waveform.shape[0]
        
        # 验证时只传音频
        output_dict = self.model({'waveform': waveform})
        
        targets = batch_data_dict['label_vector'].float()

        # --- Main Loss ---
        main_loss_dict = self.loss_func(output_dict, {'label': targets})
        main_loss = main_loss_dict['loss'] if isinstance(main_loss_dict, dict) else main_loss_dict

        # --- Aux Loss ---
        aux_ce = torch.zeros(1, device=targets.device)
        if 'aux_logits' in output_dict and output_dict['aux_logits'] and getattr(self.model, 'gamma_aux', 0.0) > 0:
            ce_losses = [torch.nn.functional.binary_cross_entropy_with_logits(lg, targets)
                         for lg in output_dict['aux_logits'].values()]
            aux_ce = sum(ce_losses) / len(ce_losses)
            aux_ce_w = aux_ce * self.model.gamma_aux
        else:
            aux_ce_w = torch.zeros(1, device=targets.device)

        # --- Distillation Losses ---
        kd_teacher_w, kd_self_w, feat_loss_w = self._compute_kd_and_feat(output_dict, targets)

        total_loss = main_loss + aux_ce_w + kd_teacher_w + kd_self_w + feat_loss_w

        # --- Logging ---
        has_t = 1.0 if 'teacher_logits' in output_dict else 0.0
        num_aux = float(len(output_dict.get('aux_logits', {}))) if isinstance(output_dict.get('aux_logits', {}), dict) else 0.0
        
        loss_dict = {
            'loss': total_loss.item(),
            'loss_main': main_loss.item(),
            'loss_aux_ce': aux_ce.item(),
            'loss_kd_teacher': kd_teacher_w.item() if isinstance(kd_teacher_w, torch.Tensor) else float(kd_teacher_w),
            'loss_kd_self': kd_self_w.item() if isinstance(kd_self_w, torch.Tensor) else float(kd_self_w),
            'loss_feat': feat_loss_w.item() if isinstance(feat_loss_w, torch.Tensor) else float(feat_loss_w),
            'has_teacher': has_t,
            'num_aux': num_aux,
        }
        
        # 恢复 metric 计算逻辑
        if self.metric_func:
            metric = self.metric_func(output_dict, {'probabilities': targets})
            for k, v in metric.items():
                loss_dict[k] = v.mean().item()
        return batchsize, loss_dict

    def on_train_batch_end(self, outputs, batch, batch_idx):
        model = getattr(self, 'model', None)
        if model is not None and hasattr(model, 'ema_update'):
            model.ema_update()
    
    # 辅助函数：统一计算所有蒸馏相关的 Loss
    def _compute_kd_and_feat(self, output_dict, targets):
        kd_teacher_w = torch.tensor(0.0, device=targets.device)
        kd_self_w = torch.tensor(0.0, device=targets.device)
        feat_loss_w = torch.tensor(0.0, device=targets.device)

        # 1. EMA Teacher Distillation (Student Final <-> Teacher Final)
        # 控制参数: alpha_kd
        if 'teacher_logits' in output_dict and getattr(self.model, 'alpha_kd', 0.0) > 0:
            student_logits = output_dict['logits']
            teacher_logits = output_dict['teacher_logits'].detach()
            
            T = getattr(self.model, 'temperature', 2.0)
            kd_loss = torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(student_logits / T, dim=1),
                torch.nn.functional.softmax(teacher_logits / T, dim=1),
                reduction='batchmean',
                log_target=False
            ) * (T * T)
            kd_teacher_w = kd_loss * self.model.alpha_kd

        # 2. Self Distillation (Student Aux <-> Student Final)
        # 深层指导浅层: Final logits teach Aux logits
        # 控制参数: alpha_self_kd (需要在 yaml 中添加，否则默认为 0 不启用)
        if 'aux_logits' in output_dict and getattr(self.model, 'alpha_self_kd', 0.0) > 0:
            final_logits = output_dict['logits'].detach() # 老师是 Final Layer，不传梯度
            T = getattr(self.model, 'temperature', 2.0)   # 复用 temperature，也可以定义 temperature_self
            
            self_distill_loss = 0.0
            for aux_lg in output_dict['aux_logits'].values():
                loss_i = torch.nn.functional.kl_div(
                    torch.nn.functional.log_softmax(aux_lg / T, dim=1),
                    torch.nn.functional.softmax(final_logits / T, dim=1),
                    reduction='batchmean'
                ) * (T * T)
                self_distill_loss += loss_i
            
            if len(output_dict['aux_logits']) > 0:
                self_distill_loss /= len(output_dict['aux_logits'])
            
            kd_self_w = self_distill_loss * self.model.alpha_self_kd

        # 3. Feature Loss (MSE)
        if 'teacher_feat' in output_dict and getattr(self.model, 'beta_feat', 0.0) > 0:
            # Feature Loss (MSE)
            # 注意：这里假设 output_dict['teacher_feat'] 是有效的特征
            pass 

        return kd_teacher_w, kd_self_w, feat_loss_w