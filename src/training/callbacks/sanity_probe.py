import torch
from lightning.pytorch.callbacks import Callback

class SanityProbe(Callback):
    def __init__(self, stop_after_batches: int = 0):
        self.stop_after_batches = stop_after_batches

    def _check_batch(self, batch):
        assert isinstance(batch, dict), f"batch 应为 dict，got {type(batch)}"
        if 'mixture' in batch:
            x = batch['mixture']
            assert x.dim() in (2,3), f"mixture 需 [B,T] 或 [B,Cin,T], got {x.shape}"
        if 'label_vector' in batch:
            y = batch['label_vector']
            assert y.dim() == 2, f"label_vector 需 [B,C], got {y.shape}"
        if 'target_sources' in batch:
            ts = batch['target_sources']
            assert ts.dim() == 3, f"target_sources 需 [B,C,T], got {ts.shape}"
            if 'label_vector' in batch:
                assert ts.size(1) == batch['label_vector'].size(1), \
                    f"class 维不一致: target_sources {ts.size(1)} vs label_vector {batch['label_vector'].size(1)}"
        if 'present_mask' in batch and 'label_vector' in batch:
            pm = batch['present_mask']; y = batch['label_vector']
            assert pm.shape == y.shape, f"present_mask {pm.shape} != label_vector {y.shape}"

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self._check_batch(batch)

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self._check_batch(batch)