import sofa
from typing import Dict, List, Optional, NoReturn
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader
import importlib
import random, numpy as np

def initialize_config(module_cfg):
    module = importlib.import_module(module_cfg["module"])
    if 'args' in module_cfg.keys(): 
        return getattr(module, module_cfg["main"])(**module_cfg["args"])
    else: 
        return getattr(module, module_cfg["main"])()

class DataModule(pl.LightningDataModule):
    # 关键修改：__init__ 签名恢复原状，但保留 transforms
    def __init__(
        self,
        train_dataloader: dict,
        val_dataloader: dict = None,
        seed: int = 0,
        transforms: dict = None, # 保留这个，因为 AudioTagging 会用到
        deterministic_loader: bool = False
    ):
        super().__init__()
        self.train_config = train_dataloader
        self.val_config = val_dataloader
        self.seed = int(seed)
        self.transforms_config = transforms
        self.deterministic_loader = bool(deterministic_loader)

        # 关键修改：不再向 dataset 注入额外参数
        train_dataset_cfg = self.train_config['dataset']
        self.train_dataset = initialize_config(train_dataset_cfg)

        if val_dataloader is not None:
            val_dataset_cfg = self.val_config['dataset']
            self.val_dataset = initialize_config(val_dataset_cfg)
        else:
            self.val_dataset = None

    def _worker_init_fn(self, worker_id: int):
        # 加入 epoch 偏移，避免每个 epoch 完全重复，但跨 run 可复现
        epoch = getattr(self.trainer, "current_epoch", 0)
        s = self.seed + worker_id + epoch * 1000003
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    def prepare_data(self):
        pass

    def setup(self, stage: Optional[str] = None) -> NoReturn:
        pass
        
    def train_dataloader(self) -> torch.utils.data.DataLoader:
        r"""Get train loader."""
        kwargs = dict(
            dataset=self.train_dataset,
            batch_size=self.train_config['batch_size'],
            collate_fn=self.train_dataset.collate_fn,
            num_workers=self.train_config['num_workers'],
            pin_memory=True,
            persistent_workers=self.train_config['persistent_workers'],
            shuffle=True
        )
        # 仅在你需要“严格复现”时启用 worker_init_fn；不传 generator，避免每个 epoch 顺序固定
        if self.deterministic_loader:
            kwargs['worker_init_fn'] = self._worker_init_fn
        return DataLoader(**kwargs)

    def val_dataloader(self):
        if self.val_dataset is not None:
            kwargs = dict(
                dataset=self.val_dataset,
                batch_size=self.val_config['batch_size'],
                collate_fn=self.val_dataset.collate_fn,
                num_workers=self.val_config['num_workers'],
                pin_memory=True,
                persistent_workers=self.val_config['persistent_workers'],
                shuffle=False
            )
            # 验证集不需要任何随机，保持默认
            return DataLoader(**kwargs)

    def test_dataloader(self):
        pass

    def teardown(self, stage=None):
        pass
