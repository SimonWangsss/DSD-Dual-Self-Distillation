import lightning.pytorch as pl

class KDSchedule(pl.Callback):
    """
    线性 warmup（前 warmup_epochs 把 alpha_kd 从 0 拉到初值），
    在 decay_start 之后线性衰减到 final_alpha。
    """
    def __init__(self, warmup_epochs=10, decay_start=150, final_alpha=0.0):
        self.warmup_epochs = warmup_epochs
        self.decay_start = decay_start
        self.final_alpha = final_alpha
        self._base_alpha = None

    def on_fit_start(self, trainer, pl_module):
        if hasattr(pl_module, "model") and hasattr(pl_module.model, "alpha_kd"):
            # 记录初始配置的 alpha_kd，作为 warmup/衰减的目标上限
            self._base_alpha = float(pl_module.model.alpha_kd)

    def on_train_epoch_start(self, trainer, pl_module):
        if self._base_alpha is None:
            return
        e = pl_module.current_epoch
        # warmup: 0 -> base_alpha
        if e < self.warmup_epochs:
            pl_module.model.alpha_kd = self._base_alpha * (e + 1) / self.warmup_epochs
            return
        # 中段保持 base_alpha，直到 decay_start
        if e < self.decay_start:
            pl_module.model.alpha_kd = self._base_alpha
            return
        # 衰减到 final_alpha
        T = max(1, trainer.max_epochs - self.decay_start)
        ratio = max(0.0, 1.0 - (e - self.decay_start) / T)
        pl_module.model.alpha_kd = self.final_alpha + (self._base_alpha - self.final_alpha) * ratio