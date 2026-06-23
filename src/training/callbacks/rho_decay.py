import lightning.pytorch as pl

class RhoDecay(pl.Callback):
    def __init__(self, factor=0.8, min_rho=0.0):
        self.factor = factor
        self.min_rho = min_rho
    def on_train_epoch_end(self, trainer, pl_module):
        m = getattr(pl_module, 'model', None)
        if not m: return
        if getattr(m, 'rho', None) is None: return
        old = m.rho
        if old <= self.min_rho: return
        m.rho = max(self.min_rho, old * self.factor)
        trainer.logger.log_metrics({'rho': m.rho}, step=trainer.global_step)
        print(f'[RhoDecay] rho: {old:.4f} -> {m.rho:.4f}')