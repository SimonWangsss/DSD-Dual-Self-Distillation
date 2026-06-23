import torch
import torch.nn.functional as F

def get_loss_func(pos_weight=None, reduction="mean", prob_eps=1e-6):
    """
    主损失：
      - 优先用 BCEWithLogitsLoss(logits, y)
      - 若只给 probabilities，则用 BCE(prob, y)
    说明：
      - KD、aux CE、feat KD 在 LightningModule 内部计算，这里不重复计算
    """
    def loss_fn(output, batch):
        y = batch['label'].float()
        if 'logits' in output:
            logits = output['logits']
            kwargs = {'reduction': reduction}
            if pos_weight is not None:
                kwargs['pos_weight'] = pos_weight.to(logits.device)
            loss_main = F.binary_cross_entropy_with_logits(logits, y, **kwargs)
        elif 'probabilities' in output:
            prob = output['probabilities'].clamp(prob_eps, 1 - prob_eps)
            loss_main = F.binary_cross_entropy(prob, y, reduction=reduction)
        else:
            raise KeyError("BCE loss expects 'logits' or 'probabilities' in output.")
        return {'loss': loss_main, 'loss_main': loss_main}
    return loss_fn