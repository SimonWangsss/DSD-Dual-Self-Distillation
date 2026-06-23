# src/models/ensemble/prob_ensemble.py
import torch
import torch.nn as nn
from typing import Dict
from src.utils import initialize_config

class ProbEnsemble(nn.Module):
    """
    将两个子模型(M2dAt + SimpleCNN6)的输出融合:
      - 子模型都返回 {'probabilities': [B, num_classes]}
      - 融合方式:
          * avg_logits: 对 logits 做加权平均，然后 sigmoid
          * avg_probs:  直接对 probabilities 做加权平均
    """
    def __init__(self, submodels: Dict, merge: str = "avg_logits", weights=(0.5, 0.5)):
        super().__init__()
        assert merge in ("avg_logits", "avg_probs")
        self.merge = merge
        w1, w2 = weights
        self.register_buffer("w", torch.tensor([w1, w2], dtype=torch.float32))

        # 实例化子模型（注意: 这里再次用 initialize_config，因此 submodels 里的配置必须完整）
        self.model1 = initialize_config(submodels["m2d"])
        self.model2 = initialize_config(submodels["cnn"])

        # 取 num_classes 做一次校验
        self.num_classes = submodels["m2d"]["args"]["num_classes"]
        assert self.num_classes == submodels["cnn"]["args"]["num_classes"], \
            "两个子模型的 num_classes 必须一致"

        # 可选：保存 head，用于 avg_logits 时把 prob 反推 logit（避免数值问题时可不启用）
        # 这里假设两个子模型都能方便地产生 logits；如果子模型只输出 prob，
        # avg_logits 模式下可以用 logit = log(p / (1-p) + eps) 反算。
        self.eps = 1e-6

    def forward(self, input_dict):
        out1 = self.model1(input_dict)   # {'probabilities': [B,C]}
        out2 = self.model2(input_dict)   # {'probabilities': [B,C]}
        p1 = out1["probabilities"]
        p2 = out2["probabilities"]

        if self.merge == "avg_probs":
            probs = self.w[0] * p1 + self.w[1] * p2
            probs = probs.clamp(0.0, 1.0)
        else:
            # avg_logits: 先把 prob 转为 logit，再加权平均，最后 sigmoid
            l1 = torch.log(p1.clamp(self.eps, 1 - self.eps)) - torch.log(1 - p1.clamp(self.eps, 1 - self.eps))
            l2 = torch.log(p2.clamp(self.eps, 1 - self.eps)) - torch.log(1 - p2.clamp(self.eps, 1 - self.eps))
            logits = self.w[0] * l1 + self.w[1] * l2
            probs = torch.sigmoid(logits)

        return {"probabilities": probs}
    
    def _get_top_prob(self, prob_vector, pthre, nevent_range):
        """
        将概率向量转为多热标签:
        - prob_vector: [batch_size, num_classes]
        - pthre: 概率阈值
        - nevent_range: [min_events, max_events]
        """
        batch_size, n_classes = prob_vector.shape
        onehots = torch.zeros_like(prob_vector)
        for i in range(batch_size):
            probs = prob_vector[i]
            selected = (probs >= pthre).nonzero(as_tuple=True)[0]
            if len(selected) < nevent_range[0]:
                topk = torch.argsort(probs, descending=True)[:nevent_range[0]]
            else:
                topk = selected[torch.argsort(probs[selected], descending=True)[:nevent_range[1]]]
            onehots[i, topk] = 1.
        return onehots
    
    def predict(self, input_dict, pthre=0.5, nevent_range=[1, 3]):
        """
        推理并生成概率 + 多热标签输出
        """
        if input_dict['waveform'].dim() == 3:
            input_dict['waveform'] = input_dict['waveform'][:, 0, :]
        output = self.forward(input_dict)
        output['multihot_vector'] = self._get_top_prob(
            output['probabilities'], pthre, nevent_range)
        return output
