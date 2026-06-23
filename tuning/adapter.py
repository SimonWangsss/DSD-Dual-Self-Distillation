import torch
import torch.nn as nn
import torch.nn.functional as F

class Adapter(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=64):
        super(Adapter, self).__init__()
        # Linear layers to create low-rank approximation (LoRA)
        self.down_proj = nn.Linear(input_dim, bottleneck_dim)
        self.up_proj = nn.Linear(bottleneck_dim, input_dim)

    def forward(self, x):
        # Apply low-rank transformations
        return self.up_proj(F.relu(self.down_proj(x)))
