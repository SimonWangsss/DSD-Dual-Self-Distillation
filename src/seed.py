import os, random
import numpy as np
import torch

def set_global_seed(seed: int):
    # 环境 hash
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 禁用 TF32（确定性）
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 确定性算法 + cuBLAS 工作区
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

def create_torch_generator(seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return g