import torch
import numpy as np
import random

def set_global_seed(seed: int = 42):
    """모든 랜덤성 고정. torch, numpy, random, CUDA 포함."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    # 주석 해제 시 재현성은 향상되지만 속도가 감소할 수 있습니다.
