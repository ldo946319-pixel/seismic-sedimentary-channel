# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import random

def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('PyTorch is not installed. Use Python 3.10-3.12 and install requirements.txt.') from exc
    return torch

def seed_everything(seed: int) -> None:
    torch = require_torch()
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
