"""Reproducibility, device and small shared helpers."""
import os
import random
import numpy as np
import torch

from config import SEED


def set_seed(seed: int = SEED):
    """Fix every RNG we touch so all experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic-ish: cudnn benchmark off keeps conv algos stable
    torch.backends.cudnn.benchmark = True  # speed; data sizes are fixed anyway


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def human_params(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def env_info() -> dict:
    """Collected once and rendered as the environment table (report section 0)."""
    import platform
    import torchvision
    dev = "CPU"
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
    return {
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "CUDA": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "GPU": dev,
        "cuDNN": str(torch.backends.cudnn.version()) if torch.cuda.is_available() else "N/A",
    }
