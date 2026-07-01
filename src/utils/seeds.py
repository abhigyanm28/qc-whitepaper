"""Random seed and device helpers."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch may be unavailable in some environments.
    torch = None


def set_global_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> str:
    """Resolve requested runtime device name."""
    if torch is None:
        return "cpu"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def maybe_torch_dtype(device: str) -> Optional["torch.dtype"]:
    """Return preferred dtype for target device."""
    if torch is None:
        return None
    if device == "cuda":
        return torch.float32
    return torch.float32
