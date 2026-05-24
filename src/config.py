# There is no license for this code, but you can use it for educational purposes.
# This code is part of the PhD at Explainable Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Global configuration for the IDC repository.

This module defines shared constants and utilities for deterministic
experiment behavior, device selection, and artifact path handling.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Final

import numpy as np
import torch

SEED_F1: Final[int] = 42
SEED_F2: Final[int] = 123
SEED_SPLIT: Final[int] = 7
SEED_SAMPLE: Final[int] = 11
ARTIFACTS: Final[Path] = Path("artifacts")
DEVICE: Final[torch.device] = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_all_seeds(seed: int) -> None:
    """
    Set the global random seeds for deterministic behavior.

    Args:
        seed (int): Seed value to use for Python, NumPy, and PyTorch.

    Returns:
        None: This function updates the global random state.

    Raises:
        ValueError: If `seed` is negative.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def initialize() -> None:
    """
    Initialize global configuration at runtime.

    This function sets random seeds and ensures the artifacts directory exists.
    """
    set_all_seeds(SEED_SPLIT)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
