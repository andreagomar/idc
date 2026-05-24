# There is no license for this code, but you can use it for educational purposes.
# This code is part of the PhD at Explainable Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Small MLP model with two hidden layers and dropout."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import SEED_F1
from models.mlp_abc import MlpABC

__all__ = ["MlpSmall"]


class MlpSmall(MlpABC):
    """Small MLP model with two hidden layers and dropout.

    This model uses a 64-32 hidden layer architecture for moderate-sized inputs.
    """

    def __init__(
        self, d_in: int, out_dim: int = 1, seed: int = SEED_F1, dropout: float = 0.1
    ) -> None:
        super().__init__(d_in, out_dim, seed, dropout)
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, out_dim),
        )
        self.out_dim = out_dim
