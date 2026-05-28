# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

import random
from pathlib import Path
from typing import Type

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb


class MLP(nn.Module):
    """MLP (64→32) with dropout — architecture for D2 (out_dim=2)."""
    def __init__(self, d_in: int, out_dim: int = 1, seed: int = 42, dropout: float = 0.1):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


class MLP_D1(nn.Module):
    """MLP (128→64) with dropout — architecture for D1 (regression, out_dim=1)."""
    def __init__(self, d_in: int, out_dim: int = 1, seed: int = 42, dropout: float = 0.1):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_mlp(
    cls: Type[nn.Module],
    path: Path,
    d_in: int,
    out_dim: int,
    seed: int = 42,
    device: str = "cpu",
) -> nn.Module:
    """Instantiate cls, load state_dict from path, return in eval mode."""
    model = cls(d_in, out_dim=out_dim, seed=seed)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def load_xgb_regressor(path: Path) -> xgb.XGBRegressor:
    m = xgb.XGBRegressor()
    m.load_model(str(path))
    return m


def load_xgb_classifier(path: Path) -> xgb.XGBClassifier:
    m = xgb.XGBClassifier()
    m.load_model(str(path))
    return m


def predict_regression(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Return scalar predictions (N,) for a regression MLP."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32).to(device))
    return out.cpu().numpy().squeeze(-1) if out.ndim > 1 else out.cpu().numpy()


def predict_classification_proba(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """Return softmax probabilities (N, C) for a classification MLP."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        return torch.softmax(logits, dim=-1).cpu().numpy()


def predict_classification_logit(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """Return logit of class 1 (N,) — the output space used for attributions."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
    return logits.cpu().numpy()[:, 1]


def predict_xgb_margin(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Return log-odds margin (N,) — same output space as TreeSHAP and KernelSHAP on XGB."""
    return model.predict(X, output_margin=True)
