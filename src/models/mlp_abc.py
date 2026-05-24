# There is no license for this code, but you can use it for educational purposes.
# This code is part of the PhD at Explainable Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Base MLP model class with training and persistence utilities.

This module defines an abstract MLP base class that implements
common training, prediction, and state persistence methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset

from config import DEVICE, SEED_F1

__all__ = ["MlpABC"]


class MlpABC(nn.Module):
    """Base MLP class with training, prediction and checkpoint methods.

    This base class provides a training loop for regression and
    classification tasks, and it defines helper methods to save and
    load model weights.
    """

    def __init__(
        self, d_in: int, out_dim: int = 1, seed: int = SEED_F1, dropout: float = 0.1
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = d_in
        self.out_dim = out_dim
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        *,
        task: str = "regression",
        epochs: int = 120,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 15,
        verbose: bool = True,
    ) -> Tuple["MlpABC", Dict[str, list[float]]]:
        """Train the model and return (self, history).

        History contains 'train' and 'val' loss lists.
        """
        assert task in ("regression", "classification")
        self.to(DEVICE)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        if task == "regression":
            loss_fn = nn.MSELoss()
            y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
            y_va_t = torch.tensor(y_va, dtype=torch.float32)
        else:
            loss_fn = nn.CrossEntropyLoss()
            y_tr_t = torch.tensor(y_tr, dtype=torch.long)
            y_va_t = torch.tensor(y_va, dtype=torch.long)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        X_va_t = torch.tensor(X_va, dtype=torch.float32).to(DEVICE)
        y_va_t_dev = y_va_t.to(DEVICE)

        ds = TensorDataset(X_tr_t, y_tr_t)
        dl = TorchDataLoader(ds, batch_size=batch_size, shuffle=True)

        best = float("inf")
        best_state = None
        bad = 0
        history: Dict[str, list[float]] = {"train": [], "val": []}

        for ep in range(1, epochs + 1):
            self.train()
            tot = 0.0
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                pred = self(xb)
                l = loss_fn(pred, yb)
                l.backward()
                opt.step()
                tot += float(l) * xb.size(0)

            tr_loss = tot / len(ds)
            self.eval()
            with torch.no_grad():
                v = float(loss_fn(self(X_va_t), y_va_t_dev))

            history["train"].append(tr_loss)
            history["val"].append(v)

            if v < best - 1e-5:
                best = v
                best_state = {
                    k: t.detach().cpu().clone() for k, t in self.state_dict().items()
                }
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    if verbose:
                        print(f"  early stop @ ep {ep} (best val={best:.4f})")
                    break

            if verbose and (ep % 10 == 0 or ep == 1):
                print(f"  ep {ep:3d} · train={tr_loss:.4f} · val={v:.4f}")

        if best_state is not None:
            self.load_state_dict(best_state)

        return self, history

    def predict(self, X: np.ndarray, *, task: str = "regression") -> np.ndarray:
        """Return raw model outputs for the given inputs."""
        assert task in ("regression", "classification")
        self.eval()
        with torch.no_grad():
            inputs = torch.tensor(X, dtype=torch.float32).to(DEVICE)
            if task == "regression":
                out = self(inputs)
                return out.cpu().numpy()
            else:
                logits = self(inputs)
                return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return softmax probabilities for a classification MLP's outputs.

        This helper sends inputs to the configured DEVICE and returns
        class probabilities via softmax over the model logits.
        """
        self.to(DEVICE)
        self.eval()
        with torch.no_grad():
            logits = self(torch.tensor(X, dtype=torch.float32).to(DEVICE))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def save_model(self, path: str | Path) -> None:
        """Save the model state dict to the given path."""
        torch.save(self.state_dict(), path)

    def load_model(self, path: str | Path) -> None:
        """Load a saved state dict from the given path."""
        state_dict = torch.load(path, map_location=DEVICE)
        self.load_state_dict(state_dict)
