# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Neural network architectures and model loading utilities.
Defines two MLP variants (one for regression, one for classification),
helpers for deterministic seeding, loaders for persisted MLP and XGBoost
models, and prediction wrappers that return numpy arrays compatible with
the attribution and metric functions in this package.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Type

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb


class MLP(nn.Module):
    """
    Two-layer MLP (64 -> 32) with dropout, intended for D2 classification.
    Architecture: Linear(d_in, 64) -> ReLU -> Dropout -> Linear(64, 32) -> ReLU
    -> Linear(32, out_dim). When out_dim=1 the output tensor is squeezed to
    shape (N,); when out_dim>1 the raw (N, out_dim) logits are returned.
    """

    def __init__(
        self, d_in: int, out_dim: int = 1, seed: int = 42, dropout: float = 0.1
    ):
        """Initialise the MLP and set the manual seed before weight initialisation.

        Args:
            d_in: Number of input features.
            out_dim: Number of output units. Use 1 for regression or binary
                classification with a scalar logit; use the number of classes
                for multi-class classification. Defaults to 1.
            seed: Seed passed to ``torch.manual_seed`` before layer creation
                to make weight initialisation reproducible. Defaults to 42.
            dropout: Dropout probability applied after the first hidden layer.
                Defaults to 0.1.
        """
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            x: Input tensor of shape (N, d_in).

        Returns:
            Tensor of shape (N,) when out_dim=1, or (N, out_dim) otherwise.
        """
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


class MLP_D1(nn.Module):
    """
    Three-layer MLP (128 -> 64) with dropout, intended for D1 regression.
    Architecture: Linear(d_in, 128) -> ReLU -> Dropout -> Linear(128, 64) -> ReLU
    -> Dropout -> Linear(64, out_dim). When out_dim=1 the output is squeezed to
    shape (N,).
    """

    def __init__(
        self, d_in: int, out_dim: int = 1, seed: int = 42, dropout: float = 0.1
    ):
        """
        Initialise the MLP_D1 and set the manual seed before weight initialisation.

        Args:
            d_in: Number of input features.
            out_dim: Number of output units. Defaults to 1 (regression).
            seed: Seed passed to ``torch.manual_seed`` before layer creation.
                Defaults to 42.
            dropout: Dropout probability applied after the first and second
                hidden layers. Defaults to 0.1.
        """
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the forward pass.

        Args:
            x: Input tensor of shape (N, d_in).

        Returns:
            Tensor of shape (N,) when out_dim=1, or (N, out_dim) otherwise.
        """
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


def set_all_seeds(seed: int) -> None:
    """
    Set random seeds for Python, NumPy, and PyTorch to ensure reproducibility.
    Also configures cuDNN to deterministic mode and disables its benchmark
    mode so convolution algorithms are selected deterministically.

    Args:
        seed: Integer seed applied to ``random``, ``numpy.random``,
            ``torch``, and (if available) ``torch.cuda``.
    """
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
    """
    Instantiate an MLP class, load a saved state dict, and return it in eval mode.

    Args:
        cls: MLP class to instantiate (e.g. :class:`MLP` or :class:`MLP_D1`).
        path: Path to the ``.pt`` file containing the saved ``state_dict``.
        d_in: Number of input features, forwarded to the constructor.
        out_dim: Number of output units, forwarded to the constructor.
        seed: Constructor seed for reproducible weight initialisation before
            the state dict is loaded. Defaults to 42.
        device: PyTorch device string (e.g. ``'cpu'`` or ``'cuda'``).
            Defaults to ``'cpu'``.

    Returns:
        The instantiated model with loaded weights, moved to device and set
        to eval mode.
    """
    model = cls(d_in, out_dim=out_dim, seed=seed)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def load_xgb_regressor(path: Path) -> xgb.XGBRegressor:
    """
    Load a saved XGBoost regressor from a model file.

    Args:
        path: Path to the file saved via ``XGBRegressor.save_model()``.

    Returns:
        Loaded ``XGBRegressor`` instance ready for prediction.
    """
    m = xgb.XGBRegressor()
    m.load_model(str(path))
    return m


def load_xgb_classifier(path: Path) -> xgb.XGBClassifier:
    """
    Load a saved XGBoost classifier from a model file.

    Args:
        path: Path to the file saved via ``XGBClassifier.save_model()``.

    Returns:
        Loaded ``XGBClassifier`` instance ready for prediction.
    """
    m = xgb.XGBClassifier()
    m.load_model(str(path))
    return m


def predict_regression(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """
    Return scalar predictions for a regression MLP.

    Args:
        model: Trained MLP instance with out_dim=1.
        X: Input array of shape (N, d), will be cast to float32.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N,) with scalar predictions.
    """
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32).to(device))
    return out.cpu().numpy().squeeze(-1) if out.ndim > 1 else out.cpu().numpy()


def predict_classification_proba(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """
    Return softmax class probabilities for a classification MLP.

    Args:
        model: Trained MLP instance with out_dim equal to the number of classes.
        X: Input array of shape (N, d), will be cast to float32.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N, C) with softmax probabilities.
    """
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        return torch.softmax(logits, dim=-1).cpu().numpy()


def predict_classification_logit(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """
    Return the class-1 logit for a binary classification MLP.
    This is the output space used for attribution methods on the D2 MLP,
    keeping gradient-based and perturbation-based methods aligned.

    Args:
        model: Trained MLP instance with out_dim=2.
        X: Input array of shape (N, d), will be cast to float32.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        float32 ndarray of shape (N,) with the raw class-1 logit per instance.
    """
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
    return logits.cpu().numpy()[:, 1]


def predict_xgb_margin(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """
    Return the log-odds margin for an XGBoost classifier.
    Using the raw margin (pre-sigmoid) keeps KernelSHAP and TreeSHAP in the
    same output space, since TreeSHAP also operates on the margin by default.

    Args:
        model: Trained ``XGBClassifier`` instance.
        X: Input array of shape (N, d).

    Returns:
        float32 ndarray of shape (N,) with log-odds margin values.
    """
    return model.predict(X, output_margin=True)


def predict_classification_class(
    model: nn.Module, X: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    """
    Return integer class indices (argmax) for a classification MLP.
    Completes the ``predict_*`` family alongside :func:`predict_classification_proba`
    and :func:`predict_classification_logit`.  The returned array has dtype
    ``np.intp`` and is directly compatible with
    :func:`idc.metrics.causality.decision_flip`, which requires integer labels.

    Args:
        model: Trained MLP instance with out_dim equal to the number of classes.
        X: Input array of shape (N, d), will be cast to float32.
        device: PyTorch device string. Defaults to ``'cpu'``.

    Returns:
        int64 ndarray of shape (N,) with the predicted class index per instance.
    """
    return predict_classification_proba(model, X, device).argmax(axis=1).astype(np.intp)


@dataclass
class ModelPredictor:
    """
    Typed prediction facade for an evaluation-mode MLP.

    Bundles a trained model with its device and exposes typed predict methods,
    eliminating the need to write ad-hoc lambda adapters at every call site.
    Each method runs under ``torch.no_grad()`` and returns a NumPy array.

    Bound methods (e.g. ``predictor.proba``) are directly passable as
    callables to SHAP ``KernelExplainer``, LIME, and the metric functions in
    this package, because a bound method is itself callable.

    Attributes:
        model: Trained MLP instance (any ``nn.Module``).
        device: PyTorch device string.  Defaults to ``'cpu'``.

    Example::

        predictor = ModelPredictor(clf_model, device="cpu")

        # Pass as callable to KernelSHAP (same as predict_fn_mlp_clf closure)
        phi = attribute_kernelshap(predictor.proba, X_sample, X_train)

        # Pass as callable to decision_flip (integer labels required)
        dfs = decision_flip(phi, X_sample, predictor.class_labels, baseline)
    """

    model: nn.Module
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.model.eval()

    # ── private helper ────────────────────────────────────────────────

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.tensor(X, dtype=torch.float32).to(self.device)

    # ── public predict methods ────────────────────────────────────────

    def regression(self, X: np.ndarray) -> np.ndarray:
        """
        Raw scalar outputs, shape (N,).  Use for regression MLPs (out_dim=1).
        Equivalent to :func:`predict_regression`.
        """
        with torch.no_grad():
            out = self.model(self._to_tensor(X))
        arr = out.cpu().numpy()
        return arr.squeeze(-1) if arr.ndim > 1 else arr

    def proba(self, X: np.ndarray) -> np.ndarray:
        """
        Softmax class probabilities, shape (N, C).  Use for classification MLPs.
        Equivalent to :func:`predict_classification_proba`.
        Pass as ``predict_fn`` to KernelSHAP / LIME for classification tasks.
        """
        with torch.no_grad():
            logits = self.model(self._to_tensor(X))
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def logit(self, X: np.ndarray) -> np.ndarray:
        """
        Class-1 logit, shape (N,).  Same output space used by gradient methods
        (IG, SG, DL) on the D2 MLP — keeps all attributors aligned.
        Equivalent to :func:`predict_classification_logit`.
        """
        with torch.no_grad():
            logits = self.model(self._to_tensor(X))
        return logits.cpu().numpy()[:, 1]

    def class_labels(self, X: np.ndarray) -> np.ndarray:
        """
        Argmax class index as ``np.intp``, shape (N,).
        Compatible with :func:`idc.metrics.causality.decision_flip`, which
        requires integer class labels rather than probabilities or logits.
        Equivalent to :func:`predict_classification_class`.
        """
        return self.proba(X).argmax(axis=1).astype(np.intp)
