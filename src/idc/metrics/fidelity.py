# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Callable, Optional

import numpy as np


def aopc(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    x_baseline: np.ndarray,
    K: Optional[int] = None,
) -> np.ndarray:
    """AOPC (Area Over Perturbation Curve), Samek 2017.

    Features are masked in descending |phi| order, replaced by x_baseline.
    Returns mean drop per instance (N,). Higher = better faithfulness.
    """
    N, d = phi.shape
    if K is None:
        K = min(d, 10)
    order = np.argsort(-np.abs(phi), axis=1)
    f0 = predict_fn(x)
    drops = np.zeros((N, K + 1))
    x_pert = x.copy()
    for k in range(1, K + 1):
        x_pert[np.arange(N), order[:, k - 1]] = x_baseline[order[:, k - 1]]
        fk = predict_fn(x_pert)
        drops[:, k] = f0 - fk
    return drops.mean(axis=1)


def infidelity(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    n_pert: int = 20,
    sigma: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Infidelity (Yeh 2019). Lower = better.

    Estimates E[(phi·delta - (f(x) - f(x-delta)))^2] via Gaussian perturbations.
    Returns per-instance scalar (N,).
    """
    rng = np.random.default_rng(seed)
    N, d = phi.shape
    fx = predict_fn(x)
    sq = np.zeros(N)
    for _ in range(n_pert):
        delta = rng.normal(0, sigma, size=x.shape).astype(np.float32)
        fx_pert = predict_fn(x - delta)
        pred_change = fx - fx_pert
        attr_change = (phi * delta).sum(axis=1)
        sq += (attr_change - pred_change) ** 2
    return sq / n_pert


def completeness(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    x_baseline: np.ndarray,
) -> np.ndarray:
    """|sum(phi) - (f(x) - f(x_baseline))| per instance. Lower = better (closer to Shapley axiom)."""
    x_b = np.broadcast_to(x_baseline, x.shape)
    delta_f = predict_fn(x) - predict_fn(x_b)
    return np.abs(phi.sum(axis=1) - delta_f)
