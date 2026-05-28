# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Callable, Optional

import numpy as np


def gini_index(phi: np.ndarray) -> np.ndarray:
    """Gini concentration index over |phi| per instance.

    Gini ≈ 1 means attribution is concentrated on few features (sparse).
    Gini ≈ 0 means attribution is uniformly spread.
    Returns per-instance scalar (N,). Higher = sparser.
    """
    N, d = phi.shape
    abs_phi = np.sort(np.abs(phi), axis=1)
    idx = np.arange(1, d + 1)
    num = ((2 * idx - d - 1) * abs_phi).sum(axis=1)
    denom = d * abs_phi.sum(axis=1) + 1e-10
    return num / denom


def sufficiency(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    x_baseline: np.ndarray,
    k: Optional[int] = None,
) -> np.ndarray:
    """Sufficiency: how well top-k features alone reproduce the model output.

    Replaces all but the top-k |phi| features with x_baseline, then computes
    -|f(x) - f(x_topk)|. Higher (less negative) = top-k features are more sufficient.
    Returns per-instance scalar (N,).
    """
    N, d = phi.shape
    if k is None:
        k = max(1, d // 4)
    order = np.argsort(-np.abs(phi), axis=1)
    top_k_mask = np.zeros((N, d), dtype=bool)
    for i in range(N):
        top_k_mask[i, order[i, :k]] = True
    x_topk = np.broadcast_to(x_baseline, x.shape).copy()
    x_topk[top_k_mask] = x[top_k_mask]
    fx = predict_fn(x)
    fk = predict_fn(x_topk)
    return -np.abs(fx - fk)
