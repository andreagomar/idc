# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Sparsity metrics for post-hoc XAI attribution methods.
Provides two complementary measures of how concentrated or focused an
attribution vector is on a small subset of features:

- Gini index : Concentration of |phi| across features per instance.
- Sufficiency: How well the top-k attributed features alone reproduce the
               model output when all others are replaced by a baseline.
"""

from typing import Callable, Optional

import numpy as np


def gini_index(phi: np.ndarray) -> np.ndarray:
    """
    Compute the Gini concentration index over absolute attributions.
    Measures inequality in the distribution of |phi| across features.
    A value close to 1 means attribution is concentrated on a few features
    (sparse); a value close to 0 means it is spread uniformly.

    Args:
        phi: Attribution matrix of shape (N, d), where N is the number of
            instances and d the number of features.

    Returns:
        ndarray of shape (N,) with the Gini index per instance. Values are
        in [0, 1]. Higher values indicate sparser attributions.
    """
    _, d = phi.shape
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
    """
    Measure how sufficient the top-k features are for reproducing model output.
    Replaces all but the top-k |phi| features with x_baseline and computes
    -|f(x) - f(x_topk)|. The negation keeps the sign consistent with the
    higher-is-better convention used throughout this package.

    Args:
        phi: Attribution matrix of shape (N, d).
        x: Input data of shape (N, d).
        predict_fn: Callable that maps an array of shape (N, d) to a
            1-D prediction array of shape (N,).
        x_baseline: Baseline feature vector of shape (d,) or broadcastable
            to (N, d). Features not in the top-k are replaced with this value.
        k: Number of top-|phi| features to retain. Defaults to max(1, d // 4).

    Returns:
        ndarray of shape (N,) with per-instance sufficiency scores. Values
        are <= 0; higher (less negative) means the top-k features better
        reproduce the original model output.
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
    fx: np.ndarray = predict_fn(x)
    fk: np.ndarray = predict_fn(x_topk)
    return -np.abs(fx - fk)
