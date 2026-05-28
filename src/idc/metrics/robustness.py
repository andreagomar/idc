# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Callable, List, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


def sensitivity_n(
    phi: np.ndarray,
    x: np.ndarray,
    predict_fn: Callable,
    n_samples_per_n: int = 30,
    ns: Optional[List[int]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Sensitivity-N (Ancona 2018). Pearson correlation between attribution sums and
    prediction changes over random feature subsets of size n, averaged over n values.

    Baseline is 0.0 (not train mean) — intentional methodological choice so that the
    masked-out contribution is zero-centered rather than mean-centered.
    Returns per-instance Pearson mean (N,). Higher = better.
    """
    rng = np.random.default_rng(seed)
    N, d = phi.shape
    if ns is None:
        ns = [max(1, d // 8), max(1, d // 4), max(1, d // 2)]
    correlations = np.zeros((N, len(ns)))
    for ni, n in enumerate(ns):
        for inst in range(N):
            attr_sums, pred_changes = [], []
            for _ in range(n_samples_per_n):
                S = rng.choice(d, size=n, replace=False)
                attr_sums.append(phi[inst, S].sum())
                x_mod = x[inst].copy()
                x_mod[S] = 0.0
                pred_changes.append(
                    predict_fn(x[inst:inst + 1])[0] - predict_fn(x_mod[None, :])[0]
                )
            if np.std(attr_sums) > 1e-8 and np.std(pred_changes) > 1e-8:
                r = np.corrcoef(attr_sums, pred_changes)[0, 1]
                correlations[inst, ni] = r if np.isfinite(r) else 0.0
    return correlations.mean(axis=1)


def local_lipschitz(
    phi: np.ndarray,
    x: np.ndarray,
    k: int = 5,
    eps: float = 0.5,
) -> np.ndarray:
    """Local Lipschitz estimate (Alvarez-Melis 2018).

    For each instance, computes max ||phi(x) - phi(x')|| / ||x - x'|| over k nearest
    neighbours within eps-ball. Lower = smoother attribution map.
    Returns per-instance estimate (N,).
    """
    N = len(x)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(x)
    dists, idxs = nbrs.kneighbors(x)
    L = np.zeros(N)
    for i in range(N):
        max_ratio = 0.0
        for j in idxs[i, 1:]:
            d_x = np.linalg.norm(x[i] - x[j])
            if d_x < 1e-8 or d_x > eps:
                continue
            d_phi = np.linalg.norm(phi[i] - phi[j])
            ratio = d_phi / d_x
            if ratio > max_ratio:
                max_ratio = ratio
        L[i] = max_ratio
    return L


def stability_rank(
    phi: np.ndarray,
    x: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Rank stability: mean Spearman rho between phi(x_i) and phi(x_j) for k nearest
    neighbours. Higher = more consistent attribution ranking across similar inputs.
    Returns per-instance mean rho (N,).
    """
    N = len(x)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(x)
    _, idxs = nbrs.kneighbors(x)
    rhos = np.zeros(N)
    for i in range(N):
        vals = []
        for j in idxs[i, 1:]:
            if np.std(phi[i]) > 1e-8 and np.std(phi[j]) > 1e-8:
                vals.append(spearmanr(phi[i], phi[j]).statistic)
        rhos[i] = np.mean(vals) if vals else 0.0
    return rhos
