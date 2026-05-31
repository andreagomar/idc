# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Robustness metrics for post-hoc XAI attribution methods.
Implements three measures that quantify how stable and consistent
attribution vectors are under input perturbations or across nearby inputs:

- Sensitivity-N  : Pearson correlation between attribution sums and
                   prediction changes over random feature subsets
                   (Ancona et al., 2018).
- Local Lipschitz: Max attribution-change / input-change ratio within a
                   local neighbourhood (Alvarez-Melis & Jaakkola, 2018).
- Stability Rank : Mean Spearman rho between attribution rankings of an
                   instance and its k nearest neighbours.
"""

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
    """
    Compute Sensitivity-N (Ancona et al., 2018).
    For each subset size n in ns, draws n_samples_per_n random feature
    subsets, zeroes them out in the input, and computes the Pearson
    correlation between the sum of the corresponding attributions and the
    resulting prediction change. Correlations are averaged over all n values.
    Baseline is 0.0 (not the training-set mean) - intentional methodological
    choice so that the masked-out contribution is zero-centred rather than
    mean-centred.

    Reference: Ancona et al. (2018), "Towards better understanding of
    gradient-based attribution methods for deep neural networks."

    Args:
        phi: Attribution matrix of shape (N, d).
        x: Input data of shape (N, d).
        predict_fn: Callable that maps an array of shape (m, d) to a
            1-D prediction array of shape (m,).
        n_samples_per_n: Number of random subsets drawn per subset size.
            Defaults to 30.
        ns: List of subset sizes to test. Defaults to
            [max(1, d//8), max(1, d//4), max(1, d//2)].
        seed: Seed for the random number generator. Defaults to 42.

    Returns:
        ndarray of shape (N,) with the mean Pearson correlation per instance
        across all tested subset sizes. Higher values indicate that the
        attribution better predicts local prediction changes.
    """
    rng = np.random.default_rng(seed)
    N, d = phi.shape
    if ns is None:
        ns = [max(1, d // 8), max(1, d // 4), max(1, d // 2)]
    correlations = np.zeros((N, len(ns)))
    for ni, n in enumerate(ns):
        for inst in range(N):
            attr_sums: list[float] = []
            pred_changes: list[float] = []
            for _ in range(n_samples_per_n):
                S = rng.choice(d, size=n, replace=False)
                attr_sums.append(phi[inst, S].sum())
                x_mod = x[inst].copy()
                x_mod[S] = 0.0
                pred_changes.append(
                    predict_fn(x[inst : inst + 1])[0] - predict_fn(x_mod[None, :])[0]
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
    """
    Estimate the local Lipschitz constant of the attribution map.
    For each instance, finds the k nearest neighbours within an eps-ball and
    returns the maximum ratio ||phi(x_i) - phi(x_j)|| / ||x_i - x_j||.
    Neighbour pairs whose input distance exceeds eps or is below 1e-8 are
    skipped.

    Reference: Alvarez-Melis & Jaakkola (2018), "On the Robustness of
    Interpretability Methods."

    Args:
        phi: Attribution matrix of shape (N, d).
        x: Input data of shape (N, d).
        k: Maximum number of nearest neighbours to consider per instance.
            Defaults to 5.
        eps: Maximum allowed Euclidean input distance for a neighbour to
            qualify. Defaults to 0.5.

    Returns:
        ndarray of shape (N,) with the local Lipschitz estimate per instance.
        Lower values indicate a smoother, more stable attribution map.
    """
    N = len(x)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(x)
    _, idxs = nbrs.kneighbors(x)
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
                max_ratio = float(ratio)
        L[i] = max_ratio
    return L


def stability_rank(
    phi: np.ndarray,
    x: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """
    Compute rank stability as the mean Spearman rho over nearest neighbours.
    For each instance, retrieves its k nearest neighbours by Euclidean
    distance in input space and averages the Spearman rank correlation
    between its attribution vector and each neighbour's. Instances or
    neighbours with near-zero attribution variance (std < 1e-8) are skipped
    to avoid undefined correlations.

    Args:
        phi: Attribution matrix of shape (N, d).
        x: Input data of shape (N, d).
        k: Number of nearest neighbours to use. Defaults to 5.

    Returns:
        ndarray of shape (N,) with the mean Spearman rho per instance.
        Higher values indicate more consistent attribution rankings across
        similar inputs.
    """
    N = len(x)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, N)).fit(x)
    _, idxs = nbrs.kneighbors(x)
    rhos: np.ndarray = np.zeros(N)
    for i in range(N):
        vals: list[float] = []
        for j in idxs[i, 1:]:
            if np.std(phi[i]) > 1e-8 and np.std(phi[j]) > 1e-8:
                vals.append(spearmanr(phi[i], phi[j]).statistic)
        rhos[i] = np.mean(vals) if vals else 0.0
    return rhos
