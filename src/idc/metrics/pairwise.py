# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Pairwise and ranking-based comparison utilities for XAI attribution methods.
Provides tools for measuring agreement and disagreement between two
explanation methods, building method rankings over a set of experimental
contexts, and computing cross-metric correlation matrices from those rankings.
"""

from typing import Dict, Hashable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.feature_selection import mutual_info_regression


def mi_between_methods(phi_A: np.ndarray, phi_B: np.ndarray, seed: int = 42) -> float:
    """
    Estimate mutual information between two attribution arrays feature-by-feature.
    Uses the KSG (Kraskov-Stogbauer-Grassberger) estimator implemented in
    sklearn's mutual_info_regression, applied column-by-column, and averages
    the result across non-degenerate features (those with standard deviation
    above 1e-8).

    Args:
        phi_A: Attribution matrix of shape (N, d) for method A.
        phi_B: Attribution matrix of shape (N, d) for method B. Must share
            the same shape as phi_A.
        seed: Random state forwarded to mutual_info_regression. Defaults to 42.

    Returns:
        Mean mutual information across features as a scalar float. Higher
        values indicate more shared information between the two attribution
        vectors. Returns 0.0 when all features are degenerate.
    """
    _, d = phi_A.shape
    mis = []
    for j in range(d):
        if np.std(phi_A[:, j]) < 1e-8 or np.std(phi_B[:, j]) < 1e-8:
            continue
        mi = mutual_info_regression(
            phi_A[:, j : j + 1], phi_B[:, j], random_state=seed
        )[0]
        mis.append(mi)
    return float(np.mean(mis)) if mis else 0.0


def rank_disagreement(phi_A: np.ndarray, phi_B: np.ndarray) -> float:
    """
    Compute rank disagreement between two attribution arrays.
    Calculates 1 - mean Spearman rho over all instances. A value of 0
    means perfect rank agreement; 1 means no correlation; values greater
    than 1 indicate systematic rank reversal (mean rho < 0). Non-finite
    Spearman values (e.g. from constant arrays) are excluded from the mean.

    Args:
        phi_A: Attribution matrix of shape (N, d) for method A.
        phi_B: Attribution matrix of shape (N, d) for method B. Must share
            the same shape as phi_A.

    Returns:
        Scalar float. Higher values indicate greater disagreement between
        the feature rankings produced by the two methods.
    """
    rhos: List[float] = [
        spearmanr(phi_A[i], phi_B[i]).statistic for i in range(len(phi_A))
    ]
    rhos = [r for r in rhos if np.isfinite(r)]
    return 1.0 - (float(np.mean(rhos)) if rhos else 0.0)


def build_rankings(
    df: pd.DataFrame,
    metric_cols: List[str],
    methods_nornd: Optional[List[str]] = None,
) -> Dict[tuple[Hashable, Hashable, str], pd.Series]:
    """
    Build per-context method rankings from a metrics DataFrame.
    Groups the DataFrame by (D, f) - dataset and model identifiers - and,
    within each group, ranks methods by their mean value on each metric
    column. Contexts with fewer than two distinct metric values are omitted.

    Args:
        df: DataFrame with at minimum the columns ``D``, ``f``, ``method``,
            and one column per name listed in metric_cols.
        metric_cols: List of column names to rank methods on.
        methods_nornd: If provided, only rows whose ``method`` value appears
            in this list are included. Typically used to exclude a random
            baseline such as RND.

    Returns:
        Dict mapping (D, f, metric_col) to a pd.Series with method names
        as the index and their ranks as values (lower rank = higher mean).
    """
    rankings: Dict[tuple[Hashable, Hashable, str], pd.Series] = {}
    if methods_nornd is not None:
        df = df[df["method"].isin(methods_nornd)]
    for (D, f), grp in df.groupby(["D", "f"]):
        for mc in metric_cols:
            if mc not in grp.columns:
                continue
            vals = grp.groupby("method")[mc].mean().dropna()
            if vals.nunique() < 2:
                continue
            rankings[(D, f, mc)] = vals.rank(method="average", ascending=False)
    return rankings


def correlation_matrix_from_rankings(
    rankings: Dict[tuple[Hashable, Hashable, str], pd.Series],
    metric_cols: List[str],
) -> pd.DataFrame:
    """
    Compute an absolute Spearman correlation matrix between metric rankings.
    For each pair of metrics (mA, mB), collects matching (method, D, f) rank
    pairs across all contexts and computes |Spearman rho|. The resulting
    matrix is symmetric with ones on the diagonal. Pairs with fewer than
    three matched observations or with constant rank vectors are left as NaN.

    Args:
        rankings: Dict produced by :func:`build_rankings`, keyed by
            (D, f, metric_col) and mapping to pd.Series(method -> rank).
        metric_cols: List of metric names that define the matrix axes.

    Returns:
        Symmetric pd.DataFrame of shape (len(metric_cols), len(metric_cols))
        indexed and columned by metric_cols, with values in [0, 1]. NaN
        entries indicate insufficient data for a given metric pair.
    """
    C = pd.DataFrame(np.nan, index=metric_cols, columns=metric_cols)
    for mA in metric_cols:
        for mB in metric_cols:
            if mA == mB:
                C.loc[mA, mB] = 1.0
                continue
            vA: List[float] = []
            vB: List[float] = []
            for (D, f, met), ranks in rankings.items():
                if met != mA:
                    continue
                ranks_B = rankings.get((D, f, mB))
                if ranks_B is None:
                    continue
                common = ranks.index.intersection(ranks_B.index)
                for m in common:
                    a = ranks.loc[m]
                    b = ranks_B.loc[m]
                    a = (
                        float(np.asarray(a).mean())
                        if hasattr(a, "__len__")
                        else float(a)
                    )
                    b = (
                        float(np.asarray(b).mean())
                        if hasattr(b, "__len__")
                        else float(b)
                    )
                    vA.append(a)
                    vB.append(b)
            if len(vA) < 3 or len(set(vA)) < 2 or len(set(vB)) < 2:
                continue
            rho, _ = spearmanr(vA, vB)
            if not np.isnan(rho):
                C.loc[mA, mB] = abs(rho)
    return C


def permtest_rho(
    vA: List[float],
    vB: List[float],
    B: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Two-sided permutation p-value for |Spearman rho| on pre-pooled rank vectors.
    Permutes vA B times and counts how often |rho_perm| >= |rho_obs|.
    Makes no distributional assumptions; valid at any effective N.

    Args:
        vA: Pooled rank values for metric A, length >= 3.
        vB: Pooled rank values for metric B, same length as vA.
        B: Number of permutation replicates. Defaults to 5000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        Tuple (rho_obs_abs, p_value). rho_obs_abs is |Spearman rho|;
        p_value is the fraction of permuted |rho| >= observed (two-sided).
    """
    rng = np.random.default_rng(seed)
    n = len(vA)

    # Pre-rank both arrays once.  Spearman rho = Pearson rho on ranks, so
    # we can avoid calling spearmanr (which re-ranks arr_B on every iteration)
    # by pre-computing ranks and using a single matmul for all B replicates.
    ra = rankdata(np.asarray(vA, dtype=float))  # (n,)
    rb = rankdata(np.asarray(vB, dtype=float))  # (n,)
    ra_c = ra - ra.mean()
    rb_c = rb - rb.mean()
    denom = np.sqrt(np.dot(ra_c, ra_c) * np.dot(rb_c, rb_c))
    if denom < 1e-15:  # one array is constant — rho undefined
        return 0.0, 1.0

    rho_obs_abs = abs(float(np.dot(ra_c, rb_c) / denom))

    # Generate all B permutations of ra in one call, then compute all B
    # Pearson correlations via a single (B, n) @ (n,) matmul.
    # rng.permuted permutes each row of the (B, n) matrix independently,
    # producing the same sequence of permutations as B calls to rng.permutation.
    perm_A = rng.permuted(np.broadcast_to(ra, (B, n)).copy(), axis=1)  # (B, n)
    # Permutations preserve mean and std of ra, so we subtract the same scalar.
    perm_A_c = perm_A - ra.mean()  # (B, n)
    all_rho_abs = np.abs(perm_A_c @ rb_c) / denom  # (B,)
    return rho_obs_abs, float(np.sum(all_rho_abs >= rho_obs_abs) / B)


def correlation_matrix_with_pvalues(
    rankings: Dict[tuple[Hashable, Hashable, str], pd.Series],
    metric_cols: List[str],
    B: int = 5000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute absolute Spearman correlation and permutation p-value matrices.
    Assembles the same pooled (method, D, f) rank vectors as
    correlation_matrix_from_rankings and applies permtest_rho on each
    off-diagonal pair. Each pair uses a distinct random seed for independence.

    Args:
        rankings: Dict produced by build_rankings.
        metric_cols: Metric column names that define the matrix axes.
        B: Permutation replicates per pair. Defaults to 5000.
        seed: Base random seed; pair i uses seed + i. Defaults to 42.

    Returns:
        Tuple (C, P) where C is |rho| and P is the permutation p-value
        matrix, both as DataFrames indexed by metric_cols.
        Diagonal entries: C = 1.0, P = 0.0.
    """
    C = pd.DataFrame(np.nan, index=metric_cols, columns=metric_cols)
    P = pd.DataFrame(np.nan, index=metric_cols, columns=metric_cols)
    n = len(metric_cols)
    for mA in metric_cols:
        for mB in metric_cols:
            if mA == mB:
                C.loc[mA, mB] = 1.0
                P.loc[mA, mB] = 0.0
                continue
            vA: List[float] = []
            vB: List[float] = []
            for (D, f, met), ranks in rankings.items():
                if met != mA:
                    continue
                ranks_B = rankings.get((D, f, mB))
                if ranks_B is None:
                    continue
                common = ranks.index.intersection(ranks_B.index)
                for m in common:
                    a = ranks.loc[m]
                    b = ranks_B.loc[m]
                    a = (
                        float(np.asarray(a).mean())
                        if hasattr(a, "__len__")
                        else float(a)
                    )
                    b = (
                        float(np.asarray(b).mean())
                        if hasattr(b, "__len__")
                        else float(b)
                    )
                    vA.append(a)
                    vB.append(b)
            if len(vA) < 3 or len(set(vA)) < 2 or len(set(vB)) < 2:
                continue
            # Seed derived from the canonical position of (mA, mB) in the
            # metric_cols grid — independent of how many pairs have data.
            pair_seed = seed + metric_cols.index(mA) * n + metric_cols.index(mB)
            rho_abs, pval = permtest_rho(vA, vB, B=B, seed=pair_seed)
            C.loc[mA, mB] = rho_abs
            P.loc[mA, mB] = pval
    return C, P
