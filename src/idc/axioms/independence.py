# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Independence axiom: evaluating metric and method independence.
- Level 1 (methods): a method is independent when it outperforms percentile thresholds.
- Level 2 (metrics): a metric is independent when max distance correlation is low.
"""

import dcor
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression


def is_independent(
    row: pd.Series,
    df_group: pd.DataFrame,
    eval_metrics: list[str],
    lower_better: list[str],
    eps: float = 0.01,
) -> list[str]:
    """
    Return the metrics on which this method beats the group's percentile threshold.
    For each metric, the threshold is P75 (for higher-better metrics) or P25
    (for lower-better metrics), computed over non-RND methods in the group.
    Metrics with spread below eps are skipped as degenerate. A method is
    considered independent (Ind) when the returned list has at least
    ``indep_min_triggers`` entries, but that check is performed externally.

    Args:
        row: pd.Series representing one (D, f, method) row of the metrics
            DataFrame. Must contain values for every name in eval_metrics.
        df_group: Subset of the metrics DataFrame for the same (D, f) context
            as row. Used to compute percentile thresholds.
        eval_metrics: List of metric column names to test.
        lower_better: List of metric names where lower values are better.
            All other metrics in eval_metrics are treated as higher-better.
        eps: Minimum range (max - min) of non-RND values for a metric to be
            considered non-degenerate. Defaults to 0.01.

    Returns:
        List of metric names for which this method beats the P75 or P25
        threshold. An empty list means no threshold was exceeded.
    """
    triggers: list[str] = []
    for metric in eval_metrics:
        if metric not in df_group.columns:
            continue
        vals: np.ndarray = df_group[df_group["method"] != "RND"][metric].values
        if len(vals) < 2:
            continue
        spread = vals.max() - vals.min()
        if spread < eps:
            continue
        is_lower = metric in lower_better
        threshold = np.percentile(vals, 25) if is_lower else np.percentile(vals, 75)
        passes = (row[metric] < threshold) if is_lower else (row[metric] > threshold)
        if passes:
            triggers.append(metric)
    return triggers


def pairwise_dcor(x: np.ndarray, y: np.ndarray, unbiased: bool = False) -> float:
    """
    Distance correlation between two metric columns.

    The default (``unbiased=False``) is the classical V-statistic estimator,
    which is *positively biased* at small n: two genuinely independent Gaussian
    samples of size 15 score ~0.44, so a threshold such as tau = 0.5 is close to
    the noise floor. The unbiased U-statistic (Szekely & Rizzo, 2014) estimates
    dCor^2 without that bias and may return negative values under independence;
    it is mapped back to a correlation-like scale via ``sqrt(max(0, .))``.

    Args:
        x: 1-D array of shape (n_obs,).
        y: 1-D array of shape (n_obs,).
        unbiased: If True, use the bias-corrected U-statistic. Defaults to False
            (classical estimator, kept as the published default).

    Returns:
        Distance correlation in [0, 1].
    """
    if not unbiased:
        return float(dcor.distance_correlation(x, y))
    return float(np.sqrt(max(0.0, dcor.u_distance_correlation_sqr(x, y))))


def _compute_max_distance_correlation(
    col_i: np.ndarray,
    score_matrix: np.ndarray,
    n_metrics: int,
    i: int,
    unbiased: bool = False,
) -> float:
    """
    Compute maximum distance correlation of column i with all other columns.

    Args:
        col_i: Column vector to compare.
        score_matrix: Full score matrix.
        n_metrics: Number of metrics (columns).
        i: Column index of col_i.
        unbiased: Forwarded to :func:`pairwise_dcor`. Defaults to False.

    Returns:
        Maximum distance correlation value.
    """
    max_dcor = 0.0
    for j in range(n_metrics):
        if i != j:
            col_j = score_matrix[:, j]
            dcor_ij = pairwise_dcor(col_i, col_j, unbiased=unbiased)
            max_dcor = max(max_dcor, dcor_ij)
    return max_dcor


def _compute_max_mutual_information(
    col_i: np.ndarray,
    score_matrix: np.ndarray,
    n_metrics: int,
    n_obs: int,
    i: int,
) -> float:
    """
    Compute maximum mutual information of column i with all other columns.
    Uses k-NN mutual information estimator from sklearn.

    Args:
        col_i: Column vector to compare.
        score_matrix: Full score matrix.
        n_metrics: Number of metrics (columns).
        n_obs: Number of observations.
        i: Column index of col_i.

    Returns:
        Maximum MI value.
    """
    n_neighbors = max(1, min(3, n_obs - 2))
    max_mi = 0.0
    for j in range(n_metrics):
        if i != j:
            col_j = score_matrix[:, j]
            mi_ij = mutual_info_regression(
                col_i.reshape(-1, 1), col_j, random_state=42, n_neighbors=n_neighbors
            )[0]
            max_mi = max(max_mi, mi_ij)
    return max_mi


def compute_metric_independence_l2(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_ind: float = 0.5,
    unbiased: bool = False,
) -> pd.DataFrame:
    """
    Compute Level 2 Independence score using distance correlation (primary)
    and mutual information (diagnostic).

    For each metric, computes:
    - max_dcor: maximum distance correlation with all other metrics
    - ind_score = 1 - max_dcor (primary independence measure)
    - max_mi: maximum mutual information with all other metrics
    - ind_score_mi = 1 - normalized_mi (diagnostic MI-based independence)
    - is_independent flag based on ind_score > tau_ind

    Metrics with ind_score > tau_ind are flagged as independent.
    MI is included as an additional diagnostic signal without changing
    the semantics of the independence decision, which remains driven by dCor.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_ind: Independence threshold for is_independent flag.
                Defaults to 0.5.
        unbiased: If True, use the bias-corrected dCor estimator (see
                :func:`pairwise_dcor`). Defaults to False.

    Returns:
        DataFrame with columns:
        [metric, ind_score, is_independent, max_dcor, max_mi, ind_score_mi],
        sorted by ind_score descending.
        Returns empty DataFrame with correct columns if n_obs < 3 or n_metrics < 2.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return pd.DataFrame(
            columns=[
                "metric",
                "ind_score",
                "is_independent",
                "max_dcor",
                "max_mi",
                "ind_score_mi",
            ]
        )

    rows = []
    for i in range(n_metrics):
        col_i = score_matrix[:, i]
        max_dcor = _compute_max_distance_correlation(
            col_i, score_matrix, n_metrics, i, unbiased=unbiased
        )
        max_mi = _compute_max_mutual_information(
            col_i, score_matrix, n_metrics, n_obs, i
        )
        ind_score = np.clip(1.0 - max_dcor, 0.0, 1.0)
        is_independent = ind_score > tau_ind

        rows.append(
            {
                "metric": metric_names[i],
                "ind_score": ind_score,
                "is_independent": is_independent,
                "max_dcor": max_dcor,
                "max_mi": max_mi,
                "ind_score_mi": None,  # Will be computed after normalization
            }
        )

    df_ind = pd.DataFrame(rows)

    # Normalize MI across all metrics and compute ind_score_mi
    mi_min = df_ind["max_mi"].min()
    mi_max = df_ind["max_mi"].max()

    if mi_min == mi_max:
        # All MI values are identical; set normalized_mi to 0
        df_ind["ind_score_mi"] = 1.0
    else:
        normalized_mi = (df_ind["max_mi"] - mi_min) / (mi_max - mi_min)
        df_ind["ind_score_mi"] = 1.0 - normalized_mi

    return df_ind.sort_values("ind_score", ascending=False).reset_index(drop=True)
