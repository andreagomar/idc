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


def _compute_max_distance_correlation(
    col_i: np.ndarray,
    score_matrix: np.ndarray,
    n_metrics: int,
    i: int,
) -> float:
    """
    Compute maximum distance correlation of column i with all other columns.

    Args:
        col_i: Column vector to compare.
        score_matrix: Full score matrix.
        n_metrics: Number of metrics (columns).
        i: Column index of col_i.

    Returns:
        Maximum distance correlation value.
    """
    max_dcor = 0.0
    for j in range(n_metrics):
        if i != j:
            col_j = score_matrix[:, j]
            dcor_ij = dcor.distance_correlation(col_i, col_j)
            max_dcor = max(max_dcor, dcor_ij)
    return max_dcor


def compute_metric_independence_l2(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_ind: float = 0.5,
) -> pd.DataFrame:
    """
    Compute Level 2 Independence score using distance correlation.
    For each metric, computes the maximum distance correlation with all
    other metrics and derives ind_score = 1 - max_dcor. Metrics with
    ind_score > tau_ind are flagged as independent.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_ind: Independence threshold for is_independent flag.
                Defaults to 0.5.

    Returns:
        DataFrame with columns [metric, ind_score, is_independent],
        sorted by ind_score descending.
        Returns empty DataFrame with correct columns if n_obs < 3 or n_metrics < 2.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return pd.DataFrame(columns=["metric", "ind_score", "is_independent"])

    rows = []
    for i in range(n_metrics):
        col_i = score_matrix[:, i]
        max_dcor = _compute_max_distance_correlation(col_i, score_matrix, n_metrics, i)
        ind_score = np.clip(1.0 - max_dcor, 0.0, 1.0)
        is_independent = ind_score > tau_ind

        rows.append(
            {
                "metric": metric_names[i],
                "ind_score": ind_score,
                "is_independent": is_independent,
            }
        )

    df_ind = pd.DataFrame(rows)
    return df_ind.sort_values("ind_score", ascending=False).reset_index(drop=True)
