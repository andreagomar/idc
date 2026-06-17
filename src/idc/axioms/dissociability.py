# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Dissociability axiom: evaluating metric and method dissociability.
- Level 1 (methods): a pair is dissociable when rank disagreement and MI are high.
- Level 2 (metrics): a pair is dissociable when distance correlation is low.
"""

import dcor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression


def is_dissociable(
    row: pd.Series,
    mi_median_group: float,
    th: dict[str, float],
) -> dict[str, bool]:
    """
    Check whether a method pair satisfies the dissociability criterion.
    Dissociability is evaluated on two independent signals:

    - Rank disagreement (``RankDis``) above a hard threshold.
    - Mutual information (``MI``) below the group median.

    Full dissociability requires both; partial dissociability requires either.

    Args:
        row: pd.Series from the pairs DataFrame. Must contain the columns
            ``RankDis`` and ``MI``.
        mi_median_group: Median MI value for the current (D, f) group, used
            as the threshold for the MI check.
        th: Thresholds dictionary. Must contain the key ``rankdis_dissoc``
            (minimum RankDis for the rank-disagreement check to pass).

    Returns:
        Dict with keys:

        - ``rd_pass``    : True if ``RankDis > th['rankdis_dissoc']``.
        - ``mi_pass``    : True if ``MI < mi_median_group``.
        - ``Dis_full``   : True if both rd_pass and mi_pass.
        - ``Dis_partial``: True if rd_pass or mi_pass.
    """
    rd_pass = row["RankDis"] > th["rankdis_dissoc"]
    mi_pass = row["MI"] < mi_median_group
    return {
        "rd_pass": rd_pass,
        "mi_pass": mi_pass,
        "Dis_full": rd_pass and mi_pass,
        "Dis_partial": rd_pass or mi_pass,
    }


def dis_matrix(
    D: str,
    f: str,
    df_dis: pd.DataFrame,
    kind: str = "Dis_full",
) -> tuple[np.ndarray, list[str]]:
    """
    Build a binary dissociability matrix for a single (D, f) context.
    Constructs a square integer matrix M where M[i, j] = 1 if the pair
    (methods[i], methods[j]) satisfies the dissociability criterion
    specified by kind, and 0 otherwise. The matrix is symmetric.

    Args:
        D: Dataset identifier matching the ``D`` column in df_dis.
        f: Model identifier matching the ``f`` column in df_dis.
        df_dis: Pairs DataFrame containing at minimum the columns ``D``,
            ``f``, ``mA``, ``mB``, and the column named by kind.
        kind: Column in df_dis to use as the dissociability flag.
            Defaults to ``'Dis_full'``.

    Returns:
        Tuple of (M, methods) where:

        - M       : integer ndarray of shape (n, n) with 0/1 entries.
        - methods : sorted list of method names defining the matrix axes.
    """
    sub = df_dis[(df_dis["D"] == D) & (df_dis["f"] == f)]
    methods = sorted(set(sub["mA"]).union(sub["mB"]))
    M = np.zeros((len(methods), len(methods)), dtype=int)
    for _, r in sub.iterrows():
        i = methods.index(r["mA"])
        j = methods.index(r["mB"])
        v = int(r[kind])
        M[i, j] = v
        M[j, i] = v
    return M, methods


def _compute_pairwise_measures(
    score_matrix: np.ndarray,
    metric_names: list[str],
) -> pd.DataFrame:
    """
    Compute Spearman, dCor, and MI for all metric pairs.

    Args:
        score_matrix: Standardized score matrix.
        metric_names: List of metric names.

    Returns:
        DataFrame with columns [metric_A, metric_B, spearman_rho, spearman_pval,
                                dcor_val, mi_val].
    """
    n_obs, n_metrics = score_matrix.shape
    rows = []
    n_neighbors = max(1, min(3, n_obs - 2))

    for i in range(n_metrics):
        for j in range(i + 1, n_metrics):
            col_i = score_matrix[:, i]
            col_j = score_matrix[:, j]

            spearman_rho, spearman_pval = spearmanr(col_i, col_j)
            dcor_val = dcor.distance_correlation(col_i, col_j)
            mi_val = mutual_info_regression(
                col_i.reshape(-1, 1), col_j, random_state=42, n_neighbors=n_neighbors
            )[0]

            rows.append(
                {
                    "metric_A": metric_names[i],
                    "metric_B": metric_names[j],
                    "spearman_rho": spearman_rho,
                    "spearman_pval": spearman_pval,
                    "dcor_val": dcor_val,
                    "mi_val": mi_val,
                }
            )

    return pd.DataFrame(rows)


def _compute_evidence_strength(
    row: pd.Series,
    mi_median: float,
    tau_dis: float,
) -> tuple[bool, str, bool, bool]:
    """
    Compute evidence strength and dissociability flags for a metric pair.

    Args:
        row: Series with [spearman_rho, dcor_val, mi_val].
        mi_median: Median MI value for flagging below-median pairs.
        tau_dis: Dissociability threshold for dCor.

    Returns:
        Tuple of (redundant, evidence_strength, dissociable, mi_below_median).
    """
    conditions = [
        abs(row["spearman_rho"]) > 0.5,
        row["dcor_val"] > 0.5,
        row["mi_val"] > mi_median,
    ]
    n_conditions = sum(conditions)
    redundant: bool = all(conditions)

    if redundant:
        strength = "strong"
    elif n_conditions == 2:
        strength = "moderate"
    elif n_conditions == 1:
        strength = "weak"
    else:
        strength = "none"

    dissociable: bool = row["dcor_val"] < tau_dis
    mi_below: bool = row["mi_val"] < mi_median

    return redundant, strength, dissociable, mi_below


def compute_metric_pairwise_dependence(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_dis: float = 0.5,
) -> pd.DataFrame:
    """
    Compute pairwise dependence measures for all metric pairs.
    For each unique pair (i, j) where i < j, computes Spearman correlation,
    distance correlation, and mutual information. Flags redundant pairs
    where all three measures indicate high dependence, and dissociable pairs
    where distance correlation is below the dissociability threshold.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_dis: Dissociability threshold for distance correlation.
                 Pairs with dcor_val < tau_dis are flagged as dissociable.
                 Defaults to 0.5.

    Returns:
        DataFrame with columns:
        [metric_A, metric_B, spearman_rho, spearman_pval, dcor_val, mi_val,
         redundant, evidence_strength, dissociable, mi_below_median]
        Sorted by dcor_val descending.
        Returns empty DataFrame with correct columns if n_obs < 3 or n_metrics < 2.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return pd.DataFrame(
            columns=[
                "metric_A",
                "metric_B",
                "spearman_rho",
                "spearman_pval",
                "dcor_val",
                "mi_val",
                "redundant",
                "evidence_strength",
                "dissociable",
                "mi_below_median",
            ]
        )

    df_pairs = _compute_pairwise_measures(score_matrix, metric_names)

    if len(df_pairs) == 0:
        df_pairs["redundant"] = pd.Series(dtype=bool)
        df_pairs["evidence_strength"] = pd.Series(dtype=str)
        df_pairs["dissociable"] = pd.Series(dtype=bool)
        df_pairs["mi_below_median"] = pd.Series(dtype=bool)
        return df_pairs

    mi_median = df_pairs["mi_val"].median()

    df_pairs[["redundant", "evidence_strength", "dissociable", "mi_below_median"]] = (
        df_pairs.apply(
            lambda r: pd.Series(_compute_evidence_strength(r, mi_median, tau_dis)),
            axis=1,
        )
    )

    return df_pairs.sort_values("dcor_val", ascending=False).reset_index(drop=True)


def compute_metric_dissociability_l2(
    score_matrix: np.ndarray,
    metric_names: list[str],
    tau_dis: float = 0.5,
) -> dict:
    """
    Compute Level-2 Dissociability summary for metric suites.

    Dissociability is assessed at the pairwise level via distance
    correlation (dcor_val) with an optional threshold tau_dis, and at
    the set level via a global dissociability rate and per-metric
    dissimilarity scores (computed as mean of 1 - dcor_val across
    all pairs containing that metric).

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
        metric_names: List of metric names, length n_metrics.
        tau_dis: Dissociability threshold. Pairs with dcor_val < tau_dis
                 are flagged as dissociable. Defaults to 0.5.

    Returns:
        Dict with keys:

        - "pair_table": pd.DataFrame
            Full output of compute_metric_pairwise_dependence,
            including "dissociable" and "mi_below_median" columns.

        - "dissociability_rate": float
            Fraction of metric pairs that are dissociable.
            Set to np.nan if there are no pairs.

        - "dissimilarity": pd.DataFrame
            Columns: ["metric", "dissimilarity_score"]
            For each metric, dissimilarity_score = mean(1 - dcor_val)
            across all pairs where the metric appears. Set to np.nan
            if a metric appears in no pairs. Sorted by
            dissimilarity_score descending.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 3 or n_metrics < 2:
        return {
            "pair_table": pd.DataFrame(
                columns=[
                    "metric_A",
                    "metric_B",
                    "spearman_rho",
                    "spearman_pval",
                    "dcor_val",
                    "mi_val",
                    "redundant",
                    "evidence_strength",
                    "dissociable",
                    "mi_below_median",
                ]
            ),
            "dissociability_rate": np.nan,
            "dissimilarity": pd.DataFrame(columns=["metric", "dissimilarity_score"]),
        }

    df_pairs = compute_metric_pairwise_dependence(score_matrix, metric_names, tau_dis)

    if len(df_pairs) == 0:
        return {
            "pair_table": df_pairs,
            "dissociability_rate": np.nan,
            "dissimilarity": pd.DataFrame(columns=["metric", "dissimilarity_score"]),
        }

    n_pairs = len(df_pairs)
    n_diss = (df_pairs["dissociable"]).sum()
    dissociability_rate = n_diss / n_pairs if n_pairs > 0 else np.nan

    dissimilarity_rows = []
    for metric in metric_names:
        sub = df_pairs[
            (df_pairs["metric_A"] == metric) | (df_pairs["metric_B"] == metric)
        ]
        if len(sub) == 0:
            score = np.nan
        else:
            score = np.clip((1.0 - sub["dcor_val"]).mean(), 0.0, 1.0)
        dissimilarity_rows.append({"metric": metric, "dissimilarity_score": score})

    df_dissimilarity = pd.DataFrame(dissimilarity_rows)
    df_dissimilarity = df_dissimilarity.sort_values(
        "dissimilarity_score", ascending=False, na_position="last"
    ).reset_index(drop=True)

    return {
        "pair_table": df_pairs,
        "dissociability_rate": dissociability_rate,
        "dissimilarity": df_dissimilarity,
    }
