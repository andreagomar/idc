# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Axiom-based evaluation functions for XAI attribution methods.
Implements the four evaluation criteria used in the IDC framework:

- Informativeness : a metric has meaningful signal when it shows
                    sufficient spread and is not dominated by the RND baseline.
- Independence    : a method is independent when it outperforms the
                    75th-percentile threshold on at least N metrics.
- Dissociability  : a pair of methods is dissociable when their
                    rank disagreement is high and/or their mutual information
                    is below the group median.
- Coverage        : a method covers a property family when it satisfies
                    a minimum number of that family's metrics; global
                    coverage requires satisfying enough families.
"""

from typing import Hashable

import numpy as np
import pandas as pd


def compute_aopc_adjusted(df: pd.DataFrame, rnd_key: str = "RND") -> pd.DataFrame:
    """
    Add an AOPC_adj column by subtracting the RND baseline AOPC per (D, f) group.
    Subtracting the RND baseline removes dataset-level prediction-drop bias
    unrelated to attribution quality (Samek 2017). The operation is applied to
    a copy of the input DataFrame, which is returned with the new column appended.

    Args:
        df: DataFrame containing at minimum the columns ``D``, ``f``,
            ``method``, and ``AOPC_mean``.
        rnd_key: Value in the ``method`` column that identifies the random
            baseline. Defaults to ``'RND'``.

    Returns:
        A copy of df with an additional ``AOPC_adj`` column equal to
        ``AOPC_mean - AOPC_mean(RND)`` for each row. Rows belonging to a
        (D, f) context with no matching RND row receive an adjustment of 0.0.
    """
    rnd_aopc = df[df["method"] == rnd_key].set_index(["D", "f"])["AOPC_mean"].to_dict()
    df = df.copy()
    df["AOPC_adj"] = df.apply(
        lambda r: r["AOPC_mean"] - rnd_aopc.get((r["D"], r["f"]), 0.0), axis=1
    )
    return df


def metric_is_informative(
    metric: str,
    df_group: pd.DataFrame,
    th: dict[str, float],
) -> tuple[bool, str]:
    """
    Check whether a metric has meaningful signal within a single (D, f) group.
    A metric is considered degenerate - and therefore non-informative - under
    any of three conditions:

    - ``'collapsed'``  : std of non-RND values < ``informative_eps``.
    - ``'no_spread'``  : max - min of non-RND values < ``informative_eps``.
    - ``'rnd_leads'``  : the RND value is as good or better than all real
                         methods (direction depends on whether the metric is
                         higher-better or lower-better).

    Args:
        metric: Name of the metric column to evaluate.
        df_group: Subset of the metrics DataFrame for a single (D, f) context.
            Must contain a ``method`` column and the column named by metric.
        th: Thresholds dictionary. Must contain the key ``informative_eps``
            (minimum spread considered non-degenerate).

    Returns:
        Tuple of (is_informative, reason). ``is_informative`` is True when the
        metric passes all three checks. ``reason`` is ``'ok'`` when informative,
        otherwise one of ``'collapsed'``, ``'no_spread'``, or ``'rnd_leads'``.
    """
    eps = th.get("informative_eps", 0.01)
    higher_better = {"AOPC_adj", "AOPC_mean", "SENS_mean", "STAB_mean", "GINI_mean"}
    lower_better = {"INFD_mean", "LIPS_mean", "COMP_mean", "SUFF_mean"}

    real = df_group[df_group["method"] != "RND"][metric]
    if real.std() < eps:
        return False, "collapsed"
    if (real.max() - real.min()) < eps:
        return False, "no_spread"
    rnd_rows = df_group[df_group["method"] == "RND"]
    if len(rnd_rows) > 0:
        rnd_val = rnd_rows[metric].iloc[0]
        if metric in higher_better and rnd_val >= real.max():
            return False, "rnd_leads"
        if metric in lower_better and rnd_val <= real.min():
            return False, "rnd_leads"
    return True, "ok"


def build_informativeness_table(
    df: pd.DataFrame,
    metrics: list[str],
    th: dict[str, float],
) -> pd.DataFrame:
    """
    Build a per-(D, f, metric) informativeness summary table.
    Iterates over every (D, f) group in df and calls
    :func:`metric_is_informative` for each metric in metrics, collecting the
    results into a flat DataFrame.

    Args:
        df: Full metrics DataFrame with columns ``D``, ``f``, ``method``,
            and one column per metric listed in metrics.
        metrics: List of metric column names to evaluate.
        th: Thresholds dictionary forwarded to :func:`metric_is_informative`.
            Must contain the key ``informative_eps``.

    Returns:
        DataFrame with columns ``[D, f, metric, informative, reason]``,
        one row per (D, f) group and metric. Metrics absent from a group's
        columns are silently skipped.
    """
    rows = []
    for (D, f), grp in df.groupby(["D", "f"]):
        for metric in metrics:
            if metric not in grp.columns:
                continue
            ok, reason = metric_is_informative(metric, grp, th)
            rows.append(
                {"D": D, "f": f, "metric": metric, "informative": ok, "reason": reason}
            )
    return pd.DataFrame(rows)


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


def metric_satisfied(
    row: pd.Series,
    metric: str,
    df_group: pd.DataFrame,
    th: dict[str, float],
) -> bool:
    """
    Return True if this method satisfies the coverage threshold for a given metric.
    Thresholds are applied differently depending on the metric:

    - ``AOPC_mean`` : ``AOPC_adj > th['aopc_adj_min']`` (absolute threshold).
    - ``GINI_mean`` : ``GINI_mean > th['gini_min']`` (absolute threshold).
    - ``STAB_mean`` : ``STAB_mean > th['stability_min']`` (absolute threshold).
    - ``INFD_mean``, ``SUFF_mean``, ``COMP_mean``: value < group P50 (relative).
    - ``SENS_mean`` : value > group P50 (relative).
    - ``LIPS_mean`` : value < group P50 (relative).

    Always returns False for unrecognised metric names.

    Args:
        row: pd.Series for one (D, f, method) row containing the metric values.
        metric: Name of the metric to check.
        df_group: Subset of the metrics DataFrame for the same (D, f) context.
            Used to compute relative (P50) thresholds.
        th: Thresholds dictionary with keys ``aopc_adj_min``, ``gini_min``,
            and ``stability_min``.

    Returns:
        True if the method meets the satisfaction criterion for the metric,
        False otherwise (including unrecognised metric names).
    """
    match metric:
        case "AOPC_mean":
            return float(row.get("AOPC_adj", 0.0)) > th["aopc_adj_min"]
        case "GINI_mean":
            return float(row["GINI_mean"]) > th["gini_min"]
        case "STAB_mean":
            return float(row["STAB_mean"]) > th["stability_min"]
        case "INFD_mean" | "SUFF_mean" | "COMP_mean":
            return float(row[metric]) < df_group[metric].median()
        case "SENS_mean":
            return float(row["SENS_mean"]) > df_group["SENS_mean"].median()
        case "LIPS_mean":
            return float(row["LIPS_mean"]) < df_group["LIPS_mean"].median()
        case _:
            return False


def compute_coverage(
    df: pd.DataFrame,
    df_dis: pd.DataFrame,
    families: dict[str, list[str]],
    th: dict[str, float],
) -> pd.DataFrame:
    """
    Compute per-(D, f, method) family coverage and global coverage scores.
    For each method in each (D, f) group, counts how many metrics within
    each family are satisfied (via :func:`metric_satisfied`) and whether
    that count meets ``th['cov_family_min_pass']``. Global coverage is
    achieved when the number of satisfied families is at least
    ``th['cov_global_min_fams']``.

    Args:
        df: Full metrics DataFrame with columns ``D``, ``f``, ``method``,
            and one column per metric referenced in families.
        df_dis: Pairs dissociability DataFrame (currently unused inside this
            function but retained for API consistency).
        families: Dict mapping family name (str) to a list of metric column
            names that constitute that family.
        th: Thresholds dictionary. Must contain the keys
            ``cov_family_min_pass`` and ``cov_global_min_fams``.

    Returns:
        DataFrame with one row per (D, f, method) and the following columns:

        - ``<family>_count``  : number of satisfied metrics in that family.
        - ``<family>_covers`` : True if count >= min(cov_family_min_pass, family size).
        - ``Cov_n_families``  : number of families that cover.
        - ``Cov_global``      : True if Cov_n_families >= cov_global_min_fams.
    """
    rows: list[dict[str, Hashable | float]] = []
    for (D, f), grp in df.groupby(["D", "f"]):
        for _, row in grp.iterrows():
            rec: dict[str, Hashable | float] = {"D": D, "f": f, "method": row["method"]}
            for fam_name, metrics in families.items():
                sat = sum(metric_satisfied(row, m, grp, th) for m in metrics)
                rec[f"{fam_name}_count"] = sat
                rec[f"{fam_name}_covers"] = sat >= min(
                    th["cov_family_min_pass"], len(metrics)
                )
            fam_passes: int = sum(rec[f"{fam}_covers"] for fam in families)
            rec["Cov_n_families"] = fam_passes
            rec["Cov_global"] = fam_passes >= th["cov_global_min_fams"]
            rows.append(rec)
    return pd.DataFrame(rows)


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
