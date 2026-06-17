# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Coverage axiom: evaluating metric and method coverage of properties.
A method/metric suite covers properties when all target properties are
evaluated by at least one metric in the suite.
"""

from typing import Hashable

import pandas as pd

# Dispatch table for metric satisfaction checks
_SATISFACTION_CHECKERS = {
    "AOPC_mean": lambda row, grp, th: float(row.get("AOPC_adj", 0.0))
    > th["aopc_adj_min"],
    "GINI_mean": lambda row, grp, th: float(row["GINI_mean"]) > th["gini_min"],
    "STAB_mean": lambda row, grp, th: float(row["STAB_mean"]) > th["stability_min"],
    "INFD_mean": lambda row, grp, th: float(row["INFD_mean"])
    < grp["INFD_mean"].median(),
    "SUFF_mean": lambda row, grp, th: float(row["SUFF_mean"])
    < grp["SUFF_mean"].median(),
    "COMP_mean": lambda row, grp, th: float(row["COMP_mean"])
    < grp["COMP_mean"].median(),
    "SENS_mean": lambda row, grp, th: float(row["SENS_mean"])
    > grp["SENS_mean"].median(),
    "LIPS_mean": lambda row, grp, th: float(row["LIPS_mean"])
    < grp["LIPS_mean"].median(),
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
    checker = _SATISFACTION_CHECKERS.get(metric)
    if checker is None:
        return False
    try:
        return checker(row, df_group, th)
    except (KeyError, ValueError):
        return False


def _compute_family_coverage(
    row: pd.Series,
    df_group: pd.DataFrame,
    family_metrics: list[str],
    th: dict[str, float],
    cov_family_min_pass: int,
) -> tuple[int, bool]:
    """
    Compute satisfaction count and coverage flag for one family.

    Args:
        row: One method row.
        df_group: Group for (D, f).
        family_metrics: Metric names in this family.
        th: Thresholds dictionary.
        cov_family_min_pass: Minimum to pass.

    Returns:
        Tuple of (satisfaction_count, covers_bool).
    """
    sat_count = sum(metric_satisfied(row, m, df_group, th) for m in family_metrics)
    min_required = min(cov_family_min_pass, len(family_metrics))
    covers = sat_count >= min_required
    return sat_count, covers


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
    rows: list[dict[str, Hashable | float | bool]] = []
    cov_family_min_pass = th.get("cov_family_min_pass", 1)

    for (D, f), grp in df.groupby(["D", "f"]):
        for _, row in grp.iterrows():
            rec: dict[str, Hashable | float | bool] = {
                "D": D,
                "f": f,
                "method": row["method"],
            }

            for fam_name, metrics in families.items():
                sat_count, covers = _compute_family_coverage(
                    row, grp, metrics, th, cov_family_min_pass
                )
                rec[f"{fam_name}_count"] = sat_count
                rec[f"{fam_name}_covers"] = covers

            fam_passes: int = sum(bool(rec[f"{fam}_covers"]) for fam in families)
            rec["Cov_n_families"] = fam_passes
            rec["Cov_global"] = fam_passes >= th.get("cov_global_min_fams", 3)
            rows.append(rec)

    return pd.DataFrame(rows)


def coverage(suite: set[str], metric_to_props: dict[str, set[str]]) -> set[str]:
    """
    Compute the union of XAI properties covered by all metrics in the suite.

    Args:
        suite: Set of metric column names (e.g. ``{'COMP_mean', 'GINI_mean'}``).
        metric_to_props: Dict mapping each metric name to the set of property
            codes it measures (see ``METRIC_TO_PROPS`` in :mod:`idc.config`).

    Returns:
        Set of property codes covered by at least one metric in suite.
        Returns an empty set when suite is empty or no metric maps to any
        property.
    """
    covered: set[str] = set()
    for m in suite:
        covered |= metric_to_props.get(m, set())
    return covered


def coverage_score(
    suite: set[str],
    metric_to_props: dict[str, set[str]],
    properties_measured: set[str],
) -> float:
    """
    Compute the fraction of target properties covered by the suite.
    Only counts properties that are in properties_measured (i.e. properties
    that are reachable by any metric). Properties outside that set are ignored.

    Args:
        suite: Set of metric column names.
        metric_to_props: Dict mapping each metric name to its property codes.
        properties_measured: Reference set of measurable property codes.
            Typically ``PROPERTIES_MEASURED`` from :mod:`idc.config`.

    Returns:
        Float in [0, 1]: ``|covered ∩ properties_measured| / |properties_measured|``.
        Returns 0.0 when properties_measured is empty.
    """
    cov = coverage(suite, metric_to_props) & properties_measured
    return len(cov) / len(properties_measured) if properties_measured else 0.0
