# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for idc.axioms - Ind/Dis/Cov predicate logic.
"""

import numpy as np
import pandas as pd
import pytest

from idc.axioms import (
    build_informativeness_table,
    compute_aopc_adjusted,
    compute_coverage,
    dis_matrix,
    is_dissociable,
    is_independent,
    metric_is_informative,
    metric_satisfied,
)
from idc.config import FAMILIES

# ── compute_aopc_adjusted ─────────────────────────────────────────────


def test_aopc_adjusted_subtracts_rnd_baseline(df_metrics):
    """IG AOPC_adj should be IG AOPC_mean - RND AOPC_mean."""
    result = compute_aopc_adjusted(df_metrics)
    rnd_aopc = df_metrics.loc[df_metrics["method"] == "RND", "AOPC_mean"].iloc[0]
    ig_aopc = df_metrics.loc[df_metrics["method"] == "IG", "AOPC_mean"].iloc[0]
    ig_adj = result.loc[result["method"] == "IG", "AOPC_adj"].iloc[0]
    assert ig_adj == pytest.approx(ig_aopc - rnd_aopc)


def test_aopc_adjusted_rnd_row_is_zero(df_metrics):
    """RND AOPC_adj should be zero since it's the baseline for itself."""
    result = compute_aopc_adjusted(df_metrics)
    rnd_adj = result.loc[result["method"] == "RND", "AOPC_adj"].iloc[0]
    assert rnd_adj == pytest.approx(0.0)


def test_aopc_adjusted_missing_rnd_defaults_to_zero():
    """If RND row is missing, AOPC_adj should equal AOPC_mean since we can't adjust."""
    df = pd.DataFrame([{"D": "D1", "f": "f1", "method": "IG", "AOPC_mean": 0.5}])
    result = compute_aopc_adjusted(df)
    assert result["AOPC_adj"].iloc[0] == pytest.approx(0.5)


def test_aopc_adjusted_does_not_mutate_input(df_metrics):
    """compute_aopc_adjusted should not add columns to the input DataFrame."""
    before = set(df_metrics.columns)
    compute_aopc_adjusted(df_metrics)
    assert set(df_metrics.columns) == before


# ── metric_is_informative ─────────────────────────────────────────────


def _group(metric, real_vals, rnd_val):
    """Helper: build a single-(D,f) group DataFrame."""
    rows = [{"method": f"m{i}", metric: v} for i, v in enumerate(real_vals)]
    rows.append({"method": "RND", metric: rnd_val})
    return pd.DataFrame(rows)


def test_informative_collapsed_when_zero_variance():
    """All real methods have the same value -> variance is zero -> metric is collapsed."""
    df = _group("AOPC_mean", [0.1, 0.1, 0.1], rnd_val=0.05)
    ok, reason = metric_is_informative("AOPC_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "collapsed"


def test_informative_rnd_leads_higher_better():
    """
    RND leads when it has a higher value than the best real method on a higher-better
    metric.
    """
    # RND >= max of real methods on a higher-better metric -> rnd_leads
    df = _group("AOPC_mean", [0.1, 0.2, 0.3], rnd_val=0.5)
    ok, reason = metric_is_informative("AOPC_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "rnd_leads"


def test_informative_rnd_leads_lower_better():
    """
    RND leads when it has a lower value than the best real method on a lower-better
    metric.
    """
    # RND <= min of real methods on a lower-better metric -> rnd_leads
    df = _group("INFD_mean", [0.1, 0.2, 0.3], rnd_val=0.05)
    ok, reason = metric_is_informative("INFD_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "rnd_leads"


def test_informative_ok_when_spread_and_rnd_not_leading():
    """Metric is informative when it has spread and RND is not leading."""
    df = _group("AOPC_mean", [0.1, 0.2, 0.3], rnd_val=0.05)
    ok, reason = metric_is_informative("AOPC_mean", df, {"informative_eps": 0.01})
    assert ok
    assert reason == "ok"


def test_informative_no_rnd_row_still_evaluates():
    """
    If RND row is missing, we should still evaluate informativeness based on variance
    alone.
    """
    df = pd.DataFrame(
        [
            {"method": "A", "AOPC_mean": 0.1},
            {"method": "B", "AOPC_mean": 0.3},
        ]
    )
    ok, reason = metric_is_informative("AOPC_mean", df, {"informative_eps": 0.01})
    assert ok
    assert reason == "ok"


def test_informative_rnd_leads_caa_mean():
    """CAA_mean is higher-better (from config); RND >= max real value triggers rnd_leads."""
    df = _group("CAA_mean", [0.1, 0.2, 0.3], rnd_val=0.5)
    ok, reason = metric_is_informative("CAA_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "rnd_leads"


def test_informative_rnd_leads_eql_mean():
    """EQL_mean is lower-better (from config); RND <= min real value triggers rnd_leads."""
    df = _group("EQL_mean", [0.2, 0.3, 0.4], rnd_val=0.05)
    ok, reason = metric_is_informative("EQL_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "rnd_leads"


def test_informative_ok_caa_mean_rnd_not_leading():
    """CAA_mean is informative when it has spread and RND is clearly below real methods."""
    df = _group("CAA_mean", [0.2, 0.4, 0.6], rnd_val=0.1)
    ok, reason = metric_is_informative("CAA_mean", df, {"informative_eps": 0.01})
    assert ok
    assert reason == "ok"


# ── build_informativeness_table ───────────────────────────────────────


def test_informativeness_table_has_required_columns(df_metrics, th):
    """The resulting table should have columns: D, f, metric, informative, reason."""
    tbl = build_informativeness_table(df_metrics, ["AOPC_mean"], th)
    assert {"D", "f", "metric", "informative", "reason"}.issubset(tbl.columns)


def test_informativeness_table_one_row_per_group_per_metric(df_metrics, th):
    """There should be one row per (D,f) group per metric."""
    tbl = build_informativeness_table(df_metrics, ["AOPC_mean", "GINI_mean"], th)
    assert len(tbl) == 2  # 1 (D,f) group × 2 metrics


def test_informativeness_table_skips_absent_columns(df_metrics, th):
    """
    If a specified metric column is not present in the DataFrame, it should be skipped
    without error.
    """
    tbl = build_informativeness_table(df_metrics, ["AOPC_mean", "NO_COL"], th)
    assert len(tbl) == 1


# ── is_independent ────────────────────────────────────────────────────


def test_independent_best_method_triggers_metric(df_metrics):
    """The best method on a metric should trigger that metric as independent."""
    grp = df_metrics[df_metrics["D"] == "D1"]
    ig_row = grp[grp["method"] == "IG"].iloc[0]
    triggers = is_independent(ig_row, grp, ["AOPC_mean"], lower_better=["INFD_mean"])
    assert "AOPC_mean" in triggers


def test_independent_rnd_triggers_nothing(df_metrics):
    """
    RND is the worst method -> should not trigger any metric as independent since it's
    not best on anything.
    """
    grp = df_metrics[df_metrics["D"] == "D1"]
    rnd_row = grp[grp["method"] == "RND"].iloc[0]
    triggers = is_independent(
        rnd_row, grp, ["AOPC_mean", "SENS_mean"], lower_better=["INFD_mean"]
    )
    assert triggers == []


def test_independent_missing_column_is_skipped(df_metrics):
    """Missing columns should be skipped without error, and not trigger anything."""
    grp = df_metrics[df_metrics["D"] == "D1"]
    row = grp.iloc[0]
    triggers = is_independent(row, grp, ["NO_SUCH_COL"], lower_better=[])
    assert triggers == []


def test_independent_lower_better_metric_triggers_for_best(df_metrics):
    """
    On a lower-better metric, the best method has the lowest value -> should trigger
    that metric as independent.
    """
    grp = df_metrics[df_metrics["D"] == "D1"]
    ig_row = grp[grp["method"] == "IG"].iloc[0]
    # IG has the lowest INFD_mean -> should beat P25 threshold
    triggers = is_independent(ig_row, grp, ["INFD_mean"], lower_better=["INFD_mean"])
    assert "INFD_mean" in triggers


# ── is_dissociable ────────────────────────────────────────────────────


def test_dissociable_full_when_both_pass(th):
    """Both RankDis and MI pass their respective thresholds -> should be fully dissociable."""
    row = pd.Series({"RankDis": 0.90, "MI": 0.10})
    result = is_dissociable(row, mi_median_group=0.50, th=th)
    assert result["rd_pass"]
    assert result["mi_pass"]
    assert result["Dis_full"]
    assert result["Dis_partial"]


def test_dissociable_partial_rd_only(th):
    """
    RankDis passes but MI does not -> should be partially dissociable based on RankDis
    alone.
    """
    row = pd.Series({"RankDis": 0.90, "MI": 0.80})
    result = is_dissociable(row, mi_median_group=0.50, th=th)
    assert not result["Dis_full"]
    assert result["Dis_partial"]


def test_dissociable_partial_mi_only(th):
    """MI passes but RankDis does not -> should be partially dissociable based on MI alone."""
    row = pd.Series({"RankDis": 0.30, "MI": 0.10})
    result = is_dissociable(row, mi_median_group=0.50, th=th)
    assert not result["Dis_full"]
    assert result["Dis_partial"]


def test_dissociable_none_when_neither_passes(th):
    """Neither RankDis nor MI pass their thresholds -> should not be dissociable."""
    row = pd.Series({"RankDis": 0.30, "MI": 0.80})
    result = is_dissociable(row, mi_median_group=0.50, th=th)
    assert not result["Dis_full"]
    assert not result["Dis_partial"]


# ── metric_satisfied ──────────────────────────────────────────────────


def test_metric_satisfied_aopc_adj_above_threshold(df_metrics, th):
    """IG should satisfy AOPC_adj since it's above the threshold, while RND does not."""
    df_adj = compute_aopc_adjusted(df_metrics)
    grp = df_adj[df_adj["D"] == "D1"]
    ig_row = grp[grp["method"] == "IG"].iloc[0]
    # IG AOPC_adj = 0.30 - 0.05 = 0.25 > th['aopc_adj_min'] = 0.10
    assert metric_satisfied(ig_row, "AOPC_mean", grp, th)


def test_metric_satisfied_aopc_adj_below_threshold(df_metrics, th):
    """RND should not satisfy AOPC_adj since it's below the threshold, while IG does."""
    df_adj = compute_aopc_adjusted(df_metrics)
    grp = df_adj[df_adj["D"] == "D1"]
    rnd_row = grp[grp["method"] == "RND"].iloc[0]
    # RND AOPC_adj = 0.0, not > 0.10
    assert not metric_satisfied(rnd_row, "AOPC_mean", grp, th)


def test_metric_satisfied_gini_above_threshold(df_metrics, th):
    """IG should satisfy GINI since it's above the threshold, while RND does not."""
    grp = df_metrics[df_metrics["D"] == "D1"]
    ig_row = grp[grp["method"] == "IG"].iloc[0]
    # IG GINI_mean = 0.70 > th['gini_min'] = 0.50
    assert metric_satisfied(ig_row, "GINI_mean", grp, th)


def test_metric_satisfied_infd_below_group_median(df_metrics, th):
    """IG should satisfy INFD since it's below the group median, while RND does not."""
    grp = df_metrics[df_metrics["D"] == "D1"]
    ig_row = grp[grp["method"] == "IG"].iloc[0]
    # IG INFD_mean = 0.05; group median = (0.07+0.09)/2 = 0.08 -> 0.05 < 0.08
    assert metric_satisfied(ig_row, "INFD_mean", grp, th)


def test_metric_satisfied_unknown_metric_returns_false(df_metrics, th):
    """If the metric is unknown, it should return False and not raise an error."""
    grp = df_metrics[df_metrics["D"] == "D1"]
    assert not metric_satisfied(grp.iloc[0], "NOT_A_METRIC", grp, th)


# ── compute_coverage ──────────────────────────────────────────────────


def test_coverage_output_has_family_columns(df_metrics, th):
    """
    The output of compute_coverage should have columns for each family count and covers,
    as well as global coverage.
    """
    df_adj = compute_aopc_adjusted(df_metrics)
    result = compute_coverage(df_adj, pd.DataFrame(), FAMILIES, th)
    for fam in FAMILIES:
        assert f"{fam}_count" in result.columns
        assert f"{fam}_covers" in result.columns
    assert "Cov_n_families" in result.columns
    assert "Cov_global" in result.columns


def test_coverage_one_row_per_method(df_metrics, th):
    """
    There should be one row per method in the output coverage DataFrame, matching the
    methods in the input DataFrame.
    """
    df_adj = compute_aopc_adjusted(df_metrics)
    result = compute_coverage(df_adj, pd.DataFrame(), FAMILIES, th)
    assert len(result) == 4  # IG, SG, LIME, RND


def test_coverage_best_method_achieves_global(df_metrics, th):
    """
    The best method (IG) should achieve global coverage since it satisfies all the
    necessary conditions.
    """
    df_adj = compute_aopc_adjusted(df_metrics)
    result = compute_coverage(df_adj, pd.DataFrame(), FAMILIES, th)
    ig_row = result[result["method"] == "IG"].iloc[0]
    assert ig_row["Cov_global"]


def test_coverage_rnd_does_not_achieve_global(df_metrics, th):
    """
    RND should not achieve global coverage since it fails to satisfy the necessary
    conditions.
    """
    df_adj = compute_aopc_adjusted(df_metrics)
    result = compute_coverage(df_adj, pd.DataFrame(), FAMILIES, th)
    rnd_row = result[result["method"] == "RND"].iloc[0]
    assert not rnd_row["Cov_global"]


# ── dis_matrix ────────────────────────────────────────────────────────

_DIS_DF = pd.DataFrame(
    [
        {"D": "D1", "f": "f1", "mA": "IG", "mB": "SG", "Dis_full": 1},
        {"D": "D1", "f": "f1", "mA": "IG", "mB": "LIME", "Dis_full": 0},
        {"D": "D1", "f": "f1", "mA": "SG", "mB": "LIME", "Dis_full": 1},
    ]
)


def test_dis_matrix_is_symmetric():
    """
    The disassociation matrix should be symmetric since if method A is fully dissociable
    from B, then B is fully dissociable from A.
    """
    M, _ = dis_matrix("D1", "f1", _DIS_DF)
    assert np.array_equal(M, M.T)


def test_dis_matrix_methods_are_sorted():
    """
    The order of methods in the disassociation matrix should be sorted alphabetically
    for consistency.
    """
    _, methods = dis_matrix("D1", "f1", _DIS_DF)
    assert methods == sorted(methods)


def test_dis_matrix_known_entries():
    """
    The known entries from the input DataFrame should be correctly reflected in the
    output matrix.
    """
    M, methods = dis_matrix("D1", "f1", _DIS_DF)
    assert M[methods.index("IG"), methods.index("SG")] == 1
    assert M[methods.index("IG"), methods.index("LIME")] == 0
    assert M[methods.index("SG"), methods.index("LIME")] == 1


def test_dis_matrix_diagonal_is_zero():
    """
    The diagonal of the disassociation matrix should be zero since a method cannot
    be dissociable from itself.
    """
    M, _ = dis_matrix("D1", "f1", _DIS_DF)
    assert np.all(np.diag(M) == 0)
