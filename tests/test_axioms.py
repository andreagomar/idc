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
    build_metric_score_matrix,
    compute_aopc_adjusted,
    compute_coverage,
    compute_metric_dissociability_l2,
    compute_metric_independence_l2,
    compute_metric_pairwise_dependence,
    compute_metric_pca,
    compute_setwise_dissociability,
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


def test_informative_unknown_metric_raises():
    """metric_is_informative raises ValueError for unknown metrics not in config."""
    df = _group("UNKNOWN_METRIC", [0.1, 0.2, 0.3], rnd_val=0.05)
    with pytest.raises(ValueError, match="Unknown metric"):
        metric_is_informative("UNKNOWN_METRIC", df, {"informative_eps": 0.01})


def test_informative_rnd_leads_cc_mean():
    """CC_mean is lower-better (from config); RND <= min real value triggers rnd_leads."""
    df = _group("CC_mean", [0.2, 0.3, 0.4], rnd_val=0.05)
    ok, reason = metric_is_informative("CC_mean", df, {"informative_eps": 0.01})
    assert not ok
    assert reason == "rnd_leads"


def test_informative_is_unary_ignores_other_metrics():
    """
    The verdict for one metric must not change when *other* metric columns
    change. Informativeness is strictly unary: it reads only its own column
    and the RND baseline, never any sibling metric.
    """
    th_local = {"informative_eps": 0.01}
    base = pd.DataFrame(
        [
            {"method": "A", "AOPC_mean": 0.1, "SENS_mean": 0.5},
            {"method": "B", "AOPC_mean": 0.2, "SENS_mean": 0.6},
            {"method": "C", "AOPC_mean": 0.3, "SENS_mean": 0.7},
            {"method": "RND", "AOPC_mean": 0.05, "SENS_mean": 0.9},
        ]
    )
    v1 = metric_is_informative("AOPC_mean", base, th_local)
    mutated = base.copy()
    mutated["SENS_mean"] = [99.0, -99.0, 0.0, 42.0]
    v2 = metric_is_informative("AOPC_mean", mutated, th_local)
    assert v1 == v2


# ── build_informativeness_table ───────────────────────────────────────


def test_informativeness_table_has_required_columns(df_metrics, th):
    """The resulting table should have columns: D, f, metric, informative, reason."""
    tbl = build_informativeness_table(df_metrics, ["AOPC_mean"], th)
    assert {"D", "f", "metric", "informative", "reason"}.issubset(tbl.columns)


def test_informativeness_table_one_row_per_group_per_metric(df_metrics, th):
    """There should be one row per (D,f) group per metric."""
    tbl = build_informativeness_table(df_metrics, ["AOPC_mean", "GINI_mean"], th)
    assert len(tbl) == 2  # 1 (D,f) group x 2 metrics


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


# ── Level 2: build_metric_score_matrix ────────────────────────────────


def test_build_metric_score_matrix_excludes_rnd(df_metrics):
    """RND method should be excluded from the score matrix."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    # df_metrics has 4 methods (IG, SG, LIME, RND), so after excluding RND we have 3
    assert score_matrix.shape[0] == 3
    assert score_matrix.shape[1] == 3


def test_build_metric_score_matrix_standardizes(df_metrics):
    """Score matrix columns should be standardized (zero mean, unit variance)."""
    metrics = ["AOPC_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    # After standardization (StandardScaler uses ddof=0), column means should be ~0
    assert np.allclose(score_matrix.mean(axis=0), 0, atol=1e-10)
    # StandardScaler uses ddof=0, so std(ddof=0) should be close to 1
    assert np.allclose(score_matrix.std(axis=0, ddof=0), 1, atol=1e-10)


def test_build_metric_score_matrix_returns_metric_names(df_metrics):
    """Returned metric names should match input."""
    metrics = ["AOPC_mean", "INFD_mean"]
    _, returned_metrics = build_metric_score_matrix(df_metrics, metrics)
    assert returned_metrics == metrics


def test_build_metric_score_matrix_edge_case_too_few_obs():
    """With fewer than 2 non-RND observations, should return empty array."""
    df = pd.DataFrame(
        [
            {"D": "D1", "f": "f1", "method": "RND", "AOPC_mean": 0.1},
        ]
    )
    metrics = ["AOPC_mean"]
    score_matrix, _ = build_metric_score_matrix(df, metrics)
    assert score_matrix.shape[0] == 0


# ── Level 2: compute_metric_pairwise_dependence ───────────────────────


def test_compute_metric_pairwise_dependence_correct_columns(df_metrics):
    """Result should have all required columns including dissociability."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics)
    expected_cols = [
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
    assert all(col in df_pairs.columns for col in expected_cols)


def test_compute_metric_pairwise_dependence_no_duplicates(df_metrics):
    """Should have exactly n*(n-1)/2 pairs (i < j)."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics)
    expected_pairs = len(metrics) * (len(metrics) - 1) // 2
    assert len(df_pairs) == expected_pairs


def test_compute_metric_pairwise_dependence_sorted_by_dcor(df_metrics):
    """Should be sorted by dcor_val descending."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics)
    if len(df_pairs) > 1:
        assert (
            df_pairs["dcor_val"].iloc[:-1].values
            >= df_pairs["dcor_val"].iloc[1:].values
        ).all()


def test_compute_metric_pairwise_dependence_edge_case_too_few_obs():
    """With fewer than 3 observations, should return empty DataFrame with correct columns."""
    score_matrix = np.array([[1.0, 2.0]])
    metrics = ["A", "B"]
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics)
    assert len(df_pairs) == 0
    assert "redundant" in df_pairs.columns
    assert "evidence_strength" in df_pairs.columns
    assert "dissociable" in df_pairs.columns
    assert "mi_below_median" in df_pairs.columns


def test_compute_metric_pairwise_dependence_dissociable_column(df_metrics):
    """Dissociable column should be True when dcor_val < tau_dis."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics, tau_dis=0.5)
    assert "dissociable" in df_pairs.columns
    assert df_pairs["dissociable"].dtype == bool


def test_compute_metric_pairwise_dependence_mi_below_median_column(df_metrics):
    """mi_below_median column should be True when mi_val < median."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_pairs = compute_metric_pairwise_dependence(score_matrix, metrics)
    assert "mi_below_median" in df_pairs.columns
    assert df_pairs["mi_below_median"].dtype == bool


# ── Level 2: compute_metric_pca ───────────────────────────────────────


def test_compute_metric_pca_correct_structure(df_metrics):
    """PCA result should have all required keys."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean", "SENS_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_pca(score_matrix, metrics)
    required_keys = [
        "n_components_threshold",
        "n_metrics",
        "collapse_ratio",
        "explained_variance_ratio",
        "cumulative_variance",
        "loadings",
        "collapse_interpretation",
    ]
    assert all(key in result for key in required_keys)


def test_compute_metric_pca_collapse_ratio_in_range(df_metrics):
    """collapse_ratio should be between 0 and 1."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_pca(score_matrix, metrics)
    assert 0 <= result["collapse_ratio"] <= 1


def test_compute_metric_pca_interpretation_valid(df_metrics):
    """collapse_interpretation should be one of the three predefined strings."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_pca(score_matrix, metrics)
    assert result["collapse_interpretation"] in [
        "strong collapse",
        "moderate collapse",
        "diverse",
    ]


def test_compute_metric_pca_loadings_shape(df_metrics):
    """Loadings DataFrame should have shape (n_metrics, n_components)."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_pca(score_matrix, metrics)
    loadings = result["loadings"]
    assert loadings.shape[0] == len(metrics)
    assert loadings.shape[1] <= len(metrics)


# ── Level 2: compute_metric_independence_l2 ──────────────────────────


def test_compute_metric_independence_l2_correct_columns(df_metrics):
    """Result should expose the dCor-based independence columns plus MI diagnostics."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_ind = compute_metric_independence_l2(score_matrix, metrics)
    assert list(df_ind.columns) == [
        "metric",
        "ind_score",
        "is_independent",
        "max_dcor",
        "max_mi",
        "ind_score_mi",
    ]


def test_compute_metric_independence_l2_correct_rows(df_metrics):
    """Result should have one row per metric."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_ind = compute_metric_independence_l2(score_matrix, metrics)
    assert len(df_ind) == len(metrics)


def test_compute_metric_independence_l2_ind_score_in_range(df_metrics):
    """ind_score should be between 0 and 1 (clamped to handle floating-point errors)."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_ind = compute_metric_independence_l2(score_matrix, metrics)
    assert (df_ind["ind_score"] >= -1e-10).all()
    assert (df_ind["ind_score"] <= 1 + 1e-10).all()


def test_compute_metric_independence_l2_sorted_by_score(df_metrics):
    """Result should be sorted by ind_score descending."""
    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    df_ind = compute_metric_independence_l2(score_matrix, metrics)
    if len(df_ind) > 1:
        assert (
            df_ind["ind_score"].iloc[:-1].values >= df_ind["ind_score"].iloc[1:].values
        ).all()


def test_compute_metric_independence_l2_edge_case_too_few_obs():
    """With fewer than 3 observations, should return empty DataFrame."""
    score_matrix = np.array([[1.0, 2.0]])
    metrics = ["A", "B"]
    df_ind = compute_metric_independence_l2(score_matrix, metrics)
    assert len(df_ind) == 0
    assert list(df_ind.columns) == [
        "metric",
        "ind_score",
        "is_independent",
        "max_dcor",
        "max_mi",
        "ind_score_mi",
    ]


# ── Level 2: compute_metric_dissociability_l2 ────────────────────────


def test_compute_metric_dissociability_l2_correct_structure(df_metrics):
    """Result should have all required keys."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean", "SENS_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    required_keys = [
        "pair_table",
        "dissociability_rate",
        "dissimilarity",
    ]
    assert all(key in result for key in required_keys)


def test_compute_metric_dissociability_l2_pair_table_has_dissociable(df_metrics):
    """pair_table should contain dissociable and mi_below_median columns."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    df_pairs = result["pair_table"]
    assert "dissociable" in df_pairs.columns
    assert "mi_below_median" in df_pairs.columns


def test_compute_metric_dissociability_l2_rate_in_range(df_metrics):
    """dissociability_rate should be between 0 and 1 (or NaN)."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    rate = result["dissociability_rate"]
    if not np.isnan(rate):
        assert 0 <= rate <= 1


def test_compute_metric_dissociability_l2_dissimilarity_structure(df_metrics):
    """dissimilarity DataFrame should have metric and dissimilarity_score columns."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    df_dissim = result["dissimilarity"]
    assert list(df_dissim.columns) == ["metric", "dissimilarity_score"]
    assert len(df_dissim) == len(metrics)


def test_compute_metric_dissociability_l2_dissimilarity_range(df_metrics):
    """dissimilarity_score should be between 0 and 1 (or NaN)."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    df_dissim = result["dissimilarity"]
    for score in df_dissim["dissimilarity_score"]:
        if not np.isnan(score):
            assert 0 <= score <= 1


def test_compute_metric_dissociability_l2_tau_dis_parameter(df_metrics):
    """Different tau_dis values should affect dissociability_rate."""
    from idc.axioms import compute_metric_dissociability_l2

    metrics = ["AOPC_mean", "INFD_mean", "COMP_mean"]
    score_matrix, _ = build_metric_score_matrix(df_metrics, metrics)
    result_low = compute_metric_dissociability_l2(score_matrix, metrics, tau_dis=0.3)
    result_high = compute_metric_dissociability_l2(score_matrix, metrics, tau_dis=0.8)
    rate_low = result_low["dissociability_rate"]
    rate_high = result_high["dissociability_rate"]
    # With lower tau_dis, more pairs should be dissociable (if not NaN)
    if not np.isnan(rate_low) and not np.isnan(rate_high):
        assert rate_low >= rate_high


def test_compute_metric_dissociability_l2_edge_case_too_few_obs():
    """With fewer than 3 observations, should return empty structures."""
    from idc.axioms import compute_metric_dissociability_l2

    score_matrix = np.array([[1.0, 2.0]])
    metrics = ["A", "B"]
    result = compute_metric_dissociability_l2(score_matrix, metrics)
    assert len(result["pair_table"]) == 0
    assert np.isnan(result["dissociability_rate"])
    assert len(result["dissimilarity"]) == 0


# ── Set-wise Dissociability (the requisite) ───────────────────────────


def test_setwise_dissociability_columns():
    """Result has the expected columns, one row per metric."""
    rng = np.random.default_rng(0)
    score_matrix = rng.normal(size=(50, 3))
    df = compute_setwise_dissociability(score_matrix, ["A", "B", "C"])
    assert list(df.columns) == [
        "metric",
        "dis_score",
        "is_dissociable",
        "dcor_with_rest",
    ]
    assert len(df) == 3


def test_setwise_dissociability_duplicate_not_dissociable():
    """A metric duplicating another is reconstructible from the set -> low dis_score."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=80)
    b = rng.normal(size=80)
    score_matrix = np.column_stack([a, b, a.copy()])  # col 2 == col 0
    df = compute_setwise_dissociability(
        score_matrix, ["A", "B", "A_copy"], tau_dis=0.5
    ).set_index("metric")
    assert not df.loc["A_copy", "is_dissociable"]
    assert df.loc["A_copy", "dis_score"] < 0.5


def test_setwise_dissociability_independent_are_dissociable():
    """Mutually independent columns are all set-wise dissociable."""
    rng = np.random.default_rng(2)
    score_matrix = rng.normal(size=(200, 3))
    df = compute_setwise_dissociability(score_matrix, ["A", "B", "C"], tau_dis=0.5)
    assert df["is_dissociable"].all()


def test_setwise_dissociability_edge_case_too_few_obs():
    """Fewer than 3 observations -> empty DataFrame with correct columns."""
    df = compute_setwise_dissociability(np.array([[1.0, 2.0]]), ["A", "B"])
    assert len(df) == 0
    assert list(df.columns) == [
        "metric",
        "dis_score",
        "is_dissociable",
        "dcor_with_rest",
    ]


def test_independence_and_dissociability_diverge():
    """
    The key I != D claim: a metric can be pairwise-independent (no single twin)
    yet set-wise non-dissociable (reconstructible from the *joint* of others).

    c = (a + b) mod 1 is marginally independent of a and of b individually, but
    (a, b) jointly determine it. So c is pairwise-independent like a genuinely
    independent reference d, yet markedly less set-wise dissociable than d.
    """
    rng = np.random.default_rng(3)
    n = 400
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = (a + b) % 1.0
    d = rng.uniform(0, 1, n)  # genuinely independent reference
    score_matrix = np.column_stack([a, b, c, d])
    metrics = ["A", "B", "C", "D"]

    ind = compute_metric_independence_l2(score_matrix, metrics).set_index("metric")
    dis = compute_setwise_dissociability(score_matrix, metrics).set_index("metric")

    # C looks independent pairwise (no single twin) ...
    assert ind.loc["C", "ind_score"] > 0.5
    # ... but is reconstructible from A and B jointly, so it is less set-wise
    # dissociable than the genuinely independent D. Independence != Dissociability.
    assert dis.loc["C", "dis_score"] < dis.loc["D", "dis_score"]
