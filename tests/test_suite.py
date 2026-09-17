# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for idc.axioms - greedy_minimal_suite convergence and suite scoring.
"""

import numpy as np
import pandas as pd
import pytest

from idc.axioms.coverage import coverage, coverage_score
from idc.axioms.greedy import evaluate_suite, greedy_minimal_suite
from idc.config import METRIC_TO_PROPS, PROPERTIES_MEASURED

# ── Helpers ───────────────────────────────────────────────────────────


def _ind_df(overrides: dict | None = None):
    """df_ind with Ind_score=0.5 for every metric; overrides applied on top."""
    rows = {m: 0.5 for m in METRIC_TO_PROPS}
    if overrides:
        rows.update(overrides)
    return pd.DataFrame({"metric": list(rows), "Ind_score": list(rows.values())})


def _no_scores() -> dict:
    """Empty score_cols dict (no dissociability signal)."""
    return {}


def _cols(**named) -> dict:
    """Build a score_cols dict from keyword arrays, e.g. _cols(AOPC=[...], SENS=[...])."""
    return {k: np.asarray(v, dtype=float) for k, v in named.items()}


# ── coverage ──────────────────────────────────────────────────────────


def test_coverage_empty_suite_returns_empty_set():
    """A suite with no metrics should cover no properties."""
    assert coverage(set(), METRIC_TO_PROPS) == set()


def test_coverage_single_metric_returns_its_properties():
    """Coverage of a suite with one metric should be the properties of that metric."""
    props = coverage({"AOPC_mean"}, METRIC_TO_PROPS)
    assert props == METRIC_TO_PROPS["AOPC_mean"]


def test_coverage_multiple_metrics_returns_union():
    """Coverage of a suite with multiple metrics should be the union of their properties."""
    props = coverage({"AOPC_mean", "SENS_mean"}, METRIC_TO_PROPS)
    assert props >= METRIC_TO_PROPS["AOPC_mean"] | METRIC_TO_PROPS["SENS_mean"]


def test_coverage_unknown_metric_ignored():
    """Coverage of a suite with an unknown metric should ignore it and not fail."""
    props = coverage({"NOT_A_METRIC"}, METRIC_TO_PROPS)
    assert props == set()


# ── coverage_score ────────────────────────────────────────────────────


def test_coverage_score_full_suite_is_one():
    """Coverage score of a suite that covers all target properties should be 1.0."""
    suite = set(METRIC_TO_PROPS.keys())
    assert coverage_score(suite, METRIC_TO_PROPS, PROPERTIES_MEASURED) == pytest.approx(
        1.0
    )


def test_coverage_score_empty_suite_is_zero():
    """Coverage score of a suite that covers no properties should be 0.0, even if there are target properties."""
    assert coverage_score(set(), METRIC_TO_PROPS, PROPERTIES_MEASURED) == pytest.approx(
        0.0
    )


def test_coverage_score_empty_target_is_zero():
    """Coverage score of any suite should be 0.0 if there are no target properties, even if the suite has metrics."""
    assert coverage_score({"AOPC_mean"}, METRIC_TO_PROPS, set()) == pytest.approx(0.0)


def test_coverage_score_is_in_unit_interval():
    """Coverage score of any suite should be between 0.0 and 1.0 inclusive."""
    score = coverage_score(
        {"AOPC_mean", "SENS_mean"}, METRIC_TO_PROPS, PROPERTIES_MEASURED
    )
    assert 0.0 <= score <= 1.0


# ── evaluate_suite ────────────────────────────────────────────────────


def test_evaluate_suite_empty_suite():
    """An empty suite should have size 0, Ind_mean 0.0, and Dis_rate None (undefined)."""
    result = evaluate_suite(set(), _ind_df(), _no_scores())
    assert result["size"] == 0
    assert result["Ind_mean"] == pytest.approx(0.0)
    assert result["Dis_rate"] is None


def test_evaluate_suite_single_metric_dis_rate_is_none():
    """
    With only one metric, there are no pairs to evaluate for dissociability, so
    Dis_rate should be None.
    """
    df_ind = pd.DataFrame({"metric": ["AOPC_mean"], "Ind_score": [0.7]})
    result = evaluate_suite({"AOPC_mean"}, df_ind, _no_scores())
    assert result["size"] == 1
    assert result["Dis_rate"] is None
    assert result["Ind_mean"] == pytest.approx(0.7)


def test_evaluate_suite_two_dissociable_metrics():
    """
    Two (near-)independent columns are set-wise dissociable, so every suite member
    passes and Dis_rate should be 1.0.
    """
    rng = np.random.default_rng(0)
    df_ind = pd.DataFrame(
        {"metric": ["AOPC_mean", "SENS_mean"], "Ind_score": [0.6, 0.4]}
    )
    cols = _cols(AOPC=rng.normal(size=200), SENS=rng.normal(size=200))
    result = evaluate_suite({"AOPC_mean", "SENS_mean"}, df_ind, cols, tau_dis=0.5)
    assert result["Dis_rate"] == pytest.approx(1.0)
    assert result["Ind_mean"] == pytest.approx(0.5)


def test_evaluate_suite_two_non_dissociable_metrics():
    """
    Two identical columns have dCor = 1, so neither member is dissociable and
    Dis_rate should be 0.0.
    """
    df_ind = pd.DataFrame(
        {"metric": ["AOPC_mean", "SENS_mean"], "Ind_score": [0.6, 0.4]}
    )
    base = np.linspace(0.0, 1.0, 50)
    cols = _cols(AOPC=base, SENS=base.copy())
    result = evaluate_suite({"AOPC_mean", "SENS_mean"}, df_ind, cols, tau_dis=0.5)
    assert result["Dis_rate"] == pytest.approx(0.0)


def test_evaluate_suite_metrics_string_uses_short_names():
    """
    Metrics in df_ind should be matched to suite metrics by their short names (without
    '_mean').
    """
    df_ind = pd.DataFrame(
        {"metric": ["AOPC_mean", "GINI_mean"], "Ind_score": [0.5, 0.5]}
    )
    result = evaluate_suite({"AOPC_mean", "GINI_mean"}, df_ind, _no_scores())
    # short names (no '_mean') should appear
    metrics = result["metrics"]
    assert isinstance(metrics, str)
    assert "AOPC" in metrics
    assert "GINI" in metrics
    assert "_mean" not in metrics


def test_evaluate_suite_unknown_metric_ind_defaults_to_zero():
    """
    If a metric in the suite is not found in df_ind, its Ind_score should default to 0.0
    for the purpose of calculating Ind_mean, but it should not cause an error or be
    included in the metrics list.
    """
    df_ind = pd.DataFrame({"metric": ["AOPC_mean"], "Ind_score": [0.8]})
    result = evaluate_suite({"NOT_IN_IND"}, df_ind, _no_scores())
    assert result["Ind_mean"] == pytest.approx(0.0)


# ── greedy_minimal_suite ──────────────────────────────────────────────


def test_greedy_covers_all_target_props():
    """
    A greedy suite should cover all target properties if possible, even if the suite is
    not minimal.
    """
    target = {"FAITH", "ROB"}
    _, covered, gaps, _ = greedy_minimal_suite(
        _ind_df(),
        _no_scores(),
        target,
        list(METRIC_TO_PROPS.keys()),
        verbose=False,
    )
    assert gaps == set()
    assert target.issubset(covered)


def test_greedy_trace_length_matches_suite_size():
    """The trace of the greedy algorithm should have one entry per metric added to the suite."""
    target = {"FAITH", "PARS"}
    suite, _, _, trace = greedy_minimal_suite(
        _ind_df(),
        _no_scores(),
        target,
        list(METRIC_TO_PROPS.keys()),
        verbose=False,
    )
    assert len(trace) == len(suite)


def test_greedy_empty_pool_leaves_all_gaps():
    """
    With an empty pool, the greedy algorithm should not be able to cover any properties,
    so all target properties should remain in gaps.
    """
    suite, _, gaps, _ = greedy_minimal_suite(
        _ind_df(),
        _no_scores(),
        target_props={"FAITH"},
        healthy_pool=[],
        verbose=False,
    )
    assert "FAITH" in gaps
    assert suite == set()


def test_greedy_unreachable_property_stays_in_gaps():
    """
    If a target property cannot be covered by any metric in the pool, it should remain in
    gaps even if the greedy algorithm runs to completion.
    """
    # 'FA' is in PROPERTIES_OPEN - no metric maps to it
    _, _, gaps, _ = greedy_minimal_suite(
        _ind_df(),
        _no_scores(),
        target_props={"FAITH", "FA"},
        healthy_pool=["AOPC_mean"],
        verbose=False,
    )
    assert "FA" in gaps


def test_greedy_is_deterministic():
    """
    Running the greedy algorithm multiple times with the same inputs should yield the same
    suite.
    """
    target = {"FAITH", "ROB", "PARS"}
    pool = list(METRIC_TO_PROPS.keys())
    s1, _, _, _ = greedy_minimal_suite(
        _ind_df(), _no_scores(), target, pool, verbose=False
    )
    s2, _, _, _ = greedy_minimal_suite(
        _ind_df(), _no_scores(), target, pool, verbose=False
    )
    assert s1 == s2


def test_greedy_higher_ind_score_breaks_ties():
    """
    If two metrics cover the same properties, the one with the higher Ind_score should be
    chosen.
    """
    # AOPC_mean and INFD_mean both cover FAITH only; give INFD a higher Ind score
    overrides = {"AOPC_mean": 0.2, "INFD_mean": 0.9}
    suite, _, _, _ = greedy_minimal_suite(
        _ind_df(overrides),
        _no_scores(),
        target_props={"FAITH"},
        healthy_pool=["AOPC_mean", "INFD_mean"],
        lambda_D=0.0,
        lambda_I=1.0,
        verbose=False,
    )
    # With lambda_I=1 and no dissociability signal, INFD wins the tie
    assert "INFD_mean" in suite


def test_greedy_coverage_dominates_soft_terms():
    """
    Lexicographic selection: a metric covering 2 props (gain 2) is chosen before
    a metric covering 1 prop (gain 1), even when the gain-1 metric has a huge soft
    score. The old additive scoring would wrongly pick the gain-1 metric here.
    """
    df_ind = pd.DataFrame({"metric": ["M1", "M2"], "Ind_score": [1.0, 0.0]})
    mapping = {"M1": {"X"}, "M2": {"X", "Y"}}
    _, _, gaps, trace = greedy_minimal_suite(
        df_ind,
        _no_scores(),
        target_props={"X", "Y"},
        healthy_pool=["M1", "M2"],
        lambda_D=100.0,
        lambda_I=100.0,
        metric_to_props=mapping,
        verbose=False,
    )
    # M2 (gain 2) chosen first despite M1's huge Ind-driven soft score.
    assert trace[0]["metric"] == "M2"
    assert gaps == set()


def test_greedy_selected_metrics_are_subset_of_pool():
    """
    The greedy algorithm should only select metrics from the provided healthy pool, so
    the suite should be a subset of the pool.
    """
    pool = ["AOPC_mean", "GINI_mean"]
    suite, _, _, _ = greedy_minimal_suite(
        _ind_df(),
        _no_scores(),
        target_props={"FAITH", "PARS"},
        healthy_pool=pool,
        verbose=False,
    )
    assert suite.issubset(set(pool))
