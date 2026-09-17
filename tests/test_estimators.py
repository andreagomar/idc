# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for the redundancy estimators behind Independence and Dissociability:
bias-corrected dCor, predictive reconstructibility, and the bilateral
(irreducibility + sufficiency) evaluation of a suite.
"""

import numpy as np
import pandas as pd
import pytest

from idc.axioms import (
    bilateral_dissociability,
    build_metric_score_matrix,
    evaluate_suite,
    greedy_minimal_suite,
    metric_is_informative,
    pairwise_dcor,
    predictive_redundancy,
)
from idc.config import TH

# ── pairwise_dcor ─────────────────────────────────────────────────────


def test_pairwise_dcor_both_estimators_in_unit_range():
    """Both estimators must return a correlation-like value in [0, 1]."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(size=40)
    for unbiased in (False, True):
        assert 0.0 <= pairwise_dcor(x, y, unbiased=unbiased) <= 1.0


def test_pairwise_dcor_detects_exact_dependence():
    """An affine relationship is dCor = 1 under either estimator."""
    x = np.linspace(-3, 3, 40)
    assert pairwise_dcor(x, 2 * x + 1) == pytest.approx(1.0, abs=1e-6)
    assert pairwise_dcor(x, 2 * x + 1, unbiased=True) == pytest.approx(1.0, abs=1e-2)


def test_unbiased_dcor_is_lower_under_independence_at_small_n():
    """
    The V-statistic is positively biased at small n; the U-statistic corrects it.
    This is why a fixed threshold on the biased estimator sits near the noise
    floor for the sample sizes used in the case study.
    """
    rng = np.random.default_rng(11)
    biased, unbiased = [], []
    for _ in range(60):
        x, y = rng.normal(size=15), rng.normal(size=15)
        biased.append(pairwise_dcor(x, y))
        unbiased.append(pairwise_dcor(x, y, unbiased=True))
    assert np.mean(biased) > 0.30
    assert np.mean(unbiased) < np.mean(biased) / 2


# ── predictive_redundancy ─────────────────────────────────────────────


def test_predictive_redundancy_empty_set_is_zero():
    """Nothing to reconstruct from means no redundancy."""
    rng = np.random.default_rng(0)
    col = rng.normal(size=30)
    assert predictive_redundancy(col, np.empty((30, 0))) == 0.0


def test_predictive_redundancy_high_for_reconstructible_metric():
    """A metric that is a function of the others is nearly fully redundant."""
    rng = np.random.default_rng(1)
    rest = rng.normal(size=(80, 2))
    col = rest[:, 0] + rest[:, 1]
    assert predictive_redundancy(col, rest, n_estimators=50) > 0.8


def test_predictive_redundancy_zero_for_independent_metric():
    """An unrelated metric cannot be predicted; negative R^2 clips to zero."""
    rng = np.random.default_rng(2)
    rest = rng.normal(size=(60, 3))
    col = rng.normal(size=60)
    assert predictive_redundancy(col, rest, n_estimators=50) == pytest.approx(
        0.0, abs=0.05
    )


def test_predictive_redundancy_catches_synergy_that_pairwise_dcor_misses():
    """
    The witness for Independence and Dissociability being logically independent:
    an XOR-structured metric that is pairwise independent of every other one,
    yet determined by their joint. Pairwise dCor sees nothing; the predictive
    criterion recovers it. This is the case that pairwise Dissociability, as a
    definition, cannot express.
    """
    rng = np.random.default_rng(3)
    a = rng.normal(size=120)
    b = rng.normal(size=120)
    synergistic = np.sign(a) * np.sign(b)

    assert pairwise_dcor(synergistic, a, unbiased=True) == pytest.approx(0.0, abs=0.1)
    assert pairwise_dcor(synergistic, b, unbiased=True) == pytest.approx(0.0, abs=0.1)
    assert (
        predictive_redundancy(synergistic, np.column_stack([a, b]), n_estimators=50)
        > 0.7
    )


def test_predictive_redundancy_switches_off_loo_for_large_samples():
    """
    LOO costs one model fit per observation, so it is used only in this
    framework's small-n regime. Both CV modes must agree on an easy signal.
    """
    rng = np.random.default_rng(7)
    rest = rng.normal(size=(200, 2))
    col = rest[:, 0] + rest[:, 1]

    kfold = predictive_redundancy(col, rest, n_estimators=50)
    forced_loo = predictive_redundancy(col, rest, n_estimators=50, loo_max_n=10_000)
    assert kfold > 0.8
    assert forced_loo == pytest.approx(kfold, abs=0.1)


def test_predictive_redundancy_is_not_diluted_by_irrelevant_columns():
    """
    The defect that motivates replacing set-wise dCor: appending columns
    unrelated to the target must not lower the measured redundancy.
    """
    rng = np.random.default_rng(4)
    signal = rng.normal(size=(80, 1))
    col = signal[:, 0] * 2.0
    noise = rng.normal(size=(80, 5))

    tight = predictive_redundancy(col, signal, n_estimators=50)
    padded = predictive_redundancy(col, np.hstack([signal, noise]), n_estimators=50)
    assert padded > tight - 0.15


# ── bilateral_dissociability ──────────────────────────────────────────


@pytest.fixture
def bilateral_matrix():
    """Pool where GINI duplicates COMP and LIPS is independent of both."""
    rng = np.random.default_rng(5)
    comp = rng.normal(size=40)
    matrix = np.column_stack([comp, comp * 1.5, rng.normal(size=40)])
    return matrix, ["COMP_mean", "GINI_mean", "LIPS_mean"]


def test_bilateral_splits_suite_from_discarded(bilateral_matrix):
    """Every pooled metric is labelled by which side of the partition it is on."""
    matrix, names = bilateral_matrix
    out = bilateral_dissociability(
        matrix, names, {"COMP_mean", "LIPS_mean"}, n_estimators=50
    )
    sides = dict(zip(out["metric"], out["side"]))
    assert sides == {
        "COMP_mean": "in_suite",
        "LIPS_mean": "in_suite",
        "GINI_mean": "discarded",
    }
    assert list(out["side"])[:2] == ["in_suite", "in_suite"]


def test_bilateral_discarded_duplicate_passes_sufficiency(bilateral_matrix):
    """A discarded metric the suite reconstructs is a safe drop."""
    matrix, names = bilateral_matrix
    out = bilateral_dissociability(
        matrix, names, {"COMP_mean", "LIPS_mean"}, n_estimators=50
    )
    gini = out[out["metric"] == "GINI_mean"].iloc[0]
    assert gini["rho"] > 0.5
    assert bool(gini["passes"])


def test_bilateral_suite_members_pass_when_irreducible(bilateral_matrix):
    """Suite members that the rest of the suite cannot predict are irreducible."""
    matrix, names = bilateral_matrix
    out = bilateral_dissociability(
        matrix, names, {"COMP_mean", "LIPS_mean"}, n_estimators=50
    )
    members = out[out["side"] == "in_suite"]
    assert (members["rho"] < 0.5).all()
    assert members["passes"].all()


def test_bilateral_thresholds_apply_in_opposite_directions(bilateral_matrix):
    """in_suite passes below tau; discarded passes above it."""
    matrix, names = bilateral_matrix
    out = bilateral_dissociability(
        matrix, names, {"COMP_mean", "LIPS_mean"}, tau=0.99, n_estimators=50
    )
    flags = dict(zip(out["metric"], out["passes"]))
    assert flags["COMP_mean"] and flags["LIPS_mean"]
    assert not flags["GINI_mean"]


def test_bilateral_empty_when_suite_has_no_pooled_metric(bilateral_matrix):
    """A suite disjoint from the pool leaves nothing to compare against."""
    matrix, names = bilateral_matrix
    assert bilateral_dissociability(matrix, names, {"OTHER_mean"}).empty


# ── redundancy_fn plumbing ────────────────────────────────────────────


@pytest.fixture
def greedy_inputs():
    rng = np.random.default_rng(6)
    names = ["COMP_mean", "GINI_mean", "LIPS_mean"]
    score_cols = {n.replace("_mean", ""): rng.normal(size=40) for n in names}
    df_ind = pd.DataFrame({"metric": names, "Ind_score": [0.4, 0.3, 0.2]})
    props = {"COMP_mean": {"FAITH"}, "GINI_mean": {"PARS"}, "LIPS_mean": {"ROB"}}
    return df_ind, score_cols, names, props


def test_greedy_accepts_custom_redundancy_estimator(greedy_inputs):
    """A custom estimator must reach the soft term and change the trace."""
    df_ind, score_cols, names, props = greedy_inputs
    kwargs = dict(metric_to_props=props, verbose=False)
    _, _, _, base = greedy_minimal_suite(
        df_ind, score_cols, {"FAITH", "PARS", "ROB"}, names, **kwargs
    )
    _, _, _, forced = greedy_minimal_suite(
        df_ind,
        score_cols,
        {"FAITH", "PARS", "ROB"},
        names,
        redundancy_fn=lambda col, rest: 1.0,
        **kwargs,
    )
    assert [s["mean_dis_with_S"] for s in forced][1:] == [0.0, 0.0]
    assert [s["mean_dis_with_S"] for s in base] != [
        s["mean_dis_with_S"] for s in forced
    ]


def test_evaluate_suite_accepts_custom_redundancy_estimator(greedy_inputs):
    """Dis_rate must follow the estimator it is given."""
    df_ind, score_cols, names, _ = greedy_inputs
    suite = set(names)
    assert evaluate_suite(
        suite, df_ind, score_cols, redundancy_fn=lambda col, rest: 0.0
    )["Dis_rate"] == pytest.approx(1.0)
    assert evaluate_suite(
        suite, df_ind, score_cols, redundancy_fn=lambda col, rest: 1.0
    )["Dis_rate"] == pytest.approx(0.0)


def test_evaluate_suite_reports_dis_mean_alongside_the_rate(greedy_inputs):
    """
    Dis_rate saturates when the whole distribution sits on one side of tau; the
    ungated mean is what still carries variation there.
    """
    df_ind, score_cols, names, _ = greedy_inputs
    ev = evaluate_suite(set(names), df_ind, score_cols, redundancy_fn=lambda c, r: 0.7)
    assert ev["Dis_rate"] == pytest.approx(0.0)  # 1 - 0.7 = 0.3, below tau = 0.5
    assert ev["Dis_mean"] == pytest.approx(0.3)  # the mean still reports it


def test_evaluate_suite_skips_unestimable_dissociability(greedy_inputs):
    """A non-finite score must not be silently counted as non-dissociable."""
    df_ind, score_cols, names, _ = greedy_inputs
    ev = evaluate_suite(
        set(names), df_ind, score_cols, redundancy_fn=lambda c, r: np.nan
    )
    assert ev["Dis_rate"] is None
    assert ev["Dis_mean"] is None


def test_greedy_warns_when_candidate_has_no_score_column(greedy_inputs):
    """Demotion by absence must be surfaced, not silent."""
    df_ind, score_cols, names, props = greedy_inputs
    props = {**props, "CA_mean": {"FAITH"}}
    with pytest.warns(UserWarning, match="no score column"):
        greedy_minimal_suite(
            df_ind,
            score_cols,
            {"FAITH", "PARS", "ROB"},
            names + ["CA_mean"],
            metric_to_props=props,
            verbose=False,
        )


# ── missing-data guards ───────────────────────────────────────────────


def _group(values):
    """COMP_mean is lower-better, so the RND entry is the worst value."""
    return pd.DataFrame(
        {"method": ["IG", "SG", "DL", "RND"], "COMP_mean": values, "D": "D1", "f": "f1"}
    )


def test_metric_never_computed_is_not_informative():
    """An all-NaN column carries no signal; NaN comparisons must not pass it."""
    ok, reason = metric_is_informative("COMP_mean", _group([np.nan] * 4), TH)
    assert not ok
    assert reason == "missing"


def test_metric_with_a_single_value_is_not_informative():
    """One real observation cannot evidence spread."""
    ok, reason = metric_is_informative(
        "COMP_mean", _group([0.5, np.nan, np.nan, 0.9]), TH
    )
    assert not ok
    assert reason == "missing"


def test_partially_observed_metric_still_evaluated():
    """Enough real values remain, so the usual spread check applies."""
    ok, reason = metric_is_informative("COMP_mean", _group([0.2, 0.5, np.nan, 0.9]), TH)
    assert ok
    assert reason == "ok"


def test_score_matrix_warns_and_drops_incomplete_rows():
    """Missing values must shrink n loudly, not turn the matrix into NaN."""
    df = pd.DataFrame(
        {
            "D": ["D1"] * 4,
            "f": ["f1"] * 4,
            "method": ["IG", "SG", "DL", "KS"],
            "AOPC_mean": [0.1, 0.2, 0.3, 0.4],
            "COMP_mean": [0.5, np.nan, 0.7, 0.8],
        }
    )
    with pytest.warns(UserWarning, match="dropped 1 of 4 rows"):
        matrix, names = build_metric_score_matrix(df, ["AOPC_mean", "COMP_mean"])
    assert matrix.shape == (3, 2)
    assert not np.isnan(matrix).any()
    assert names == ["AOPC_mean", "COMP_mean"]


def test_score_matrix_returns_only_present_metrics():
    """Column i of the matrix must correspond to metric_names[i]."""
    df = pd.DataFrame(
        {
            "D": ["D1"] * 3,
            "f": ["f1"] * 3,
            "method": ["IG", "SG", "DL"],
            "AOPC_mean": [0.1, 0.2, 0.3],
        }
    )
    matrix, names = build_metric_score_matrix(df, ["AOPC_mean", "ABSENT_mean"])
    assert names == ["AOPC_mean"]
    assert matrix.shape[1] == len(names)
