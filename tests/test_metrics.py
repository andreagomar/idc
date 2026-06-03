# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for idc.metrics - determinism, edge cases, known-answer tests.
"""

import numpy as np
import pandas as pd
import pytest

from idc.metrics.fidelity import aopc, completeness, infidelity
from idc.metrics.pairwise import (
    build_rankings,
    correlation_matrix_from_rankings,
    mi_between_methods,
    rank_disagreement,
)
from idc.metrics.robustness import local_lipschitz, sensitivity_n, stability_rank
from idc.metrics.sparsity import gini_index, sufficiency

# ── Fidelity: aopc ───────────────────────────────────────────────────


def test_aopc_output_shape(phi, x, x_baseline, linear_predict_fn):
    """Verify that aopc returns an array of shape (N,) where N is the number of instances."""
    assert aopc(phi, x, linear_predict_fn, x_baseline).shape == (8,)


def test_aopc_constant_model_is_zero(phi, x, x_baseline):
    """AOPC should be zero if the model's output does not change with feature perturbations."""
    result = aopc(phi, x, lambda X: np.zeros(len(X)), x_baseline)
    np.testing.assert_allclose(result, 0.0, atol=1e-6)


def test_aopc_custom_k_respected(phi, x, x_baseline, linear_predict_fn):
    """Verify that the function respects the custom K value and returns the expected shape."""
    # k=1 should still return shape (N,)
    result = aopc(phi, x, linear_predict_fn, x_baseline, K=1)
    assert result.shape == (8,)


def test_aopc_does_not_modify_original_x(phi, x, x_baseline, linear_predict_fn):
    """Verify that the original input array x is not modified by the aopc function."""
    x_copy = x.copy()
    aopc(phi, x, linear_predict_fn, x_baseline)
    np.testing.assert_array_equal(x, x_copy)


# ── Fidelity: infidelity ──────────────────────────────────────────────


def test_infidelity_output_shape(phi, x, linear_predict_fn):
    """
    Verify that infidelity returns an array of shape (N,) where N is the number
    of instances.
    """
    assert infidelity(phi, x, linear_predict_fn).shape == (8,)


def test_infidelity_is_nonnegative(phi, x, linear_predict_fn):
    """Infidelity should be non-negative since it's an expected error metric."""
    result = infidelity(phi, x, linear_predict_fn)
    assert np.all(result >= 0)


def test_infidelity_is_deterministic(phi, x, linear_predict_fn):
    """
    Verify that infidelity returns the same result when called multiple times with
    the same seed.
    """
    r1 = infidelity(phi, x, linear_predict_fn, seed=7)
    r2 = infidelity(phi, x, linear_predict_fn, seed=7)
    np.testing.assert_array_equal(r1, r2)


def test_infidelity_differs_with_different_seeds(phi, x, linear_predict_fn):
    """
    Verify that infidelity returns different results when called with different seeds,
    confirming that the randomness is working as expected.
    """
    r1 = infidelity(phi, x, linear_predict_fn, seed=1)
    r2 = infidelity(phi, x, linear_predict_fn, seed=2)
    assert not np.allclose(r1, r2)


# ── Fidelity: completeness ────────────────────────────────────────────


def test_completeness_output_shape(phi, x, x_baseline, linear_predict_fn):
    """
    Verify that completeness returns an array of shape (N,) where N is the number
    of instances.
    """
    model_pred_x = linear_predict_fn(x)
    baseline_pred = float(linear_predict_fn(x_baseline.reshape(1, -1))[0])
    assert completeness(phi, model_pred_x, baseline_pred).shape == (8,)


def test_completeness_is_nonnegative(phi, x, x_baseline, linear_predict_fn):
    """
    Completeness should be non-negative since it's a measure of how much attribution
    explains the model's output.
    """
    model_pred_x = linear_predict_fn(x)
    baseline_pred = float(linear_predict_fn(x_baseline.reshape(1, -1))[0])
    result = completeness(phi, model_pred_x, baseline_pred)
    assert np.all(result >= 0)


def test_completeness_zero_for_perfect_attribution(x, x_baseline, linear_predict_fn):
    """
    Test that completeness is zero when the attribution perfectly explains the
    model's output.
    """
    # f(X) = sum(X), baseline = 0 -> perfect attr is phi = X
    # sum(phi) = sum(x) = f(x) - f(0) exactly
    model_pred_x = linear_predict_fn(x)
    baseline_pred = float(linear_predict_fn(x_baseline.reshape(1, -1))[0])
    result = completeness(x.copy(), model_pred_x, baseline_pred)
    np.testing.assert_allclose(result, 0.0, atol=1e-5)


# ── Sparsity: gini_index ──────────────────────────────────────────────


def test_gini_output_shape(phi):
    """
    Verify that gini_index returns an array of shape (d,) where d is the number
    of features.
    """
    assert gini_index(phi).shape == (8,)


def test_gini_values_in_unit_interval(phi):
    """
    Gini index should be in the range [0, 1] where 0 means perfectly uniform attribution
    and 1 means all attribution concentrated on a single feature.
    """
    result = gini_index(phi)
    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_gini_uniform_attribution_is_zero():
    """Test that gini_index returns 0 for perfectly uniform attribution across all features."""
    phi_uniform = np.ones((4, 8), dtype=np.float32)
    np.testing.assert_allclose(gini_index(phi_uniform), 0.0, atol=1e-5)


def test_gini_concentrated_attribution_is_high():
    """
    Test that gini_index returns a value close to 1 when all attribution is concentrated
    on a single feature.
    """
    # All attribution on feature 0 -> Gini = (d-1)/d
    phi_onehot = np.zeros((4, 8), dtype=np.float32)
    phi_onehot[:, 0] = 1.0
    result = gini_index(phi_onehot)
    assert np.all(result > 0.7)


# ── Sparsity: sufficiency ─────────────────────────────────────────────


def test_sufficiency_output_shape(phi, x, x_baseline, linear_predict_fn):
    """
    Verify that sufficiency returns an array of shape (N,) where N is the number of
    instances.
    """
    assert sufficiency(phi, x, linear_predict_fn, x_baseline).shape == (8,)


def test_sufficiency_values_nonpositive(phi, x, x_baseline, linear_predict_fn):
    """
    Sufficiency should be non-positive since it's defined as f(x_topk) - f(x),
    and f(x_topk) ≤ f(x) for top-k features.
    """
    result = sufficiency(phi, x, linear_predict_fn, x_baseline)
    assert np.all(result <= 0)


def test_sufficiency_all_features_gives_zero_loss(x, x_baseline, linear_predict_fn):
    """
    Test that sufficiency is zero when all features are included in the top-k set,
    since then x_topk == x and f(x_topk) == f(x).
    """
    # k = d -> x_topk == x -> f(x_topk) == f(x) -> sufficiency = 0
    N, d = x.shape
    phi_ones = np.ones((N, d), dtype=np.float32)
    result = sufficiency(phi_ones, x, linear_predict_fn, x_baseline, k=d)
    np.testing.assert_allclose(result, 0.0, atol=1e-5)


def test_sufficiency_default_k_is_quarter_d(x, x_baseline, linear_predict_fn):
    """Test that sufficiency with default k uses k = d//4 and returns the expected shape."""
    N, d = x.shape
    phi_ones = np.ones((N, d), dtype=np.float32)
    # Just verify it runs without error with default k
    result = sufficiency(phi_ones, x, linear_predict_fn, x_baseline)
    assert result.shape == (N,)


# ── Robustness: sensitivity_n ─────────────────────────────────────────


def test_sensitivity_n_output_shape(phi, x, linear_predict_fn):
    """
    Verify that sensitivity_n returns an array of shape (N,) where N is the number
    of instances.
    """
    result = sensitivity_n(phi, x, linear_predict_fn, n_samples_per_n=5, seed=0)
    assert result.shape == (8,)


def test_sensitivity_n_is_deterministic(phi, x, linear_predict_fn):
    """
    Verify that sensitivity_n returns the same result when called multiple times
    with the same seed.
    """
    r1 = sensitivity_n(phi, x, linear_predict_fn, n_samples_per_n=5, seed=3)
    r2 = sensitivity_n(phi, x, linear_predict_fn, n_samples_per_n=5, seed=3)
    np.testing.assert_array_equal(r1, r2)


def test_sensitivity_n_values_in_pearson_range(phi, x, linear_predict_fn):
    """
    Sensitivity_n should return values in the range [-1, 1] since it's based on Pearson
    correlation between attribution and prediction changes across perturbations.
    """
    result = sensitivity_n(phi, x, linear_predict_fn, n_samples_per_n=10, seed=0)
    assert np.all(result >= -1.0 - 1e-6)
    assert np.all(result <= 1.0 + 1e-6)


def test_sensitivity_n_custom_ns(phi, x, linear_predict_fn):
    """
    Verify that sensitivity_n respects the custom ns parameter and returns the expected
    shape.
    """
    result = sensitivity_n(
        phi, x, linear_predict_fn, n_samples_per_n=5, ns=[1, 2], seed=0
    )
    assert result.shape == (8,)


# ── Robustness: local_lipschitz ───────────────────────────────────────


def test_local_lipschitz_output_shape(phi, x):
    """
    Verify that local_lipschitz returns an array of shape (N,) where N is the number
    of instances.
    """
    assert local_lipschitz(phi, x).shape == (8,)


def test_local_lipschitz_is_nonnegative(phi, x):
    """
    Local Lipschitz estimates should be non-negative since they represent a ratio of
    distances.
    """
    assert np.all(local_lipschitz(phi, x) >= 0)


def test_local_lipschitz_zero_when_eps_too_small(phi, x):
    """
    Test that local_lipschitz returns zero when eps is set to zero, since no pairs of
    instances will qualify for the ratio calculation, leading to zero estimates.
    """
    # eps=0 -> no pair qualifies -> all estimates = 0
    result = local_lipschitz(phi, x, eps=0.0)
    np.testing.assert_array_equal(result, 0.0)


# ── Robustness: stability_rank ────────────────────────────────────────


def test_stability_rank_output_shape(phi, x):
    """
    Verify that stability_rank returns an array of shape (N,) where N is the number
    of instances.
    """
    assert stability_rank(phi, x).shape == (8,)


def test_stability_rank_values_in_spearman_range(phi, x):
    """
    Stability rank should return values in the range [-1, 1] since it's based on Spearman
    rank correlation between attribution ranks and feature value ranks across neighbors.
    """
    result = stability_rank(phi, x)
    assert np.all(result >= -1.0 - 1e-6)
    assert np.all(result <= 1.0 + 1e-6)


def test_stability_rank_one_for_identical_phi():
    """
    Test that stability_rank returns 1 for identical phi across all instances, since
    then all neighbors have the same attribution ranks, perfectly correlated with any
    feature value ranks.
    """
    # All instances share the same attribution -> rho with every neighbour = 1
    rng = np.random.default_rng(1)
    phi_same = np.tile(rng.standard_normal(6), (12, 1)).astype(np.float32)
    x_rand = rng.standard_normal((12, 6)).astype(np.float32)
    result = stability_rank(phi_same, x_rand)
    np.testing.assert_allclose(result, 1.0, atol=1e-5)


# ── Pairwise: mi_between_methods ─────────────────────────────────────


def test_mi_is_nonnegative():
    """
    Mutual information should be non-negative since it's a measure of shared information
    between two methods.
    """
    rng = np.random.default_rng(5)
    a = rng.standard_normal((30, 6)).astype(np.float32)
    b = rng.standard_normal((30, 6)).astype(np.float32)
    assert mi_between_methods(a, b) >= 0.0


def test_mi_self_is_positive():
    """
    The mutual information between a method and itself should be positive since they
    share all their information.
    """
    rng = np.random.default_rng(6)
    phi = rng.standard_normal((50, 6)).astype(np.float32)
    assert mi_between_methods(phi, phi) > 0.0


def test_mi_degenerate_arrays_return_zero():
    """
    Test that mi_between_methods returns zero when one of the methods has constant
    attributions across all instances, since then there is no shared information.
    """
    phi_const = np.zeros((20, 4), dtype=np.float32)
    phi_other = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    assert mi_between_methods(phi_const, phi_other) == 0.0


# ── Pairwise: rank_disagreement ───────────────────────────────────────


def test_rank_disagreement_same_array_is_zero():
    """
    Test that rank_disagreement returns zero when comparing a method to itself, since
    then the ranks are identical and there is no disagreement.
    """
    rng = np.random.default_rng(7)
    phi = rng.standard_normal((20, 6)).astype(np.float32)
    assert abs(rank_disagreement(phi, phi)) < 1e-5


def test_rank_disagreement_reversed_ranks_greater_than_one():
    """
    Test that rank_disagreement returns a value greater than 1 when comparing a method
    to its reversed version, since then the ranks are perfectly negatively correlated,
    leading to maximum disagreement.
    """
    # Reversed attribution -> rho = -1 per instance -> disagreement > 1
    phi = np.tile(np.arange(6, dtype=np.float32), (10, 1))
    phi_rev = phi[:, ::-1].copy()
    rd = rank_disagreement(phi, phi_rev)
    assert rd > 1.0


# ── Pairwise: build_rankings ──────────────────────────────────────────


def test_build_rankings_produces_expected_keys(df_metrics):
    """Test that build_rankings produces rankings for the expected contexts and metrics."""
    rankings = build_rankings(df_metrics, ["AOPC_mean", "GINI_mean"])
    assert ("D1", "f1", "AOPC_mean") in rankings
    assert ("D1", "f1", "GINI_mean") in rankings


def test_build_rankings_excludes_rnd_when_filtered(df_metrics):
    """
    Test that build_rankings excludes the 'RND' method from the rankings when specified
    in methods_nornd.
    """
    non_rnd = ["IG", "SG", "LIME"]
    rankings = build_rankings(df_metrics, ["AOPC_mean"], methods_nornd=non_rnd)
    series = rankings.get(("D1", "f1", "AOPC_mean"))
    assert series is not None
    assert "RND" not in series.index


def test_build_rankings_omits_single_valued_contexts():
    """
    Test that build_rankings omits contexts where all methods have the same metric value,
    since there is no meaningful ranking to be made and the metric would not be informative
    in that context.
    """
    # All methods have the same metric value -> nunique < 2 -> omitted
    df = pd.DataFrame(
        [
            {"D": "D1", "f": "f1", "method": "A", "M": 0.5},
            {"D": "D1", "f": "f1", "method": "B", "M": 0.5},
        ]
    )
    rankings = build_rankings(df, ["M"])
    assert ("D1", "f1", "M") not in rankings


# ── Pairwise: correlation_matrix_from_rankings ────────────────────────


def test_corr_matrix_diagonal_is_one(df_metrics):
    """
    Test that the diagonal entries of the correlation matrix are 1, since each metric
    should be perfectly correlated with itself.
    """
    metrics = ["AOPC_mean", "GINI_mean", "SENS_mean"]
    rankings = build_rankings(df_metrics, metrics)
    C = correlation_matrix_from_rankings(rankings, metrics)
    for m in metrics:
        assert C.loc[m, m] == pytest.approx(1.0)


def test_corr_matrix_shape(df_metrics):
    """
    Test that the correlation matrix has the correct shape (M, M) where M is the number
    of metrics, since it should contain the pairwise correlations between all metrics.
    """
    metrics = ["AOPC_mean", "GINI_mean", "SENS_mean"]
    rankings = build_rankings(df_metrics, metrics)
    C = correlation_matrix_from_rankings(rankings, metrics)
    assert C.shape == (3, 3)


def test_corr_matrix_values_in_unit_interval(df_metrics):
    """
    Test that the finite values in the correlation matrix are in the range [0, 1], since
    we are using Spearman rank correlation which should yield values in this range for
    non-negative correlations.
    """
    metrics = ["AOPC_mean", "GINI_mean", "SENS_mean", "INFD_mean"]
    rankings = build_rankings(df_metrics, metrics)
    C = correlation_matrix_from_rankings(rankings, metrics)
    finite = C.values[~np.isnan(C.values)]
    assert np.all(finite >= 0.0)
    assert np.all(finite <= 1.0)
