# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Tests for idc.metrics.causality — CAA and DFS metrics."""

import numpy as np
import pytest

from idc.metrics.causality import counterfactual_attribution_agreement, decision_flip

# ── helpers ────────────────────────────────────────────────────────────


def _int_class_fn(batch: np.ndarray) -> np.ndarray:
    """Class 1 if first feature > 0.5, else 0. Returns np.intp (integer)."""
    return (np.asarray(batch)[:, 0] > 0.5).astype(np.intp)


def _float_class_fn(batch: np.ndarray) -> np.ndarray:
    """Returns the row-sum as float — must trigger TypeError in decision_flip."""
    return np.asarray(batch, dtype=np.float32).sum(axis=1)


# ── CAA: counterfactual_attribution_agreement ──────────────────────────


def test_caa_output_shape():
    """CAA returns an ndarray of shape (N,)."""
    rng = np.random.default_rng(0)
    N, M, d = 5, 20, 6
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X_sample = rng.standard_normal((N, d)).astype(np.float32)
    X_ref = rng.standard_normal((M, d)).astype(np.float32)
    pred_sample = np.zeros(N, dtype=int)
    pred_reference = np.ones(M, dtype=int)  # all opposite class
    scores = counterfactual_attribution_agreement(
        phi, X_sample, X_ref, pred_sample, pred_reference
    )
    assert scores.shape == (N,)


def test_caa_all_nan_when_no_opposite_class():
    """CAA is NaN for every instance when the reference pool has only one class."""
    rng = np.random.default_rng(1)
    N, M, d = 4, 10, 5
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X_sample = rng.standard_normal((N, d)).astype(np.float32)
    X_ref = rng.standard_normal((M, d)).astype(np.float32)
    pred_sample = np.ones(N, dtype=int)
    pred_reference = np.ones(M, dtype=int)  # same class as sample -> no opposite
    scores = counterfactual_attribution_agreement(
        phi, X_sample, X_ref, pred_sample, pred_reference
    )
    assert np.all(np.isnan(scores))


def test_caa_nan_when_counterfactual_identical():
    """CAA is NaN when the only opposite-class reference equals x_i (delta std = 0)."""
    d = 4
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    X_ref = x.copy()  # identical point, but labelled with a different class
    phi = np.ones((1, d), dtype=np.float32)
    pred_sample = np.array([0], dtype=int)
    pred_reference = np.array([1], dtype=int)
    scores = counterfactual_attribution_agreement(
        phi, x, X_ref, pred_sample, pred_reference
    )
    assert np.all(np.isnan(scores))


def test_caa_nan_when_attribution_constant():
    """CAA is NaN when the attribution vector is constant (std < 1e-10)."""
    d = 5
    X_sample = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    X_ref = np.array([[5.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # opposite class
    phi_const = np.ones((1, d), dtype=np.float32)  # std = 0
    pred_sample = np.array([0], dtype=int)
    pred_reference = np.array([1], dtype=int)
    scores = counterfactual_attribution_agreement(
        phi_const, X_sample, X_ref, pred_sample, pred_reference
    )
    assert np.all(np.isnan(scores))


def test_caa_values_in_spearman_range():
    """All non-NaN CAA scores are in [-1, 1]."""
    rng = np.random.default_rng(2)
    N, M, d = 10, 30, 8
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X_sample = rng.standard_normal((N, d)).astype(np.float32)
    X_ref = rng.standard_normal((M, d)).astype(np.float32)
    pred_sample = (rng.random(N) > 0.5).astype(int)
    pred_reference = (rng.random(M) > 0.5).astype(int)
    scores = counterfactual_attribution_agreement(
        phi, X_sample, X_ref, pred_sample, pred_reference
    )
    finite = scores[np.isfinite(scores)]
    if len(finite):
        assert np.all(finite >= -1.0 - 1e-6)
        assert np.all(finite <= 1.0 + 1e-6)


# ── DFS: decision_flip ─────────────────────────────────────────────────


def test_dfs_output_shape():
    """decision_flip returns an ndarray of shape (N,)."""
    rng = np.random.default_rng(3)
    N, d = 6, 8
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X = rng.standard_normal((N, d)).astype(np.float32)
    baseline = np.zeros(d, dtype=np.float32)
    scores = decision_flip(phi, X, _int_class_fn, baseline)
    assert scores.shape == (N,)


def test_dfs_values_in_unit_interval():
    """All DFS scores are in [0, 1]."""
    rng = np.random.default_rng(4)
    N, d = 8, 6
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X = rng.standard_normal((N, d)).astype(np.float32)
    baseline = np.zeros(d, dtype=np.float32)
    scores = decision_flip(phi, X, _int_class_fn, baseline)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_dfs_zero_when_no_flip():
    """DFS = 0 when the baseline keeps every instance in the same class as the original."""
    d, N = 5, 4
    # All instances: first feature = 1.0 > 0.5 -> class 1.
    # Baseline also 1.0 on all features -> masking any feature with 1.0 never changes class.
    X = np.ones((N, d), dtype=np.float32)
    phi = np.ones((N, d), dtype=np.float32)
    baseline = np.ones(d, dtype=np.float32)  # positive baseline keeps class 1
    scores = decision_flip(phi, X, _int_class_fn, baseline)
    np.testing.assert_array_equal(scores, 0.0)


def test_dfs_one_when_top_feature_triggers_immediate_flip():
    """
    DFS = 1.0 when the single most-important feature alone flips the decision (k_flip=1).

    Construction: feature 0 drives the class (X[0,0]=1.0 > 0.5 -> class 1).
    phi assigns highest weight to feature 0. Masking feature 0 with baseline=0.0
    gives X[0,0]=0.0 ≤ 0.5 -> class 0.  Score = (d - 1 + 1) / d = 1.0.
    """
    d = 4
    X = np.array([[1.0, 0.3, 0.3, 0.3]], dtype=np.float32)
    phi = np.array([[10.0, 1.0, 1.0, 1.0]], dtype=np.float32)  # feature 0 top-ranked
    baseline = np.zeros(d, dtype=np.float32)
    scores = decision_flip(phi, X, _int_class_fn, baseline)
    np.testing.assert_allclose(scores, [1.0], atol=1e-6)


def test_dfs_raises_typeerror_on_float_class_fn():
    """decision_flip raises TypeError when predict_class_fn returns floats, not integers."""
    rng = np.random.default_rng(5)
    phi = rng.standard_normal((3, 4)).astype(np.float32)
    X = rng.standard_normal((3, 4)).astype(np.float32)
    baseline = np.zeros(4, dtype=np.float32)
    with pytest.raises(TypeError, match="integer class labels"):
        decision_flip(phi, X, _float_class_fn, baseline)


def test_dfs_raises_valueerror_on_shape_mismatch():
    """decision_flip raises ValueError when phi and X have different feature dimensions."""
    phi = np.ones((3, 4), dtype=np.float32)
    X = np.ones((3, 5), dtype=np.float32)  # d differs
    baseline = np.zeros(5, dtype=np.float32)
    with pytest.raises(ValueError):
        decision_flip(phi, X, _int_class_fn, baseline)


def test_dfs_is_deterministic():
    """Two identical decision_flip calls return bit-for-bit identical results."""
    rng = np.random.default_rng(6)
    N, d = 5, 6
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X = rng.standard_normal((N, d)).astype(np.float32)
    baseline = np.zeros(d, dtype=np.float32)
    r1 = decision_flip(phi, X, _int_class_fn, baseline)
    r2 = decision_flip(phi, X, _int_class_fn, baseline)
    np.testing.assert_array_equal(r1, r2)


def test_dfs_max_features_limits_steps():
    """max_features caps the removal sequence; output is still a valid (N,) array in [0,1]."""
    rng = np.random.default_rng(7)
    N, d = 4, 8
    phi = rng.standard_normal((N, d)).astype(np.float32)
    X = rng.standard_normal((N, d)).astype(np.float32)
    baseline = np.zeros(d, dtype=np.float32)
    scores_cap = decision_flip(phi, X, _int_class_fn, baseline, max_features=2)
    assert scores_cap.shape == (N,)
    assert np.all((scores_cap >= 0.0) & (scores_cap <= 1.0))
