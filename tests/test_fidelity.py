# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Tests for idc.metrics.fidelity — AOPC, Infidelity, Completeness."""

import numpy as np
import pytest

from idc.metrics.fidelity import aopc, completeness, infidelity


def _simple_predict_fn(X: np.ndarray) -> np.ndarray:
    """Simple predict function: sum of features."""
    return np.asarray(X, dtype=np.float32).sum(axis=1)


# ── AOPC: Area Over Perturbation Curve ─────────────────────────────


def test_aopc_output_shape():
    """AOPC returns an ndarray of shape (N,)."""
    rng = np.random.default_rng(0)
    N, d = 5, 8
    phi = rng.standard_normal((N, d)).astype(np.float32)
    x = rng.standard_normal((N, d)).astype(np.float32)
    baseline = np.zeros(d, dtype=np.float32)
    scores = aopc(phi, x, _simple_predict_fn, baseline)
    assert scores.shape == (N,)


def test_aopc_baseline_shape_mismatch_raises():
    """AOPC raises ValueError when baseline has wrong number of features."""
    rng = np.random.default_rng(1)
    phi = rng.standard_normal((5, 8)).astype(np.float32)
    x = rng.standard_normal((5, 8)).astype(np.float32)
    baseline_wrong = np.zeros(7, dtype=np.float32)  # Should be 8
    with pytest.raises(ValueError, match="x_baseline must have d=8 features"):
        aopc(phi, x, _simple_predict_fn, baseline_wrong)


def test_aopc_baseline_with_nan_raises():
    """AOPC raises ValueError when baseline contains NaN."""
    rng = np.random.default_rng(2)
    phi = rng.standard_normal((5, 8)).astype(np.float32)
    x = rng.standard_normal((5, 8)).astype(np.float32)
    baseline_nan = np.zeros(8, dtype=np.float32)
    baseline_nan[3] = np.nan
    with pytest.raises(ValueError, match="x_baseline contains NaN or Inf"):
        aopc(phi, x, _simple_predict_fn, baseline_nan)


def test_aopc_baseline_with_inf_raises():
    """AOPC raises ValueError when baseline contains Inf."""
    rng = np.random.default_rng(3)
    phi = rng.standard_normal((5, 8)).astype(np.float32)
    x = rng.standard_normal((5, 8)).astype(np.float32)
    baseline_inf = np.zeros(8, dtype=np.float32)
    baseline_inf[2] = np.inf
    with pytest.raises(ValueError, match="x_baseline contains NaN or Inf"):
        aopc(phi, x, _simple_predict_fn, baseline_inf)


def test_aopc_valid_baseline_succeeds():
    """AOPC succeeds with valid baseline."""
    rng = np.random.default_rng(4)
    phi = rng.standard_normal((5, 8)).astype(np.float32)
    x = rng.standard_normal((5, 8)).astype(np.float32)
    baseline = np.zeros(8, dtype=np.float32)
    scores = aopc(phi, x, _simple_predict_fn, baseline, K=5)
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))


# ── Infidelity ─────────────────────────────────────────────────────


def test_infidelity_output_shape():
    """Infidelity returns an ndarray of shape (N,)."""
    rng = np.random.default_rng(5)
    N, d = 6, 7
    phi = rng.standard_normal((N, d)).astype(np.float32)
    x = rng.standard_normal((N, d)).astype(np.float32)
    scores = infidelity(phi, x, _simple_predict_fn, n_pert=10)
    assert scores.shape == (N,)


def test_infidelity_is_non_negative():
    """Infidelity scores should be non-negative (squared error)."""
    rng = np.random.default_rng(6)
    phi = rng.standard_normal((4, 5)).astype(np.float32)
    x = rng.standard_normal((4, 5)).astype(np.float32)
    scores = infidelity(phi, x, _simple_predict_fn, n_pert=20)
    assert np.all(scores >= -1e-6)  # Allow small numerical error


# ── Completeness ───────────────────────────────────────────────────


def test_completeness_output_shape():
    """Completeness returns an ndarray of shape (N,)."""
    N, d = 5, 8
    phi = np.ones((N, d), dtype=np.float32)
    model_pred = np.ones(N, dtype=np.float32)
    baseline_pred = 0.0
    scores = completeness(phi, model_pred, baseline_pred)
    assert scores.shape == (N,)


def test_completeness_close_to_zero_when_axiom_satisfied():
    """Completeness ≈ 0 when sum(phi) ≈ (model_pred - baseline_pred)."""
    N, d = 3, 5
    # Each row sums to 2.0
    phi = np.full((N, d), 0.4, dtype=np.float32)
    # model_pred - baseline_pred = 2.0
    model_pred = np.full(N, 2.5, dtype=np.float32)
    baseline_pred = 0.5
    scores = completeness(phi, model_pred, baseline_pred)
    # sum(phi) = 2.0, (model_pred - baseline_pred) = 2.0, diff = 0
    np.testing.assert_allclose(scores, 0.0, atol=1e-6)
