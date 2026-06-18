# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Tests for idc.metrics.causality — DFS metric.

Note: CAA (Counterfactual Attribution Agreement) is deprecated and no longer used.
The function is retained in src/idc/metrics/causality.py for reference only.
"""

import numpy as np
import pytest

from idc.metrics.causality import decision_flip

# ── helpers ────────────────────────────────────────────────────────────


def _int_class_fn(batch: np.ndarray) -> np.ndarray:
    """Class 1 if first feature > 0.5, else 0. Returns np.intp (integer)."""
    return (np.asarray(batch)[:, 0] > 0.5).astype(np.intp)


def _float_class_fn(batch: np.ndarray) -> np.ndarray:
    """Returns the row-sum as float — must trigger TypeError in decision_flip."""
    return np.asarray(batch, dtype=np.float32).sum(axis=1)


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
