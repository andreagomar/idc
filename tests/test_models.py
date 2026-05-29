# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for idc.models - load/save roundtrip, forward pass shapes.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from idc.models import (
    MLP,
    MLP_D1,
    load_mlp,
    predict_classification_logit,
    predict_classification_proba,
    predict_regression,
    set_all_seeds,
)

_X_NP = np.random.default_rng(0).standard_normal((8, 6)).astype(np.float32)
_X_T = torch.tensor(_X_NP)


# ── MLP ───────────────────────────────────────────────────────────────


class TestMLP:
    def test_forward_regression_shape(self):
        """out_dim=1 should produce (8,) shape for regression."""
        model = MLP(d_in=6, out_dim=1)
        assert model(_X_T).shape == (8,)

    def test_forward_classification_shape(self):
        """out_dim=2 should produce (8, 2) shape for classification."""
        model = MLP(d_in=6, out_dim=2)
        assert model(_X_T).shape == (8, 2)

    def test_same_seed_same_output(self):
        """Two MLPs with the same seed should produce the same output."""
        # eval() disables Dropout so forward is deterministic given identical weights
        m1 = MLP(d_in=6, out_dim=1, seed=42).eval()
        m2 = MLP(d_in=6, out_dim=1, seed=42).eval()
        assert torch.allclose(m1(_X_T), m2(_X_T))

    def test_different_seed_different_output(self):
        """Two MLPs with different seeds should produce different outputs."""
        m1 = MLP(d_in=6, out_dim=1, seed=1)
        m2 = MLP(d_in=6, out_dim=1, seed=2)
        assert not torch.allclose(m1(_X_T), m2(_X_T))

    def test_out_dim_stored(self):
        """out_dim should be stored as an attribute for later use in load_mlp."""
        m = MLP(d_in=6, out_dim=3)
        assert m.out_dim == 3


# ── MLP_D1 ────────────────────────────────────────────────────────────


class TestMLP_D1:
    def test_forward_regression_shape(self):
        """out_dim=1 should produce (5,) shape for regression."""
        model = MLP_D1(d_in=8, out_dim=1)
        x = torch.randn(5, 8)
        assert model(x).shape == (5,)

    def test_same_seed_same_output(self):
        """Two MLP_D1s with the same seed should produce the same output."""
        m1 = MLP_D1(d_in=8, out_dim=1, seed=99).eval()
        m2 = MLP_D1(d_in=8, out_dim=1, seed=99).eval()
        x = torch.ones(3, 8)
        assert torch.allclose(m1(x), m2(x))


# ── set_all_seeds ─────────────────────────────────────────────────────


def test_set_all_seeds_makes_torch_deterministic():
    """set_all_seeds should make torch.randn produce the same output."""
    set_all_seeds(42)
    t1 = torch.randn(4)
    set_all_seeds(42)
    t2 = torch.randn(4)
    assert torch.allclose(t1, t2)


def test_set_all_seeds_makes_numpy_deterministic():
    """set_all_seeds should make np.random.randn produce the same output."""
    set_all_seeds(42)
    a1 = np.random.randn(4)
    set_all_seeds(42)
    a2 = np.random.randn(4)
    np.testing.assert_array_equal(a1, a2)


# ── load_mlp (save-load roundtrip) ───────────────────────────────────


def test_load_mlp_roundtrip():
    """Saving and loading an MLP should produce the same output on the same input."""
    model = MLP(d_in=6, out_dim=1, seed=7)
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mlp.pt"
        torch.save(model.state_dict(), path)
        loaded = load_mlp(MLP, path, d_in=6, out_dim=1, seed=7)
        torch.testing.assert_close(model(_X_T), loaded(_X_T))


def test_load_mlp_returns_eval_mode():
    """Loading an MLP should return a model in eval mode (training=False)."""
    model = MLP(d_in=6, out_dim=1, seed=7)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mlp.pt"
        torch.save(model.state_dict(), path)
        loaded = load_mlp(MLP, path, d_in=6, out_dim=1)
        assert not loaded.training


# ── predict_* wrappers ────────────────────────────────────────────────


def test_predict_regression_shape():
    """predict_regression should return a 1D array of shape (8,) for out_dim=1."""
    model = MLP(d_in=6, out_dim=1).eval()
    result = predict_regression(model, _X_NP)
    assert result.shape == (8,)
    assert result.dtype == np.float32


def test_predict_classification_proba_shape():
    """predict_classification_proba should return a 2D array of shape (8, 2) for out_dim=2."""
    model = MLP(d_in=6, out_dim=2).eval()
    proba = predict_classification_proba(model, _X_NP)
    assert proba.shape == (8, 2)


def test_predict_classification_proba_sums_to_one():
    """predict_classification_proba should return probabilities that sum to 1 across classes."""
    model = MLP(d_in=6, out_dim=2).eval()
    proba = predict_classification_proba(model, _X_NP)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(8), atol=1e-5)


def test_predict_classification_logit_shape():
    """
    predict_classification_logit should return a 1D array of shape (8,) with class indices
    for out_dim=2.
    """
    model = MLP(d_in=6, out_dim=2).eval()
    logit = predict_classification_logit(model, _X_NP)
    assert logit.shape == (8,)


def test_predict_wrappers_are_numpy():
    """All predict_* wrappers should return numpy arrays, not torch tensors."""
    model = MLP(d_in=6, out_dim=1).eval()
    result = predict_regression(model, _X_NP)
    assert isinstance(result, np.ndarray)
