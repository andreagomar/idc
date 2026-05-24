# There is no license for this code, but you can use it for educational purposes.
# This code is part of the PhD at Explainable Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Unit tests for the MLP model in src/models/mlp.py."""

import sys
from pathlib import Path

import numpy as np

# ensure `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from models.mlp_small import MlpSmall


def test_mlp_regression_fit_predict():
    """Test that MLP can fit a simple regression task and produce predictions of correct shape."""
    rng = np.random.RandomState(1)
    X = rng.randn(200, 2).astype(np.float32)
    # simple linear target
    y = (X[:, 0] * 2.0 + X[:, 1] * -1.0 + 0.5).astype(np.float32)

    # split
    X_tr, X_va = X[:160], X[160:]
    y_tr, y_va = y[:160], y[160:]

    model = MlpSmall(d_in=2, out_dim=1, seed=42)
    model, history = model.fit(
        X_tr,
        y_tr,
        X_va,
        y_va,
        task="regression",
        epochs=3,
        batch_size=32,
        lr=1e-2,
        patience=2,
        verbose=False,
    )

    preds = model.predict(X_va)
    assert preds.shape == (40,)
    assert "train" in history and "val" in history


def test_predict_proba_shape_and_normalization():
    rng = np.random.RandomState(3)
    X = rng.randn(50, 4).astype(np.float32)
    _ = (X.sum(axis=1) > 0).astype(int)

    model = MlpSmall(d_in=4, out_dim=2, seed=1)
    probs = model.predict_proba(X)

    assert probs.shape == (50, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_save_and_load_model_state(tmp_path):
    rng = np.random.RandomState(4)
    X = rng.randn(20, 4).astype(np.float32)

    model = MlpSmall(d_in=4, out_dim=2, seed=1)
    model_path = tmp_path / "mlp_state.pt"
    model.save_model(model_path)

    new_model = MlpSmall(d_in=4, out_dim=2, seed=1)
    new_model.load_model(model_path)

    p1 = model.predict_proba(X)
    p2 = new_model.predict_proba(X)
    assert np.allclose(p1, p2, atol=1e-6)


def test_mlp_classification_smoke():
    """Test that MLP can fit a simple classification task and produce predictions of correct shape."""
    rng = np.random.RandomState(2)
    n = 200
    X = rng.randn(n, 4).astype(np.float32)
    # two classes separated by sign of sum
    y = (X.sum(axis=1) > 0).astype(int)

    X_tr, X_va = X[:160], X[160:]
    y_tr, y_va = y[:160], y[160:]

    model = MlpSmall(d_in=4, out_dim=2, seed=1)
    model, _ = model.fit(
        X_tr,
        y_tr,
        X_va,
        y_va,
        task="classification",
        epochs=3,
        batch_size=32,
        lr=1e-2,
        patience=2,
        verbose=False,
    )

    preds = model.predict(X_va)
    assert preds.shape == (40, 2)
    assert preds.dtype == np.float32
