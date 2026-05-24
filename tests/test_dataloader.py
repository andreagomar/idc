# There is no license for this code, but you can use it for educational purposes.
# This code is part of the PhD at Explainable Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Unit tests for the DataLoader class in src/dataloaders/dataloader.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ensure `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataloaders.dataloader import DataLoader


def test_load_sklearn_dataset_shapes_and_names():
    """Test that loading a sklearn-like dataset produces correct shapes and feature names."""
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3)
    y = rng.randn(100)
    dataset = type(
        "DS", (), {"data": X, "target": y, "feature_names": ["f0", "f1", "f2"]}
    )

    dl = DataLoader(test_size=0.25, random_state=1)
    split = dl.load_sklearn_dataset(dataset)

    assert isinstance(split.X_train, np.ndarray)
    assert isinstance(split.y_train, np.ndarray)
    assert split.X_train.shape[0] + split.X_test.shape[0] == 100
    assert split.X_train.shape[1] == 3
    assert split.feature_names == ["f0", "f1", "f2"]


def test_load_url_dataset_csv(tmp_path):
    """Test that loading a CSV dataset from a URL produces correct shapes and feature names."""
    # build a tiny CSV with a label column
    df = pd.DataFrame(
        {"a": np.arange(50), "b": np.arange(50) * 2, "label": (np.arange(50) % 2)}
    )
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)

    dl = DataLoader(test_size=0.2, random_state=2)
    split = dl.load_url_dataset([(str(p), False)], label_column="label")

    # sizes
    total = split.X_train.shape[0] + split.X_test.shape[0]
    assert total == 50
    # feature names should exclude the label
    assert set(split.feature_names) == {"a", "b"}
