# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""Tests for idc.metrics.fairness — FA_EQL and FA_EQT metrics."""

import numpy as np
import pytest

from idc.metrics.fairness import gini_group_fairness


def test_returns_float_tuple():
    """gini_group_fairness returns a (float, float) tuple for valid 2-D input."""
    rng = np.random.default_rng(0)
    gini = rng.uniform(0, 1, 20).astype(np.float32)
    sens = rng.integers(0, 2, (20, 1)).astype(np.float32)
    eql, eqt = gini_group_fairness(gini, sens)
    assert isinstance(eql, float)
    assert isinstance(eqt, float)


def test_nan_when_all_groups_too_small():
    """Returns (nan, nan) when every group has exactly one instance (< 2 guard)."""
    gini = np.array([0.3, 0.6, 0.9], dtype=np.float32)
    # Three distinct groups, each with exactly 1 instance
    sens = np.array([[0], [1], [2]], dtype=np.float32)
    eql, eqt = gini_group_fairness(gini, sens)
    assert np.isnan(eql) and np.isnan(eqt)


def test_nan_when_only_one_group_qualifies():
    """
    With a majority group (10 instances, qualifies) and a minority group (1 instance,
    dropped), eql_groups has only 1 entry.  The >= 2 guard means the attribute does
    not contribute -> (nan, nan).
    """
    rng = np.random.default_rng(1)
    gini = rng.uniform(0, 1, 11).astype(np.float32)
    col = np.array([0] + [1] * 10, dtype=np.float32).reshape(-1, 1)
    eql, eqt = gini_group_fairness(gini, col)
    assert np.isnan(eql) and np.isnan(eqt)


def test_nonnegative_for_two_balanced_groups():
    """EQL and EQT are non-negative for balanced binary groups with varied GINI."""
    rng = np.random.default_rng(2)
    gini = rng.uniform(0, 1, 20).astype(np.float32)
    col = np.array([0] * 10 + [1] * 10, dtype=np.float32).reshape(-1, 1)
    eql, eqt = gini_group_fairness(gini, col)
    assert eql >= 0.0 and eqt >= 0.0


def test_zero_for_identical_group_distributions():
    """
    EQL = EQT = 0 when both groups have exactly the same GINI values.

    With uniform GINI = 0.5 split evenly, Wasserstein distance between each
    group's distribution (point mass at 0.5) and the global (also point mass
    at 0.5) is exactly 0.
    """
    gini = np.full(10, 0.5, dtype=np.float32)
    col = np.array([0] * 5 + [1] * 5, dtype=np.float32).reshape(-1, 1)
    eql, eqt = gini_group_fairness(gini, col)
    assert eql == pytest.approx(0.0, abs=1e-6)
    assert eqt == pytest.approx(0.0, abs=1e-6)


def test_raises_on_1d_sens_sample():
    """ValueError with message mentioning '2-D' when sens_sample is a flat 1-D array."""
    gini = np.ones(10, dtype=np.float32)
    sens_1d = np.zeros(10, dtype=np.float32)  # wrong shape: (10,) not (10, 1)
    with pytest.raises(ValueError, match="2-D"):
        gini_group_fairness(gini, sens_1d)


def test_attr_names_accepted_without_crash():
    """Custom attr_names list is accepted and the function returns valid floats."""
    rng = np.random.default_rng(3)
    gini = rng.uniform(0, 1, 20).astype(np.float32)
    col = np.array([0] * 10 + [1] * 10, dtype=np.float32).reshape(-1, 1)
    eql, eqt = gini_group_fairness(gini, col, attr_names=["gender"])
    assert isinstance(eql, float) and isinstance(eqt, float)


def test_multiple_attributes_two_columns():
    """sens_sample with two attribute columns runs without error and returns valid floats."""
    rng = np.random.default_rng(4)
    gini = rng.uniform(0, 1, 20).astype(np.float32)
    sens = rng.integers(0, 2, (20, 2)).astype(np.float32)
    eql, eqt = gini_group_fairness(gini, sens)
    assert isinstance(eql, float) and isinstance(eqt, float)
