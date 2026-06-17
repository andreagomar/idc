# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Shared pytest fixtures: tiny synthetic data used across the test suite.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    """Seeded Generator - state is fresh per test function."""
    return np.random.default_rng(0)


@pytest.fixture
def phi(rng):
    """Attribution matrix: 8 instances x 6 features (float32)."""
    return rng.standard_normal((8, 6)).astype(np.float32)


@pytest.fixture
def x(rng):
    """Input matrix: 8 instances x 6 features (float32, scale 0.5)."""
    return (rng.standard_normal((8, 6)) * 0.5).astype(np.float32)


@pytest.fixture
def x_baseline():
    """Zero baseline vector: shape (6,)."""
    return np.zeros(6, dtype=np.float32)


@pytest.fixture
def linear_predict_fn():
    """f(x) = sum(x) per instance - analytically tractable."""
    return lambda X: np.asarray(X, dtype=np.float32).sum(axis=1)


@pytest.fixture
def df_metrics():
    """Tiny (D1, f1) x {IG, SG, LIME, RND} metrics DataFrame.
    Values are hand-crafted so that IG is clearly best, RND is clearly worst,
    and the group has sufficient spread to be informative.
    """
    rows = [
        # method   AOPC   INFD  COMP  SENS  LIPS  GINI  SUFF   STAB
        ("IG", 0.30, 0.05, 0.02, 0.80, 0.10, 0.70, -0.05, 0.75),
        ("SG", 0.25, 0.07, 0.04, 0.75, 0.12, 0.65, -0.07, 0.70),
        ("LIME", 0.20, 0.09, 0.06, 0.65, 0.15, 0.55, -0.10, 0.60),
        ("RND", 0.05, 0.20, 0.15, 0.30, 0.40, 0.20, -0.30, 0.20),
    ]
    return pd.DataFrame(
        [
            {
                "D": "D1",
                "f": "f1",
                "method": m,
                "AOPC_mean": ao,
                "INFD_mean": inf,
                "COMP_mean": co,
                "SENS_mean": se,
                "LIPS_mean": li,
                "GINI_mean": gi,
                "SUFF_mean": su,
                "STAB_mean": st,
            }
            for m, ao, inf, co, se, li, gi, su, st in rows
        ]
    )


@pytest.fixture
def th():
    """TH dict from config - the same thresholds used in production."""
    from idc.config import TH

    return TH
