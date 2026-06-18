# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Sparsity metrics for post-hoc XAI attribution methods.
Provides measures of how concentrated or focused an attribution vector is
on a small subset of features:

- Gini index : Concentration of |phi| across features per instance.

Note: Sufficiency metric has been removed (globally degenerate).
Replaced by causal_alignment() for causality measurement.
"""

from typing import Callable, Optional

import numpy as np


def gini_index(phi: np.ndarray) -> np.ndarray:
    """
    Compute the Gini concentration index over absolute attributions.
    Measures inequality in the distribution of |phi| across features.
    A value close to 1 means attribution is concentrated on a few features
    (sparse); a value close to 0 means it is spread uniformly.

    Args:
        phi: Attribution matrix of shape (N, d), where N is the number of
            instances and d the number of features.

    Returns:
        ndarray of shape (N,) with the Gini index per instance. Values are
        in [0, 1]. Higher values indicate sparser attributions.
    """
    _, d = phi.shape
    abs_phi = np.sort(np.abs(phi), axis=1)
    idx = np.arange(1, d + 1)
    num = ((2 * idx - d - 1) * abs_phi).sum(axis=1)
    denom = d * abs_phi.sum(axis=1) + 1e-10
    return num / denom


# REMOVED: sufficiency()
# Reason: SUFF metric is globally degenerate (RND baseline wins in most contexts).
# Conceptual issue: magnitude-preservation metric fails for regression with dense
# dependencies (D1 has all 8 features moderately important).
# Replaced by causal_alignment() in src/idc/metrics/causality.py (CA metric).
