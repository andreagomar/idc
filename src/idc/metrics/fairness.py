# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Fairness (FA) metrics for XAI attribution methods following the two-dimensional
Equality / Equity framework of González-Sendino et al. (2025).

Reference:
    González-Sendino, R., Serrano, E., Bajo, J. (2025).
    Quantifying algorithmic discrimination: A two-dimensional approach to
    fairness in artificial intelligence. Engineering Applications of Artificial
    Intelligence, 144, 109979.
    https://doi.org/10.1016/j.engappai.2024.109979

Definitions used here
---------------------
The metric is applied to the per-instance GINI scores of an attribution method,
stratified by sensitive group membership:

FA_EQL (Equality):
    Maximum Wasserstein-1 distance between any group's GINI distribution and the
    global GINI distribution, maximised over all sensitive attributes.
    Lower = more equal across groups.

FA_EQT (Equity):
    Maximum mean absolute deviation of any group's GINI values from the global
    mean (equivalent to W1 from the group distribution to a point mass at the
    global mean), maximised over all sensitive attributes.
    Lower = more equitable across groups.

Both axes are reported as the worst-case disparity across attributes, so a
single scalar captures the most unfair dimension for each attribution method.
"""

import numpy as np
from scipy.stats import wasserstein_distance


def gini_group_fairness(
    gini_vals: np.ndarray,
    sens_sample: np.ndarray,
    attr_names: list[str] | None = None,
) -> tuple[float, float]:
    """
    Compute FA_EQL and FA_EQT for one attribution method on one explain set.

    Args:
        gini_vals: Per-instance GINI scores, shape (N,), from the attribution
            method being evaluated.
        sens_sample: Binary sensitive attribute matrix of shape (N, A), where
            each column is a group indicator (e.g. 1 = privileged group).
        attr_names: Optional list of A attribute name strings for reporting.
            If None, columns are labelled 'attr_0', 'attr_1', ...

    Returns:
        Tuple (FA_EQL, FA_EQT) — both non-negative scalars in the same unit
        as gini_vals (Wasserstein distance). Lower values indicate fairer
        attribution quality distributions across groups.

        Returns (nan, nan) when no attribute produces at least two groups
        with more than one instance each.
    """
    if sens_sample.ndim != 2:
        raise ValueError(
            f"sens_sample must be 2-D (N, A); got shape {sens_sample.shape}. "
            "Pass a column vector, e.g. df[['gender']].values instead of df['gender'].values."
        )
    if attr_names is None:
        attr_names = [f"attr_{i}" for i in range(sens_sample.shape[1])]

    global_mean = float(gini_vals.mean())
    eql_per_attr: list[float] = []
    eqt_per_attr: list[float] = []

    for a in range(sens_sample.shape[1]):
        col = sens_sample[:, a]
        groups = np.unique(col)
        eql_groups: list[float] = []
        eqt_groups: list[float] = []
        for g in groups:
            g_vals = gini_vals[col == g]
            if len(g_vals) < 2:
                continue
            # Equality: W1 between group distribution and global distribution
            eql_groups.append(wasserstein_distance(g_vals, gini_vals))
            # Equity: W1 from group distribution to point mass at global mean
            #         = mean absolute deviation from the global mean
            eqt_groups.append(float(np.mean(np.abs(g_vals - global_mean))))
        if len(eql_groups) >= 2:
            eql_per_attr.append(max(eql_groups))
            eqt_per_attr.append(max(eqt_groups))

    if not eql_per_attr:
        return float("nan"), float("nan")

    return float(max(eql_per_attr)), float(max(eqt_per_attr))
