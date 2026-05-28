# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression


def mi_between_methods(phi_A: np.ndarray, phi_B: np.ndarray, seed: int = 42) -> float:
    """KSG mutual information estimate averaged feature-by-feature.

    Uses sklearn's mutual_info_regression on matched feature columns.
    Returns mean MI (scalar). Higher = more shared information.
    """
    N, d = phi_A.shape
    mis = []
    for j in range(d):
        if np.std(phi_A[:, j]) < 1e-8 or np.std(phi_B[:, j]) < 1e-8:
            continue
        mi = mutual_info_regression(phi_A[:, j:j + 1], phi_B[:, j], random_state=seed)[0]
        mis.append(mi)
    return float(np.mean(mis)) if mis else 0.0


def rank_disagreement(phi_A: np.ndarray, phi_B: np.ndarray) -> float:
    """1 - mean Spearman rho across instances. Higher = more disagreement.

    Values > 1 are possible when mean rho < 0 (systematic rank reversal).
    """
    rhos = [spearmanr(phi_A[i], phi_B[i]).statistic for i in range(len(phi_A))]
    rhos = [r for r in rhos if np.isfinite(r)]
    return 1.0 - (float(np.mean(rhos)) if rhos else 0.0)


def build_rankings(
    df: pd.DataFrame,
    metric_cols: List[str],
    methods_nornd: Optional[List[str]] = None,
) -> Dict:
    """Build per-(D, f, metric) ranking dicts from a metrics DataFrame.

    Excludes RND (or any method not in methods_nornd if supplied).
    Returns dict keyed by (D, f, metric_col) → pd.Series(method → rank).
    """
    rankings: Dict = {}
    if methods_nornd is not None:
        df = df[df['method'].isin(methods_nornd)]
    for (D, f), grp in df.groupby(['D', 'f']):
        for mc in metric_cols:
            if mc not in grp.columns:
                continue
            vals = grp.groupby('method')[mc].mean().dropna()
            if vals.nunique() < 2:
                continue
            rankings[(D, f, mc)] = vals.rank(method='average', ascending=False)
    return rankings


def correlation_matrix_from_rankings(
    rankings: Dict,
    metric_cols: List[str],
) -> pd.DataFrame:
    """Compute |Spearman rho| matrix between metric ranking vectors.

    Concatenates matched (method, context) pairs across all (D, f) contexts.
    Returns a symmetric DataFrame indexed and columned by metric_cols.
    """
    C = pd.DataFrame(np.nan, index=metric_cols, columns=metric_cols)
    for mA in metric_cols:
        for mB in metric_cols:
            if mA == mB:
                C.loc[mA, mB] = 1.0
                continue
            vA, vB = [], []
            for (D, f, met), ranks in rankings.items():
                if met != mA:
                    continue
                ranks_B = rankings.get((D, f, mB))
                if ranks_B is None:
                    continue
                common = ranks.index.intersection(ranks_B.index)
                for m in common:
                    a = ranks.loc[m]
                    b = ranks_B.loc[m]
                    a = float(np.asarray(a).mean()) if hasattr(a, '__len__') else float(a)
                    b = float(np.asarray(b).mean()) if hasattr(b, '__len__') else float(b)
                    vA.append(a)
                    vB.append(b)
            if len(vA) < 3 or len(set(vA)) < 2 or len(set(vB)) < 2:
                continue
            rho, _ = spearmanr(vA, vB)
            if not np.isnan(rho):
                C.loc[mA, mB] = abs(rho)
    return C
