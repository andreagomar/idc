# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Shared utilities for Level-2 metric analysis.
Common preprocessing and dimensionality analysis functions.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def build_metric_score_matrix(
    df: pd.DataFrame,
    metrics: list[str],
    exclude_method: str = "RND",
) -> tuple[np.ndarray, list[str]]:
    """
    Build the standardized score matrix for Level 2 metric analysis.
    For each (D, f) group, excludes the specified method (typically RND)
    and stacks all remaining rows. Rows with missing values in any requested
    metric are dropped (with a warning), then each metric column is
    standardized to zero mean and unit variance.

    Args:
        df: DataFrame with columns [D, f, method, <metric_cols>].
        metrics: List of metric column names to include.
        exclude_method: Method to exclude (typically "RND"). Defaults to "RND".

    Returns:
        Tuple of (score_matrix, metric_names) where:

        - score_matrix: ndarray of shape (n_obs, n_metrics), standardized.
                        n_obs = complete non-excluded rows across all (D, f)
                        groups, so a metric that is undefined in some contexts
                        reduces n for every other metric too.
        - metric_names: The requested metrics actually present in df, in the
                        given order. Column i of score_matrix corresponds to
                        metric_names[i].

        Returns (empty array, []) if n_obs < 2 or no requested metric is present.

    Warns:
        UserWarning: When rows are dropped, reporting how many and which
            metrics carried the missing values.
    """
    rows_list = []
    for _, grp in df.groupby(["D", "f"]):
        sub = grp[grp["method"] != exclude_method]
        if len(sub) > 0:
            rows_list.append(sub)

    if len(rows_list) == 0:
        return np.array([]).reshape(0, len(metrics)), metrics

    stacked = pd.concat(rows_list, ignore_index=True)
    if len(stacked) < 2:
        return np.array([]).reshape(len(stacked), len(metrics)), metrics

    present = [m for m in metrics if m in stacked.columns]
    if not present:
        return np.array([]).reshape(len(stacked), 0), []

    # Drop incomplete rows explicitly. StandardScaler propagates NaN, so a
    # single all-NaN metric would otherwise turn the whole matrix into NaN
    # without raising -- and a metric that is undefined in some contexts
    # silently shrinks n. Warn with the counts so the caller sees the cost.
    complete = stacked[present].dropna()
    n_dropped = len(stacked) - len(complete)
    if n_dropped:
        offenders = stacked[present].isna().sum()
        offenders = offenders[offenders > 0].sort_values(ascending=False)
        warnings.warn(
            f"build_metric_score_matrix dropped {n_dropped} of {len(stacked)} rows "
            f"with missing values; n={len(complete)}. Missing per metric: "
            f"{offenders.to_dict()}",
            stacklevel=2,
        )

    score_matrix = complete.values
    if score_matrix.shape[0] < 2:
        return score_matrix, present

    scaler = StandardScaler()
    score_matrix = scaler.fit_transform(score_matrix)
    return score_matrix, present


def compute_metric_pca(
    score_matrix: np.ndarray,
    metric_names: list[str],
    variance_threshold: float = 0.90,
) -> dict:
    """
    Global dimensionality analysis of the metric space via PCA.
    Fits PCA to the standardized score matrix and computes the minimum
    number of components needed to explain a given variance threshold.
    Computes a collapse_ratio to assess metric space diversity.

    Args:
        score_matrix: ndarray of shape (n_obs, n_metrics), already standardized.
        metric_names: List of metric names, length n_metrics.
        variance_threshold: Target cumulative variance ratio. Defaults to 0.90.

    Returns:
        Dict with keys:
        - n_components_threshold: int, components needed for variance_threshold
        - n_metrics: int, total number of metrics
        - collapse_ratio: float, n_components_threshold / n_metrics
        - explained_variance_ratio: list[float], per-component variance
        - cumulative_variance: list[float], cumulative variance
        - loadings: pd.DataFrame, shape (n_metrics, n_components),
                    rows=metric_names, cols=["PC1", "PC2", ...]
        - collapse_interpretation: str, one of
                    "strong collapse", "moderate collapse", "diverse"

        Returns a dict with NaN/empty values if n_obs < 2 or n_metrics < 1.
    """
    n_obs, n_metrics = score_matrix.shape
    if n_obs < 2 or n_metrics < 1:
        return {
            "n_components_threshold": np.nan,
            "n_metrics": n_metrics,
            "collapse_ratio": np.nan,
            "explained_variance_ratio": [],
            "cumulative_variance": [],
            "loadings": pd.DataFrame(),
            "collapse_interpretation": "unknown",
        }

    n_components_fit = min(n_obs, n_metrics)
    pca = PCA(n_components=n_components_fit)
    pca.fit(score_matrix)

    explained_var = pca.explained_variance_ratio_.tolist()
    cumulative_var = np.cumsum(explained_var).tolist()

    n_components_threshold = 1
    for k, cum_var in enumerate(cumulative_var):
        if cum_var >= variance_threshold:
            n_components_threshold = k + 1
            break
    else:
        n_components_threshold = n_components_fit

    collapse_ratio = n_components_threshold / n_metrics
    if collapse_ratio < 0.30:
        interpretation = "strong collapse"
    elif collapse_ratio < 0.60:
        interpretation = "moderate collapse"
    else:
        interpretation = "diverse"

    loadings_data = pca.components_[:n_components_threshold].T
    loadings_cols = [f"PC{k+1}" for k in range(n_components_threshold)]
    loadings_df = pd.DataFrame(loadings_data, index=metric_names, columns=loadings_cols)

    return {
        "n_components_threshold": n_components_threshold,
        "n_metrics": n_metrics,
        "collapse_ratio": collapse_ratio,
        "explained_variance_ratio": explained_var,
        "cumulative_variance": cumulative_var,
        "loadings": loadings_df,
        "collapse_interpretation": interpretation,
    }
