# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Data loaders for axiom-based evaluation CSV files.
Ensures consistent naming normalization when loading metrics data.
All metric names are normalized to include the '_mean' suffix.
"""

from pathlib import Path
from typing import Union

import pandas as pd


def _normalize_metric_names(series: pd.Series) -> pd.Series:
    """
    Normalize metric names to include '_mean' suffix if not already present.

    Args:
        series: Series containing metric names (short or full form).

    Returns:
        Series with normalized metric names (all ending in '_mean').
    """
    return series.apply(lambda x: x if x.endswith("_mean") else x + "_mean")


def load_metric_independence(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load metric independence CSV with automatic name normalization.
    Ensures the 'metric' column contains full names with '_mean' suffix.

    Args:
        csv_path: Path to metric_independence.csv from notebook 05.

    Returns:
        DataFrame with columns [metric, Ind_score, ...] where all metric
        names have the '_mean' suffix for compatibility with greedy_minimal_suite.
    """
    df = pd.read_csv(csv_path)
    df["metric"] = _normalize_metric_names(df["metric"])
    return df


def load_metric_pairs(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load metric pairs CSV with automatic name normalization.
    Ensures the 'mA' and 'mB' columns contain full names with '_mean' suffix.

    Args:
        csv_path: Path to metric_dissociability_pairs.csv from notebook 05.

    Returns:
        DataFrame with columns [mA, mB, abs_rho, dissociable, ...] where
        all metric names have the '_mean' suffix.
    """
    df = pd.read_csv(csv_path)
    for col in ["mA", "mB"]:
        if col in df.columns:
            df[col] = _normalize_metric_names(df[col])
    return df


def load_metric_informativeness(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load metric informativeness CSV with automatic name normalization.
    Ensures the 'metric' column contains full names with '_mean' suffix.

    Args:
        csv_path: Path to metric_informativeness.csv from notebook 04.

    Returns:
        DataFrame with columns [D, f, metric, informative, reason] where
        all metric names have the '_mean' suffix.
    """
    df = pd.read_csv(csv_path)
    if "metric" in df.columns:
        df["metric"] = _normalize_metric_names(df["metric"])
    return df
