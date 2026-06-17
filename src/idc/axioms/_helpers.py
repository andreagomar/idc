# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Helper utilities for axiom-based evaluation.
Common functions used across the axioms submodules.
"""

import pandas as pd


def compute_aopc_adjusted(df: pd.DataFrame, rnd_key: str = "RND") -> pd.DataFrame:
    """
    Add an AOPC_adj column by subtracting the RND baseline AOPC per (D, f) group.
    Subtracting the RND baseline removes dataset-level prediction-drop bias
    unrelated to attribution quality (Samek 2017). The operation is applied to
    a copy of the input DataFrame, which is returned with the new column appended.

    Args:
        df: DataFrame containing at minimum the columns ``D``, ``f``,
            ``method``, and ``AOPC_mean``.
        rnd_key: Value in the ``method`` column that identifies the random
            baseline. Defaults to ``'RND'``.

    Returns:
        A copy of df with an additional ``AOPC_adj`` column equal to
        ``AOPC_mean - AOPC_mean(RND)`` for each row. Rows belonging to a
        (D, f) context with no matching RND row receive an adjustment of 0.0.
    """
    rnd_aopc = df[df["method"] == rnd_key].set_index(["D", "f"])["AOPC_mean"].to_dict()
    df = df.copy()
    df["AOPC_adj"] = df.apply(
        lambda r: r["AOPC_mean"] - rnd_aopc.get((r["D"], r["f"]), 0.0), axis=1
    )
    return df
