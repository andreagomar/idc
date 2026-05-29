# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Dataset loading and preprocessing for D1 (California Housing) and D2 (Adult Census Income).
Provides two raw loaders and two preprocessing pipelines:

- D1 (regression)       : California Housing from sklearn, standardised split.
- D2 (binary classification): Adult Census Income from UCI/OpenML,
                               with one-hot encoding and selective standardisation.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ADULT_COLS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

_ADULT_NUM_COLS = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
_ADULT_CAT_COLS = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "native_country",
]
_ADULT_SENSITIVE = ["sex", "race"]


def load_adult() -> pd.DataFrame:
    """
    Load the Adult Census Income dataset from UCI, falling back to OpenML.
    Attempts to download both the training and test splits from the UCI
    Machine Learning Repository, concatenates them, strips trailing dots
    from the income column, and drops rows with missing values. On any
    network or parsing error the function falls back to sklearn's
    ``fetch_openml`` with ``adult`` version 2.

    Returns:
        DataFrame with columns defined by ``ADULT_COLS``, with NaN rows
        removed and the index reset. The ``income`` column contains string
        values (``'<=50K'`` or ``'>50K'``).

    Raises:
        Exception: Propagated from ``fetch_openml`` if both the UCI download
            and the OpenML fallback fail.
    """
    try:
        dfs = []
        for url, skip in [
            (
                "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
                0,
            ),
            (
                "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
                1,
            ),
        ]:
            df = pd.read_csv(
                url,
                names=ADULT_COLS,
                na_values=" ?",
                skipinitialspace=True,
                skiprows=skip,
            )
            dfs.append(df)
        df = pd.concat(dfs, ignore_index=True)
        df["income"] = df["income"].str.rstrip(".").str.strip()
        return df.dropna().reset_index(drop=True)
    except Exception as e:
        print(f"UCI load failed ({e}). Falling back to fetch_openml...")
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml("adult", version=2, as_frame=True)
        df = (
            bunch.frame.rename(columns={"class": "income"})
            .dropna()
            .reset_index(drop=True)
        )
        return df


def load_d1() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load the California Housing dataset (D1, regression).
    Wraps sklearn's ``fetch_california_housing`` and returns the raw
    arrays without any preprocessing.

    Returns:
        Tuple of (X_full, y_full, feature_names) where:

        - X_full       : float64 ndarray of shape (N, 8).
        - y_full       : float64 ndarray of shape (N,), median house values.
        - feature_names: list of 8 feature name strings.
    """
    raw = fetch_california_housing()
    return raw.data, raw.target, list(raw.feature_names)


def preprocess_d1(
    X_full: np.ndarray, y_full: np.ndarray, seed_split: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Apply train/test split and StandardScaler to the D1 regression dataset.
    The scaler is fit on the training split only. Both splits are cast to
    float32 to match the MLP input dtype.

    Args:
        X_full: Feature matrix of shape (N, d) as returned by :func:`load_d1`.
        y_full: Target vector of shape (N,) as returned by :func:`load_d1`.
        seed_split: Random seed for the 80/20 train/test split.

    Returns:
        Tuple of (X_tr_s, X_te_s, y_tr, y_te, scaler) where:

        - X_tr_s : float32 scaled training features, shape (0.8·N, d).
        - X_te_s : float32 scaled test features, shape (0.2·N, d).
        - y_tr   : float32 training targets, shape (0.8·N,).
        - y_te   : float32 test targets, shape (0.2·N,).
        - scaler : fitted StandardScaler instance.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_full, y_full, test_size=0.2, random_state=seed_split
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    y_tr = y_tr.astype(np.float32)
    y_te = y_te.astype(np.float32)
    return X_tr_s, X_te_s, y_tr, y_te, scaler


def preprocess_d2(
    adult_df: pd.DataFrame, seed_split: int
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]
]:
    """
    Encode and scale the D2 Adult Census Income dataset for binary classification.
    Binarises the income target (``>50K`` = 1). Extracts and binarises the
    sensitive attributes (sex: Male=1, race: White=1) into a separate array.
    Applies one-hot encoding (drop_first=True) to categorical columns and
    StandardScaler (fit on train) to the six numeric columns only.

    Args:
        adult_df: Raw Adult DataFrame as returned by :func:`load_adult`.
        seed_split: Random seed for the stratified 80/20 train/test split.

    Returns:
        Tuple of (X_tr, X_te, y_tr, y_te, sens_tr, sens_te, feature_names) where:

        - X_tr         : float32 encoded+scaled training features, shape (0.8·N, d).
        - X_te         : float32 encoded+scaled test features, shape (0.2·N, d).
        - y_tr         : int64 binary training targets, shape (0.8·N,).
        - y_te         : int64 binary test targets, shape (0.2·N,).
        - sens_tr      : int64 sensitive-attribute training array, shape (0.8·N, 2).
        - sens_te      : int64 sensitive-attribute test array, shape (0.2·N, 2).
        - feature_names: list of d feature name strings after one-hot encoding.
    """
    y_full = (
        (adult_df["income"].astype(str).str.contains(">50K")).astype(np.int64).values
    )

    sensitive = adult_df[_ADULT_SENSITIVE].copy()
    sensitive["sex"] = (sensitive["sex"].astype(str).str.strip() == "Male").astype(
        np.int64
    )
    sensitive["race"] = (sensitive["race"].astype(str).str.strip() == "White").astype(
        np.int64
    )

    X_cat = pd.get_dummies(adult_df[_ADULT_CAT_COLS], drop_first=True).astype(
        np.float32
    )
    X_num = adult_df[_ADULT_NUM_COLS].astype(np.float32)
    X_full = pd.concat([X_num, X_cat], axis=1)
    feature_names: List[str] = list(X_full.columns)

    X_tr, X_te, y_tr, y_te, sens_tr, sens_te = train_test_split(
        X_full.values,
        y_full,
        sensitive.values,
        test_size=0.2,
        random_state=seed_split,
        stratify=y_full,
    )
    scaler = StandardScaler().fit(X_tr[:, : len(_ADULT_NUM_COLS)])
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    X_tr[:, : len(_ADULT_NUM_COLS)] = scaler.transform(X_tr[:, : len(_ADULT_NUM_COLS)])
    X_te[:, : len(_ADULT_NUM_COLS)] = scaler.transform(X_te[:, : len(_ADULT_NUM_COLS)])
    X_tr = X_tr.astype(np.float32)
    X_te = X_te.astype(np.float32)

    return X_tr, X_te, y_tr, y_te, sens_tr, sens_te, feature_names
