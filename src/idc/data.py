# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ADULT_COLS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income',
]

_ADULT_NUM_COLS = ['age', 'fnlwgt', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
_ADULT_CAT_COLS = ['workclass', 'education', 'marital_status', 'occupation', 'relationship', 'native_country']
_ADULT_SENSITIVE = ['sex', 'race']


def load_adult() -> pd.DataFrame:
    """Load Adult Census Income from UCI. Falls back to fetch_openml on network failure."""
    try:
        dfs = []
        for url, skip in [
            ('https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data', 0),
            ('https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test', 1),
        ]:
            df = pd.read_csv(url, names=ADULT_COLS, na_values=' ?',
                             skipinitialspace=True, skiprows=skip)
            dfs.append(df)
        df = pd.concat(dfs, ignore_index=True)
        df['income'] = df['income'].str.rstrip('.').str.strip()
        return df.dropna().reset_index(drop=True)
    except Exception as e:
        print(f'UCI load failed ({e}). Falling back to fetch_openml...')
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml('adult', version=2, as_frame=True)
        df = bunch.frame.rename(columns={'class': 'income'}).dropna().reset_index(drop=True)
        return df


def load_d1():
    """Return (X_full, y_full, feature_names) for California Housing."""
    raw = fetch_california_housing()
    return raw.data, raw.target, list(raw.feature_names)


def preprocess_d1(X_full: np.ndarray, y_full: np.ndarray, seed_split: int):
    """Train/test split + StandardScaler for D1 (regression).

    Returns (X_tr_s, X_te_s, y_tr, y_te, scaler).
    Scaler is fit on train only; both splits are float32.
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


def preprocess_d2(adult_df: pd.DataFrame, seed_split: int):
    """One-hot encode + scale D2 (Adult Census Income, binary classification).

    Returns (X_tr, X_te, y_tr, y_te, sens_tr, sens_te, feature_names).
    Sensitive columns (sex, race) are binarized and returned separately.
    Numeric columns are standardized; categorical columns are one-hot encoded (drop_first=True).
    """
    y_full = (adult_df['income'].astype(str).str.contains('>50K')).astype(np.int64).values

    sensitive = adult_df[_ADULT_SENSITIVE].copy()
    sensitive['sex'] = (sensitive['sex'].astype(str).str.strip() == 'Male').astype(np.int64)
    sensitive['race'] = (sensitive['race'].astype(str).str.strip() == 'White').astype(np.int64)

    X_cat = pd.get_dummies(adult_df[_ADULT_CAT_COLS], drop_first=True).astype(np.float32)
    X_num = adult_df[_ADULT_NUM_COLS].astype(np.float32)
    X_full = pd.concat([X_num, X_cat], axis=1)
    feature_names = list(X_full.columns)

    X_tr, X_te, y_tr, y_te, sens_tr, sens_te = train_test_split(
        X_full.values, y_full, sensitive.values,
        test_size=0.2, random_state=seed_split, stratify=y_full,
    )
    scaler = StandardScaler().fit(X_tr[:, :len(_ADULT_NUM_COLS)])
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    X_tr[:, :len(_ADULT_NUM_COLS)] = scaler.transform(X_tr[:, :len(_ADULT_NUM_COLS)])
    X_te[:, :len(_ADULT_NUM_COLS)] = scaler.transform(X_te[:, :len(_ADULT_NUM_COLS)])
    X_tr = X_tr.astype(np.float32)
    X_te = X_te.astype(np.float32)

    return X_tr, X_te, y_tr, y_te, sens_tr, sens_te, feature_names
