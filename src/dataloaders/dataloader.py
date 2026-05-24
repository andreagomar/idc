# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
DataLoader class to load datasets from sklearn or from URL(s), then split into train/test.
"""


import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class DataSplit(object):
    """Container for train/test feature and target splits."""

    def __init__(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> None:
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names or []

    def __repr__(self) -> str:
        return (
            f"DataSplit(X_train={self.X_train.shape}, X_test={self.X_test.shape}, "
            f"y_train={self.y_train.shape}, y_test={self.y_test.shape}, "
            f"feature_names={self.feature_names})"
        )


class DataLoader:
    """Load raw datasets from sklearn or from URL(s), then split into train/test."""

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        logger: logging.Logger | None = None,
    ) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.logger = logger or logging.getLogger(__name__)

    def _log(self, message: str, level: int = logging.INFO) -> None:
        if self.logger:
            self.logger.log(level, message)
        else:
            print(message)

    def _validate_arrays(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"Features and targets must have the same number of rows: "
                f"{X_arr.shape[0]} != {y_arr.shape[0]}"
            )
        return X_arr.astype(np.float32), y_arr.astype(np.float32)

    def _split(self, X: np.ndarray, y: np.ndarray) -> DataSplit:
        X, y = self._validate_arrays(X, y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True,
        )
        return DataSplit(X_train, X_test, y_train, y_test)

    def _read_url(
        self,
        url: str,
        sep: str,
        header: int | list[int] | None | str,
        names: list[str] | None,
        comment: str,
        skipinitialspace: bool,
        na_values: Any,
    ) -> pd.DataFrame:
        if names is not None and header == "infer":
            header = None
        self._log(f"Loading URL dataset from {url}")
        return pd.read_csv(
            url,
            sep=sep,
            header=header,
            names=names,
            comment=comment,
            skipinitialspace=skipinitialspace,
            na_values=na_values,
        )

    def _extract_xy(
        self,
        frame: pd.DataFrame,
        label_column: int | str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(label_column, int):
            # Accept both positive and negative integer column indices
            label_column = frame.columns[label_column]
        if isinstance(label_column, str):
            if label_column not in frame.columns:
                raise ValueError(f"Label column '{label_column}' not found in dataset")
        X = frame.drop(columns=[label_column]).to_numpy()
        y = frame[label_column].to_numpy()
        return X, y

    def load_sklearn_dataset(
        self,
        dataset: Any,
        feature_names: list[str] | None = None,
    ) -> DataSplit:
        """Load an sklearn dataset object and split it into train/test."""
        if not hasattr(dataset, "data") or not hasattr(dataset, "target"):
            raise TypeError(
                "The sklearn dataset should expose .data and .target attributes"
            )
        X = dataset.data
        y = dataset.target
        names = feature_names or getattr(dataset, "feature_names", None) or []
        split = self._split(X, y)
        split.feature_names = list(names)
        self._log(
            f"Loaded sklearn dataset: X={split.X_train.shape[0] + split.X_test.shape[0]} rows, "
            f"features={split.X_train.shape[1]}, "
            f"train={split.X_train.shape}, test={split.X_test.shape}"
        )
        return split

    def load_url_dataset(
        self,
        urls: list[tuple[str, bool]],
        label_column: int | str = -1,
        feature_names: list[str] | None = None,
        sep: str = ",",
        header: int | list[int] | None | str = "infer",
        comment: str = "#",
        skipinitialspace: bool = True,
        na_values: Any = None,
    ) -> DataSplit:
        """Load a dataset from one or more URLs and split into train/test.

        If the URL list contains one or more items with the second value True,
        these are treated as explicit test files. If there are no explicit test
        files, the combined data will be split into train/test using `test_size`.
        """
        train_frames: list[pd.DataFrame] = []
        test_frames: list[pd.DataFrame] = []
        for url, is_test in urls:
            frame = self._read_url(
                url,
                sep=sep,
                header=header,
                names=feature_names,
                comment=comment,
                skipinitialspace=skipinitialspace,
                na_values=na_values,
            )
            if is_test:
                test_frames.append(frame)
            else:
                train_frames.append(frame)

        if test_frames and train_frames:
            train_frame = pd.concat(train_frames, ignore_index=True)
            test_frame = pd.concat(test_frames, ignore_index=True)
            X_train, y_train = self._extract_xy(train_frame, label_column)
            X_test, y_test = self._extract_xy(test_frame, label_column)
            split = DataSplit(
                X_train.astype(np.float32),
                X_test.astype(np.float32),
                y_train.astype(np.float32),
                y_test.astype(np.float32),
                feature_names or list(train_frame.columns.drop(label_column)),
            )
            self._log(
                f"Loaded URL train/test files: train={split.X_train.shape}, test={split.X_test.shape}"
            )
            return split

        all_frames = pd.concat(train_frames + test_frames, ignore_index=True)
        X, y = self._extract_xy(all_frames, label_column)
        split = self._split(X, y)
        split.feature_names = feature_names or list(
            all_frames.columns.drop(label_column)
        )
        self._log(
            f"Loaded URL dataset and split 80/20: total={all_frames.shape}, "
            f"train={split.X_train.shape}, test={split.X_test.shape}"
        )
        return split

    def load(
        self,
        source: Any,
        **kwargs: Any,
    ) -> DataSplit:
        """Automatically load either an sklearn dataset or a URL dataset list."""
        if hasattr(source, "data") and hasattr(source, "target"):
            return self.load_sklearn_dataset(source, **kwargs)
        if isinstance(source, list):
            return self.load_url_dataset(source, **kwargs)
        raise TypeError(
            "Unsupported source type. Provide an sklearn dataset object with "
            ".data and .target, or a list of (url, is_test) tuples."
        )
