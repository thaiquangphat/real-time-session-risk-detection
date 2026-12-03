"""Training-compatible preprocessing for raw session records."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "label"
CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]
IDENTIFIER_COLUMNS = ["session_id", "account_id", "event_ts", "sensor_payload"]
N_COMPONENTS = 14


def parse_sensor_payload(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        payload = value
    elif isinstance(value, str) and value.strip():
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return {}
    else:
        return {}

    if not isinstance(payload, dict):
        return {}

    features = {}
    for sensor, stats in payload.items():
        if not isinstance(stats, dict):
            continue
        for metric, raw_value in stats.items():
            numeric_value = pd.to_numeric(raw_value, errors="coerce")
            if pd.notna(numeric_value):
                features[f"sensor_{sensor}_{metric}"] = float(numeric_value)
    return features


def sensor_payload_is_valid(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        return isinstance(json.loads(value), dict)
    except (json.JSONDecodeError, TypeError):
        return False


class SessionPCAPreprocessor:
    """Reproduce the preprocessing used to create the saved 14-PC SVM inputs."""

    def __init__(self, n_components: int = N_COMPONENTS):
        self.n_components = n_components
        self.is_fitted_ = False

    def _categorical_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        categorical = df.reindex(columns=CATEGORICAL_COLUMNS).copy()
        for column in CATEGORICAL_COLUMNS:
            categorical[column] = (
                categorical[column].astype("string").str.strip()
                .replace("", pd.NA).fillna("__MISSING__").astype(str)
            )
        return categorical

    def _numerical_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        base = pd.DataFrame(index=df.index)
        for column in self.base_numeric_columns_:
            if column in df.columns:
                base[column] = pd.to_numeric(df[column], errors="coerce")
            else:
                base[column] = np.nan

        sensor_records = [parse_sensor_payload(value) for value in df.get("sensor_payload", pd.Series(index=df.index, dtype=object))]
        sensors = pd.DataFrame.from_records(sensor_records, index=df.index)
        numerical = pd.concat([base, sensors], axis=1)
        numerical = numerical.reindex(columns=self.numerical_feature_columns_)
        return numerical.replace([np.inf, -np.inf], np.nan)

    def fit(self, df: pd.DataFrame) -> "SessionPCAPreprocessor":
        excluded = {TARGET_COLUMN, *CATEGORICAL_COLUMNS, *IDENTIFIER_COLUMNS}
        self.base_numeric_columns_ = [
            column for column in df.select_dtypes(include=np.number).columns
            if column not in excluded
        ]

        numerical = self._numerical_frame_for_fit(df)
        numerical = numerical.dropna(axis=1, how="all")
        self.numerical_feature_columns_ = numerical.columns.tolist()

        self.imputer_ = SimpleImputer(strategy="median")
        numerical_array = self.imputer_.fit_transform(numerical)
        self.numerical_scaler_ = StandardScaler()
        numerical_array = self.numerical_scaler_.fit_transform(numerical_array)

        categorical = self._categorical_frame(df)
        try:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        except TypeError:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float64)
        categorical_array = self.encoder_.fit_transform(categorical)
        self.categorical_scaler_ = StandardScaler()
        categorical_array = self.categorical_scaler_.fit_transform(categorical_array)

        feature_matrix = np.concatenate([numerical_array, categorical_array], axis=1)
        self.pca_ = PCA(n_components=None, svd_solver="full")
        self.pca_.fit(feature_matrix)
        if not 1 <= self.n_components <= min(feature_matrix.shape):
            raise ValueError(f"n_components must be between 1 and {min(feature_matrix.shape)}")

        self.feature_names_ = self.numerical_feature_columns_ + self.encoder_.get_feature_names_out(CATEGORICAL_COLUMNS).tolist()
        self.n_features_in_ = len(self.feature_names_)
        self.is_fitted_ = True
        return self

    def _numerical_frame_for_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        base = df[self.base_numeric_columns_].apply(pd.to_numeric, errors="coerce")
        sensor_records = [parse_sensor_payload(value) for value in df["sensor_payload"]]
        sensors = pd.DataFrame.from_records(sensor_records, index=df.index)
        return pd.concat([base, sensors], axis=1).replace([np.inf, -np.inf], np.nan)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("SessionPCAPreprocessor must be fitted before transform")

        numerical = self._numerical_frame(df)
        numerical_array = self.imputer_.transform(numerical)
        numerical_array = self.numerical_scaler_.transform(numerical_array)

        categorical = self._categorical_frame(df)
        categorical_array = self.encoder_.transform(categorical)
        categorical_array = self.categorical_scaler_.transform(categorical_array)

        feature_matrix = np.concatenate([numerical_array, categorical_array], axis=1)
        transformed = self.pca_.transform(feature_matrix)[:, :self.n_components]
        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessing produced non-finite PCA features")
        return transformed

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
