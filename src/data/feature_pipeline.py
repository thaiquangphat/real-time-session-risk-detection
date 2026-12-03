"""Training-compatible feature engineering and PCA for raw session records."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "label"
IDENTIFIER_COLUMNS = ["session_id", "account_id"]
BASE_NUMERIC_COLUMNS = [
    "handshake_ms",
    "retry_count",
    "sensor_consistency",
    "session_duration_s",
    "scan_duration_ms",
    "visible_network_count",
    "battery_level",
    "storage_free_ratio",
    "ram_used_ratio",
    "process_count",
    "step_ratio",
    "hour_of_day",
    "noise_a",
    "noise_b",
    "noise_c",
]
CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]
UA_CATEGORICAL_COLUMNS = ["client_ua_os", "client_ua_channel", "client_ua_format"]
SENSOR_NAMES = ["accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot"]
SENSOR_METRICS = ["mean", "var", "n"]
PERMISSION_SPLIT = ";"


def _as_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    raise TypeError("SessionPCAPreprocessor expects a pandas DataFrame of raw session records")


def _safe_string(value: Any) -> str:
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    return str(value).strip()


def parse_sensor_payload(value: Any) -> dict[str, dict[str, float]]:
    """Parse a sensor JSON object; malformed payloads become empty readings."""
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

    parsed = {}
    for sensor in SENSOR_NAMES:
        stats = payload.get(sensor)
        if not isinstance(stats, dict):
            continue
        parsed[sensor] = {
            metric: pd.to_numeric(stats.get(metric), errors="coerce")
            for metric in SENSOR_METRICS
        }
    return parsed


def sensor_payload_is_valid(value: Any) -> bool:
    if isinstance(value, dict):
        return True
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        return isinstance(json.loads(value), dict)
    except (json.JSONDecodeError, TypeError):
        return False


def parse_permissions(value: Any) -> set[str]:
    text = _safe_string(value)
    if not text:
        return set()
    return {token.strip().lower() for token in text.split(PERMISSION_SPLIT) if token.strip()}


def parse_client_ua(value: Any) -> dict[str, Any]:
    """Normalize inconsistent GCApp user-agent formats into stable features."""
    text = _safe_string(value).lower()
    version_match = re.search(r"(?<!\d)(\d+)\.(\d+)\.(\d+)(?!\d)", text)
    os_match = re.search(r"\bos[_-]?([a-z])\b", text)

    if "gcapp/" in text:
        ua_format = "slash"
    elif re.search(r"\bgcapp-\d", text):
        ua_format = "dash"
    elif re.search(r"\bgcapp\s+v", text):
        ua_format = "space_v"
    else:
        ua_format = "unknown"

    channel = next((name for name in ("stable", "beta", "internal") if re.search(rf"\b{name}\b", text)), "unknown")
    return {
        "client_ua_major": float(version_match.group(1)) if version_match else np.nan,
        "client_ua_minor": float(version_match.group(2)) if version_match else np.nan,
        "client_ua_patch": float(version_match.group(3)) if version_match else np.nan,
        "client_ua_version_missing": float(version_match is None),
        "client_ua_os": f"os_{os_match.group(1)}" if os_match else "unknown",
        "client_ua_channel": channel,
        "client_ua_format": ua_format,
    }


class SessionPCAPreprocessor(BaseEstimator, TransformerMixin):
    """Engineer raw session fields and fit imputation, encoding, scaling and PCA.

    This transformer is intended to live inside an sklearn Pipeline. When the
    pipeline is cross-validated, every learned operation (permission vocabulary,
    imputers, encoders, scalers and PCA) is fitted only on that fold's training
    partition.
    """

    def __init__(self, n_components: int = 14):
        self.n_components = n_components

    def _permission_vocabulary(self, frame: pd.DataFrame) -> list[str]:
        vocabulary = set()
        for value in frame.get("granted_permissions", pd.Series(index=frame.index, dtype=object)):
            vocabulary.update(parse_permissions(value))
        return sorted(vocabulary)

    def _engineer_features(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = _as_frame(frame)
        numeric = pd.DataFrame(index=frame.index)
        categorical = pd.DataFrame(index=frame.index)

        # original numerical columns
        for column in BASE_NUMERIC_COLUMNS:
            values = frame[column] if column in frame.columns else pd.Series(np.nan, index=frame.index)
            numeric[column] = pd.to_numeric(values, errors="coerce")

        # sensor_payload: statistics, availability, and aggregate coverage
        sensor_records = [parse_sensor_payload(value) for value in frame.get("sensor_payload", pd.Series(index=frame.index, dtype=object))]
        sensor_counts = []
        for sensor in SENSOR_NAMES:
            present_values = []
            metric_values = {metric: [] for metric in SENSOR_METRICS}
            for readings in sensor_records:
                stats = readings.get(sensor)
                present_values.append(float(stats is not None))
                for metric in SENSOR_METRICS:
                    metric_values[metric].append(stats.get(metric, np.nan) if stats else np.nan)
            numeric[f"sensor_{sensor}_present"] = present_values
            for metric in SENSOR_METRICS:
                numeric[f"sensor_{sensor}_{metric}"] = metric_values[metric]
        for readings in sensor_records:
            sensor_counts.append(len(readings))
        numeric["sensor_count"] = sensor_counts
        numeric["sensor_coverage_ratio"] = np.asarray(sensor_counts, dtype=float) / len(SENSOR_NAMES)

        # event_ts: cyclic time features and an explicit missingness indicator
        timestamps = pd.to_datetime(frame.get("event_ts", pd.Series(index=frame.index, dtype=object)), errors="coerce", utc=True)
        hour = timestamps.dt.hour + timestamps.dt.minute / 60.0 + timestamps.dt.second / 3600.0
        weekday = timestamps.dt.dayofweek.astype(float)
        month = timestamps.dt.month.astype(float) - 1.0
        numeric["event_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        numeric["event_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        numeric["event_weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
        numeric["event_weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
        numeric["event_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        numeric["event_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
        numeric["event_is_weekend"] = np.where(weekday.notna(), (weekday >= 5).astype(float), np.nan)
        numeric["event_ts_missing"] = timestamps.isna().astype(float)

        # granted_permissions: learned multi-hot vocabulary plus summary counts
        permissions = [parse_permissions(value) for value in frame.get("granted_permissions", pd.Series(index=frame.index, dtype=object))]
        known = set(self.permission_vocabulary_)
        for permission in self.permission_vocabulary_:
            safe_name = re.sub(r"[^a-z0-9]+", "_", permission.lower()).strip("_")
            numeric[f"permission_{safe_name}"] = [float(permission in values) for values in permissions]
        numeric["permission_count"] = [len(values) for values in permissions]
        numeric["permission_unknown_count"] = [len(values - known) for values in permissions]
        numeric["permissions_missing"] = [float(not _safe_string(value)) for value in frame.get("granted_permissions", pd.Series(index=frame.index, dtype=object))]

        # client_ua: normalized version, OS, channel, and formatting convention
        ua_records = [parse_client_ua(value) for value in frame.get("client_ua", pd.Series(index=frame.index, dtype=object))]
        ua_frame = pd.DataFrame(ua_records, index=frame.index)
        for column in ("client_ua_major", "client_ua_minor", "client_ua_patch", "client_ua_version_missing"):
            numeric[column] = ua_frame[column]
        for column in UA_CATEGORICAL_COLUMNS:
            categorical[column] = ua_frame[column].astype("string").fillna("unknown").astype(str)

        # original categorical columns
        for column in CATEGORICAL_COLUMNS:
            values = frame[column] if column in frame.columns else pd.Series("__MISSING__", index=frame.index)
            categorical[column] = values.astype("string").str.strip().str.lower().replace("", pd.NA).fillna("__MISSING__").astype(str)

        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        return numeric, categorical

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SessionPCAPreprocessor":
        frame = _as_frame(X)
        self.base_numeric_columns_ = BASE_NUMERIC_COLUMNS.copy()
        self.permission_vocabulary_ = self._permission_vocabulary(frame)
        numeric, categorical = self._engineer_features(frame)

        # Remove columns that are entirely missing in this training fold only.
        numeric = numeric.dropna(axis=1, how="all")
        self.numeric_feature_columns_ = numeric.columns.tolist()
        self.categorical_feature_columns_ = categorical.columns.tolist()

        self.imputer_ = SimpleImputer(strategy="median")
        numeric_array = self.imputer_.fit_transform(numeric)
        self.numeric_scaler_ = StandardScaler()
        numeric_array = self.numeric_scaler_.fit_transform(numeric_array)

        try:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        except TypeError:  # scikit-learn < 1.2 compatibility
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float64)
        categorical_array = self.encoder_.fit_transform(categorical)
        self.categorical_scaler_ = StandardScaler()
        categorical_array = self.categorical_scaler_.fit_transform(categorical_array)

        feature_matrix = np.concatenate([numeric_array, categorical_array], axis=1)
        max_components = min(feature_matrix.shape)
        if not 1 <= self.n_components <= max_components:
            raise ValueError(f"n_components must be between 1 and {max_components}; got {self.n_components}")

        self.pca_ = PCA(n_components=self.n_components, svd_solver="full")
        self.pca_.fit(feature_matrix)
        self.n_features_in_ = len(frame.columns)
        self.n_features_out_ = self.n_components
        self.n_engineered_features_ = feature_matrix.shape[1]
        self.n_samples_seen_ = len(frame)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SessionPCAPreprocessor must be fitted before transform")

        numeric, categorical = self._engineer_features(_as_frame(X))
        numeric = numeric.reindex(columns=self.numeric_feature_columns_)
        categorical = categorical.reindex(columns=self.categorical_feature_columns_).fillna("__MISSING__")
        numeric_array = self.numeric_scaler_.transform(self.imputer_.transform(numeric))
        categorical_array = self.categorical_scaler_.transform(self.encoder_.transform(categorical))
        feature_matrix = np.concatenate([numeric_array, categorical_array], axis=1)
        transformed = self.pca_.transform(feature_matrix)

        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessing produced non-finite PCA features")
        return transformed

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SessionPCAPreprocessor must be fitted before requesting feature names")
        return np.asarray([f"PC{i + 1}" for i in range(self.n_components)], dtype=object)
