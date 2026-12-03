"""Raw engineered features for optional tree-model comparisons."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

DATA_PATH = Path("data/raw/sessions_train.csv")
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
N_SPLITS = 5

NUMERIC_COLUMNS = [
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level", "storage_free_ratio",
    "ram_used_ratio", "process_count", "step_ratio", "hour_of_day", "noise_a", "noise_b", "noise_c",
]
SENSOR_NAMES = ["accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot"]
SENSOR_METRICS = ["mean", "var", "n"]
PERMISSION_NAMES = [
    "accounts", "camera", "contacts", "loc.coarse", "loc.fine",
    "net.state", "phone.state", "sms", "storage.read", "wifi.state",
]
CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]
CATEGORICAL_FEATURES = CATEGORICAL_COLUMNS + ["client_ua_format"]


def parse_sensor_payload(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        payload = value
    else:
        try:
            payload = json.loads(value) if isinstance(value, str) and value.strip() else {}
        except (json.JSONDecodeError, TypeError):
            payload = {}
    if not isinstance(payload, dict):
        return {}

    features = {}
    for sensor in SENSOR_NAMES:
        stats = payload.get(sensor)
        if not isinstance(stats, dict):
            continue
        for metric in SENSOR_METRICS:
            number = pd.to_numeric(stats.get(metric), errors="coerce")
            features[f"sensor_{sensor}_{metric}"] = float(number) if pd.notna(number) else np.nan
    return features


def parse_client_ua(value: Any) -> dict:
    text = str(value).strip().lower() if pd.notna(value) else ""
    version = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if "gcapp/" in text:
        ua_format = "slash"
    elif "gcapp-" in text:
        ua_format = "dash"
    elif re.search(r"gcapp\s+v", text):
        ua_format = "space"
    else:
        ua_format = "unknown"
    return {
        "client_ua_major": int(version.group(1)) if version else np.nan,
        "client_ua_minor": int(version.group(2)) if version else np.nan,
        "client_ua_patch": int(version.group(3)) if version else np.nan,
        "client_ua_format": ua_format,
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    required = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [
        "event_ts", "sensor_payload", "granted_permissions", "client_ua",
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    numerical = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    sensors = pd.DataFrame(
        [parse_sensor_payload(value) for value in df["sensor_payload"]], index=df.index,
    )
    timestamp = pd.to_datetime(df["event_ts"], utc=True, errors="coerce")
    hour = timestamp.dt.hour + timestamp.dt.minute / 60
    weekday = timestamp.dt.dayofweek
    time_features = pd.DataFrame({
        "event_hour_sin": np.sin(2 * np.pi * hour / 24),
        "event_hour_cos": np.cos(2 * np.pi * hour / 24),
        "event_weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "event_weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "event_is_weekend": weekday.ge(5).where(weekday.notna()),
    }, index=df.index)

    permission_sets = [set(str(value).split(";")) if pd.notna(value) else set() for value in df["granted_permissions"]]
    permission_features = pd.DataFrame({
        f"permission_{name.replace('.', '_')}": [int(name in values) for values in permission_sets]
        for name in PERMISSION_NAMES
    }, index=df.index)
    permission_features["permission_count"] = [len(values.intersection(PERMISSION_NAMES)) for values in permission_sets]

    ua_features = pd.DataFrame([parse_client_ua(value) for value in df["client_ua"]], index=df.index)
    categorical = df[CATEGORICAL_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        categorical[column] = categorical[column].astype("string").str.strip().str.lower().fillna("__missing__").astype(str)
    categorical["client_ua_format"] = ua_features["client_ua_format"]

    features = pd.concat([
        numerical, sensors, time_features, permission_features,
        ua_features.drop(columns="client_ua_format"), categorical,
    ], axis=1)
    return features.replace([np.inf, -np.inf], np.nan)


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(DATA_PATH)
    X = build_features(frame)
    y = frame["label"].to_numpy(dtype=np.int64)
    groups = frame["account_id"].fillna("__missing_account__").astype(str).to_numpy()
    print("\n=== TREE DATASET ===")
    print(f"Samples: {len(X)} | Features: {X.shape[1]}")
    print(f"Categorical features: {CATEGORICAL_FEATURES}")
    print(f"Account groups: {len(np.unique(groups))}")
    print(f"Positive samples: {(y == 1).sum()}")
    return X, y, groups


def split_data(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> dict:
    outer = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(outer.split(X, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=RANDOM_STATE)
    train_rel, val_rel = next(inner.split(X.iloc[train_val_idx], y[train_val_idx], groups[train_val_idx]))
    train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]

    group_sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
    if any(group_sets[i].intersection(group_sets[j]) for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError("Account leakage detected across data splits")

    data = {
        "X_train": X.iloc[train_idx].reset_index(drop=True), "y_train": y[train_idx],
        "X_val": X.iloc[val_idx].reset_index(drop=True), "y_val": y[val_idx],
        "X_test": X.iloc[test_idx].reset_index(drop=True), "y_test": y[test_idx],
        "groups_train": groups[train_idx],
    }
    print("\n=== TREE DATA SPLIT ===")
    for name in ("train", "val", "test"):
        labels = data[f"y_{name}"]
        print(f"{name.upper():5s}: {len(labels):5d} rows | positive rate: {labels.mean():.2%}")
        if np.unique(labels).size != 2:
            raise ValueError(f"{name} split contains only one class")
    return data


def get_cv_splits(data: dict) -> list:
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(data["X_train"], data["y_train"], data["groups_train"]))
    for train_idx, val_idx in folds:
        if np.unique(data["y_train"][train_idx]).size != 2 or np.unique(data["y_train"][val_idx]).size != 2:
            raise ValueError("A cross-validation fold contains only one class")
    return folds
