"""Load raw sessions and create account-disjoint train/validation/test splits."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

DATA_PATH = Path("data/raw/sessions_train.csv")
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
N_SPLITS = 4
N_GROUP_SPLIT_CANDIDATES = 500


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA_PATH)
    required_columns = {"label", "session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions", "client_ua"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df["label"].isna().any() or not df["label"].isin([0, 1]).all():
        raise ValueError("Training labels must be non-missing binary values (0 or 1)")
    if df["account_id"].isna().any():
        raise ValueError("account_id contains missing values; group-aware evaluation requires account IDs")

    y = df["label"].to_numpy(dtype=np.int64)
    groups = df["account_id"].astype(str).to_numpy()
    X = df.drop(columns=["label", "session_id", "account_id"]).copy()

    print("\n=== RAW DATASET ===")
    print(f"Samples: {len(X)} | Raw columns: {X.shape[1]}")
    print(f"Positive: {(y == 1).sum()} | Negative: {(y == 0).sum()} | Positive rate: {y.mean():.2%}")
    print(f"Unique accounts: {len(np.unique(groups))}")
    print("Raw engineered fields: event_ts, sensor_payload, granted_permissions, client_ua")
    return X, y, groups


def _best_group_holdout(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, test_size: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Choose a group-disjoint holdout close to target size and label prevalence."""
    splitter = GroupShuffleSplit(n_splits=N_GROUP_SPLIT_CANDIDATES, test_size=test_size, random_state=random_state)
    target_rate = float(y.mean())
    best_split = None
    best_score = float("inf")

    for train_idx, holdout_idx in splitter.split(X, y, groups):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[holdout_idx])) < 2:
            continue
        size_error = abs(len(holdout_idx) / len(y) - test_size)
        prevalence_error = abs(float(y[holdout_idx].mean()) - target_rate)
        score = size_error + 2.0 * prevalence_error
        if score < best_score:
            best_score = score
            best_split = (train_idx, holdout_idx)

    if best_split is None:
        raise ValueError("Could not create a group-disjoint split containing both classes; inspect account/label distribution")
    return best_split


def split_data(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> dict:
    if len(X) != len(y) or len(y) != len(groups):
        raise ValueError("Features, labels, and account groups must have equal lengths")

    train_val_idx, test_idx = _best_group_holdout(X, y, groups, TEST_SIZE, RANDOM_STATE)
    relative_val_size = VAL_SIZE / (1.0 - TEST_SIZE)
    train_rel, val_rel = _best_group_holdout(
        X.iloc[train_val_idx], y[train_val_idx], groups[train_val_idx], relative_val_size, RANDOM_STATE + 1
    )
    train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]

    train_groups, val_groups, test_groups = groups[train_idx], groups[val_idx], groups[test_idx]
    if set(train_groups) & set(val_groups) or set(train_groups) & set(test_groups) or set(val_groups) & set(test_groups):
        raise RuntimeError("Account leakage detected between train, validation and test splits")

    data = {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "y_train": y[train_idx],
        "X_val": X.iloc[val_idx].reset_index(drop=True),
        "y_val": y[val_idx],
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_test": y[test_idx],
        "groups_train": groups[train_idx],
        "groups_val": groups[val_idx],
        "groups_test": groups[test_idx],
    }

    print("\n=== ACCOUNT-GROUPED DATA SPLIT ===")
    for name in ("train", "val", "test"):
        labels = data[f"y_{name}"]
        split_groups = data["groups_train"] if name == "train" else (val_groups if name == "val" else test_groups)
        print(f"{name.upper():5s}: {len(labels):5d} rows | {len(np.unique(split_groups)):5d} accounts | positive rate: {labels.mean():.2%}")
        if len(np.unique(labels)) < 2:
            raise ValueError(f"{name} split contains only one class")
    return data


def get_cv_splits(data: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    X, y, groups = data["X_train"], data["y_train"], data["groups_train"]
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(X, y, groups))

    print("\n=== GROUPED CV FOLDS ===")
    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
            raise ValueError(f"CV fold {fold_id} contains only one class")
        train_accounts = set(groups[train_idx])
        val_accounts = set(groups[val_idx])
        if train_accounts & val_accounts:
            raise RuntimeError(f"Account leakage detected in CV fold {fold_id}")
        print(f"Fold {fold_id}: {len(train_idx)} train | {len(val_idx)} validation | "
              f"positive rate: {y[val_idx].mean():.2%} | accounts: {len(val_accounts)}")
    return folds
