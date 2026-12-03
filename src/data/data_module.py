
from pathlib import Path

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

DATA_PATH = Path("reports/eda/pca_features.npz")
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
N_FEATURES = 14
N_SPLITS = 5


# load processed data
def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with np.load(DATA_PATH, allow_pickle=False) as data:
        X, y = data["X"], data["y"].astype(int)
        groups = data["groups"].astype(str) if "groups" in data.files else None

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} features, got {X.shape}")
    if len(X) != len(y) or (groups is not None and len(groups) != len(y)):
        raise ValueError("Features, labels, and groups must have equal lengths")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary (0 or 1)")

    print("\n=== DATASET ===")
    print(f"Samples: {len(X)} | Features: {X.shape[1]}")
    print(f"Positive: {(y == 1).sum()} | Negative: {(y == 0).sum()}")
    print(f"Account groups: {len(np.unique(groups)) if groups is not None else 'Unavailable'}")
    return X, y, groups


# split train, validation and test data
def split_data(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> dict:
    indices = np.arange(len(y))

    if groups is None:
        train_val_idx, test_idx = train_test_split(
            indices, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=VAL_SIZE / (1 - TEST_SIZE),
            stratify=y[train_val_idx], random_state=RANDOM_STATE
        )
    else:
        outer = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        train_val_idx, test_idx = next(outer.split(X, y, groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=RANDOM_STATE)
        train_rel, val_rel = next(inner.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx]))
        train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]

        train_groups, val_groups, test_groups = groups[train_idx], groups[val_idx], groups[test_idx]
        assert not set(train_groups) & set(val_groups)
        assert not set(train_groups) & set(test_groups)
        assert not set(val_groups) & set(test_groups)

    data = {
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_val": X[val_idx], "y_val": y[val_idx],
        "X_test": X[test_idx], "y_test": y[test_idx],
        "groups_train": groups[train_idx] if groups is not None else None,
    }

    print("\n=== DATA SPLIT ===")
    for name in ["train", "val", "test"]:
        labels = data[f"y_{name}"]
        print(f"{name.upper():5s}: {len(labels):5d} samples | positive rate: {labels.mean():.2%}")
        if np.unique(labels).size != 2:
            raise ValueError(f"{name} split contains only one class")

    return data


# generate cross-validation folds
def get_cv_splits(data: dict) -> list:
    X, y, groups = data["X_train"], data["y_train"], data["groups_train"]

    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        folds = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        folds = list(splitter.split(X, y))

    for train_idx, val_idx in folds:
        if len(np.unique(y[train_idx])) != 2 or len(np.unique(y[val_idx])) != 2:
            raise ValueError("A cross-validation fold contains only one class")

    return folds
