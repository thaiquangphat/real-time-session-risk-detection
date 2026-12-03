"""Exploratory PCA visualization only; model training fits PCA inside each fold.

The generated PCA files are for inspection and are not consumed by src.train.
"""


import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/sessions_train.csv")
OUTPUT_DIR = Path("reports/eda")
TARGET_COLUMN = "label"

CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]
IDENTIFIER_COLUMNS = ["session_id", "account_id", "event_ts", "sensor_payload"]

STANDARDIZE_ONE_HOT = True

N_COMPONENTS = 14  # number of principal components to retain

# processing sensor_payload
def parse_sensor_payload(value: Any) -> dict[str, float]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}

    features = {}
    for sensor, stats in payload.items():
        if not isinstance(stats, dict):
            continue
        for metric, raw in stats.items():
            num_value = pd.to_numeric(raw, errors="coerce")
            if pd.notna(num_value):
                features[f"sensor_{sensor}_{metric}"] = float(num_value)
    return features


def extract_sensor_features(df: pd.DataFrame) -> pd.DataFrame:
    records = [parse_sensor_payload(value) for value in df["sensor_payload"]]
    return pd.DataFrame.from_records(records, index=df.index)


# load processed data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required_columns = [TARGET_COLUMN, *CATEGORICAL_COLUMNS, *IDENTIFIER_COLUMNS]
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


# build numerical features
def build_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    excluded_columns = {TARGET_COLUMN, *CATEGORICAL_COLUMNS, *IDENTIFIER_COLUMNS}
    numerical_columns = [col for col in df.select_dtypes(include=np.number).columns if col not in excluded_columns]
    numerical_features = pd.concat([df[numerical_columns], extract_sensor_features(df)], axis=1)
    numerical_features = numerical_features.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")

    print("\n=== NUMERICAL FEATURES ===")
    print(f"Original numerical features: {len(numerical_columns)}")
    print(f"Sensor-derived features: {numerical_features.shape[1] - len(numerical_columns)}")
    print(f"Total numerical features: {numerical_features.shape[1]}")
    return numerical_features


# build categorical features
def build_categorical_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    categorical_features = df[CATEGORICAL_COLUMNS].copy()
    for col in CATEGORICAL_COLUMNS:
        categorical_features[col] = categorical_features[col].astype("string").str.strip().replace("", pd.NA).fillna("__MISSING__").astype(str)

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float64)

    encoded_features = encoder.fit_transform(categorical_features)
    feature_names = encoder.get_feature_names_out(CATEGORICAL_COLUMNS).tolist()

    if STANDARDIZE_ONE_HOT:
        encoded_features = StandardScaler().fit_transform(encoded_features)

    print("\n=== CATEGORICAL FEATURES ===")
    for col, categories in zip(CATEGORICAL_COLUMNS, encoder.categories_):
        print(f"{col}: {len(categories)} categories")
    print(f"Total one-hot features: {encoded_features.shape[1]}")
    return encoded_features, feature_names


# construct feature vector
def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    numerical_features = build_numerical_features(df)
    numerical_names = numerical_features.columns.tolist()
    numerical_features = SimpleImputer(strategy="median").fit_transform(numerical_features)
    numerical_features = StandardScaler().fit_transform(numerical_features)

    categorical_features, categorical_names = build_categorical_features(df)
    X = np.concatenate([numerical_features, categorical_features], axis=1)
    feature_names = numerical_names + categorical_names

    print("\n=== FEATURE MATRIX ===")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    return X, feature_names


# perform PCA
def analyze_pca(df: pd.DataFrame, X: np.ndarray, y: pd.Series) -> np.ndarray:
    if N_COMPONENTS < 2 or N_COMPONENTS > min(X.shape):
        raise ValueError(f"N_COMPONENTS must be between 2 and {min(X.shape)}")

    pca = PCA(n_components=None, svd_solver="full")
    pca.fit(X)

    results = pd.DataFrame({
        "component": np.arange(1, len(pca.singular_values_) + 1),
        "singular_value": pca.singular_values_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
    })

    print("\n=== PCA SINGULAR VALUES ===")
    print(results.to_string(index=False, formatters={
        "singular_value": "{:.6f}".format,
        "explained_variance_ratio": "{:.6%}".format,
        "cumulative_variance_ratio": "{:.6%}".format,
    }))

    X_all_pca = pca.transform(X)
    X_pca = X_all_pca[:, :N_COMPONENTS]

    # visualize first two principal components
    labels = y.to_numpy()
    X_2d = X_all_pca[:, :2]

    fig, ax = plt.subplots(figsize=(10, 7))
    for label in np.unique(labels):
        mask = labels == label
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], label=f"Label {label}", alpha=0.4, s=15)

    ax.set_title("PCA Projection: First Two Principal Components")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / "pca_exploration_2d.png", dpi=200)
    plt.show()

    # save exploratory PCA projection
    groups = df["account_id"].astype("string").fillna("__MISSING__").to_numpy(dtype=np.str_)
    np.savez_compressed(OUTPUT_DIR / "pca_exploration.npz", X=X_pca.astype(np.float64), y=labels.astype(np.int64), groups=groups)
    feature_df = pd.DataFrame(X_pca, columns=[f"PC{i+1}" for i in range(N_COMPONENTS)])
    feature_df.insert(0, TARGET_COLUMN, labels)
    feature_df.to_csv(OUTPUT_DIR / "pca_exploration.csv", index=False)

    results.to_csv(OUTPUT_DIR / "pca_exploration_singular_values.csv", index=False)

    print(f"\nSaved PCA features: {X_pca.shape}")
    print(f"Saved visualization: {OUTPUT_DIR / 'pca_exploration_2d.png'}")

    return X_pca


# main
def main() -> None:
    df = load_data()
    X, feature_names = build_feature_matrix(df)
    y = df[TARGET_COLUMN]
    X_pca = analyze_pca(df, X, y)


if __name__ == "__main__":
    main()
