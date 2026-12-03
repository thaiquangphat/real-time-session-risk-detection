
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.data.tree_data_module import load_data, split_data, get_cv_splits, CATEGORICAL_FEATURES
from src.models.tree_models import build_tree_model


# configuration
PARAM_GRIDS = {
    "xgboost": [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 4, "learning_rate": 0.05},
        {"max_depth": 3, "learning_rate": 0.10},
        {"max_depth": 5, "learning_rate": 0.05},
    ],
    "catboost": [
        {"depth": 4, "learning_rate": 0.05},
        {"depth": 5, "learning_rate": 0.05},
        {"depth": 6, "learning_rate": 0.05},
        {"depth": 5, "learning_rate": 0.10},
    ],
    "lightgbm": [
        {"num_leaves": 15, "learning_rate": 0.05},
        {"num_leaves": 31, "learning_rate": 0.05},
        {"num_leaves": 15, "learning_rate": 0.10},
        {"num_leaves": 31, "learning_rate": 0.10},
    ],
}

MODEL_DIR = Path("artifacts")
OUTPUT_DIR = Path("reports/model")


# build and fit model
def fit_model(model, model_name: str, X: pd.DataFrame, y: np.ndarray) -> None:
    if model_name == "catboost":
        model.fit(X, y, cat_features=CATEGORICAL_FEATURES, verbose=False)
    else:
        model.fit(X, y)


# obtain positive-class scores
def get_scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


# cross-validation
def cross_validate(model_name: str, data: dict, folds: list, numerical_columns: list) -> tuple[dict, pd.DataFrame]:
    param_grid = PARAM_GRIDS[model_name]
    tasks = [(params, fold) for params in param_grid for fold in folds]
    scores = []

    for params, (train_idx, val_idx) in tqdm(tasks, desc=f"{model_name.upper()} CV", unit="fit"):
        X_train = data["X_train"].iloc[train_idx]
        y_train = data["y_train"][train_idx]
        X_val = data["X_train"].iloc[val_idx]
        y_val = data["y_train"][val_idx]

        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        model = build_tree_model(
            model_name, params, numerical_columns, CATEGORICAL_FEATURES, scale_pos_weight
        )
        fit_model(model, model_name, X_train, y_train)

        predictions = get_scores(model, X_val)
        scores.append({**params, "fold_ap": average_precision_score(y_val, predictions)})

    parameter_columns = list(param_grid[0].keys())
    results = pd.DataFrame(scores).groupby(parameter_columns, as_index=False).agg(
        mean_ap=("fold_ap", "mean"),
        std_ap=("fold_ap", "std"),
    ).sort_values("mean_ap", ascending=False).reset_index(drop=True)

    best_row = results.iloc[0]
    best_params = {
        col: type(param_grid[0][col])(best_row[col])
        for col in parameter_columns
    }

    print(f"\n=== {model_name.upper()} CV RESULTS ===")
    print(results.to_string(index=False))
    print(f"\nBest parameters: {best_params}")

    return best_params, results


# select threshold using validation data
def select_threshold(model, X: pd.DataFrame, y: np.ndarray, model_name: str) -> float:
    scores = get_scores(model, X)
    precision, recall, thresholds = precision_recall_curve(y, scores)

    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = np.argmax(f1_values)
    threshold = float(thresholds[best_idx])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    plt.plot(recall, precision, label=f"PR curve (AP = {average_precision_score(y, scores):.4f})")
    plt.scatter(recall[best_idx], precision[best_idx], color="red", s=70, label=f"Selected F1 = {f1_values[best_idx]:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name.upper()} Precision-Recall Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{model_name}_precision_recall_curve.png", dpi=200)
    plt.close()

    print(f"\n=== {model_name.upper()} THRESHOLD ===")
    print(f"Threshold: {threshold:.6f}")
    print(f"Validation precision: {precision[best_idx]:.4f}")
    print(f"Validation recall: {recall[best_idx]:.4f}")
    print(f"Validation F1: {f1_values[best_idx]:.4f}")

    return threshold


# evaluate model
def evaluate_model(model, X: pd.DataFrame, y: np.ndarray, threshold: float, split_name: str) -> dict:
    scores = get_scores(model, X)
    predictions = (scores >= threshold).astype(int)

    ap = average_precision_score(y, scores)
    auc = roc_auc_score(y, scores)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    print(f"\n=== {split_name.upper()} PERFORMANCE ===")
    print(f"Threshold: {threshold:.6f}")
    print(f"Average Precision: {ap:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(classification_report(y, predictions, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return {
        "average_precision": float(ap),
        "roc_auc": float(auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
    }


# train and evaluate one model
def run_experiment(model_name: str, data: dict, folds: list, numerical_columns: list) -> dict:
    best_params, cv_results = cross_validate(model_name, data, folds, numerical_columns)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUTPUT_DIR / f"{model_name}_cv_results.csv", index=False)

    y_train = data["y_train"]
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = build_tree_model(
        model_name, best_params, numerical_columns, CATEGORICAL_FEATURES, scale_pos_weight
    )

    with tqdm(total=1, desc=f"{model_name.upper()} training") as pbar:
        fit_model(model, model_name, data["X_train"], y_train)
        pbar.update(1)

    threshold = select_threshold(model, data["X_val"], data["y_val"], model_name)
    val_metrics = evaluate_model(model, data["X_val"], data["y_val"], threshold, "validation")
    test_metrics = evaluate_model(model, data["X_test"], data["y_test"], threshold, "test")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "threshold": threshold,
        "best_params": best_params,
        "categorical_features": CATEGORICAL_FEATURES,
    }, MODEL_DIR / f"{model_name}_model.joblib")

    return {
        "best_params": best_params,
        "cv_mean_ap": float(cv_results.iloc[0]["mean_ap"]),
        "validation": val_metrics,
        "test": test_metrics,
    }


# main
def train() -> None:
    X, y, groups = load_data()
    data = split_data(X, y, groups)

    folds = get_cv_splits(data)
    categorical_columns = CATEGORICAL_FEATURES
    numerical_columns = [col for col in X.columns if col not in categorical_columns]

    results = {}
    for model_name in ["xgboost", "catboost", "lightgbm"]:
        results[model_name] = run_experiment(model_name, data, folds, numerical_columns)

    comparison = pd.DataFrame([
        {
            "model": name,
            "best_params": str(result["best_params"]),
            "cv_ap": result["cv_mean_ap"],
            "val_ap": result["validation"]["average_precision"],
            "val_precision": result["validation"]["precision"],
            "val_recall": result["validation"]["recall"],
            "test_ap": result["test"]["average_precision"],
            "test_precision": result["test"]["precision"],
            "test_recall": result["test"]["recall"],
            "test_f1": result["test"]["f1"],
        }
        for name, result in results.items()
    ])

    print("\n=== TREE MODEL COMPARISON ===")
    print(comparison.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_DIR / "tree_model_comparison.csv", index=False)

    with open(OUTPUT_DIR / "tree_model_comparison.json", "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nResults saved to: {OUTPUT_DIR / 'tree_model_comparison.csv'}")


if __name__ == "__main__":
    train()
