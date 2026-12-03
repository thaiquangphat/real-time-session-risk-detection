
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

from data.data_module import load_data, split_data, get_cv_splits
from models.svm import build_linear_svm, build_rbf_svm


# configuration
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
GAMMA_VALUES = [0.01, 0.1, "scale", 1.0]

MODEL_DIR = Path("artifacts")
OUTPUT_DIR = Path("reports/model")


# build model
def build_model(model_type: str, params: dict):
    if model_type == "linear":
        return build_linear_svm(C=params["C"])
    if model_type == "rbf":
        return build_rbf_svm(C=params["C"], gamma=params["gamma"])
    raise ValueError(f"Unknown model type: {model_type}")


# hyperparameter search
def cross_validate(model_type: str, data: dict, folds: list) -> tuple[dict, pd.DataFrame]:
    param_grid = (
        [{"C": C} for C in C_VALUES]
        if model_type == "linear"
        else [{"C": C, "gamma": gamma} for C in C_VALUES for gamma in GAMMA_VALUES]
    )

    scores = []
    tasks = [(params, fold) for params in param_grid for fold in folds]

    for params, (train_idx, val_idx) in tqdm(tasks, desc=f"{model_type.upper()} cross-validation", unit="fit"):
        model = build_model(model_type, params)
        model.fit(data["X_train"][train_idx], data["y_train"][train_idx])
        predictions = model.decision_function(data["X_train"][val_idx])
        scores.append({**params, "fold_ap": average_precision_score(data["y_train"][val_idx], predictions)})

    parameter_columns = ["C"] if model_type == "linear" else ["C", "gamma"]
    results = pd.DataFrame(scores).groupby(parameter_columns, as_index=False).agg(
        mean_ap=("fold_ap", "mean"),
        std_ap=("fold_ap", "std"),
    ).sort_values("mean_ap", ascending=False).reset_index(drop=True)

    best_row = results.iloc[0]
    best_params = {"C": float(best_row["C"])}
    if model_type == "rbf":
        best_params["gamma"] = best_row["gamma"]
        if isinstance(best_params["gamma"], np.generic):
            best_params["gamma"] = best_params["gamma"].item()

    print(f"\n=== {model_type.upper()} CV RESULTS ===")
    print(results.to_string(index=False))
    print(f"\nBest parameters: {best_params}")
    return best_params, results


# select classification threshold using validation data
def select_threshold(model, X: np.ndarray, y: np.ndarray, model_type: str) -> float:
    scores = model.decision_function(X)
    precision, recall, thresholds = precision_recall_curve(y, scores)

    # calculate F1 for every available threshold
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = np.argmax(f1_values)
    best_threshold = float(thresholds[best_idx])

    # calculate average precision
    ap = average_precision_score(y, scores)

    # visualize precision-recall curve
    plt.figure(figsize=(9, 6))
    plt.plot(recall, precision, linewidth=2, label=f"PR curve (AP = {ap:.4f})")
    plt.scatter(recall[best_idx], precision[best_idx], color="red", s=80, zorder=3, label=f"Best F1 = {f1_values[best_idx]:.4f}")
    plt.axhline(y.mean(), linestyle="--", alpha=0.6, label=f"Random baseline = {y.mean():.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_type.upper()} SVM: Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / f"{model_type}_precision_recall_curve.png", dpi=200)
    plt.show()
    plt.close()

    print(f"\n=== {model_type.upper()} THRESHOLD SELECTION ===")
    print(f"Selected threshold: {best_threshold:.6f}")
    print(f"Validation precision: {precision[best_idx]:.4f}")
    print(f"Validation recall: {recall[best_idx]:.4f}")
    print(f"Validation F1: {f1_values[best_idx]:.4f}")

    return best_threshold


# evaluate model
def evaluate_model(model, X: np.ndarray, y: np.ndarray, threshold: float, split_name: str) -> dict:
    scores = model.decision_function(X)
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
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification Report:")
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


# train and evaluate one approach
def run_experiment(model_type: str, data: dict, folds: list) -> dict:
    best_params, cv_results = cross_validate(model_type, data, folds)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUTPUT_DIR / f"{model_type}_cv_results.csv", index=False)

    # fit model using training data
    model = build_model(model_type, best_params)
    with tqdm(total=1, desc=f"{model_type.upper()} training") as pbar:
        model.fit(data["X_train"], data["y_train"])
        pbar.update(1)

    # select threshold using validation data
    threshold = select_threshold(model, data["X_val"], data["y_val"], model_type)

    val_metrics = evaluate_model(model, data["X_val"], data["y_val"], threshold, "validation")

    # evaluate once on held-out test data
    test_metrics = evaluate_model(model, data["X_test"], data["y_test"], threshold, "test")

    # save model and threshold together
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "threshold": threshold, "best_params": best_params},
        MODEL_DIR / f"{model_type}_svm_9pc.joblib",
    )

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

    results = {}
    for model_type in ["linear", "rbf"]:
        results[model_type] = run_experiment(model_type, data, folds)

    # compare both approaches
    comparison = pd.DataFrame([
        {
            "model": name,
            "best_params": str(result["best_params"]),
            "cv_ap": result["cv_mean_ap"],
            "val_ap": result["validation"]["average_precision"],
            "threshold": result["validation"]["threshold"],
            "test_ap": result["test"]["average_precision"],
            "test_precision": result["test"]["precision"],
            "test_recall": result["test"]["recall"],
            "test_f1": result["test"]["f1"],
            "test_roc_auc": result["test"]["roc_auc"],
        }
        for name, result in results.items()
    ])

    print("\n=== MODEL COMPARISON ===")
    print(comparison.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_DIR / "svm_comparison.csv", index=False)

    with open(OUTPUT_DIR / "svm_comparison.json", "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved comparison to: {OUTPUT_DIR / 'svm_comparison.csv'}")


if __name__ == "__main__":
    train()
