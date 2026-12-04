"""Train and evaluate the selected RBF SVM on raw session records."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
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
from sklearn.metrics import matthews_corrcoef

from src.data.data_module import load_data, split_data, get_cv_splits
from src.models.svm import build_rbf_svm


# configuration
C_VALUES = [0.5, 1.0, 1.5, 2.0, 10.0]
GAMMA_VALUES = [0.005, 0.01, 0.015, 0.02, 0.1]
N_COMPONENTS = 14
RANDOM_STATE = 42
MODEL_PATH = Path("artifacts/rbf_svm_pipeline.joblib")
OUTPUT_DIR = Path("reports/model")


# cross-validation

def cross_validate(data: dict, folds: list) -> tuple[dict, pd.DataFrame]:
    parameter_grid = [{"C": C, "gamma": gamma} for C in C_VALUES for gamma in GAMMA_VALUES]
    tasks = [(params, fold_id, fold) for params in parameter_grid for fold_id, fold in enumerate(folds, start=1)]
    scores = []

    for params, fold_id, (train_idx, val_idx) in tqdm(tasks, desc="RBF SVM cross-validation", unit="fit"):
        model = build_rbf_svm(C=params["C"], gamma=params["gamma"], n_components=N_COMPONENTS)
        X_train = data["X_train"].iloc[train_idx]
        X_val = data["X_train"].iloc[val_idx]
        y_train, y_val = data["y_train"][train_idx], data["y_train"][val_idx]

        model.fit(X_train, y_train)
        val_predictions = model.predict(X_val)
        scores.append({**params, "fold": fold_id, "fold_mcc": matthews_corrcoef(y_val, val_predictions)})

    fold_results = pd.DataFrame(scores)
    results = fold_results.groupby(["C", "gamma"], as_index=False).agg(
        mean_mcc=("fold_mcc", "mean"),
        std_mcc=("fold_mcc", "std"),
    ).sort_values(["mean_mcc", "std_mcc"], ascending=[False, True]).reset_index(drop=True)

    best_row = results.iloc[0]
    best_params = {"C": float(best_row["C"]), "gamma": float(best_row["gamma"])}

    print("\n=== ACCOUNT-GROUPED CROSS-VALIDATION ===")
    print(results.to_string(index=False, formatters={"mean_mcc": "{:.4f}".format, "std_mcc": "{:.4f}".format}))
    print(f"\nBest parameters: {best_params}")
    return best_params, results



# select classification threshold using validation data

def select_threshold(model, X: pd.DataFrame, y: np.ndarray) -> float:
    scores = model.decision_function(X)
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_values))
    threshold = float(thresholds[best_idx])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    plt.plot(recall, precision, linewidth=2, label=f"PR curve (AP = {average_precision_score(y, scores):.4f})")
    plt.scatter(recall[best_idx], precision[best_idx], color="red", s=75, zorder=3, label=f"Selected threshold (F1 = {f1_values[best_idx]:.4f})")
    plt.axhline(float(y.mean()), linestyle="--", alpha=0.6, label=f"Prevalence = {y.mean():.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("RBF SVM: Validation Precision-Recall Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rbf_precision_recall_curve.png", dpi=200)
    plt.close()

    print("\n=== VALIDATION THRESHOLD ===")
    print(f"Threshold: {threshold:.8f}")
    print(f"Precision: {precision[best_idx]:.4f} | Recall: {recall[best_idx]:.4f} | F1: {f1_values[best_idx]:.4f}")
    return threshold


# evaluate model

def evaluate_model(model, X: pd.DataFrame, y: np.ndarray, threshold: float, split_name: str) -> dict:
    scores = model.decision_function(X)
    predictions = (scores >= threshold).astype(int)
    metrics = {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "accuracy": float((predictions == y).mean()),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "threshold": float(threshold),
    }

    print(f"\n=== {split_name.upper()} PERFORMANCE ===")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    print("\nClassification report:")
    print(classification_report(y, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))
    return metrics


# train selected model

def train() -> None:
    X, y, groups = load_data()
    data = split_data(X, y, groups)
    folds = get_cv_splits(data)
    best_params, cv_results = cross_validate(data, folds)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUTPUT_DIR / "rbf_cv_results.csv", index=False)

    # fit preprocessing and PCA only on the training partition
    model = build_rbf_svm(C=best_params["C"], gamma=best_params["gamma"], n_components=N_COMPONENTS)
    with tqdm(total=1, desc="Final RBF SVM fit") as pbar:
        model.fit(data["X_train"], data["y_train"])
        pbar.update(1)

    threshold = select_threshold(model, data["X_val"], data["y_val"])
    validation_metrics = evaluate_model(model, data["X_val"], data["y_val"], threshold, "validation")
    test_metrics = evaluate_model(model, data["X_test"], data["y_test"], threshold, "test")

    fitted_preprocessor = model.named_steps["preprocessor"]
    fitted_svm = model.named_steps["model"]
    bundle = {
        "preprocessor": fitted_preprocessor,
        "model": fitted_svm,
        "threshold": threshold,
        "best_params": best_params,
        "metadata": {
            "model_type": "RBF SVM",
            "n_components": N_COMPONENTS,
            "raw_feature_engineering": ["numeric_features", "sensor_payload", "event_ts", "granted_permissions", "client_ua", "categorical_features"],
            "pca_fit_scope": "training partition only; independently refit in every CV fold",
            "threshold_selection": "maximum validation F1",
            "risk_score_type": "SVC decision_function margin; not a calibrated probability",
            "train_rows": int(len(data["y_train"])),
            "validation_rows": int(len(data["y_val"])),
            "test_rows": int(len(data["y_test"])),
            "train_accounts": int(len(np.unique(data["groups_train"]))),
            "best_cv_mcc": float(cv_results.iloc[0]["mean_mcc"]),
        },
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)

    metrics = {
        "best_params": best_params,
        "cross_validation": cv_results.to_dict(orient="records"),
        "validation": validation_metrics,
        "test": test_metrics,
        "pca_fit_scope": "training data only within each CV fold and final training fit",
    }
    (OUTPUT_DIR / "rbf_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    comparison = pd.DataFrame([{
        "model": "RBF SVM",
        "C": best_params["C"],
        "gamma": best_params["gamma"],
        "cv_mcc": float(cv_results.iloc[0]["mean_mcc"]),
        "cv_mcc_std": float(cv_results.iloc[0]["std_mcc"]),
        "val_ap": validation_metrics["average_precision"],
        "test_ap": test_metrics["average_precision"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "test_roc_auc": test_metrics["roc_auc"],
    }])
    comparison.to_csv(OUTPUT_DIR / "svm_comparison.csv", index=False)

    print(f"\nLeakage-free inference bundle saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {OUTPUT_DIR / 'rbf_metrics.json'}")


if __name__ == "__main__":
    train()
