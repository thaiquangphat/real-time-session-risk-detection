"""Package the selected SVM together with its complete raw-to-PCA transform."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from src.data.feature_pipeline import N_COMPONENTS, SessionPCAPreprocessor

TRAIN_PATH = Path("data/raw/sessions_train.csv")
PCA_FEATURES_PATH = Path("reports/eda/pca_features.npz")
SOURCE_MODEL_PATH = Path("artifacts/rbf_svm.joblib")
OUTPUT_MODEL_PATH = Path("artifacts/rbf_svm_pipeline.joblib")


def export_model() -> Path:
    for path in (TRAIN_PATH, PCA_FEATURES_PATH, SOURCE_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", InconsistentVersionWarning)
        source_bundle = joblib.load(SOURCE_MODEL_PATH)
    version_warnings = [warning for warning in captured if issubclass(warning.category, InconsistentVersionWarning)]
    if version_warnings:
        raise RuntimeError(
            "The source SVM was saved with a different scikit-learn version. "
            "Use the pinned requirements before exporting the inference bundle."
        )

    model = source_bundle["model"]
    threshold = float(source_bundle["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("The source model decision threshold is not finite")
    if not np.array_equal(getattr(model, "classes_", []), np.array([0, 1])):
        raise ValueError("The source SVM must use classes [0, 1]")
    if getattr(model, "n_features_in_", None) != N_COMPONENTS:
        raise ValueError(
            f"The selected SVM expects {getattr(model, 'n_features_in_', None)} features, "
            f"but the configured PCA output has {N_COMPONENTS}."
        )

    training_frame = pd.read_csv(TRAIN_PATH)
    preprocessor = SessionPCAPreprocessor(n_components=N_COMPONENTS).fit(training_frame)
    reconstructed = preprocessor.transform(training_frame)

    with np.load(PCA_FEATURES_PATH, allow_pickle=False) as saved_features:
        reference = saved_features["X"]
    if reference.shape != reconstructed.shape or not np.allclose(reconstructed, reference, rtol=1e-8, atol=1e-8):
        difference = float(np.max(np.abs(reconstructed - reference))) if reconstructed.shape == reference.shape else float("inf")
        raise RuntimeError(
            "The reconstructed preprocessing does not match reports/eda/pca_features.npz. "
            f"Reconstructed shape={reconstructed.shape}, saved shape={reference.shape}, "
            f"maximum absolute difference={difference:.3e}. Refusing to package a mismatched model."
        )

    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "threshold": threshold,
        "metadata": {
            "model_type": "RBF SVM",
            "n_components": N_COMPONENTS,
            "training_rows": int(len(training_frame)),
            "input_feature_count": int(preprocessor.n_features_in_),
            "best_params": source_bundle.get("best_params", {}),
            "threshold_selection": "maximum validation F1",
            "risk_score_type": "SVC decision_function margin; not a calibrated probability",
            "scikit_learn_version": sklearn.__version__,
            "source_model": str(SOURCE_MODEL_PATH),
        },
    }

    OUTPUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_MODEL_PATH, compress=3)
    print(f"Inference bundle saved: {OUTPUT_MODEL_PATH}")
    print(f"Preprocessing verification: passed ({reconstructed.shape[0]} rows, {reconstructed.shape[1]} components)")
    print(f"SVM threshold: {threshold:.8f}")
    return OUTPUT_MODEL_PATH


def main() -> None:
    export_model()


if __name__ == "__main__":
    main()
