"""Validate the trained RBF SVM inference bundle before streaming."""

from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path("artifacts/rbf_svm_pipeline.joblib")
REQUIRED_KEYS = {"preprocessor", "model", "threshold", "best_params", "metadata"}


def validate_model() -> Path:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained inference artifact not found: {MODEL_PATH}. Run `make train` first, "
            "then commit this artifact before submitting the repository."
        )

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not REQUIRED_KEYS.issubset(bundle):
        raise ValueError(f"Model bundle must contain: {sorted(REQUIRED_KEYS)}")

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    metadata = bundle["metadata"]
    threshold = float(bundle["threshold"])

    if not np.isfinite(threshold):
        raise ValueError("Model decision threshold is not finite")
    if not np.array_equal(getattr(model, "classes_", []), np.array([0, 1])):
        raise ValueError("RBF SVM must be fitted with classes [0, 1]")
    if getattr(model, "n_features_in_", None) != int(metadata["n_components"]):
        raise ValueError("SVM input dimension does not match preprocessing output")
    if not hasattr(preprocessor, "transform"):
        raise TypeError("Preprocessor must provide transform(raw_session_dataframe)")

    print(f"Validated model: {MODEL_PATH}")
    print(f"Model: {metadata.get('model_type', 'RBF SVM')}")
    print(f"PCA components: {metadata['n_components']}")
    print(f"Threshold: {threshold:.8f}")
    print(f"Preprocessing fields: {', '.join(metadata.get('raw_feature_engineering', []))}")
    return MODEL_PATH


def main() -> None:
    validate_model()


if __name__ == "__main__":
    main()
