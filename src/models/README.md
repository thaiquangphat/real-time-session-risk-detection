# `src/models/`

`svm.py` defines the selected **RBF-kernel SVC** as a scikit-learn `Pipeline`:

1. `SessionPCAPreprocessor` — feature engineering, imputation, one-hot encoding, scaling, and 14-component PCA.
2. `StandardScaler` — scales the PCA components.
3. `SVC(kernel="rbf", class_weight="balanced", probability=False)` — returns a decision margin.

The checked-in model uses `C=0.5` and `gamma=0.015`. Hyperparameters are selected by mean four-fold account-grouped CV MCC; the classification threshold is chosen separately on the validation split by maximum F1.

The model is serialized as `artifacts/rbf_svm_pipeline.joblib`, including the fitted preprocessing pipeline, fitted SVC, threshold, selected parameters, and metadata. `src/streaming/spark_consumer.py` loads this exact bundle for inference.

See [`reports/model/README.md`](../../reports/model/README.md) for feature details, evaluation metrics, confusion matrices, model-selection rationale, and limitations.
