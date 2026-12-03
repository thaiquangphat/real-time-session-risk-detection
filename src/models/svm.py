"""SVM estimators with fold-local raw feature processing and PCA."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.feature_pipeline import SessionPCAPreprocessor


def build_rbf_svm(C: float = 1.0, gamma: float | str = 0.01, n_components: int = 14) -> Pipeline:
    preprocessor = Pipeline([
        ("features", SessionPCAPreprocessor(n_components=n_components)),
        ("component_scaler", StandardScaler()),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", SVC(
            C=float(C),
            kernel="rbf",
            gamma=gamma,
            class_weight="balanced",
            cache_size=1000,
            probability=False,
        )),
    ])
