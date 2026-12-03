
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


# build linear SVM
def build_linear_svm(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=False,
            class_weight="balanced",
            max_iter=20000,
            random_state=42,
        )),
    ])


# build RBF kernel SVM
def build_rbf_svm(C: float = 1.0, gamma: float | str = "scale") -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            class_weight="balanced",
            cache_size=1000,
            probability=False,
        )),
    ])
