"""Optional XGBoost, CatBoost and LightGBM model builders."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier


def build_preprocessor(numerical_columns: list, categorical_columns: list) -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("categorical", encoder, categorical_columns),
        ("numerical", "passthrough", numerical_columns),
    ])


def build_xgboost(params: dict, numerical_columns: list, categorical_columns: list, scale_pos_weight: float) -> Pipeline:
    preprocessor = build_preprocessor(numerical_columns, categorical_columns)
    model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_estimators=500,
        learning_rate=float(params["learning_rate"]), max_depth=int(params["max_depth"]),
        min_child_weight=3, subsample=0.85, colsample_bytree=0.85, reg_lambda=3.0,
        scale_pos_weight=scale_pos_weight, n_jobs=-1, random_state=42, verbosity=0,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def build_catboost(params: dict) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=500, depth=int(params["depth"]), learning_rate=float(params["learning_rate"]),
        loss_function="Logloss", auto_class_weights="Balanced", l2_leaf_reg=5.0,
        random_seed=42, thread_count=-1, verbose=False, allow_writing_files=False,
    )


def build_lightgbm(params: dict, numerical_columns: list, categorical_columns: list, scale_pos_weight: float) -> Pipeline:
    preprocessor = build_preprocessor(numerical_columns, categorical_columns)
    model = LGBMClassifier(
        objective="binary", n_estimators=500, learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]), max_depth=-1, min_child_samples=30,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_lambda=3.0,
        scale_pos_weight=scale_pos_weight, n_jobs=-1, random_state=42, verbosity=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def build_tree_model(model_name: str, params: dict, numerical_columns: list, categorical_columns: list, scale_pos_weight: float):
    if model_name == "xgboost":
        return build_xgboost(params, numerical_columns, categorical_columns, scale_pos_weight)
    if model_name == "catboost":
        return build_catboost(params)
    if model_name == "lightgbm":
        return build_lightgbm(params, numerical_columns, categorical_columns, scale_pos_weight)
    raise ValueError(f"Unknown tree model: {model_name}")
