from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.data_module import load_data, split_data
from src.data.feature_pipeline import SessionPCAPreprocessor, parse_client_ua, parse_permissions, parse_sensor_payload

ROOT = Path(__file__).resolve().parents[1]
STREAM_PATH = ROOT / "data" / "raw" / "stream_sessions.csv"


def test_parsers_handle_malformed_raw_fields():
    assert parse_sensor_payload('{"gyro":{"mean":0.2,"var":0.1,"n":5}}')["gyro"]["mean"] == 0.2
    assert parse_sensor_payload('{"gyro":') == {}
    assert parse_sensor_payload(None) == {}
    assert parse_permissions("camera; contacts ;wifi.state") == {"camera", "contacts", "wifi.state"}
    assert parse_permissions(None) == set()
    ua = parse_client_ua("GCApp/3.1.0 (os_a; build=stable)")
    assert ua["client_ua_major"] == 3
    assert ua["client_ua_os"] == "os_a"
    assert ua["client_ua_channel"] == "stable"
    assert ua["client_ua_format"] == "slash"


def test_feature_pipeline_engineers_all_four_raw_fields():
    X, y, groups = load_data()
    train_idx, _ = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    preprocessor = SessionPCAPreprocessor(n_components=14).fit(X.iloc[train_idx])

    assert "sensor_count" in preprocessor.numeric_feature_columns_
    assert "event_hour_sin" in preprocessor.numeric_feature_columns_
    assert "event_weekday_cos" in preprocessor.numeric_feature_columns_
    assert "permission_count" in preprocessor.numeric_feature_columns_
    assert any(name.startswith("permission_") for name in preprocessor.numeric_feature_columns_)
    assert "client_ua_major" in preprocessor.numeric_feature_columns_
    assert "client_ua_os" in preprocessor.categorical_feature_columns_
    assert "client_ua_format" in preprocessor.categorical_feature_columns_
    assert "client_ua_channel" in preprocessor.categorical_feature_columns_


def test_pca_is_fitted_only_on_the_training_partition():
    X, y, groups = load_data()
    data = split_data(X, y, groups)
    preprocessor = SessionPCAPreprocessor(n_components=14).fit(data["X_train"])

    assert preprocessor.pca_.n_samples_ == len(data["X_train"])
    assert preprocessor.pca_.n_samples_ < len(X)
    transformed = preprocessor.transform(data["X_val"].head(32))
    assert transformed.shape == (min(32, len(data["X_val"])), 14)
    assert np.isfinite(transformed).all()


def test_account_groups_do_not_overlap_between_splits():
    X, y, groups = load_data()
    data = split_data(X, y, groups)
    assert set(data["groups_train"]).isdisjoint(set(data["groups_val"]))
    assert set(data["groups_train"]).isdisjoint(set(data["groups_test"]))
    assert set(data["groups_val"]).isdisjoint(set(data["groups_test"]))


def test_all_stream_rows_transform_with_training_fitted_preprocessor():
    X, y, groups = load_data()
    data = split_data(X, y, groups)
    preprocessor = SessionPCAPreprocessor(n_components=14).fit(data["X_train"])
    stream = pd.read_csv(STREAM_PATH, dtype=str, keep_default_na=False)
    transformed = preprocessor.transform(stream.drop(columns=["session_id", "account_id"], errors="ignore"))

    assert transformed.shape == (len(stream), 14)
    assert np.isfinite(transformed).all()


def test_rbf_pipeline_fits_preprocessor_inside_training_fold_and_scores_stream(tmp_path):
    import joblib
    from sklearn.model_selection import train_test_split
    from src.models.svm import build_rbf_svm

    X, y, groups = load_data()
    train_idx, _ = train_test_split(np.arange(len(y)), train_size=1200, stratify=y, random_state=7)
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    model = build_rbf_svm(C=1.0, gamma=0.01, n_components=14)
    model.fit(X_train, y_train)

    fitted_features = model.named_steps["preprocessor"].named_steps["features"]
    assert fitted_features.pca_.n_samples_ == len(X_train)

    stream = pd.read_csv(STREAM_PATH, dtype=str, keep_default_na=False)
    stream_features = stream.drop(columns=["session_id", "account_id"], errors="ignore")
    scores = model.decision_function(stream_features)
    assert scores.shape == (len(stream),)
    assert np.isfinite(scores).all()

    # Exercise serialization and the exact bundle-loading path used by Spark.
    from src.streaming.spark_consumer import SparkScoringConsumer

    model_path = tmp_path / "rbf_svm_pipeline.joblib"
    joblib.dump({
        "preprocessor": model.named_steps["preprocessor"],
        "model": model.named_steps["model"],
        "threshold": 0.0,
        "best_params": {"C": 1.0, "gamma": 0.01},
        "metadata": {"model_type": "RBF SVM", "n_components": 14},
    }, model_path)
    consumer = SparkScoringConsumer("unused:9092", "test-topic", model_path, tmp_path / "outputs")
    records = [
        {"record_id": f"{index:06d}", "raw_record": row}
        for index, row in enumerate(stream.to_dict(orient="records"))
    ]
    scored, dead_letters = consumer._score_records(records)
    assert len(scored) == len(stream)
    assert dead_letters == []
    assert all(np.isfinite(item["risk_score"]) for item in scored)
    assert any(item["status"] == "scored_with_warnings" for item in scored)
    warning_text = "|".join(item["quality_warnings"] for item in scored)
    assert "malformed_or_missing_sensor_payload" in warning_text
    assert "invalid_or_missing_event_ts" in warning_text
    assert "non_numeric:" in warning_text
