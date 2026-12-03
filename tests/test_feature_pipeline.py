from pathlib import Path

import numpy as np
import pandas as pd

from src.data.feature_pipeline import N_COMPONENTS, SessionPCAPreprocessor, parse_sensor_payload
from src.streaming.spark_consumer import SparkScoringConsumer

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "raw" / "sessions_train.csv"
STREAM_PATH = ROOT / "data" / "raw" / "stream_sessions.csv"
PCA_PATH = ROOT / "reports" / "eda" / "pca_features.npz"


def test_parse_sensor_payload_handles_malformed_json():
    assert parse_sensor_payload('{"gyro":{"mean":0.2,"var":0.1,"n":5}}')["sensor_gyro_mean"] == 0.2
    assert parse_sensor_payload('{"gyro":') == {}
    assert parse_sensor_payload(None) == {}


def test_preprocessor_reconstructs_saved_training_components():
    training = pd.read_csv(TRAIN_PATH)
    preprocessor = SessionPCAPreprocessor(n_components=N_COMPONENTS).fit(training)
    reconstructed = preprocessor.transform(training)

    with np.load(PCA_PATH, allow_pickle=False) as saved:
        reference = saved["X"]

    assert reconstructed.shape == reference.shape
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-8, atol=1e-8)


def test_preprocessor_scores_malformed_stream_fields_as_missing_values():
    training = pd.read_csv(TRAIN_PATH)
    stream = pd.read_csv(STREAM_PATH, dtype=str, keep_default_na=False)
    row = stream.iloc[[0]].copy()
    row.loc[row.index[0], "sensor_payload"] = '{"gyro":'
    row.loc[row.index[0], "event_ts"] = ""
    row.loc[row.index[0], "handshake_ms"] = "not-a-number"
    row.loc[row.index[0], "os_family"] = "future_os"

    preprocessor = SessionPCAPreprocessor(n_components=N_COMPONENTS).fit(training)
    transformed = preprocessor.transform(row)

    assert transformed.shape == (1, N_COMPONENTS)
    assert np.isfinite(transformed).all()


def test_all_stream_rows_transform_and_selected_svm_scores():
    import joblib
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning

    training = pd.read_csv(TRAIN_PATH)
    stream = pd.read_csv(STREAM_PATH, dtype=str, keep_default_na=False)
    preprocessor = SessionPCAPreprocessor(n_components=N_COMPONENTS).fit(training)
    transformed = preprocessor.transform(stream)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        model_bundle = joblib.load(ROOT / "artifacts" / "rbf_svm.joblib")
    model = model_bundle["model"]
    scores = model.decision_function(transformed)

    assert transformed.shape == (len(stream), N_COMPONENTS)
    assert scores.shape == (len(stream),)
    assert np.isfinite(scores).all()

    # Exercise the same row-isolated scoring path used by Spark foreachBatch.
    consumer = object.__new__(SparkScoringConsumer)
    consumer.preprocessor = preprocessor
    consumer.model = model
    consumer.threshold = float(model_bundle["threshold"])
    records = [
        {"record_id": f"{index:06d}", "raw_record": row}
        for index, row in enumerate(stream.to_dict(orient="records"))
    ]
    scored, dead_letters = consumer._score_records(records)

    assert len(scored) == len(stream)
    assert dead_letters == []
    assert all(np.isfinite(item["risk_score"]) for item in scored)
    assert any(item["status"] == "scored_with_warnings" for item in scored)
