import importlib
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pandas as pd

from src.streaming.spark_consumer import SparkScoringConsumer
from src.streaming.metrics import RECORDS_DEAD_LETTERED, RECORDS_RECEIVED, RECORDS_SCORED


class FakeFuture:
    def get(self, timeout=None):
        return None


class FakeKafkaProducer:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = []
        self.closed = False
        self.instances.append(self)

    def send(self, topic, key, value):
        self.messages.append((topic, key, value))
        return FakeFuture()

    def flush(self, timeout=None):
        return None

    def close(self, timeout=None):
        self.closed = True


class FakePreprocessor:
    def transform(self, frame):
        return np.ones((len(frame), 14), dtype=float)


class FakeModel:
    n_features_in_ = 14

    def decision_function(self, features):
        return np.linspace(0.5, 1.5, len(features))


class FakeFeatureTransformer:
    base_numeric_columns_ = ["handshake_ms"]


class FakeRow(dict):
    pass


class FakeBatchFrame:
    def __init__(self, rows):
        self.rows = rows

    def select(self, *columns):
        return self

    def collect(self):
        return self.rows


def test_kafka_producer_publishes_sessions_and_end_marker(tmp_path, monkeypatch):
    fake_kafka = types.ModuleType("kafka")
    fake_kafka.KafkaProducer = FakeKafkaProducer
    monkeypatch.setitem(sys.modules, "kafka", fake_kafka)
    sys.modules.pop("src.streaming.kafka_producer", None)
    producer_module = importlib.import_module("src.streaming.kafka_producer")
    FakeKafkaProducer.instances.clear()

    csv_path = tmp_path / "stream.csv"
    pd.DataFrame({"session_id": ["s1", "s2"], "handshake_ms": [10, 20]}).to_csv(csv_path, index=False)
    count = producer_module.publish_csv(csv_path, "localhost:9092", "test-topic", delay_seconds=0)

    producer = FakeKafkaProducer.instances[-1]
    assert count == 2
    assert len(producer.messages) == 3
    assert [message[2]["event_type"] for message in producer.messages] == ["session", "session", "end"]
    assert producer.messages[0][2]["raw_record"]["session_id"] == "s1"
    assert producer.closed


def test_spark_batch_scoring_end_marker_and_output_completeness(tmp_path):
    received_before = RECORDS_RECEIVED._value.get()
    scored_before = RECORDS_SCORED._value.get()
    dead_letter_before = RECORDS_DEAD_LETTERED._value.get()
    consumer = object.__new__(SparkScoringConsumer)
    consumer.preprocessor = FakePreprocessor()
    consumer.feature_transformer = FakeFeatureTransformer()
    consumer.model = FakeModel()
    consumer.threshold = 1.0
    consumer.metadata = {"model_type": "RBF SVM"}
    consumer.topic = "test-topic"
    consumer.output_dir = tmp_path
    consumer.scored_batches = tmp_path / "batches" / "scored"
    consumer.dead_letter_batches = tmp_path / "batches" / "dead_letter"
    consumer.end_seen = threading.Event()

    good_record = {
        "session_id": "s1", "account_id": "a1", "event_ts": "2026-10-01T12:00:00Z",
        "sensor_payload": '{"gyro":{"mean":0.2,"var":0.1,"n":5}}',
        "granted_permissions": "camera;contacts", "client_ua": "GCApp/3.1.0 (os_a; build=stable)",
        "handshake_ms": "120",
    }
    malformed_sensor = {**good_record, "session_id": "s2", "sensor_payload": '{"gyro":', "handshake_ms": "not-a-number"}
    rows = [
        FakeRow(kafka_key="000000", value=json.dumps({"event_type": "session", "record_id": "000000", "raw_record": good_record}), partition=0, offset=0),
        FakeRow(kafka_key="000001", value=json.dumps({"event_type": "session", "record_id": "000001", "raw_record": malformed_sensor}), partition=0, offset=1),
        FakeRow(kafka_key="000002", value="not-json", partition=0, offset=2),
        FakeRow(kafka_key="__end__", value=json.dumps({"event_type": "end"}), partition=0, offset=3),
    ]

    consumer.process_batch(FakeBatchFrame(rows), batch_id=0)
    summary = consumer.finalize_outputs()

    scored = pd.read_csv(tmp_path / "scored_sessions.csv")
    dead = pd.read_csv(tmp_path / "dead_letter.csv")
    assert consumer.end_seen.is_set()
    assert len(scored) == 2
    assert set(scored["session_id"]) == {"s1", "s2"}
    assert (scored["status"] == "scored_with_warnings").sum() == 1
    assert len(dead) == 1
    scored_batch = tmp_path / "batches" / "scored" / "batch-00000000.jsonl"
    scored_batch_records = [json.loads(line) for line in scored_batch.read_text().splitlines()]
    assert scored_batch_records[0]["raw_record"]["session_id"] in {"s1", "s2"}
    assert summary["input_records_processed"] == 3
    assert summary["scored_records"] == 2
    assert summary["dead_letter_records"] == 1
