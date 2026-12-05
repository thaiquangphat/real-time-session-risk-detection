"""Spark Structured Streaming consumer with row-level fault isolation."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.feature_pipeline import parse_client_ua, parse_permissions, sensor_payload_is_valid
from src.streaming.loki import LokiClient
from src.streaming.metrics import (
    BATCH_DURATION,
    BATCHES_PROCESSED,
    CONSUMER_UP,
    DECISION_SCORE,
    END_MARKER_SEEN,
    INFERENCE_DURATION,
    KAFKA_MESSAGES_RECEIVED,
    LAST_BATCH_TIMESTAMP,
    MODEL_THRESHOLD,
    PREDICTIONS,
    QUALITY_WARNINGS,
    RECORDS_DEAD_LETTERED,
    RECORDS_PER_BATCH,
    RECORDS_RECEIVED,
    RECORDS_SCORED,
    start_metrics_server,
)

LOGGER = logging.getLogger(__name__)


class SparkScoringConsumer:
    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        model_path: Path,
        output_dir: Path,
        max_offsets_per_trigger: int = 250,
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.model_path = model_path
        self.output_dir = output_dir
        self.max_offsets_per_trigger = max_offsets_per_trigger
        self.end_seen = threading.Event()
        self.query = None
        self.spark = None
        self.metrics_server = None
        self.metrics_thread = None
        self.scored_batches = output_dir / "batches" / "scored"
        self.dead_letter_batches = output_dir / "batches" / "dead_letter"
        self.loki_client = LokiClient.from_env()

        if not model_path.exists():
            raise FileNotFoundError(f"Inference model bundle not found: {model_path}. Run `make train` first to create the model bundle.")

        bundle = joblib.load(model_path)
        required_keys = {"preprocessor", "model", "threshold", "metadata"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
            raise ValueError(f"Model bundle must contain: {sorted(required_keys)}")

        self.preprocessor = bundle["preprocessor"]
        self.model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self.metadata = bundle["metadata"]
        self.feature_transformer = self.preprocessor.named_steps.get("features") if hasattr(self.preprocessor, "named_steps") else self.preprocessor

        expected_features = int(self.metadata["n_components"])
        if getattr(self.model, "n_features_in_", None) != expected_features:
            raise ValueError("Model input dimension does not match the packaged PCA output dimension")
        if not hasattr(self.model, "decision_function"):
            raise TypeError("The selected model must expose decision_function")
        if not np.isfinite(self.threshold):
            raise ValueError("The packaged decision threshold must be finite")
        if not np.array_equal(getattr(self.model, "classes_", []), np.array([0, 1])):
            raise ValueError("The packaged SVM must use classes [0, 1] so positive margins represent label 1")

    def start(self) -> None:
        from pyspark.sql import SparkSession

        if os.getenv("PROMETHEUS_METRICS_ENABLED", "true").lower() == "true":
            metrics_port = int(os.getenv("PROMETHEUS_METRICS_PORT", "8000"))
            self.metrics_server, self.metrics_thread = start_metrics_server(metrics_port)
            MODEL_THRESHOLD.set(self.threshold)
            LOGGER.info("Prometheus application metrics available on port %s", metrics_port)

        spark_version = os.getenv("SPARK_VERSION", "3.5.10")
        kafka_package = f"org.apache.spark:spark-sql-kafka-0-10_2.12:{spark_version}"
        self.spark = (
            SparkSession.builder.appName("session-risk-streaming")
            .master(os.getenv("SPARK_MASTER", "local[2]"))
            .config("spark.jars.packages", kafka_package)
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.ui.enabled", os.getenv("SPARK_UI_ENABLED", "true"))
            .config("spark.ui.port", os.getenv("SPARK_UI_PORT", "4040"))
            .config("spark.sql.streaming.metricsEnabled", "true")
            .config("spark.metrics.conf.*.sink.prometheusServlet.class", "org.apache.spark.metrics.sink.PrometheusServlet")
            .config("spark.metrics.conf.*.sink.prometheusServlet.path", "/metrics/prometheus")
            .getOrCreate()
        )
        self.spark.sparkContext.setLogLevel("WARN")

        stream = (
            self.spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", self.bootstrap_servers)
            .option("subscribe", self.topic)
            .option("startingOffsets", "earliest")
            .option("failOnDataLoss", "false")
            .option("maxOffsetsPerTrigger", str(self.max_offsets_per_trigger))
            .load()
        )

        self.query = (
            stream.selectExpr(
                "CAST(key AS STRING) AS kafka_key",
                "CAST(value AS STRING) AS value",
                "partition",
                "offset",
            )
            .writeStream.foreachBatch(self.process_batch)
            .option("checkpointLocation", str(self.output_dir / "checkpoint"))
            .trigger(processingTime="1 second")
            .start()
        )
        CONSUMER_UP.set(1)
        END_MARKER_SEEN.set(0)
        LOGGER.info("Spark Structured Streaming started; topic=%s", self.topic)

    def _quality_warnings(self, record: dict[str, Any]) -> list[str]:
        warnings = []
        timestamp = record.get("event_ts")
        if pd.isna(pd.to_datetime(timestamp, utc=True, errors="coerce")):
            warnings.append("invalid_or_missing_event_ts")

        payload = record.get("sensor_payload")
        if not sensor_payload_is_valid(payload):
            warnings.append("malformed_or_missing_sensor_payload")

        if not parse_permissions(record.get("granted_permissions")):
            warnings.append("missing_or_empty_granted_permissions")

        ua = parse_client_ua(record.get("client_ua"))
        if not str(record.get("client_ua", "")).strip():
            warnings.append("missing_client_ua")
        elif ua["client_ua_format"] == "unknown":
            warnings.append("unrecognized_client_ua_format")

        for column in getattr(self.feature_transformer, "base_numeric_columns_", []):
            value = record.get(column)
            if value is None or str(value).strip() == "":
                continue
            if pd.isna(pd.to_numeric(value, errors="coerce")):
                warnings.append(f"non_numeric:{column}")
        return warnings

    def _score_one(self, item: dict[str, Any]) -> dict[str, Any]:
        raw = item["raw_record"]
        features = self.preprocessor.transform(pd.DataFrame([raw]))
        score = float(self.model.decision_function(features)[0])
        if not np.isfinite(score):
            raise ValueError("model_returned_non_finite_score")

        warnings = self._quality_warnings(raw)
        return {
            "record_id": item["record_id"],
            "session_id": raw.get("session_id", ""),
            "account_id": raw.get("account_id", ""),
            "raw_record": raw,
            "event_ts": raw.get("event_ts", ""),
            "risk_score": score,
            "risk_score_type": "svm_decision_function_margin",
            "decision_threshold": self.threshold,
            "predicted_label": int(score >= self.threshold),
            "quality_warnings": "|".join(warnings),
            "status": "scored_with_warnings" if warnings else "scored",
        }

    def _score_records(self, records: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
        if not records:
            return [], []

        frame = pd.DataFrame([item["raw_record"] for item in records])
        try:
            features = self.preprocessor.transform(frame)
            scores = np.asarray(self.model.decision_function(features), dtype=float).reshape(-1)
            if len(scores) != len(records):
                raise ValueError("model_returned_unexpected_number_of_scores")
            if not np.isfinite(scores).all():
                raise ValueError("model_returned_non_finite_score")

            scored = []
            for item, score in zip(records, scores):
                raw = item["raw_record"]
                warnings = self._quality_warnings(raw)
                scored.append({
                    "record_id": item["record_id"],
                    "session_id": raw.get("session_id", ""),
                    "account_id": raw.get("account_id", ""),
                    "raw_record": raw,
                    "event_ts": raw.get("event_ts", ""),
                    "risk_score": float(score),
                    "risk_score_type": "svm_decision_function_margin",
                    "decision_threshold": self.threshold,
                    "predicted_label": int(score >= self.threshold),
                    "quality_warnings": "|".join(warnings),
                    "status": "scored_with_warnings" if warnings else "scored",
                })
            return scored, []
        except Exception as batch_error:
            LOGGER.warning("Batch inference failed; retrying records individually: %s", batch_error)

        scored, dead_letters = [], []
        for item in records:
            raw = item["raw_record"]
            try:
                scored.append(self._score_one(item))
            except Exception as error:
                dead_letters.append({
                    "record_id": item.get("record_id", ""),
                    "session_id": raw.get("session_id", "") if isinstance(raw, dict) else "",
                    "reason": f"inference_error:{type(error).__name__}:{error}",
                    "raw_record": json.dumps(raw, ensure_ascii=False, default=str)[:2000],
                })
        return scored, dead_letters

    @staticmethod
    def _atomic_write_jsonl(path: Path, records: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary_path, path)

    def process_batch(self, batch_df, batch_id: int) -> None:
        batch_started = time.perf_counter()
        rows = batch_df.select("kafka_key", "value", "partition", "offset").collect()
        KAFKA_MESSAGES_RECEIVED.inc(len(rows))
        session_records = []
        dead_letters = []
        end_marker_seen = False

        for row in rows:
            raw_message = row["value"]
            try:
                envelope = json.loads(raw_message)
                if not isinstance(envelope, dict):
                    raise ValueError("Kafka envelope must be a JSON object")
                event_type = envelope.get("event_type")
                if event_type == "end":
                    end_marker_seen = True
                    continue
                if event_type != "session":
                    raise ValueError(f"Unsupported event_type: {event_type}")
                raw_record = envelope.get("raw_record")
                if not isinstance(raw_record, dict):
                    raise ValueError("raw_record must be a JSON object")
                session_records.append({
                    "record_id": str(envelope.get("record_id", row["kafka_key"] or row["offset"])),
                    "raw_record": raw_record,
                })
            except Exception as error:
                dead_letters.append({
                    "record_id": str(row["kafka_key"] or f"{row['partition']}-{row['offset']}"),
                    "session_id": "",
                    "reason": f"invalid_envelope:{type(error).__name__}:{error}",
                    "raw_record": str(raw_message)[:2000],
                })

        records_received = len(session_records) + len(dead_letters)
        inference_started = time.perf_counter()
        scored, inference_failures = self._score_records(session_records)
        inference_elapsed = time.perf_counter() - inference_started
        INFERENCE_DURATION.observe(inference_elapsed)
        dead_letters.extend(inference_failures)

        if scored:
            self._atomic_write_jsonl(self.scored_batches / f"batch-{batch_id:08d}.jsonl", scored)
        if dead_letters:
            self._atomic_write_jsonl(self.dead_letter_batches / f"batch-{batch_id:08d}.jsonl", dead_letters)

        # Loki is an observability sink, not the source of truth. The durable
        # local JSONL files are written first, and a Loki outage never aborts scoring.
        loki_client = getattr(self, "loki_client", None)
        if loki_client is not None:
            loki_client.push_batch(scored, dead_letters, batch_id)

        # Update counters only after the corresponding batch outputs are written.
        RECORDS_RECEIVED.inc(records_received)
        RECORDS_SCORED.inc(len(scored))
        RECORDS_DEAD_LETTERED.inc(len(dead_letters))
        RECORDS_PER_BATCH.observe(records_received)
        BATCHES_PROCESSED.inc()

        for item in scored:
            prediction = "suspicious" if item["predicted_label"] == 1 else "normal"
            PREDICTIONS.labels(prediction=prediction).inc()
            DECISION_SCORE.observe(float(item["risk_score"]))
            warning_values = [value for value in item.get("quality_warnings", "").split("|") if value]
            if warning_values:
                for warning in warning_values:
                    warning_type = "non_numeric_field" if warning.startswith("non_numeric:") else warning
                    QUALITY_WARNINGS.labels(warning_type=warning_type).inc()

        elapsed = time.perf_counter() - batch_started
        BATCH_DURATION.observe(elapsed)
        LAST_BATCH_TIMESTAMP.set(time.time())
        if end_marker_seen:
            END_MARKER_SEEN.set(1)

        LOGGER.info(
            "micro-batch=%s received=%s scored=%s dead_letter=%s duration=%.3fs",
            batch_id, records_received, len(scored), len(dead_letters), elapsed,
        )
        if end_marker_seen:
            self.end_seen.set()

    def wait_for_end(self, timeout_seconds: int = 300) -> None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self.end_seen.wait(timeout=1):
                return
            if self.query is not None and not self.query.isActive:
                exception = self.query.exception()
                raise RuntimeError(f"Spark query stopped before the end marker: {exception}")
        raise TimeoutError(f"No end marker received within {timeout_seconds} seconds")

    def stop(self) -> None:
        if self.query is not None and self.query.isActive:
            self.query.stop()
            self.query.awaitTermination(30)
        if self.spark is not None:
            self.spark.stop()
        CONSUMER_UP.set(0)
        if self.metrics_server is not None:
            self.metrics_server.shutdown()
            self.metrics_server.server_close()
            if self.metrics_thread is not None:
                self.metrics_thread.join(timeout=2)
            self.metrics_server = None
            self.metrics_thread = None

    def finalize_outputs(self) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        scored_records = self._read_jsonl_batches(self.scored_batches)
        dead_letters = self._read_jsonl_batches(self.dead_letter_batches)

        scored_records.sort(key=lambda item: item.get("record_id", ""))
        dead_letters.sort(key=lambda item: item.get("record_id", ""))

        scored_frame = pd.DataFrame(scored_records, columns=[
            "record_id", "session_id", "account_id", "event_ts", "risk_score",
            "risk_score_type", "decision_threshold", "predicted_label", "quality_warnings", "status",
        ])
        dead_letter_frame = pd.DataFrame(dead_letters, columns=[
            "record_id", "session_id", "reason", "raw_record",
        ])
        scored_frame.drop_duplicates(subset=["record_id"], keep="last", inplace=True)
        dead_letter_frame.drop_duplicates(subset=["record_id"], keep="last", inplace=True)
        scored_frame.to_csv(self.output_dir / "scored_sessions.csv", index=False)
        dead_letter_frame.to_csv(self.output_dir / "dead_letter.csv", index=False)

        summary = {
            "topic": self.topic,
            "model_type": self.metadata.get("model_type", "RBF SVM"),
            "model_threshold": self.threshold,
            "input_records_processed": int(len(scored_frame) + len(dead_letter_frame)),
            "scored_records": int(len(scored_frame)),
            "dead_letter_records": int(len(dead_letter_frame)),
            "scored_with_warnings": int((scored_frame.get("status", pd.Series(dtype=str)) == "scored_with_warnings").sum()),
            "positive_predictions": int((scored_frame.get("predicted_label", pd.Series(dtype=int)) == 1).sum()),
            "risk_score_type": "SVC decision_function margin; not a calibrated probability",
        }
        (self.output_dir / "stream_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        LOGGER.info("Final scored output: %s", self.output_dir / "scored_sessions.csv")
        LOGGER.info("Final dead-letter output: %s", self.output_dir / "dead_letter.csv")
        return summary

    @staticmethod
    def _read_jsonl_batches(directory: Path) -> list[dict]:
        records = []
        if not directory.exists():
            return records
        for path in sorted(directory.glob("batch-*.jsonl")):
            with path.open("r", encoding="utf-8") as handle:
                records.extend(json.loads(line) for line in handle if line.strip())
        return records
