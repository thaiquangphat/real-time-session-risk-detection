"""Prometheus metrics for the session-risk streaming application."""

from prometheus_client import Counter, Gauge, Histogram, start_http_server

KAFKA_MESSAGES_RECEIVED = Counter(
    "session_risk_kafka_messages_received",
    "Kafka messages read by Spark, including the end-of-stream marker.",
)
RECORDS_RECEIVED = Counter(
    "session_risk_records_received",
    "Session-like records received, excluding the end-of-stream marker.",
)
RECORDS_SCORED = Counter(
    "session_risk_records_scored",
    "Records successfully scored by the selected RBF SVM.",
)
RECORDS_DEAD_LETTERED = Counter(
    "session_risk_records_dead_lettered",
    "Records that could not be parsed or scored and were sent to the dead-letter output.",
)
PREDICTIONS = Counter(
    "session_risk_predictions",
    "Model predictions by class.",
    labelnames=("prediction",),
)
QUALITY_WARNINGS = Counter(
    "session_risk_quality_warnings",
    "Data-quality warnings attached to successfully scored records.",
    labelnames=("warning_type",),
)
BATCHES_PROCESSED = Counter(
    "session_risk_batches_processed",
    "Spark micro-batches processed by the application callback.",
)
RECORDS_PER_BATCH = Histogram(
    "session_risk_records_per_batch",
    "Number of session records in a Spark micro-batch.",
    buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
)
BATCH_DURATION = Histogram(
    "session_risk_batch_processing_seconds",
    "End-to-end time spent parsing, scoring, and writing one micro-batch.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
INFERENCE_DURATION = Histogram(
    "session_risk_inference_batch_seconds",
    "Time spent transforming and scoring the valid sessions in a micro-batch.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
DECISION_SCORE = Histogram(
    "session_risk_decision_score",
    "Distribution of RBF SVM decision-function margins (not probabilities).",
    buckets=(-10, -5, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10),
)
CONSUMER_UP = Gauge(
    "session_risk_consumer_up",
    "Whether the Spark scoring consumer is currently running.",
)
END_MARKER_SEEN = Gauge(
    "session_risk_end_marker_seen",
    "Whether the replay end-of-stream marker has been processed.",
)
MODEL_THRESHOLD = Gauge(
    "session_risk_model_threshold",
    "Decision threshold loaded with the selected RBF SVM.",
)
LOKI_RECORDS_PUSHED = Counter(
    "session_risk_loki_records_pushed",
    "Structured inference records successfully sent to Grafana Loki.",
)
LOKI_PUSH_FAILURES = Counter(
    "session_risk_loki_push_failures",
    "Spark micro-batch log pushes that failed after retries.",
)
LAST_BATCH_TIMESTAMP = Gauge(
    "session_risk_last_batch_timestamp_seconds",
    "Unix timestamp when the most recent Spark micro-batch completed.",
)


def start_metrics_server(port: int = 8000):
    """Expose application metrics at http://0.0.0.0:<port>/metrics."""
    return start_http_server(port=port, addr="0.0.0.0")
