"""Run one complete CSV -> Kafka -> Spark Structured Streaming replay."""

from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
from pathlib import Path

from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

from src.streaming.kafka_producer import publish_csv
from src.streaming.spark_consumer import SparkScoringConsumer

ROOT = Path(__file__).resolve().parents[2]
STREAM_PATH = Path(os.getenv("STREAM_CSV_PATH", "data/raw/stream_sessions.csv"))
MODEL_PATH = Path(os.getenv("MODEL_BUNDLE_PATH", "artifacts/rbf_svm_pipeline.joblib"))
OUTPUT_DIR = Path(os.getenv("STREAM_OUTPUT_DIR", "outputs/streaming"))
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_PREFIX = os.getenv("KAFKA_TOPIC", "session-risk-events")
STREAM_DELAY_SECONDS = float(os.getenv("STREAM_DELAY_SECONDS", "0.005"))


def ensure_topic(bootstrap_servers: str, topic: str) -> None:
    last_error = None
    for attempt in range(1, 31):
        admin = None
        try:
            admin = KafkaAdminClient(
                bootstrap_servers=bootstrap_servers.split(","),
                client_id="session-risk-topic-admin",
                request_timeout_ms=10000,
                api_version_auto_timeout_ms=10000,
            )
            try:
                futures = admin.create_topics([NewTopic(name=topic, num_partitions=1, replication_factor=1)])
                futures[topic].get(timeout=15)
            except TopicAlreadyExistsError:
                pass
            return
        except Exception as error:
            last_error = error
            logging.warning("Waiting for Kafka (%s/30): %s", attempt, error)
            time.sleep(2)
        finally:
            if admin is not None:
                admin.close()
    raise RuntimeError(f"Could not create Kafka topic {topic}: {last_error}")



def delete_topic(bootstrap_servers: str, topic: str) -> None:
    """Best-effort cleanup for this one-shot replay's run-scoped topic."""
    admin = None
    try:
        admin = KafkaAdminClient(
            bootstrap_servers=bootstrap_servers.split(","),
            client_id="session-risk-topic-cleanup",
            request_timeout_ms=10000,
            api_version_auto_timeout_ms=10000,
        )
        futures = admin.delete_topics([topic])
        futures[topic].get(timeout=15)
        logging.info("Deleted temporary Kafka topic %s", topic)
    except Exception as error:
        logging.warning("Could not delete temporary Kafka topic %s: %s", topic, error)
    finally:
        if admin is not None:
            admin.close()


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not STREAM_PATH.is_absolute():
        stream_path = ROOT / STREAM_PATH
    else:
        stream_path = STREAM_PATH
    if not MODEL_PATH.is_absolute():
        model_path = ROOT / MODEL_PATH
    else:
        model_path = MODEL_PATH
    if not OUTPUT_DIR.is_absolute():
        output_dir = ROOT / OUTPUT_DIR
    else:
        output_dir = OUTPUT_DIR

    if not stream_path.exists():
        raise FileNotFoundError(f"Stream CSV not found: {stream_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Inference bundle not found: {model_path}. Run `make train` first to create the leakage-free inference bundle.")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    topic = f"{TOPIC_PREFIX}-{uuid.uuid4().hex[:8]}"
    consumer = None
    topic_created = False

    try:
        # Validate and load the model before creating streaming resources.
        consumer = SparkScoringConsumer(
            bootstrap_servers=BOOTSTRAP_SERVERS,
            topic=topic,
            model_path=model_path,
            output_dir=output_dir,
            max_offsets_per_trigger=int(os.getenv("MAX_OFFSETS_PER_TRIGGER", "250")),
        )
        ensure_topic(BOOTSTRAP_SERVERS, topic)
        topic_created = True
        consumer.start()
        # The Spark query is active before the producer begins sending records.
        time.sleep(2)
        count = publish_csv(stream_path, BOOTSTRAP_SERVERS, topic, STREAM_DELAY_SECONDS)
        consumer.wait_for_end(timeout_seconds=max(300, count // 10 + 120))
        summary = consumer.finalize_outputs()
        logging.info("Replay complete: %s", summary)
    finally:
        try:
            if consumer is not None:
                consumer.stop()
        finally:
            if topic_created:
                delete_topic(BOOTSTRAP_SERVERS, topic)


if __name__ == "__main__":
    main()
