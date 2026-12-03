"""Replay the unlabelled CSV to Kafka as an ordered stream of JSON envelopes."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

LOGGER = logging.getLogger(__name__)


def publish_csv(
    csv_path: Path,
    bootstrap_servers: str,
    topic: str,
    delay_seconds: float = 0.005,
) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"Stream input not found: {csv_path}")

    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "session_id" not in frame.columns:
        raise ValueError("stream_sessions.csv must contain session_id")

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        key_serializer=lambda value: value.encode("utf-8"),
        value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
        acks="all",
        retries=5,
        max_in_flight_requests_per_connection=1,
        request_timeout_ms=30000,
        max_block_ms=60000,
    )

    futures = []
    try:
        for row_index, row in enumerate(frame.to_dict(orient="records")):
            record_id = f"{row_index:06d}"
            envelope = {
                "event_type": "session",
                "record_id": record_id,
                "raw_record": row,
            }
            futures.append(producer.send(topic, key=record_id, value=envelope))
            if delay_seconds > 0:
                time.sleep(delay_seconds)

        end_id = f"{len(frame):06d}"
        futures.append(producer.send(
            topic,
            key="__end__",
            value={"event_type": "end", "record_id": end_id},
        ))
        producer.flush(timeout=60)
        for future in futures:
            future.get(timeout=30)
    finally:
        producer.close(timeout=10)

    LOGGER.info("Published %s session records and one end marker to %s", len(frame), topic)
    return len(frame)
