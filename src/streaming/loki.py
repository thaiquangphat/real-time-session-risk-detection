"""Best-effort structured event shipping to Grafana Loki.

Session identifiers and raw record values are kept in the JSON log body, not
as Loki labels, to avoid high-cardinality label sets.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from typing import Any

from src.streaming.metrics import LOKI_PUSH_FAILURES, LOKI_RECORDS_PUSHED

LOGGER = logging.getLogger(__name__)


class LokiClient:
    """Push one Spark micro-batch of scored and dead-letter records to Loki."""

    def __init__(
        self,
        url: str = "http://loki:3100",
        timeout_seconds: float = 3.0,
        retries: int = 3,
        retry_backoff_seconds: float = 0.25,
    ) -> None:
        self.push_url = f"{url.rstrip('/')}/loki/api/v1/push"
        self.timeout_seconds = timeout_seconds
        self.retries = max(1, retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    @classmethod
    def from_env(cls) -> "LokiClient | None":
        """Create a client when ``LOKI_ENABLED`` is enabled (the Compose default)."""
        if os.getenv("LOKI_ENABLED", "true").strip().lower() not in {"1", "true", "yes", "on"}:
            return None
        return cls(
            url=os.getenv("LOKI_URL", "http://loki:3100"),
            timeout_seconds=float(os.getenv("LOKI_TIMEOUT_SECONDS", "3")),
            retries=int(os.getenv("LOKI_RETRIES", "3")),
        )

    def push_batch(
        self,
        scored_records: list[dict[str, Any]],
        dead_letter_records: list[dict[str, Any]],
        batch_id: int,
    ) -> bool:
        """Send this batch to Loki. Failures are logged but never fail inference."""
        streams = []
        timestamp_ns = time.time_ns()
        total_records = 0

        try:
            for record_type, records in (
                ("scored", scored_records),
                ("dead_letter", dead_letter_records),
            ):
                if not records:
                    continue

                values = []
                for index, record in enumerate(records):
                    # Keep identifiers and input fields in the JSON body. Only the
                    # low-cardinality record_type is a Loki stream label.
                    log_entry = dict(record)
                    log_entry["record_type"] = record_type
                    log_entry["batch_id"] = int(batch_id)
                    log_entry["observed_at_unix_ns"] = str(timestamp_ns + index)
                    values.append([
                        str(timestamp_ns + index),
                        json.dumps(log_entry, ensure_ascii=False, allow_nan=False, default=str),
                    ])
                streams.append({
                    "stream": {
                        "job": "session-risk",
                        "component": "spark-inference",
                        "record_type": record_type,
                    },
                    "values": values,
                })
                total_records += len(records)

            if not streams:
                return True

            payload = json.dumps({"streams": streams}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except Exception as error:
            LOKI_PUSH_FAILURES.inc()
            LOGGER.warning(
                "Could not serialize record logs for Loki batch %s: %s; local JSONL batch files remain available",
                batch_id,
                error,
            )
            return False
        request = urllib.request.Request(
            self.push_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    if response.status not in (200, 204):
                        raise RuntimeError(f"Loki returned HTTP {response.status}")
                LOKI_RECORDS_PUSHED.inc(total_records)
                LOGGER.debug("Pushed %s record logs to Loki for batch %s", total_records, batch_id)
                return True
            except Exception as error:  # Loki must not take down the scoring pipeline.
                last_error = error
                if attempt < self.retries and self.retry_backoff_seconds:
                    time.sleep(self.retry_backoff_seconds * attempt)

        LOKI_PUSH_FAILURES.inc()
        LOGGER.warning(
            "Could not push %s record logs to Loki for batch %s after %s attempt(s): %s; "
            "local JSONL batch files remain available",
            total_records,
            batch_id,
            self.retries,
            last_error,
        )
        return False
