# `src/streaming/`

This package replays unlabelled session records through Kafka and Spark Structured Streaming, then exposes operational metrics and structured record logs.

- `run_pipeline.py` validates the model, creates a run-scoped Kafka topic, starts Spark, publishes the CSV, waits for the end marker, writes final outputs, and removes the temporary topic.
- `kafka_producer.py` publishes one JSON envelope per CSV row with a deterministic `record_id`, followed by an end-of-stream marker. `STREAM_DELAY_SECONDS` controls the replay pace (Compose defaults to `0.1` seconds per record for easier observation).
- `spark_consumer.py` reads Kafka in micro-batches, applies the packaged preprocessor and RBF SVM, thresholds the decision margin, writes scored/dead-letter batch files, and assembles final CSV/JSON outputs.
- `metrics.py` exposes counters, gauges, and histograms for Prometheus.
- `loki.py` pushes structured scored/dead-letter records to Loki. Each scored log contains both the original `raw_record` and the model output. Loki failures are non-fatal because local JSONL batch files are written first.

## Monitoring

Run `make stream` from the repository root. The Compose stack starts Kafka, Prometheus, Loki, and Grafana. Open Grafana at `http://localhost:3000` and select the **Session Risk Streaming** dashboard in the **Streaming** folder.

- Prometheus panels show aggregate counts, prediction classes, data-quality warnings, throughput, latency, threshold, and service health.
- The **Recent scored sessions — raw input + prediction** panel shows individual scored records. Expand a row to inspect its JSON fields, including `raw_record`.
- The **Dead-letter records — details** panel shows invalid envelopes and records that could not be scored.

You can also open Grafana Explore and run:

```logql
{job="session-risk", record_type="scored"} | json
```

The replay is finite. The Python producer uses a default `0.1` second delay between records so the live dashboard is easier to observe. Change `STREAM_DELAY_SECONDS` in `docker-compose.yml` to adjust it.

**Failure behavior:** malformed envelopes go to the dead-letter output; a failed batch scoring attempt is retried record-by-record; individual failures are dead-lettered. Recoverable input-quality issues can still be scored and marked with warnings. Loki is an optional, best-effort sink; if it is unavailable, scoring continues and the JSONL files remain on disk. A missing or invalid model bundle stops startup before Kafka/Spark resources are created.
