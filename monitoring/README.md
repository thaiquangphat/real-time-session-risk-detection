# `monitoring/`

Local observability configuration for the Kafka/Spark inference replay.

- `prometheus.yml` scrapes application metrics (`pipeline:8000`), Spark driver metrics (`pipeline:4040`), and Loki metrics (`loki:3100`) every second.
- `loki.yml` configures single-process Loki with local filesystem storage and seven-day retention.
- `grafana/provisioning/datasources/` provisions Prometheus and Loki as Grafana data sources.
- `grafana/dashboards/session-risk-streaming.json` provisions the dashboard, including aggregate metric panels and record-level log panels.

Start all observability services with `make monitor-up`, or let `make stream` start them automatically:

- Grafana: `http://localhost:3000`
- Prometheus: `http://localhost:9090`
- Loki readiness: `http://localhost:3100/ready`

## What appears in Grafana?

**Prometheus panels** show throughput, scored/dead-letter counts, prediction totals, micro-batch and inference latency, data-quality warnings, model threshold, and service health.

**Loki panels** show one structured JSON log entry per scored record and one per dead-letter record. Expand a scored entry to inspect its original `raw_record`, session/account identifiers, event timestamp, SVM decision margin, threshold, predicted label, status, and quality warnings. Expand a dead-letter entry to inspect the failure reason and captured raw record.

Useful LogQL queries in Grafana Explore:

```logql
{job="session-risk", record_type="scored"} | json
```

```logql
{job="session-risk", record_type="dead_letter"} | json
```

To find one session, add a filter after the JSON parser, for example:

```logql
{job="session-risk", record_type="scored"} | json | session_id="h_001243"
```

Loki labels are deliberately limited to low-cardinality values (`job`, `component`, and `record_type`). Session and account identifiers remain in the JSON log body, not labels.

The application writes batch JSONL files locally before attempting to push them to Loki. Loki is best-effort: an unavailable Loki service does not stop scoring, and the local batch files remain available. Logs are retained for seven days in the named `loki-data` Docker volume. `make monitor-down` stops Grafana, Prometheus, and Loki without deleting their volumes; `make down` also stops the rest of the stack.

**Data handling:** the scored event includes the original raw input record to support debugging. This is appropriate for the supplied local assignment dataset; redact or minimize raw fields before using this pattern with production or personal data.
