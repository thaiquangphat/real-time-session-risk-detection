# Real-Time Session Risk Detection

An end-to-end session-risk classification project. It trains an **RBF-kernel Support Vector Machine (SVM)** on labelled session data, then replays unseen sessions through **Kafka and Spark Structured Streaming** for inference. Prometheus, Loki, and Grafana provide aggregate monitoring and record-level inference inspection.

![Training, inference, and streaming architecture](docs/pipeline.svg)

## Project at a glance

- **Training data:** 15,368 labelled sessions; 4.2% are suspicious.
- **Inference data:** 4,430 unlabelled sessions from different accounts.
- **Model:** RBF SVM (`C=0.5`, `gamma=0.015`, class-balanced), using 14 PCA components.
- **Engineering focus:** raw-field feature extraction, account-disjoint evaluation, reusable model packaging, malformed-record isolation, and observable streaming inference.

### Held-out model results

| Split | Average Precision | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.8317 | 0.9717 | 0.9814 | 0.8235 | 0.7143 | 0.7650 |
| Test | **0.8347** | **0.9761** | **0.9822** | **0.8481** | **0.6979** | **0.7657** |

The threshold (`0.3424329`) is selected on validation data by maximum F1 and then kept fixed for test evaluation and inference. The CV search selects `C` and `gamma` by mean four-fold grouped-CV MCC (`0.5658 ± 0.2933`). See [model evaluation details](reports/model/README.md) for the split sizes, confusion matrices, feature design, and limitations.

> **Score interpretation:** `risk_score` is the SVM `decision_function` margin, not a calibrated probability. Larger values mean stronger evidence for the suspicious class.

## Technology

**Python 3.11**, pandas, NumPy, scikit-learn, joblib, PySpark Structured Streaming, Apache Kafka, Docker Compose, Prometheus, Loki, Grafana, and pytest. The Docker image installs OpenJDK 17 for Spark; a local Java or Python installation is not required to run the supplied Make targets.

## Run it

### Requirements

Install Docker Engine or Docker Desktop with the **Docker Compose v2** plugin, plus `make` and Git. Docker must be running. The commands below use the pinned container environment (`python:3.11-slim-bookworm`, OpenJDK 17, and the versions in `requirements.txt`). Allow Docker to download the required images and Python packages on the first build.

### From a fresh checkout

```bash
git clone <your-public-repository-url>
cd <repository-folder>

# Build the Python/Spark application image.
make build

# Train the model (you don't need to run this unless train new model)
make train

# Prepare model for streaming
make prepare-model

# Replay the unlabelled sessions through Kafka -> Spark -> SVM.
# This also validates the model and starts Prometheus, Loki, and Grafana.
make stream
```

`make train` creates or refreshes `artifacts/rbf_svm_pipeline.joblib` and the evaluation files under `reports/model/`. The trained artifact is included in this repository, so retraining is optional when you only want to run inference; it is shown above to reproduce the evaluation.

`make stream` runs a finite replay of `data/raw/stream_sessions.csv`. When it completes, inspect:

- `outputs/streaming/scored_sessions.csv` — session IDs, SVM margins, predicted labels, threshold, and data-quality warnings.
- `outputs/streaming/dead_letter.csv` — invalid envelopes or records that could not be scored.
- `outputs/streaming/stream_summary.json` — input, scored, dead-letter, warning, and positive-prediction totals.

The stream file has no labels, so online accuracy, precision, recall, F1, and ROC-AUC are **not available** from the replay itself.

### Tests and useful commands

```bash
make test           # run unit and streaming-component tests
make monitor-up     # start Grafana, Prometheus, and Loki separately
make monitor-down   # stop Grafana, Prometheus, and Loki
make down           # stop Compose services
make clean          # remove generated streaming outputs
```

While the pipeline is running:

- Grafana: <http://localhost:3000> (default local login `admin` / `admin`; set `GRAFANA_ADMIN_PASSWORD` to override it on first initialization)
- Prometheus: <http://localhost:9090>
- Loki readiness: <http://localhost:3100/ready>
- Spark Web UI: <http://localhost:4040>
- Application metrics: <http://localhost:8000/metrics>

`make stream` starts Prometheus, Loki, and Grafana automatically. The Compose replay delay defaults to `STREAM_DELAY_SECONDS=0.1` so records arrive gradually enough to observe the dashboards; adjust this value in `docker-compose.yml` to speed up or slow down the replay.

The Grafana dashboard includes **Recent scored sessions — raw input + prediction** and **Dead-letter records — details** panels. Expand a Loki log entry to inspect the original `raw_record`, identifiers, event timestamp, SVM decision margin, decision threshold, predicted label, status, and quality warnings. You can also use Grafana Explore with `{job="session-risk", record_type="scored"} | json`. Prometheus remains responsible for aggregate counters, throughput, latency, and health metrics; Loki stores individual structured events.

## Design notes and operational limits

- **Splitting:** train, validation, and test accounts are disjoint. Preprocessing, the learned permission vocabulary, and PCA are fitted only on each CV fold's training data and on the final training partition.
- **Bad data:** malformed Kafka envelopes are sent to the dead-letter output. If a batch-level scoring attempt fails, the consumer retries records individually; a record that still fails is dead-lettered. Records with recoverable field-quality issues can still be scored and marked with warnings.
- **Model loading:** the consumer loads and validates the model bundle before creating the Kafka topic or starting Spark. A missing or incompatible bundle fails fast.
- **Scale trade-off:** this is a local, finite replay with one Kafka partition and Spark `local[2]`. The current `foreachBatch` implementation collects each bounded micro-batch to the driver for pandas/scikit-learn inference. It is deliberately simple for the assignment, not a horizontally scalable production serving design.
- **Consumer lag:** `MAX_OFFSETS_PER_TRIGGER` bounds records read per micro-batch (default 250). If Spark falls behind, Kafka retains queued records, but this project does not implement distributed autoscaling or a dedicated lag-alert policy.
- **Record-level observability:** each scored/dead-letter JSONL record is written locally before a best-effort push to Loki. The scored event includes the original raw input to support debugging. Loki uses low-cardinality labels; session/account identifiers stay in the JSON body. The local Loki instance retains logs for seven days. Do not ship sensitive production fields without reviewing/redacting them first.
- **Production work:** durable shared output/checkpoint storage, schema evolution, authenticated Kafka, multi-partition load testing, model/version governance, lag and drift alerting, calibrated probabilities if required, and a label-feedback loop would be needed before production use.

## Repository map

| Path | Purpose |
|---|---|
| `src/data/` | Raw data loading, account-level splitting, feature engineering, and PCA |
| `src/models/` | RBF SVM pipeline definition |
| `src/streaming/` | Kafka producer, Spark scoring consumer, Prometheus metrics, and Loki event shipping |
| `src/eda/` | Exploratory data and PCA reports (not used for model fitting) |
| `artifacts/` | Serialized inference bundle |
| `reports/model/` | Cross-validation, validation, and test metrics |
| `monitoring/` | Prometheus, Loki, and Grafana configuration |
| `tests/` | Feature, streaming, and monitoring tests |
| `docs/` | Pipeline figure and editable diagram source |

Each major folder has a short README with its contents and purpose.
