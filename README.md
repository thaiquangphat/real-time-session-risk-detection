# Real-Time Session Risk Detection

An end-to-end session-risk classification and streaming inference project. The selected model is an **RBF-kernel SVM**. The main engineering focus is deliberate feature extraction from raw session fields, leakage-aware evaluation, and replaying unlabelled sessions through Kafka and Spark Structured Streaming.

## Repository layout

```text
.
├── ASSIGNMENT.md
├── artifacts/
│   ├── rbf_svm_pre_feature_update.joblib   # legacy model; not used by streaming
│   └── linear_svm_pre_feature_update.joblib # legacy comparison; not used by streaming
├── data/raw/
│   ├── sessions_train.csv
│   └── stream_sessions.csv
├── reports/
│   ├── eda/                                # exploratory outputs only
│   └── model/                              # generated CV and evaluation reports
├── src/
│   ├── data/
│   │   ├── data_module.py                  # raw data loading and account-group splits
│   │   └── feature_pipeline.py              # fold-local feature engineering and PCA
│   ├── eda/
│   ├── models/svm.py
│   ├── export_model.py                     # validate the trained inference bundle
│   ├── streaming/
│   │   ├── kafka_producer.py
│   │   ├── metrics.py                  # Prometheus application metrics
│   │   ├── spark_consumer.py
│   │   └── run_pipeline.py
│   └── train.py
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/                        # provisioned data source and dashboard
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Part 1 — Feature engineering and model

### Feature engineering

The training code starts from raw rows in `sessions_train.csv`. It does not consume the precomputed PCA matrix in `reports/eda`. The transformer in `src/data/feature_pipeline.py` engineers the four raw fields called out in the assignment:

| Raw field | Derived features |
|---|---|
| `sensor_payload` | Per-sensor availability indicators; numeric `mean`, `var`, and `n` statistics; total sensor count and coverage ratio. Malformed or absent JSON becomes missing sensor statistics plus explicit availability features. |
| `event_ts` | Cyclical hour-of-day, day-of-week, and month features; weekend indicator; missing-timestamp indicator. Parsing is explicitly UTC. |
| `granted_permissions` | Multi-hot indicators for permission tokens observed in the current training fold; permission count; unknown-permission count; missing/empty indicator. Unseen validation/stream permissions are represented through the unknown count. |
| `client_ua` | Extracted semantic version (major/minor/patch); missing-version indicator; normalized OS family, build channel and formatting convention (`slash`, `dash`, `space_v`, `unknown`). |

The original numerical fields and three original categorical fields (`connection_type`, `os_family`, `app_build_channel`) are retained. Numeric missing values are median-imputed; numeric and one-hot features are standardized; PCA retains 14 components. Unknown categorical values are handled with `OneHotEncoder(handle_unknown="ignore")`.

### Leakage-aware evaluation

`src/data/data_module.py` loads the raw DataFrame and labels. Account IDs are kept separately for grouping and are not model features. The train, validation and test partitions are disjoint by `account_id`; the split helper samples candidate group holdouts and chooses one close to the requested split size and overall positive prevalence.

The RBF SVM is trained through an sklearn `Pipeline`:

```text
raw session DataFrame
        |
        v
SessionPCAPreprocessor
  - parse and engineer raw fields
  - fit median imputer
  - fit numerical scaler
  - fit one-hot encoder and categorical scaler
  - fit PCA (14 components)
        |
        v
PCA-component scaler
        |
        v
RBF SVC (class_weight="balanced")
```

**PCA leakage is addressed in the current training path.** The entire preprocessing transformer—including permission vocabulary, imputation, encoding, scaling and PCA—is fitted inside each CV fold using only that fold's training partition. After hyperparameter selection, a new pipeline is fitted on the training split only. The validation split selects the decision threshold (maximum F1); the held-out test split is evaluated once using that fixed threshold. The model is not refitted on train plus validation after threshold selection, so the threshold remains associated with the exact fitted model that is saved and served.

Cross-validation uses four-fold `StratifiedGroupKFold` to avoid account overlap. Four folds are used because the training set contains a small number of accounts with concentrated positive labels; this fold count gives a more balanced positive prevalence across held-out account groups than five folds for this dataset. Average Precision is the primary hyperparameter-selection metric because the positive class is rare. The initial search is intentionally small (`C` in 0.1, 1, 10 and `gamma` in 0.001, 0.01, 0.1); model tuning is not the main objective of this assignment.

### Model artifact and current experiment status

Run `make train` to create:

```text
artifacts/rbf_svm_pipeline.joblib
```

The bundle contains the fitted raw-to-PCA preprocessor, fitted RBF SVM, validation-selected threshold, chosen hyperparameters and metadata. The existing `*_pre_feature_update.joblib` files are preserved only as historical artifacts from the earlier PCA-only experiment; they are **not compatible with the updated feature pipeline and are not used for streaming**.

Training also writes:

```text
reports/model/rbf_cv_results.csv
reports/model/rbf_precision_recall_curve.png
reports/model/rbf_metrics.json
reports/model/svm_comparison.csv
```

The metrics in those files are generated by the updated leakage-aware pipeline when `make train` is run. Earlier PCA-only metrics are retained under `reports/model/legacy_pca_only/` and should not be presented as results for the updated pipeline.

The SVM `risk_score` is its `decision_function` margin, **not a calibrated probability** and not constrained to [0, 1]. Larger values indicate stronger evidence for label 1. The stored threshold turns the margin into `predicted_label`.

## Part 2 — Kafka and Spark Structured Streaming

### Architecture

```text
stream_sessions.csv (unlabelled)
          |
          v
Python Kafka producer
  - one JSON envelope per row
  - deterministic record_id
  - sends end-of-stream marker
          |
          v
Kafka topic (one partition for ordered replay)
          |
          v
Spark Structured Streaming Kafka source
  - checkpointed offsets
  - bounded micro-batches
          |
          v
foreachBatch inference
  - same fitted raw feature transformer and PCA
  - same RBF SVM
  - same validation-selected threshold
          |
          +-------------------------+
          |                         |
          v                         v
scored_sessions.csv           dead_letter.csv
```

The pipeline uses a single-broker Kafka KRaft container and local-mode Spark. This is intentionally compact enough for a developer machine and for the 4,430-row replay. Spark reads Kafka in micro-batches; `maxOffsetsPerTrigger` is 250 by default. A single Kafka partition preserves the source replay order.

The producer publishes each source row with a deterministic `record_id`, then publishes an end marker. The consumer stops only after the end marker has passed through a Spark batch. Each replay uses a fresh run-scoped topic and checkpoint. Batch outputs are written to deterministic batch-ID JSONL files using atomic replacement, then assembled and deduplicated by `record_id` into final CSVs.

### Output

`outputs/streaming/scored_sessions.csv` includes at least:

- `session_id`
- `risk_score` (SVM decision margin)
- `predicted_label`
- `decision_threshold`
- `risk_score_type`
- `quality_warnings`
- `status`

`outputs/streaming/dead_letter.csv` contains invalid envelopes and records that still cannot be scored after row-level retry. `stream_summary.json` reports input, scored, dead-letter, warning and positive-prediction counts.

The stream file is unlabelled at inference time. Therefore the streaming run cannot calculate accuracy, precision, recall, F1 or ROC-AUC without the separately held ground-truth labels. The assignment says those labels are held by the company. Streaming predictions can be joined to those labels by `session_id` for offline scoring when the labels are made available; the project does not treat predictions as ground truth.

### Live monitoring dashboard

The replay includes a lightweight observability stack:

- **Prometheus** scrapes application metrics from the scoring consumer at `pipeline:8000/metrics` every second and retains seven days of time series in a named Docker volume.
- **Grafana** uses the provisioned Prometheus data source and loads the `Session Risk — Streaming Monitor` dashboard automatically.
- **Spark Web UI** is exposed on port `4040` for stages, jobs, tasks and Structured Streaming execution details. Spark's Prometheus metrics servlet is also enabled and scraped separately (Spark documents this servlet sink as experimental).

The dashboard includes records received/scored/dead-lettered, normal and suspicious prediction counts, scoring throughput, micro-batch and inference latency quantiles, data-quality warning rates, decision-score quantiles, the stored decision threshold, and monitoring-target health. The RBF SVM score is a decision margin, so the score-distribution panel must not be interpreted as probability calibration.

Start the dashboard independently with `make monitor-up`, or let `make stream` start it automatically. Open:

- Grafana: `http://localhost:3000` (local default login: `admin` / `admin`; set `GRAFANA_ADMIN_PASSWORD` to override it).
- Prometheus: `http://localhost:9090`.
- Spark Web UI while the replay is running: `http://localhost:4040`.

`make stream` runs only the pipeline and its Kafka dependency; Grafana and Prometheus remain running after the finite replay completes. Prometheus stores the samples in a named volume, so the dashboard can still be inspected after the scoring process exits. Use `make monitor-down` to stop just the monitoring services while retaining their stored data; `make down` stops all Compose services but also preserves named volumes unless `-v` is explicitly supplied.

This is application- and Spark-level monitoring for the assignment replay. It does not provide full Kafka broker/JMX telemetry, host-level monitoring, alert delivery, or production-grade log aggregation.

### Failure handling

- **Malformed `sensor_payload`:** parsed as no sensor readings; fitted imputation handles the absent statistics and the scored row receives a quality warning.
- **Missing/invalid `event_ts`:** temporal features become missing and are imputed; the row receives a warning.
- **Missing permissions or malformed/unknown `client_ua`:** missing/unknown indicators are created; the row remains scoreable and receives a warning where appropriate.
- **Text in a numerical field:** coerced to missing, handled by the fitted median imputer and reported as a quality warning.
- **Unknown categorical values:** ignored by the fitted one-hot encoder rather than crashing inference.
- **Invalid Kafka envelope or a record that still fails inference:** sent to the dead-letter file; other records in the same batch continue.
- **Missing, unreadable or incompatible model bundle:** the consumer fails fast before starting the stream; it does not emit fabricated scores.
- **Consumer falls behind:** Kafka retains the published messages while Spark processes bounded batches. The producer does not need to wait for an individual prediction.

### Trade-offs and production gaps

This is a demonstration pipeline, not a highly available production service:

- Kafka has one broker and one partition; there is no broker replication or failover.
- Spark runs locally with a single driver. `foreachBatch` collects each bounded micro-batch to the driver for scikit-learn inference. This is appropriate for this replay size, not high throughput.
- Kafka has no authentication/TLS and no persistent broker volume.
- Output is written to local CSV/dead-letter files rather than a transactional database or object store.
- The SVM margin is not calibrated as a probability.

At substantially higher volume, I would add replicated Kafka brokers and multiple partitions, distributed inference or a dedicated model-serving service, a durable idempotent sink, consumer-lag and dead-letter monitoring, schema versioning, TLS/authentication, and model/version monitoring.

## Part 3 — Make it runnable

### Prerequisites

- Docker Engine/Desktop with Docker Compose v2.20 or later (`docker compose up --wait` is used to wait for Kafka's health check).
- A shell and `make`.
- Internet access for the initial Docker build and Spark's Kafka connector download.

The container uses Python 3.11 and OpenJDK 17. Python dependencies are pinned in `requirements.txt`; Spark 3.5.10 uses the matching `spark-sql-kafka-0-10_2.12` connector. No host-side Python environment or JDK is required for the documented Make targets. On Windows, run the Make commands from WSL or another shell with `make` installed.

### First-time development / retraining

The revised feature set and leakage-free PCA require a new model fit. From the repository root:

```bash
# 1. Build the pinned app image
make build

# 2. Train and evaluate the updated RBF SVM
make train

# 3. Verify the newly created model artifact
make prepare-model

# 4. Run unit and streaming-component integration tests
make test

# 5. Start monitoring, then run Kafka -> Spark -> RBF SVM replay
make monitor-up   # optional; make stream also starts it
make stream
```

`make train` creates `artifacts/rbf_svm_pipeline.joblib`; it does not use the legacy PCA-only estimators. After successful training and verification, **commit the generated inference bundle** so the submitted public repository contains the trained model artifact, as required by the assignment. A clean checkout with the committed bundle can run `make build`, `make prepare-model`, `make stream`, and `make test` without retraining.

`make stream` validates the trained bundle, starts Prometheus and Grafana, waits for Kafka to become healthy, then starts the pipeline as a one-shot container and follows its logs. When the replay finishes, it stops Kafka and returns the pipeline's exit status; Grafana and Prometheus remain running so you can inspect the stored metrics.

Expected outputs:

```text
artifacts/rbf_svm_pipeline.joblib
outputs/streaming/
├── scored_sessions.csv
├── dead_letter.csv
├── stream_summary.json
├── checkpoint/
└── batches/
```

The supplied stream has 4,430 rows. Malformed sensor JSON, missing timestamps and non-numeric values should be scored with quality warnings when their remaining features permit inference. Invalid envelopes or records that still fail inference are listed in `dead_letter.csv`.

Useful commands:

```bash
make monitor-up    # start Grafana and Prometheus
make monitor-down  # stop monitoring only; retain metrics volume
make down          # stop all Compose services; retain named volumes
make clean         # remove generated streaming outputs
make help          # list targets
```

Optional XGBoost/CatBoost/LightGBM comparisons are separate experiments and are not required by the serving application. Install `requirements-experiments.txt` before running `python -m src.tree_train`.

## Tests and verification

The automated tests cover:

- parsing of sensor JSON, permission strings and client user-agent formats;
- creation of timestamp, permission and user-agent features;
- fitting PCA only on the selected training partition;
- account-disjoint data splits;
- raw-to-PCA-to-RBF scoring for all 4,430 stream rows;
- Kafka producer record and end-marker publishing (using a test double);
- Spark batch envelope parsing, row-level dead-letter handling, end-marker handling and final output completeness (using a test double for the Spark DataFrame boundary);
- Prometheus metric exposition and dashboard/configuration JSON validity.

These component integration tests do not replace the required real Docker/Kafka/Spark clean-machine run. Before submission, run `make stream` on a machine with Docker and confirm that the summary reports 4,430 total processed session records (scored plus dead-letter) and that the output files are present.

## Least certain aspects

The main uncertainty is generalization to future sessions and accounts beyond the supplied synthetic data. The positive class is rare, account-grouped evaluation reduces account overlap, and PCA is now fitted only within training folds; nevertheless, feature drift, synthetic-data patterns and the use of an uncalibrated SVM margin may limit transfer to production. The stream's hidden labels are required to measure actual streaming precision/recall after scoring.


## Monitoring references

- [Prometheus: first steps and metric scraping](https://prometheus.io/docs/introduction/first_steps/)
- [Grafana: Prometheus data source](https://grafana.com/docs/grafana/latest/datasources/prometheus/)
- [Spark 3.5 monitoring and metrics](https://spark.apache.org/docs/3.5.10/monitoring.html)
