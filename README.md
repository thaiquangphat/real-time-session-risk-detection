# Session Risk Scoring

A small end-to-end session-risk project. The selected model is the **RBF-kernel SVM** trained on 14 PCA components. The repository also contains linear-SVM and optional XGBoost/CatBoost/LightGBM experiments, but the streaming application serves only the selected RBF SVM.

The main engineering focus is Part 2 of the take-home: replaying unlabelled sessions through Kafka, scoring them with the saved model in Spark Structured Streaming, and surviving malformed feature values without stopping the stream.

## Repository layout

```text
.
├── ASSIGNMENT.md
├── artifacts/
│   ├── rbf_svm.joblib           # original fitted SVM bundle (legacy filename; expects 14 PCs)
│   └── rbf_svm_pipeline.joblib      # generated full inference bundle
├── data/raw/
│   ├── sessions_train.csv
│   └── stream_sessions.csv
├── src/
│   ├── data/
│   │   ├── data_module.py
│   │   ├── feature_pipeline.py
│   │   └── tree_data_module.py
│   ├── eda/
│   ├── models/svm.py
│   ├── models/tree_models.py       # optional XGBoost/CatBoost/LightGBM
│   ├── export_model.py
│   ├── streaming/
│   │   ├── kafka_producer.py
│   │   ├── spark_consumer.py
│   │   └── run_pipeline.py
│   ├── train.py
│   └── tree_train.py               # exploratory model comparison
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Part 1 — Model and evaluation

### Selected model

The currently selected model is an RBF-kernel SVM. The saved estimator uses `C=1.0`, `gamma=0.01`, class weighting, and a `StandardScaler` over the 14 PCA components. The decision threshold stored with the model is `1.0256176014671572`, selected by maximizing F1 on the validation set.

The original artifact is named `rbf_svm_9pc.joblib`, but its fitted estimator expects **14 input features**. The code checks this dimension rather than trusting the filename.

### Current feature construction

The existing EDA feature script:

1. Keeps the original numerical columns.
2. Parses `sensor_payload` and extracts each reported sensor's numerical `mean`, `var`, and `n` values.
3. Median-imputes numerical missing values and standardizes the numerical columns.
4. One-hot encodes `connection_type`, `os_family`, and `app_build_channel`, then standardizes the encoded columns.
5. Concatenates the numerical and categorical matrices and fits PCA, retaining the first 14 components.

The serving preprocessor in `src/data/feature_pipeline.py` reproduces those operations. `src/export_model.py` rebuilds the transformation from the supplied training CSV and checks it against `reports/eda/pca_features.npz` before producing the full inference artifact. The check is intentional: it prevents a subtly different preprocessor from being deployed with the fitted SVM.

**Known Part 1 limitation:** the selected model's current feature matrix does not derive features from `event_ts`, `granted_permissions`, or `client_ua`. Those fields are not used by the trained model. The assignment calls out all four raw fields as feature-engineering opportunities; only `sensor_payload` is currently incorporated. This is a real limitation, not something the serving code pretends to solve. Adding those fields requires a new training/evaluation run and a new model artifact.

**Evaluation limitation:** the existing PCA was fitted on the full training feature matrix before the account-grouped train/validation/test split. The target labels were not used to fit PCA, but the held-out feature distributions influenced the PCA directions. A stricter next iteration would fit imputation, scaling, encoding and PCA inside each training fold, then refit the full transformer on training data only.

### Evaluation choice and current results

The positive class is rare (about 4.2%), so Average Precision is used as the primary model-selection metric instead of accuracy. Account IDs are used for grouped splitting and grouped cross-validation to reduce account overlap between training and evaluation partitions. The decision threshold is selected on validation data and then held fixed for the held-out test evaluation.

The checked-in `reports/model/svm_comparison.csv` records these RBF SVM results:

| Metric | Result |
|---|---:|
| Cross-validation Average Precision | 0.7459 |
| Validation Average Precision | 0.7632 |
| Test Average Precision | 0.8822 |
| Test ROC-AUC | 0.9797 |
| Test precision, positive class | 0.8211 |
| Test recall, positive class | 0.8387 |
| Test F1, positive class | 0.8298 |

These are the results from the current saved experiment, not a promise of performance on a new production population. The stream file contains different accounts from the training file and is intended for the scoring pipeline; its held labels are not used at inference time.

The least certain aspects are the incomplete engineering of three raw fields, the pre-split PCA fitting noted above, and how well the threshold transfers to future data with a potentially different fraud prevalence.

## Part 2 — Kafka and Spark Structured Streaming

### Architecture

```text
stream_sessions.csv (unlabelled)
          |
          v
Python Kafka producer
  - one JSON envelope per row
  - preserves source row order
  - appends an end-of-stream marker
          |
          v
Kafka topic (one partition for ordered replay)
          |
          v
Spark Structured Streaming Kafka source
  - micro-batches, checkpointed offsets
  - maxOffsetsPerTrigger bounds each batch
          |
          v
foreachBatch inference on the Spark driver
  - reconstruct 14 PCA features
  - apply the packaged RBF SVM
  - apply the validation-selected threshold
          |
          +------------------------+
          |                        |
          v                        v
scored_sessions.csv          dead_letter.csv
```

The pipeline uses a single-broker Kafka KRaft container and local-mode Spark. This is intentionally small enough to run on a developer machine and sufficient for the 4,430-row replay file. Spark reads from Kafka in micro-batches; the inference callback processes at most the configured number of offsets per trigger (250 by default).

The producer publishes a deterministic `record_id` with each session and sends an end marker after the final row. The Spark job stops only after that marker has passed through inference and the batch output has been written. Each replay uses a fresh, single-partition topic; the runner deletes that temporary topic after the query stops.

### Model artifact and inference

`artifacts/rbf_svm_9pc.joblib` contains the fitted SVM estimator, but not the preprocessing that creates its 14 inputs. Run `make prepare-model` to generate `artifacts/rbf_svm_pipeline.joblib`. This bundles:

- the fitted imputer, numerical scaler, one-hot encoder and categorical scaler;
- the fitted PCA transformation, retaining the first 14 components;
- the existing fitted RBF SVM;
- the validation-selected decision threshold and metadata.

No model training is performed by `make prepare-model`. It reconstructs the preprocessing using the supplied training file and verifies the reconstructed training PCA matrix against the saved NPZ before writing the artifact. The generated `rbf_svm_pipeline.joblib` should be committed to the public repository before submission.

The output field `risk_score` is the SVM `decision_function` margin. It is **not a calibrated probability** and is not constrained to the range 0–1. Higher scores indicate a stronger prediction for the suspicious class. `predicted_label` applies the stored validation threshold.

### Malformed-record and failure behaviour

- **Malformed `sensor_payload`:** the parser returns no sensor statistics for that record. The fitted median imputer fills the missing sensor features, and the row is still scored with a quality warning.
- **Missing or invalid timestamp:** the current SVM does not use `event_ts` as a model feature. The row is still scored and receives a quality warning.
- **Text in a numerical field:** the serving transformer coerces non-numeric values to missing values; the fitted median imputer handles them. A quality warning is included in the scored row.
- **Unknown categorical value:** the fitted one-hot encoder uses `handle_unknown="ignore"`; the row can still be transformed.
- **Invalid Kafka envelope or inference failure for an individual row:** the row is written to the dead-letter output, and processing continues with other records.
- **Model bundle missing, unreadable or dimensionally incompatible:** the application fails fast before it starts consuming. It does not silently emit fabricated scores.
- **Consumer falls behind:** Kafka retains the published messages while Spark processes bounded micro-batches. The Spark checkpoint records query progress during the run; the producer does not need to wait for each individual score.

Batch outputs are written to deterministic batch-ID files using atomic replacement. The final CSV files are assembled from those files and deduplicated by `record_id`. The replay runner uses a fresh run-scoped Kafka topic and checkpoint for each invocation, so rerunning the assignment replays the source CSV from the beginning and rebuilds the outputs.

### Trade-offs and production gaps

This is a demonstration pipeline, not a highly available production service:

- Kafka has one broker and one partition; there is no broker replication or failover.
- Spark runs in local mode with a single driver. `foreachBatch` collects each bounded micro-batch to the driver for scikit-learn inference. That is appropriate for this small replay, not for high throughput.
- The local Kafka setup has no authentication or TLS, and the broker does not use a persistent volume.
- The output is a local CSV/dead-letter file sink, not a transactional database or object store.
- The score is an uncalibrated SVM margin, not a probability.

At substantially higher volume, I would add multiple Kafka partitions, a persistent broker cluster, distributed inference using Spark partition-level processing or a dedicated model-serving service, a durable idempotent sink, metrics/alerts for consumer lag and dead-letter rates, schema versioning, authentication/TLS, and model/version monitoring. The current single-partition replay is deliberate because preserving the CSV's event order and making the demo easy to run matter more here than parallel throughput.

## Part 3 — Make it runnable

### Prerequisites

- Docker Engine/Desktop with Docker Compose v2. The official Apache Kafka Docker guide requires Docker 20.10.4 or later.
- `make` and a shell.
- Internet access on the first build/run, so Docker can pull the pinned images/packages and Spark can resolve the Kafka connector from Maven Central.

Python 3.11 and OpenJDK 17 are installed inside the application container. The Python dependencies are pinned in `requirements.txt`; Spark 3.5.10 uses the matching `spark-sql-kafka-0-10_2.12` connector. No host-side JDK or Python environment is required for the documented Make targets.

### How to run

From a fresh checkout, run these commands in order:

```bash
# 1. Build the pinned application image
make build

# 2. Package the selected RBF SVM with its complete preprocessing
make prepare-model

# 3. Run the Kafka -> Spark replay and scoring pipeline
make stream

# 4. Run the included unit tests
make test
```

`make stream` also runs `make prepare-model`, so step 2 can be omitted when using the single-command workflow. It starts Kafka, waits for the broker health check, starts Spark Structured Streaming, replays `data/raw/stream_sessions.csv`, waits for the end marker, writes the outputs and shuts down the Compose services.

Expected outputs on the host:

```text
artifacts/rbf_svm_pipeline.joblib
outputs/streaming/
├── scored_sessions.csv
├── dead_letter.csv
├── stream_summary.json
├── checkpoint/
└── batches/
```

The scored CSV contains at least `session_id` and `risk_score`, plus the decision threshold, predicted label, source record ID and data-quality warnings. The replay input has 4,430 records. The included preprocessing tests verify that all 4,430 supplied rows (including the intentionally malformed sensor JSON, missing timestamp and non-numeric values) can be transformed and scored; those cases should therefore appear in `scored_sessions.csv` with quality warnings rather than requiring dead-lettering. Invalid Kafka envelopes or rows that still fail inference are listed in `dead_letter.csv`.

The tree-model scripts are optional experiments and are not required by the streaming application. To install their extra dependencies and run that comparison separately:

```bash
pip install -r requirements-experiments.txt
python -m src.tree_train
```

Useful additional commands:

```bash
make down      # stop Compose services
make clean     # remove generated streaming outputs
make help      # list Make targets
```

## Reproducibility notes

- The original SVM artifact was saved with scikit-learn 1.5.2. The Docker image pins the same version before loading and packaging it.
- The model bundle exporter refuses to proceed if it detects a scikit-learn artifact-version mismatch or if reconstructed PCA inputs differ from the saved training matrix.
- The generated full inference bundle is a build artifact and should be added to version control after `make prepare-model`.
- The source data and original SVM artifact are included. No training or hyperparameter search is required to run the stream.

## References

- [Apache Spark 3.5.10 Structured Streaming + Kafka integration](https://spark.apache.org/docs/3.5.10/structured-streaming-kafka-integration.html)
- [Apache Spark 3.5.10 installation and runtime requirements](https://spark.apache.org/docs/3.5.10/api/python/getting_started/install.html)
- [Apache Kafka 4.4 Docker guide](https://kafka.apache.org/44/getting-started/docker/)
