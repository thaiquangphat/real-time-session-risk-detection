# Pipeline diagram

This folder contains the editable and rendered versions of the project's end-to-end architecture figure.

## Files

- `pipeline.drawio` — **recommended for editing**. Open directly in [diagrams.net / draw.io](https://app.diagrams.net/) and move boxes, change labels, or add official technology icons.
- `pipeline.svg` — vector export for the root README, reports, or slides.
- `pipeline-preview.png` — quick preview of the SVG.
- `pipeline.mmd` — Mermaid source; in draw.io, use **Arrange → Insert → Advanced → Mermaid**.
- `pipeline.dot` — Graphviz source for an alternative render.

## How to read the figure

1. **Model training and selection:** labeled sessions are split by `account_id`; fold-local feature engineering and PCA feed four-fold `StratifiedGroupKFold` model selection. The final RBF SVM is fitted on the training split, its threshold is selected using validation F1, and the held-out test split is evaluated once. The fitted preprocessor, SVM, and threshold are packaged together.
2. **Streaming inference:** unlabelled CSV rows are published by the Python producer to Kafka. Spark Structured Streaming consumes checkpointed micro-batches, loads the same packaged model, and writes scored outputs. Invalid envelopes and record-level scoring failures go to the dead-letter output.
3. **Observability:** Prometheus collects aggregate application and Spark metrics. The scoring consumer also pushes per-record JSON events—including original raw fields and predictions—to Loki. Grafana combines Prometheus metric panels with Loki log panels; the Spark Web UI is available for runtime diagnostics.

## Scope note

The figure reflects the repository as implemented: a **local, finite CSV replay** orchestrated with Docker Compose. It does not claim a deployed REST API, Kubernetes cluster, cloud model registry, or always-on production service. Loki is a local observability sink; it is not a durable business database. Add other components only if they are implemented later.

Technology labels inside the boxes are placeholders; replace them with official icons or logos when customizing the figure.
