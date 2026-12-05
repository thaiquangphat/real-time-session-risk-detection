# `src/`

Python application code for the session-risk project.

- `train.py` — runs grouped cross-validation, fits the final RBF SVM, selects the validation threshold, evaluates the test split, and writes the model bundle and reports.
- `export_model.py` — checks that the trained bundle exists and has the expected structure before streaming starts.
- `data/` — raw data loading, group-aware splits, and fold-local feature processing.
- `models/` — the scikit-learn RBF SVM pipeline definition.
- `streaming/` — CSV-to-Kafka publishing, Spark Structured Streaming inference, output writing, and Prometheus metrics.
- `eda/` — data-quality summaries and exploratory PCA visualizations; these outputs are not model-training inputs.

Run application modules from the repository root, for example `python -m src.train`. The recommended reproducible workflow is through the Makefile and Docker Compose.
