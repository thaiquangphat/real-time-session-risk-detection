# `reports/`

Generated analysis and evaluation outputs.

- `eda/` — optional exploratory data-quality summaries and PCA visualizations from `src/eda/`.
- `model/` — saved cross-validation results, validation/test metrics, the precision-recall curve, and the model-comparison summary.

The model reports are produced by `make train`. See [`model/README.md`](model/README.md) for metric definitions and interpretation. Exploratory PCA output is not consumed by the training or streaming application.
