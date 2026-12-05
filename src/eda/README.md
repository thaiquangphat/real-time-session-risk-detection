# `src/eda/`

Exploratory analysis helpers. They are useful for inspecting data quality and understanding feature distributions, but **their transformed matrices are not used by `src.train`**.

- `data.py` writes a compact JSON data-quality summary plus numeric and categorical summaries.
- `feature.py` creates an exploratory feature matrix and PCA projection for visualization.

Run from the repository root:

```bash
python -m src.eda.data
python -m src.eda.feature
```

The data report defaults to `reports/eda/`. The PCA script also writes exploratory CSV/NPZ and image outputs there. For training and inference, use `SessionPCAPreprocessor` in `src/data/feature_pipeline.py`; it fits preprocessing and PCA only on the relevant training fold.
