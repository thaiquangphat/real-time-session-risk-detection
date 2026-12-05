# `src/data/`

This package converts raw session rows into a model-ready representation and creates leakage-aware data splits.

- `data_module.py` loads `data/raw/sessions_train.csv`, removes `label` and identifiers from model inputs, and retains `account_id` only for grouping. It builds account-disjoint train/validation/test partitions and four `StratifiedGroupKFold` folds.
- `feature_pipeline.py` implements `SessionPCAPreprocessor`, the shared train/inference transformer. It extracts sensor, timestamp, permission, and user-agent features; imputes and scales numeric data; one-hot encodes categoricals; and fits 14-component PCA.

All learned preprocessing state is fitted within the training partition supplied to `fit()`. Unknown permission tokens are counted, and unseen one-hot categories are ignored safely. The streaming application loads this fitted transformer from the serialized model bundle rather than fitting a new one.

The model pipeline is defined in `src/models/svm.py`; see `../models/README.md` for the estimator and results.
