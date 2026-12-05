# `artifacts/`

`rbf_svm_pipeline.joblib` is the serialized inference bundle used by the Spark consumer. It contains:

- the fitted raw-session preprocessor (including the learned permission vocabulary, encoders, imputers, scalers, and PCA),
- the fitted RBF SVM,
- the validation-selected decision threshold,
- selected `C`/`gamma` values and training metadata.

The training command creates or refreshes it:

```bash
make train
```

Before streaming, `make prepare-model` runs `src.export_model` to validate the bundle structure, class labels, PCA dimension, and finite threshold. Keep the artifact and its dependency versions together: scikit-learn/joblib pickle compatibility depends on the environment used to serialize the model. The supplied Docker image and pinned requirements provide that environment.
