# Model evaluation — RBF SVM

This report describes the checked-in `artifacts/rbf_svm_pipeline.joblib` and the metrics in `rbf_metrics.json`.

## Data and split strategy

The labelled dataset contains **15,368 sessions**, of which **646 (4.20%)** are suspicious. Splitting is by `account_id`, not by row, so the same account cannot appear in more than one partition.

| Partition | Sessions | Accounts | Suspicious sessions | Positive rate |
|---|---:|---:|---:|---:|
| Train | 10,759 | 98 | 452 | 4.20% |
| Validation | 2,306 | 21 | 98 | 4.25% |
| Test | 2,303 | 21 | 96 | 4.17% |

The split helper samples group holdouts and chooses those closest to the requested 70/15/15 row proportions and overall positive prevalence. Hyperparameter selection uses four `StratifiedGroupKFold` folds over the training partition. Each fold has disjoint account groups.

## Feature engineering

The raw columns contain more information than their serialized values expose. `SessionPCAPreprocessor` converts them to numeric/categorical features before fitting PCA:

| Raw input | Transformation | Why it is useful |
|---|---|---|
| Existing numeric columns | Numeric coercion, median imputation, standardization | Preserves timing, count, ratio, and sensor-quality signals while handling missing/invalid values. |
| `sensor_payload` | Parse JSON; per-sensor availability; `mean`, `var`, and `n` for each supported sensor; total sensor count and coverage ratio | Captures both sensor readings and which sensors were available. Malformed payloads become missing statistics rather than crashing feature extraction. |
| `event_ts` | UTC parsing; sine/cosine encodings for hour, weekday, and month; weekend and missing-timestamp indicators | Represents repeating time patterns without treating adjacent cycle boundaries as far apart. |
| `granted_permissions` | Fold-learned multi-hot permission vocabulary; total permission count; unknown-permission count; missing indicator | Captures individual permissions and the breadth/unseen nature of permission sets. |
| `client_ua` | Semantic-version major/minor/patch; missing-version indicator; normalized OS, build channel, and formatting style | Extracts stable attributes from inconsistent user-agent strings. |
| Original categoricals | One-hot encoding with unknown-category handling, followed by scaling | Preserves connection type, OS family, and app build channel. |

Numeric features are median-imputed and standardized. Categorical features are one-hot encoded (`handle_unknown="ignore"`) and scaled. The combined matrix is reduced to **14 PCA components**, followed by a scaler before the SVM.

All learned steps—including permission vocabulary, imputation, encoding, scaling, and PCA—are fitted inside each CV training fold. The final transformer is fitted only on the 10,759-row training partition. Validation and test data do not contribute to the fitted preprocessing state.

## Model selection and threshold

The selected estimator is an RBF-kernel SVM with `class_weight="balanced"` and `probability=False`.

- Search grid: `C ∈ {0.5, 1, 1.5, 2, 10}` and `gamma ∈ {0.005, 0.01, 0.015, 0.02, 0.1}`.
- CV: four account-grouped, stratified folds.
- **Hyperparameter-selection metric:** mean Matthews correlation coefficient (MCC), computed from each fold's default SVM predictions. The chosen parameters are `C=0.5`, `gamma=0.015`.
- **CV result:** mean MCC **0.5658**, standard deviation **0.2933**.
- After selecting parameters, the model is fitted on the training partition. The validation split chooses the decision threshold that maximizes F1: **0.3424329**.
- The same fitted model and fixed threshold are evaluated on the held-out test split. The test set is not used to choose parameters or threshold.

Average Precision (AP) and ROC-AUC are reported as ranking metrics because the positive class is rare. AP is **not** the metric used by the current hyperparameter-search code; the search uses MCC.

## Validation and test results

| Metric | Validation | Test |
|---|---:|---:|
| Average Precision | 0.8317 | **0.8347** |
| ROC-AUC | 0.9717 | **0.9761** |
| Accuracy | 0.9814 | **0.9822** |
| Precision | 0.8235 | **0.8481** |
| Recall | 0.7143 | **0.6979** |
| F1 | 0.7650 | **0.7657** |
| Decision threshold | 0.3424329 | 0.3424329 |

Confusion matrices use rows = true labels `[normal, suspicious]` and columns = predicted labels `[normal, suspicious]`:

**Validation**

```text
[[2193   15]
 [  28   70]]
```

**Test**

```text
[[2195   12]
 [  29   67]]
```

No in-sample training precision/recall/F1 is reported by the training script. The training partition is used to fit the model; grouped CV and the untouched validation/test partitions are the more informative performance estimates.

## Why this model, and how to interpret the result

The checked-in model is the project's selected baseline. The saved `svm_comparison.csv` currently contains one RBF SVM result, so it records the selected configuration but does **not** provide a reproducible head-to-head ranking against other model families. Avoid claiming that this report proves the SVM outperformed alternatives unless those comparison results are added.

The test metrics are consistent with the validation metrics, which is encouraging for this account-disjoint split. However, the data is synthetic, only 140 accounts are available, and the held-out test set contains 96 positive sessions. The test recall of about 69.8% also means that roughly 30% of suspicious sessions are missed at the selected threshold. The threshold optimizes F1, not an explicitly defined business cost or alert-volume constraint.

The SVM's `decision_function` output is an uncalibrated margin, not a probability. It can be thresholded for classification and monitored as a score distribution, but it should not be presented as “risk = 83%” or otherwise interpreted probabilistically.

## Files

- `rbf_metrics.json` — selected hyperparameters and validation/test metrics.
- `rbf_cv_results.csv` — mean and standard deviation of MCC for each `C`/`gamma` pair.
- `rbf_precision_recall_curve.png` — validation precision-recall curve and selected F1 point.
- `svm_comparison.csv` — compact selected-model summary.
