# `data/raw/`

- `sessions_train.csv` — labelled training data (15,368 rows, 25 columns). `label=1` means confirmed suspicious and `label=0` means confirmed normal. `account_id` is used to keep accounts separated across data splits and is not a model feature.
- `stream_sessions.csv` — unlabelled inference input (4,430 rows, 24 columns). It represents unseen accounts and contains deliberately malformed or incomplete values to exercise streaming fault handling.

The feature pipeline specifically engineers `sensor_payload`, `event_ts`, `granted_permissions`, and `client_ua`. Other numeric and categorical columns are also retained as model inputs after preprocessing.

Do not join hidden/held-out stream labels into the online inference path. The replay produces predictions only; offline evaluation requires the corresponding ground-truth labels to be supplied separately.
