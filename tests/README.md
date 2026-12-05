# `tests/`

The test suite covers the most important correctness boundaries:

- `test_feature_pipeline.py` — parsing of malformed sensor/permission/user-agent fields, feature construction, PCA fit scope, account-disjoint splits, transformation of the unlabelled stream, and model-bundle scoring.
- `test_streaming_integration.py` — Kafka producer envelopes and end marker, Spark micro-batch processing, warning/dead-letter behavior, and final output completeness using test doubles.
- `test_monitoring.py` — Prometheus exposition, Loki provisioning, and the Grafana dashboard configuration.
- `test_loki.py` — structured Loki push payloads, JSON record contents, low-cardinality labels, and non-fatal failure handling.

Run from the repository root:

```bash
make test
```

This executes pytest inside the pinned Docker application image. For a local environment with the project dependencies installed, use `python -m pytest -q`.
