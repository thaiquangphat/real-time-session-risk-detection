import json
from pathlib import Path

from prometheus_client import generate_latest

from src.streaming.metrics import (
    BATCH_DURATION,
    CONSUMER_UP,
    RECORDS_RECEIVED,
    RECORDS_SCORED,
)

ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_metrics_are_exposed_in_prometheus_text_format():
    RECORDS_RECEIVED.inc(3)
    RECORDS_SCORED.inc(2)
    BATCH_DURATION.observe(0.05)
    CONSUMER_UP.set(1)

    exposition = generate_latest().decode("utf-8")
    assert "session_risk_records_received_total" in exposition
    assert "session_risk_records_scored_total" in exposition
    assert "session_risk_batch_processing_seconds_bucket" in exposition
    assert "session_risk_consumer_up" in exposition


def test_grafana_dashboard_configuration_is_valid():
    dashboard_path = ROOT / "monitoring" / "grafana" / "dashboards" / "session-risk-streaming.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))

    assert dashboard["uid"] == "session-risk-streaming"
    titles = {panel["title"] for panel in dashboard["panels"]}
    assert "Sessions scored" in titles
    assert "Dead-letter records" in titles
    assert "Scoring throughput" in titles
    assert "Data-quality warnings" in titles
    assert "Recent scored sessions — raw input + prediction" in titles
    assert "Dead-letter records — details" in titles
    assert "Loki metrics target" in titles


def test_prometheus_scrapes_application_and_spark_targets():
    config = (ROOT / "monitoring" / "prometheus.yml").read_text(encoding="utf-8")
    assert 'targets: ["pipeline:8000"]' in config
    assert 'targets: ["pipeline:4040"]' in config
    assert 'targets: ["loki:3100"]' in config


def test_loki_is_provisioned_as_a_grafana_datasource():
    config_path = ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "loki.yml"
    config = config_path.read_text(encoding="utf-8")
    assert "uid: loki" in config
    assert "url: http://loki:3100" in config
