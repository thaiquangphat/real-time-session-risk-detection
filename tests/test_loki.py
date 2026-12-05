import json
from urllib.error import URLError

from src.streaming.loki import LokiClient
from src.streaming.metrics import LOKI_PUSH_FAILURES, LOKI_RECORDS_PUSHED


class FakeResponse:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


def test_loki_client_pushes_structured_scored_and_dead_letter_records(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setattr("src.streaming.loki.urllib.request.urlopen", fake_urlopen)
    pushed_before = LOKI_RECORDS_PUSHED._value.get()

    client = LokiClient(url="http://loki:3100", retries=1)
    ok = client.push_batch(
        scored_records=[{
            "record_id": "000001",
            "session_id": "session-1",
            "predicted_label": 1,
            "risk_score": 0.8,
            "raw_record": {"sensor_payload": "{\"gyro\":1}"},
        }],
        dead_letter_records=[{"record_id": "000002", "reason": "invalid_json", "raw_record": "bad"}],
        batch_id=4,
    )

    assert ok is True
    assert captured["url"] == "http://loki:3100/loki/api/v1/push"
    streams = captured["payload"]["streams"]
    assert {stream["stream"]["record_type"] for stream in streams} == {"scored", "dead_letter"}
    scored_stream = next(stream for stream in streams if stream["stream"]["record_type"] == "scored")
    scored_entry = json.loads(scored_stream["values"][0][1])
    assert scored_entry["session_id"] == "session-1"
    assert scored_entry["raw_record"]["sensor_payload"] == '{"gyro":1}'
    assert scored_entry["batch_id"] == 4
    assert "session_id" not in scored_stream["stream"]  # no high-cardinality labels
    assert LOKI_RECORDS_PUSHED._value.get() == pushed_before + 2


def test_loki_failure_is_best_effort_and_counted(monkeypatch):
    def failing_urlopen(request, timeout):
        raise URLError("Loki unavailable")

    monkeypatch.setattr("src.streaming.loki.urllib.request.urlopen", failing_urlopen)
    failures_before = LOKI_PUSH_FAILURES._value.get()
    client = LokiClient(url="http://loki:3100", retries=1, retry_backoff_seconds=0)

    ok = client.push_batch([{"record_id": "000001"}], [], batch_id=0)

    assert ok is False
    assert LOKI_PUSH_FAILURES._value.get() == failures_before + 1
