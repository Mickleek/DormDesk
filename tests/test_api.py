import pytest

from app.main import app
from app.domain import normalize
from scripts.monitor import read_lines


def test_health_and_version(client):
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    response = client.get("/version")
    meta = response.json()
    assert response.status_code == 200 and meta["variant"] == "candidate"
    assert meta["version"] == health.json()["version"] == "1.1.0"
    assert len(meta["model_sha256"]) == len(meta["eval_sha256"]) == 64


def test_success_and_safe_log(client, home):
    text = "Капает кран на кухне"
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["category"] == "plumbing"
    assert data["version"] == "1.1.0" and 0 <= data["score"] <= 1
    assert response.headers["X-Request-ID"] == data["request_id"]
    line, = read_lines(home / "requests.jsonl")
    assert line["result"] == "plumbing" and line["request_id"] == data["request_id"]
    assert line["input_bytes"] > 0 and line["inference_ms"] <= line["latency_ms"]
    assert text not in str(line) and "text" not in line


@pytest.mark.parametrize("payload", [
    {}, {"text": ""}, {"text": "   "}, {"text": None}, {"text": 12},
    {"text": "<script>alert(1)</script>"}, {"text": "а" * 301}, {"text": "123"},
    {"text": "заявка", "extra": True}, {"text": "слово\u0000слово"},
])
def test_bad_input_no_inference(client, home, monkeypatch, payload):
    calls = []
    monkeypatch.setattr(app.state.model, "predict_proba", lambda value: calls.append(value))
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 and calls == []
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    line, = read_lines(home / "requests.jsonl")
    assert line["status"] == 422 and line["result"] is None and line["inference_ms"] is None
    assert "script" not in response.text + str(line)


def test_too_large_and_broken_json(client, home):
    response = client.post("/predict", json={"text": "а" * 2100})
    assert response.status_code == 413
    broken = client.post("/predict", content=b"{", headers={"Content-Type": "application/json"})
    assert broken.status_code == 422
    assert [r["status"] for r in read_lines(home / "requests.jsonl")] == [413, 422]


def test_model_exception_is_private(client, home, monkeypatch):
    def fail(_):
        raise RuntimeError("private-test-value")
    monkeypatch.setattr(app.state.model, "predict_proba", fail)
    response = client.post("/predict", json={"text": "заявка"})
    assert response.status_code == 500
    assert "private-test-value" not in response.text + (home / "requests.jsonl").read_text()


def test_normalization():
    assert normalize("  ТЕЧЁТ   кран ") == "течет кран"
    assert len(normalize("а" * 300)) == 300
