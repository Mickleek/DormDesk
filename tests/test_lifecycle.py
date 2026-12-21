import pytest

from app.main import load_release
from pipeline.quality import check_data, decision
from pipeline.steps import Blocked, evaluate, prepare, publish, run, validate
from pipeline.storage import POLICY, digest, job_dir, pointer, read, write
from scripts.monitor import quality


def test_block_keeps_last_release(home):
    good = run("candidate")
    before = digest(pointer("candidate"))
    failed = job_dir("bad")
    prepare(failed, "baseline")
    evaluate(failed)
    with pytest.raises(Blocked):
        validate(failed)
    with pytest.raises(Blocked):
        publish(failed)
    assert not (failed / "published.json").exists()
    assert digest(pointer("candidate")) == before
    assert read(good / "report.json")["eval_sha256"] == read(failed / "report.json")["eval_sha256"]


def test_publish_requires_validate_and_unchanged_files(home):
    job = job_dir("trial")
    prepare(job, "candidate")
    evaluate(job)
    with pytest.raises(FileNotFoundError):
        publish(job)
    validate(job)
    report = read(job / "report.json")
    report["metrics"]["accuracy"] = 1.0
    write(job / "report.json", report)
    with pytest.raises(ValueError):
        publish(job)
    assert not pointer("candidate").exists()


def test_repeated_release_has_distinct_jobs(home):
    a = run("candidate")
    before = digest(a / "report.json")
    b = run("candidate")
    assert a != b and digest(a / "report.json") == before
    assert digest(a / "model.joblib") == digest(b / "model.joblib")
    assert read(pointer("candidate"))["job"] == b.name


def test_gate_boundaries_and_invalid():
    policy = read(POLICY)
    m = {"accuracy": .80, "recall": {"power": .50}, "by_category": {"invalid": 1.0}}
    assert decision(m, policy)["passed"]
    assert not decision({**m, "accuracy": .799}, policy)["passed"]
    assert not decision({**m, "recall": {"power": .25}}, policy)["passed"]
    assert not decision({**m, "by_category": {"invalid": .75}}, policy)["passed"]


def test_no_data_leakage(home):
    job = job_dir("source")
    prepare(job, "previous")
    d = read(job / "input.json")
    d["cases"][0]["text"] = d["train"][0]["text"].upper()
    with pytest.raises(ValueError, match="пересечение"):
        check_data(d["train"], d["cases"], d["policy"])


def test_rollback_and_integrity(home):
    run("previous")
    run("candidate")
    meta, _ = load_release("previous")
    assert meta["version"] == "1.0.0"
    path = home / "releases/previous" / meta["job"] / "model.joblib"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        load_release("previous")
    assert load_release("candidate")[0]["version"] == "1.1.0"


def test_delayed_labels():
    logs = [{"request_id": str(i), "result": "power", "status": 200, "ts": i,
             "route": "/predict", "job": "one"} for i in range(20)]
    labels = [{"request_id": str(i), "label": "network" if i < 5 else "power"} for i in range(20)]
    assert quality(logs, labels[:19])["action"] == "collect"
    assert quality(logs, labels)["action"] == "investigate"
    labels[0]["label"] = "power"
    assert quality(logs, labels)["action"] == "ok"
    with pytest.raises(ValueError):
        quality(logs, labels * 2)
