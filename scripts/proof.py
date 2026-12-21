"""Сбор и независимая проверка компактных свидетельств. check работает без pip."""
import argparse
import json
import shutil
from pathlib import Path

from pipeline.storage import ROOT, TRAIN, EVAL, POLICY, digest, read, runtime, write
from scripts.monitor import quality, read_lines, summarize

VERSIONS = ("baseline", "previous", "candidate")


def collect(dest):
    from mlflow import MlflowClient

    home = runtime()
    latest = home / "demo" / read(home / "demo/latest.json")["folder"]
    service = read(latest / "service.json")
    data = read_lines(latest / "requests.jsonl")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("service.json", "requests.jsonl", "regular.jsonl", "shift.jsonl"):
        shutil.copyfile(latest / name, dest / name)
    shutil.copyfile(home / "airflow-demo/airflow.json", dest / "airflow.json")
    client = MlflowClient(tracking_uri="sqlite:///" + (home / "mlflow.db").as_posix())
    jobs = {e["version"]["variant"]: e["version"]["job"] for e in service["smoke"]}
    reports = sorted((home / "jobs").glob("*/tracking.json"),
                     key=lambda p: p.stat().st_mtime_ns, reverse=True)
    jobs["baseline"] = next(p.parent.name for p in reports if read(p)["tags"]["variant"] == "baseline")
    for variant, name in jobs.items():
        job = home / "jobs" / name
        folder = dest / variant
        folder.mkdir(parents=True, exist_ok=True)
        for file in ("report.json", "gate.json", "tracking.json", "published.json"):
            if (job / file).exists():
                shutil.copyfile(job / file, folder / file)
        meta = read(folder / "tracking.json")
        run_id = meta["run_id"]
        assert client.get_run(run_id).info.status == "FINISHED"
        if variant != "baseline":
            sample = next(r for r in data if r["mlflow_run_id"] == run_id and r["result"])
            client.log_dict(run_id, sample, "monitoring/request.json")
            meta["artifacts"] = [a.path for a in client.list_artifacts(run_id)]
            write(folder / "tracking.json", meta)
        saved = Path(client.download_artifacts(run_id, "evaluation/report.json"))
        assert digest(saved) == digest(folder / "report.json")
    print("Collected:", dest)


def check(src):
    models = {}
    commits = set()
    for variant in VERSIONS:
        d = src / variant
        report, gate, run = [read(d / f"{key}.json") for key in ("report", "gate", "tracking")]
        models[variant] = report
        commits.add(report["code_revision"])
        assert digest(d / "report.json") == gate["report_sha256"] == run["report_sha256"]
        for file, key in [(TRAIN, "train"), (EVAL, "eval"), (POLICY, "policy")]:
            assert digest(file) == report[key + "_sha256"] == run["tags"][key + "_sha256"]
        assert report["job"] == run["tags"]["job"] == gate["job"]
        assert report["code_revision"] == run["tags"]["code_revision"]
        assert report["model_sha256"] == run["tags"]["model_sha256"]
        assert report["variant"] == run["tags"]["variant"] == variant
        assert run["status"] == "FINISHED" and len(run["run_id"]) == 32
        assert gate["policy"] == read(POLICY)
        assert [x["id"] for x in report["cases"]] == [x["id"] for x in read_lines(EVAL)]
        for row, gold in zip(report["cases"], read_lines(EVAL)):
            assert all(row[k] == value for k, value in gold.items())
            assert row["correct"] == (row["prediction"] == row["expected"])
        valid = [x for x in report["cases"] if x["expected"] != "reject"]
        rejected = [x for x in report["cases"] if x["prediction"] == x["expected"] == "reject"]
        score = sum(x["correct"] for x in valid) / len(valid)
        worst = min(sum(x["correct"] for x in valid if x["expected"] == k) / 4
                    for k in ("network", "plumbing", "power", "repair"))
        assert report["metrics"]["accuracy"] == run["metrics"]["accuracy"] == score
        assert len(valid) == 16 and len(rejected) == 4
        assert gate["passed"] == (score >= .80 and worst >= .50) == (variant != "baseline")
        assert (d / "published.json").exists() == gate["passed"]
        if gate["passed"]:
            release = read(d / "published.json")
            assert run["registry_version"] == release["registry_version"] and run["reload_verified"]
            assert run["run_id"] == release["mlflow_run_id"]
            assert "monitoring" in run["artifacts"]
        else:
            assert run["registry_version"] is None
        print(variant, score, "PASS" if gate["passed"] else "BLOCK", run["run_id"])
    assert len(commits) == 1
    airflow = read(src / "airflow.json")
    a, b, c = airflow["runs"]
    assert airflow["repeat_verified"] and [a["state"], b["state"], c["state"]] == [
        "success", "failed", "success"]
    assert all(r["eval_sha256"] == digest(EVAL) and r["code_revision"] in commits
               for r in airflow["runs"])
    assert b["tasks"]["publish"] == "upstream_failed" and not b["published"]
    assert b["active_job"] == a["job"] != c["job"]
    assert a["model_sha256"] == c["model_sha256"] == models["candidate"]["model_sha256"]
    report, logs = read(src / "service.json"), read_lines(src / "requests.jsonl")
    assert report["summary"] == summarize(logs)
    assert len(set(r["request_id"] for r in logs)) == len(logs)
    assert all(set(r) == {"ts", "request_id", "route", "status", "version", "job",
                          "mlflow_run_id", "latency_ms", "inference_ms", "input_bytes", "result"}
               for r in logs)
    assert [s["version"]["variant"] for s in report["smoke"]] == ["candidate", "previous", "candidate"]
    for shot in report["smoke"]:
        variant = shot["version"]["variant"]
        assert shot["version"] == read(src / variant / "published.json")
        row = next(r for r in logs if r["request_id"] == shot["predict"]["request_id"])
        assert row["result"] == shot["predict"]["category"] == "plumbing"
        assert row["mlflow_run_id"] == shot["version"]["mlflow_run_id"]
    for window in ("regular", "shift"):
        assert report["windows"][window] == quality(logs, read_lines(src / f"{window}.jsonl"))
    print("Lineage, gate, MLflow, Airflow, HTTP, rollback and monitoring OK")
    if (src / "docker.json").exists():
        docker = read(src / "docker.json")
        assert docker["tag"] == "dormdesk:1.1.0"
        assert [s["version"]["variant"] for s in docker["checks"]] == [
            "candidate", "previous", "candidate"]
        assert docker["image"].startswith("sha256:") and len(docker["image"]) == 71
        assert docker["checks"][0]["version"] == docker["checks"][2]["version"]
        for shot in docker["checks"]:
            meta = shot["version"]
            ref = models[meta["variant"]]
            assert meta["train_sha256"] == digest(TRAIN) and meta["eval_sha256"] == digest(EVAL)
            assert meta["accuracy"] == ref["metrics"]["accuracy"]
            assert meta["code_revision"] == docker["code_revision"]
            assert meta["version"] == shot["predict"]["version"] == ref["params"]["version"]
            assert shot["health"]["status"] == "ok" and shot["predict"]["category"] == "plumbing"
            assert shot["empty_status"] == 422 and shot["predict"]["request_id"]
        print("Docker smoke record OK")
    else:
        print("Docker smoke record not present")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Запустите без -O для проверки утверждений")
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "check"], default="check", nargs="?")
    parser.add_argument("--dir", type=Path)
    args = parser.parse_args()
    folder = args.dir or (runtime() / "proof" if args.action == "collect" else ROOT / "artifacts")
    if args.action == "collect":
        collect(folder)
    check(folder)
