"""Три настоящих DagRun с проверкой состояний задач и артефактов."""
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("DORM_HOME", ROOT / ".runtime")).resolve() / "airflow-demo"
HOME.mkdir(parents=True, exist_ok=True)
os.environ["DORM_HOME"] = str(HOME)
os.environ.setdefault("AIRFLOW_HOME", str(HOME / "metadata"))
os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")
os.environ.setdefault("AIRFLOW__DATABASE__LOAD_DEFAULT_CONNECTIONS", "False")
os.environ.setdefault("AIRFLOW__CORE__DAGS_FOLDER", str(ROOT / "dags"))

import airflow
from airflow.utils import db
from dags.dormdesk import PHASES, dag
from pipeline.storage import digest, job_dir, pointer, read, write


def run_demo():
    db.initdb()
    edges = {task.task_id: sorted(task.downstream_task_ids) for task in dag.tasks}
    expected = {"prepare": ["evaluate"], "evaluate": ["validate"],
                "validate": ["publish"], "publish": []}
    assert edges == expected
    proof = {"dag": dag.dag_id, "airflow": airflow.__version__,
             "python_airflow": platform.python_version(), "system": platform.system(),
             "mode": "dag.test()", "downstream": edges, "runs": []}
    for variant in ["candidate", "baseline", "candidate"]:
        value = dag.test(run_conf={"variant": variant})
        status = {x.task_id: str(x.state) for x in value.get_task_instances()}
        job = value.get_task_instance("prepare").xcom_pull(task_ids="prepare")
        job_path = job_dir(job)
        report = read(job_path / "report.json")
        gate = read(job_path / "gate.json")
        published = (job_path / "published.json").is_file()
        passed = variant == "candidate"
        assert value.state == ("success" if passed else "failed"), status
        assert status == (dict.fromkeys(PHASES, "success") if passed else
                          {"prepare": "success", "evaluate": "success",
                           "validate": "failed", "publish": "upstream_failed"}), status
        assert published == gate["passed"] == passed
        current = read(pointer("candidate"))
        assert current["job"] == (job if passed else proof["runs"][0]["job"])
        proof["runs"].append({
            "run_id": value.run_id, "state": str(value.state), "variant": variant,
            "tasks": status, "job": job, "published": published, "gate": gate["checks"],
            "active_job": current["job"], "accuracy": report["metrics"]["accuracy"],
            "model_sha256": report["model_sha256"], "eval_sha256": report["eval_sha256"],
            "code_revision": report["code_revision"], "python_ml": report["python"],
            "report_sha256": digest(job_path / "report.json"),
        })
    first, blocked, repeat = proof["runs"]
    assert first["job"] != repeat["job"] and first["model_sha256"] == repeat["model_sha256"]
    assert first["report_sha256"] == digest(job_dir(first["job"]) / "report.json")
    assert len({r["eval_sha256"] for r in proof["runs"]}) == 1
    proof["repeat_verified"] = True
    write(HOME / "airflow.json", proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    run_demo()
