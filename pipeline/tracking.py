"""Локальный MLflow с SQLite. Запускается только при --track."""
from importlib.metadata import version

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from app.domain import normalize
from pipeline.storage import ROOT, digest, read, runtime

EXPERIMENT = "DormDesk-routing-v1"
REGISTRY = "DormDesk-router"


def log_run(job):
    home = runtime()
    mlflow.set_tracking_uri("sqlite:///" + (home / "mlflow.db").as_posix())
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    exp_id = exp.experiment_id if exp else client.create_experiment(
        EXPERIMENT, artifact_location=(home / "mlartifacts").as_uri())
    report = read(job / "report.json")
    gate = read(job / "gate.json")
    variant = report["variant"]
    tags = {k: report[k] for k in ("job", "variant", "code_revision", "eval_sha256",
                                   "train_sha256", "policy_sha256", "model_sha256")}
    tags.update({"gate": "PASS" if gate["passed"] else "BLOCK",
                 "mlflow.source.git.commit": report["code_revision"],
                 "mlflow.user": "dormdesk", "mlflow.source.name": "pipeline"})
    with mlflow.start_run(experiment_id=exp_id, run_name=variant, tags=tags) as active:
        rid = active.info.run_id
        m = report["metrics"]
        mlflow.log_params({**report["params"], **report["libraries"],
                           "python": report["python"], "mlflow": version("mlflow"),
                           "normalization": report["normalization"],
                           "train": report["train"], "eval": report["eval"],
                           "command": "python -m pipeline all --track",
                           "min_accuracy": gate["policy"]["min_accuracy"]})
        mlflow.log_metrics({"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                            "min_recall": min(m["recall"].values()),
                            "invalid_rejection": m["by_category"]["invalid"],
                            "gate_passed": int(gate["passed"]), "bytes": report["bytes"],
                            "features": report["vocabulary"]})
        for name in ("gate.json", "report.json", "input.json"):
            mlflow.log_artifact(str(job / name), "evaluation")
        # Артефакт с тем же SHA-256, который будет читать FastAPI.
        mlflow.log_artifact(str(job / "model.joblib"), "native")
        model = joblib.load(job / "model.joblib")
        sample = [normalize(r["text"]) for r in report["cases"] if r["expected"] != "reject"]
        signature = mlflow.models.infer_signature(sample, model.predict(sample))
        mlflow.sklearn.log_model(
            model, "model", signature=signature, serialization_format="pickle",
            pip_requirements=(ROOT / "requirements-model.txt").read_text("utf-8").splitlines())
        registry_version = None
        if gate["passed"]:
            mv = mlflow.register_model(f"runs:/{rid}/model", REGISTRY)
            registry_version = str(mv.version)
            client.set_model_version_tag(REGISTRY, registry_version, "model_sha256",
                                         report["model_sha256"])
            client.set_model_version_tag(REGISTRY, registry_version, "release",
                                         report["params"]["version"])
            client.set_registered_model_alias(REGISTRY, variant, registry_version)
            reloaded = mlflow.sklearn.load_model(f"models:/{REGISTRY}/{registry_version}")
            assert list(reloaded.predict(sample)) == list(model.predict(sample))
            assert client.get_model_version(REGISTRY, registry_version).run_id == rid
    saved = client.get_run(rid)
    assert saved.info.status == "FINISHED"
    return {"experiment": EXPERIMENT, "experiment_id": exp_id,
            "run_id": rid, "status": saved.info.status,
            "registry": REGISTRY if registry_version else None,
            "registry_version": registry_version, "alias": variant if registry_version else None,
            "reload_verified": registry_version is not None, "tags": tags,
            "params": saved.data.params, "metrics": saved.data.metrics,
            "artifacts": [a.path for a in client.list_artifacts(rid)],
            "report_sha256": digest(job / "report.json")}
