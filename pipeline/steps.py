"""Четыре одинаковых шага для CLI, CI и задач Airflow."""
import csv
import json
import os
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib

from app.domain import normalize
from pipeline.model import SEED, VARIANTS, build
from pipeline.quality import check_data, decision, evaluate_cases, metrics
from pipeline.storage import (EVAL, POLICY, TRAIN, digest, job_dir, pointer, read,
                              revision, write)


class Blocked(RuntimeError):
    """Отдельный код возврата для осознанной блокировки."""


def prepare(job: Path, variant: str):
    train = list(csv.DictReader(TRAIN.read_text("utf-8").splitlines()))
    cases = [json.loads(line) for line in EVAL.read_text("utf-8").splitlines()]
    policy = read(POLICY)
    check_data(train, cases, policy)
    meta = {
        "job": job.name, "variant": variant, "code_revision": revision(),
        "python": platform.python_version(), "system": platform.system(),
        "libraries": {p: version(p) for p in ("scikit-learn", "joblib", "numpy",
                                              "scipy", "threadpoolctl")},
        "command": f"python -m pipeline run --variant {variant}",
        "train": TRAIN.name, "train_sha256": digest(TRAIN), "n_train": len(train),
        "eval": EVAL.name, "eval_sha256": digest(EVAL), "policy_sha256": digest(POLICY),
        "model": "TfidfVectorizer + LogisticRegression", "normalization": "text-v1",
        "params": {**VARIANTS[variant], "seed": SEED, "solver": "lbfgs", "max_iter": 600,
                   "sublinear_tf": True, "norm": "l2"},
    }
    snapshot = {"meta": meta, "train": train, "cases": cases, "policy": policy}
    # Повтор того же задания не меняет уже сохранённые входы.
    if (job / "input.json").exists():
        if read(job / "input.json") != json.loads(json.dumps(snapshot)):
            raise ValueError("ID занят другим запуском")
        return
    write(job / "input.json", snapshot)


def evaluate(job: Path):
    data = read(job / "input.json")
    meta = data["meta"]
    check_data(data["train"], data["cases"], data["policy"])
    model = build(meta["variant"])
    model.fit([normalize(r["text"]) for r in data["train"]],
              [r["label"] for r in data["train"]])
    rows = evaluate_cases(model, data["cases"])
    tmp = job / f".{uuid4().hex}.joblib"
    joblib.dump(model, tmp, compress=3)
    path = job / "model.joblib"
    os.replace(tmp, path)
    report = {
        **meta, "model_file": path.name, "model_sha256": digest(path),
        "bytes": path.stat().st_size, "vocabulary": len(model["tfidf"].vocabulary_),
        "metrics": metrics(rows), "cases": rows,
    }
    write(job / "report.json", report)
    return report


def verify(job: Path):
    data, report = read(job / "input.json"), read(job / "report.json")
    if any(report[k] != v for k, v in data["meta"].items()):
        raise ValueError("Метаданные запуска изменились")
    if (digest(TRAIN), digest(EVAL), digest(POLICY)) != (
            report["train_sha256"], report["eval_sha256"], report["policy_sha256"]):
        raise ValueError("Версии входов изменились")
    if read(POLICY) != data["policy"] or digest(job / "model.joblib") != report["model_sha256"]:
        raise ValueError("Конфигурация или модель изменились")
    originals = [{k: row[k] for k in ("id", "category", "text", "expected")}
                 for row in report["cases"]]
    if originals != data["cases"] or any(
        r["correct"] != (r["expected"] == r["prediction"]) for r in report["cases"]
    ) or metrics(report["cases"]) != report["metrics"]:
        raise ValueError("Данные отчёта повреждены")
    return {**decision(report["metrics"], data["policy"]),
            "report_sha256": digest(job / "report.json"), "job": job.name}


def validate(job: Path):
    gate = verify(job)
    write(job / "gate.json", gate)
    if not gate["passed"]:
        raise Blocked(str(gate["checks"]))
    return gate


def publish(job: Path, tracking=None):
    gate = read(job / "gate.json")
    if not gate["passed"] or gate != verify(job):
        raise Blocked("Проверка не пройдена или изменился отчёт")
    report = read(job / "report.json")
    variant = report["variant"]
    target = pointer(variant)
    release = {
        "variant": variant, "version": report["params"]["version"], "job": job.name,
        "features": report["params"]["features"], "model_sha256": report["model_sha256"],
        "code_revision": report["code_revision"], "eval_sha256": report["eval_sha256"],
        "train_sha256": report["train_sha256"], "accuracy": report["metrics"]["accuracy"],
        "mlflow_run_id": (tracking or {}).get("run_id"),
        "registry_version": (tracking or {}).get("registry_version"),
    }
    # Каждый запуск хранит свой результат. Читатели видят замену указателя целиком.
    path = target.parent / variant / job.name
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / f".{uuid4().hex}.joblib"
    shutil.copyfile(job / "model.joblib", tmp)
    if digest(tmp) != report["model_sha256"]:
        raise ValueError("Некорректная копия модели")
    os.replace(tmp, path / "model.joblib")
    write(path / "manifest.json", release)
    write(target, release)
    write(job / "published.json", release)
    return release


STEPS = ("prepare", "evaluate", "validate", "publish")


def single(step: str, variant: str, job_id: str):
    job = job_dir(job_id)
    if step == "prepare":
        prepare(job, variant)
    else:
        if read(job / "input.json")["meta"]["variant"] != variant:
            raise ValueError("Задача запущена для другой версии")
        {"evaluate": evaluate, "validate": validate, "publish": publish}[step](job)


def run(variant: str, track=False):
    job = job_dir(uuid4().hex)
    prepare(job, variant)
    report = evaluate(job)
    passed = True
    try:
        validate(job)
    except Blocked:
        passed = False
    tracking = None
    if track:
        from pipeline.tracking import log_run
        tracking = log_run(job)
        write(job / "tracking.json", tracking)
    if passed:
        publish(job, tracking)
    m = report["metrics"]
    print(f'{variant} {job.name}: {m["correct"]}/{m["n"]}, '
          f'accuracy={m["accuracy"]:.4f}, macro-F1={m["macro_f1"]:.4f}, '
          f'{"PASS" if passed else "BLOCK"}')
    if not passed:
        raise Blocked(str(read(job / "gate.json")["checks"]))
    return job
