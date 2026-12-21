"""Файлы запуска, версии и атомарная замена указателей выпуска."""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/train_v1.csv"
EVAL = ROOT / "eval/cases_v1.jsonl"
POLICY = ROOT / "eval/policy_v1.json"


def runtime() -> Path:
    return Path(os.getenv("DORM_HOME", str(ROOT / ".runtime"))).resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision():
    if os.getenv("CODE_REVISION"):
        return os.environ["CODE_REVISION"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        source = ROOT / "REVISION"
        if source.is_file():
            saved = source.read_text("utf-8").strip()
            if re.fullmatch(r"[a-f0-9]{40}", saved):
                return saved
        return "source-archive"


def job_dir(job_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
        raise ValueError("Недопустимый идентификатор запуска")
    return runtime() / "jobs" / job_id


def pointer(variant):
    if variant not in ("candidate", "previous"):
        raise ValueError("Нет выпуска для такой версии")
    return runtime() / "releases" / f"{variant}.json"
