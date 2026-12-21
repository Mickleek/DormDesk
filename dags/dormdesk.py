"""Ручной DAG. Отдельный процесс для ML сохраняет независимость от окружения Airflow."""
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("prepare", "evaluate", "validate", "publish")


def execute_phase(phase, **context):
    variant = (context["dag_run"].conf or {}).get("variant", "candidate")
    if variant not in ("baseline", "previous", "candidate"):
        raise ValueError("Неизвестная версия")
    ti = context["ti"]
    job = uuid4().hex if phase == "prepare" else ti.xcom_pull(task_ids="prepare")
    python = os.getenv("DORM_PYTHON", sys.executable)
    subprocess.run([python, "-m", "pipeline", phase, "--variant", variant,
                    "--job", job], check=True, cwd=ROOT)
    return job


with DAG("dormdesk_release", schedule=None, start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         catchup=False, max_active_runs=1, default_args={"retries": 0},
         tags=["dormdesk", "ml"]) as dag:
    steps = [PythonOperator(task_id=phase, python_callable=execute_phase,
                            op_kwargs={"phase": phase}) for phase in PHASES]
    for upstream, downstream in zip(steps, steps[1:]):
        upstream >> downstream
