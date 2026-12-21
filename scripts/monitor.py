"""Сводка по логу сервиса и отложенным меткам диспетчера."""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from app.domain import LABELS
from pipeline.storage import runtime


def read_lines(path):
    return [json.loads(row) for row in Path(path).read_text("utf-8").splitlines() if row.strip()]


def stats(values):
    if not values:
        return None
    return {"mean": round(statistics.mean(values), 3),
            "p50": round(statistics.median(values), 3),
            "p95": sorted(values)[math.ceil(.95 * len(values)) - 1],
            "max": max(values)}


def summarize(logs):
    predictions = [r for r in logs if r["route"] == "/predict"]
    successful = [r for r in predictions if r["status"] == 200]
    return {"requests": len(logs), "predict": len(predictions), "successful": len(successful),
            "http_status": dict(Counter(str(r["status"]) for r in logs)),
            "client_errors": sum(400 <= r["status"] < 500 for r in logs),
            "server_errors": sum(r["status"] >= 500 for r in logs),
            "successful_input_bytes": stats([r["input_bytes"] for r in successful]),
            "predict_ms": stats([r["latency_ms"] for r in successful]),
            "inference_ms": stats([r["inference_ms"] for r in successful])}


def quality(logs, feedback, window=20):
    by_id = {r["request_id"]: r for r in logs if r["route"] == "/predict" and r["status"] == 200}
    if len(set(r["request_id"] for r in feedback)) != len(feedback):
        raise ValueError("Повторная разметка одного request_id")
    if any(f["label"] not in LABELS or f["request_id"] not in by_id for f in feedback):
        raise ValueError("Неизвестный request_id или метка")
    sample = sorted(feedback, key=lambda f: by_id[f["request_id"]]["ts"])[-window:]
    if len({by_id[f["request_id"]]["job"] for f in sample}) > 1:
        raise ValueError("Нельзя смешивать выпуски в одном окне")
    correct = sum(by_id[f["request_id"]]["result"] == f["label"] for f in sample)
    accuracy = correct / len(sample) if sample else None
    return {"n": len(sample), "correct": correct, "accuracy": accuracy,
            "action": "collect" if len(sample) < window else
                      ("investigate" if accuracy < 0.80 else "ok")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=runtime() / "requests.jsonl")
    parser.add_argument("--feedback", type=Path)
    args = parser.parse_args()
    logs = read_lines(args.log)
    result = summarize(logs)
    if args.feedback:
        result["quality"] = quality(logs, read_lines(args.feedback))
    print(json.dumps(result, indent=2))
