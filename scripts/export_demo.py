"""Офлайн-копия двух обученных моделей для демонстрации без Python и сети."""
import argparse
import json
from pathlib import Path

import joblib

from pipeline.storage import ROOT, digest, read, runtime


def export_variant(variant, root):
    reports = sorted((root / "jobs").glob("*/report.json"),
                     key=lambda p: p.stat().st_mtime_ns, reverse=True)
    job = next(p.parent for p in reports if read(p)["variant"] == variant)
    report = read(job / "report.json")
    assert report["model_sha256"] == digest(job / "model.joblib")
    assert digest(job / "report.json") == read(job / "gate.json")["report_sha256"]
    model = joblib.load(job / "model.joblib")
    tfidf = model["tfidf"]
    clf = model["classifier"]
    return {"terms": tfidf.get_feature_names_out().tolist(), "idf": tfidf.idf_.tolist(),
            "weights": clf.coef_.tolist(), "bias": clf.intercept_.tolist(),
            "labels": clf.classes_.tolist(), "config": report["params"],
            "metrics": report["metrics"], "cases": report["cases"],
            "eval": report["eval_sha256"], "code": report["code_revision"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=runtime() / "demo.html")
    args = parser.parse_args()
    pair = [export_variant(v, runtime()) for v in ("baseline", "candidate")]
    assert pair[0]["eval"] == pair[1]["eval"]
    template = (ROOT / "scripts/template.html").read_text("utf-8")
    payload = json.dumps(pair, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("/*MODELS*/null", payload), "utf-8", newline="\n")
    print(args.out)


if __name__ == "__main__":
    main()
