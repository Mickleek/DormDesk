"""Оценка на фиксированном наборе. Невалидные входы не повышают accuracy."""
from collections import Counter

from sklearn.metrics import confusion_matrix, f1_score

from app.domain import LABELS, classify, normalize


def check_data(train, cases, policy):
    if len(train) != 72 or Counter(r["label"] for r in train) != Counter({k: 18 for k in LABELS}):
        raise ValueError("Нарушена схема train v1")
    if len({r["id"] for r in train + cases}) != len(train) + len(cases):
        raise ValueError("Повтор id")
    expected = {k: policy["examples_per_class"] for k in LABELS}
    expected["reject"] = policy["invalid_cases"]
    if Counter(r["expected"] for r in cases) != expected:
        raise ValueError("Неполный контрольный набор")
    if Counter(r["category"] for r in cases) != {"normal": 12, "boundary": 4, "invalid": 4}:
        raise ValueError("Нарушены группы eval v1")
    texts = [normalize(r["text"]) for r in train]
    for r in cases:
        if (r["category"] == "invalid") != (r["expected"] == "reject"):
            raise ValueError("Ошибочная категория разметки")
        if r["expected"] != "reject":
            texts.append(normalize(r["text"]))
    if len(texts) != len(set(texts)):
        raise ValueError("Дубликат или пересечение train и eval")


def evaluate_cases(model, cases):
    rows = []
    for case in cases:
        try:
            text = normalize(case["text"])
        except ValueError:
            prediction, score = "reject", None
        else:
            prediction, score = classify(model, text)
        rows.append({**case, "prediction": prediction, "score": score,
                     "correct": prediction == case["expected"]})
    return rows


def metrics(rows):
    valid = [r for r in rows if r["expected"] != "reject"]
    true = [r["expected"] for r in valid]
    pred = [r["prediction"] for r in valid]

    def ratio(items):
        return sum(r["correct"] for r in items) / len(items) if items else 0.0

    groups = {k: ratio([r for r in rows if r["category"] == k])
              for k in ("normal", "boundary", "invalid")}
    recalls = {k: ratio([r for r in valid if r["expected"] == k]) for k in LABELS}
    return {
        "accuracy": ratio(valid), "correct": sum(r["correct"] for r in valid),
        "n": len(valid), "macro_f1": float(f1_score(true, pred, labels=LABELS,
                                                   average="macro", zero_division=0)),
        "recall": recalls, "by_category": groups,
        "labels": [*LABELS, "reject"],
        "confusion": confusion_matrix(true, pred, labels=[*LABELS, "reject"]).tolist()[:-1]
    }


def decision(m, policy):
    checks = {
        "accuracy": m["accuracy"] >= policy["min_accuracy"],
        "recall": min(m["recall"].values()) >= policy["min_class_recall"],
        "invalid": m["by_category"]["invalid"] >= policy["required_invalid_rejection"],
    }
    return {"passed": all(checks.values()), "checks": checks, "policy": policy}
