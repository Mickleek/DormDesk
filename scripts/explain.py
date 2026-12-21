"""Вклад признаков в разность логитов выбранной и правильной службы."""
from app.domain import normalize
from app.main import load_release
from pipeline.storage import job_dir, read, runtime, write


def main():
    release, model = load_release("candidate")
    report = read(job_dir(release["job"]) / "report.json")
    tfidf, classifier = model["tfidf"], model["classifier"]
    names = tfidf.get_feature_names_out()
    labels = classifier.classes_.tolist()
    results = []
    for case in report["cases"]:
        if case["correct"] or case["expected"] == "reject":
            continue
        vector = tfidf.transform([normalize(case["text"])])
        pred, truth = labels.index(case["prediction"]), labels.index(case["expected"])
        diff = classifier.coef_[pred] - classifier.coef_[truth]
        bias = float(classifier.intercept_[pred] - classifier.intercept_[truth])
        parts = sorted([(float(x * diff[i]), str(names[i])) for i, x in
                        zip(vector.indices, vector.data)], reverse=True)
        margin = bias + sum(value for value, name in parts)
        assert margin > 0
        results.append({"id": case["id"], "predicted": labels[pred], "expected": labels[truth],
                        "logit_difference": round(margin, 5), "intercept_difference": round(bias, 5),
                        "toward_prediction": [[k, round(v, 5)] for v, k in parts[:5] if v > 0],
                        "toward_expected": [[k, round(v, 5)] for v, k in parts[:-6:-1] if v < 0]})
    write(runtime() / "errors.json", {"model_sha256": release["model_sha256"], "errors": results})
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
