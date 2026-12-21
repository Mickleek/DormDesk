from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED = 42
VARIANTS = {
    "baseline": {"version": "0.1.0", "features": "words-v1", "analyzer": "word",
                 "ngram_range": (1, 1), "C": 1.0},
    "previous": {"version": "1.0.0", "features": "chars-v1", "analyzer": "char_wb",
                 "ngram_range": (2, 4), "C": 4.0},
    "candidate": {"version": "1.1.0", "features": "chars-v2", "analyzer": "char_wb",
                  "ngram_range": (3, 5), "C": 8.0},
}


def build(variant: str) -> Pipeline:
    cfg = VARIANTS[variant]
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=cfg["analyzer"], ngram_range=cfg["ngram_range"],
                                  lowercase=False, sublinear_tf=True, norm="l2")),
        ("classifier", LogisticRegression(C=cfg["C"], solver="lbfgs", max_iter=600,
                                          random_state=SEED)),
    ])
