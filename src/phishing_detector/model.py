"""Classifieur de phishing : construction, evaluation, persistance."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .config import MAX_MAIL_CHARS, MODEL_PATH


def _tfidf(ngram_range: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_features=100_000, sublinear_tf=True)


def candidate_models() -> dict[str, Pipeline]:
    """Modeles compares a l'entrainement (experience : hyperparametre C et famille de modele)."""
    return {
        "logreg_C=1": Pipeline([("tfidf", _tfidf()), ("clf", LogisticRegression(C=1, max_iter=1000))]),
        "logreg_C=10": Pipeline([("tfidf", _tfidf()), ("clf", LogisticRegression(C=10, max_iter=1000))]),
        "logreg_C=10_unigrammes": Pipeline([("tfidf", _tfidf((1, 1))),
                                            ("clf", LogisticRegression(C=10, max_iter=1000))]),
        "naive_bayes": Pipeline([("tfidf", _tfidf()), ("clf", ComplementNB())]),
    }


def evaluate(model: Pipeline, texts: pd.Series, y: pd.Series) -> dict:
    pred = model.predict(texts)
    return {
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),  # [[TN, FP], [FN, TP]]
    }


def save(model: Pipeline, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


@lru_cache(maxsize=1)
def load(path: Path = MODEL_PATH) -> Pipeline:
    """Charge le modele une seule fois par processus (jamais de reentrainement a la requete)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lancez `python scripts/train.py`.")
    return joblib.load(path)


def phishing_probability(text: str, model: Pipeline | None = None) -> float:
    model = model or load()
    return float(model.predict_proba([text[:MAX_MAIL_CHARS]])[0][1])
