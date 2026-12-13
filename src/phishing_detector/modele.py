"""Classifieur de phishing : construction, evaluation, persistance."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .configuration import CHEMIN_MODELE, SEUIL_PAR_DEFAUT
from .constantes import tronquer_mail


def _tfidf(plage_ngrammes: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=plage_ngrammes, min_df=3, max_features=100_000, sublinear_tf=True)


def modeles_candidats() -> dict[str, Pipeline]:
    """Modeles compares a l'entrainement (experience : hyperparametre C et famille de modele)."""
    return {
        "logreg_C=1": Pipeline([("tfidf", _tfidf()), ("classifieur", LogisticRegression(C=1, max_iter=1000))]),
        "logreg_C=10": Pipeline([("tfidf", _tfidf()), ("classifieur", LogisticRegression(C=10, max_iter=1000))]),
        "logreg_C=10_unigrammes": Pipeline([("tfidf", _tfidf((1, 1))),
                                            ("classifieur", LogisticRegression(C=10, max_iter=1000))]),
        "naive_bayes": Pipeline([("tfidf", _tfidf()), ("classifieur", ComplementNB())]),
    }


@dataclass(frozen=True)
class Classifieur:
    """Pipeline entraine + seuil de decision choisi sur la validation (pas sur le test)."""

    pipeline: Pipeline
    seuil: float = SEUIL_PAR_DEFAUT

    def probabilite(self, texte: str) -> float:
        return float(self.pipeline.predict_proba([tronquer_mail(texte)])[0][1])

    def est_phishing(self, texte: str) -> bool:
        return self.probabilite(texte) >= self.seuil


def evaluer(pipeline: Pipeline, textes: pd.Series, y: pd.Series, seuil: float = SEUIL_PAR_DEFAUT) -> dict:
    """Metriques au seuil donne (0,5 par defaut). `confusion_matrix` = [[TN, FP], [FN, TP]]."""
    prediction = (pipeline.predict_proba(textes)[:, 1] >= seuil).astype(int)
    return {
        "threshold": float(seuil),
        "precision": float(precision_score(y, prediction)),
        "recall": float(recall_score(y, prediction)),
        "f1": float(f1_score(y, prediction)),
        "confusion_matrix": confusion_matrix(y, prediction).tolist(),
    }


def choisir_seuil(y_vrai: pd.Series, probabilites: np.ndarray, rappel_cible: float) -> float:
    """Plus grand seuil dont le rappel atteint `rappel_cible` : on perd le moins de precision possible."""
    _, rappel, seuils = precision_recall_curve(y_vrai, probabilites)
    retenus = seuils[rappel[:-1] >= rappel_cible]  # rappel[-1] = 0 n'a pas de seuil associe
    return float(retenus.max()) if len(retenus) else SEUIL_PAR_DEFAUT


def table_compromis(y_vrai: pd.Series, probabilites: np.ndarray, seuils: list[float]) -> list[dict]:
    """Precision / rappel / faux positifs / faux negatifs pour quelques seuils (affichage, slides)."""
    lignes = []
    for seuil in seuils:
        prediction = probabilites >= seuil
        lignes.append({"threshold": seuil, "precision": float(precision_score(y_vrai, prediction)),
                       "recall": float(recall_score(y_vrai, prediction)),
                       "false_positives": int((prediction & (y_vrai == 0)).sum()),
                       "false_negatives": int((~prediction & (y_vrai == 1)).sum())})
    return lignes


def sauvegarder(classifieur: Classifieur, chemin: Path = CHEMIN_MODELE) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifieur, chemin)


@lru_cache(maxsize=1)
def charger(chemin: Path = CHEMIN_MODELE) -> Classifieur:
    """Charge le modele une seule fois par processus (jamais de reentrainement a la requete)."""
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable : lancez `python scripts/entrainer.py`.")
    return joblib.load(chemin)


def probabilite_phishing(texte: str) -> float:
    return charger().probabilite(texte)


def est_phishing(texte: str) -> bool:
    return charger().est_phishing(texte)
