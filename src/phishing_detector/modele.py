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


# Construit le vectoriseur TF-IDF (texte -> vecteur numerique), reutilise par tous les modeles candidats.
def _tfidf(plage_ngrammes: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    """Vectoriseur TF-IDF : transforme un texte en vecteur de poids de mots (et de paires de mots).

    - min_df=3 : on ignore les termes presents dans moins de 3 mails (bruit, fautes de frappe).
    - max_features : on garde au plus 100 000 termes pour limiter la taille du modele.
    - sublinear_tf : on amortit l'effet des mots tres repetes (1 + log(tf)).
    """
    return TfidfVectorizer(ngram_range=plage_ngrammes, min_df=3, max_features=100_000, sublinear_tf=True)


# Renvoie les pipelines a comparer a l'entrainement (regression logistique, Naive Bayes...).
def modeles_candidats() -> dict[str, Pipeline]:
    """Modeles compares a l'entrainement (experience : hyperparametre C et famille de modele)."""
    return {
        "logreg_C=1": Pipeline([("tfidf", _tfidf()), ("classifieur", LogisticRegression(C=1, max_iter=1000))]),
        "logreg_C=10": Pipeline([("tfidf", _tfidf()), ("classifieur", LogisticRegression(C=10, max_iter=1000))]),
        "logreg_C=10_unigrammes": Pipeline([("tfidf", _tfidf((1, 1))),
                                            ("classifieur", LogisticRegression(C=10, max_iter=1000))]),
        "naive_bayes": Pipeline([("tfidf", _tfidf()), ("classifieur", ComplementNB())]),
    }


# Classifieur final : pipeline entraine + seuil de decision, sauvegarde et charge d'un bloc.
@dataclass(frozen=True)
class Classifieur:
    """Pipeline entraine + seuil de decision choisi sur la validation (pas sur le test).

    Classe immuable (frozen) : une fois le modele entraine et sauvegarde, rien ne le modifie.
    Elle est serialisee telle quelle par joblib (pipeline + seuil voyagent ensemble).
    """

    pipeline: Pipeline  # TF-IDF + modele sklearn, deja entraine
    seuil: float = SEUIL_PAR_DEFAUT  # probabilite minimale pour decider « phishing »

    # Calcule la probabilite (0 a 1) qu'un mail soit du phishing.
    def probabilite(self, texte: str) -> float:
        """Probabilite (0 a 1) que le mail soit du phishing.

        `predict_proba` renvoie [[P(legitime), P(phishing)]] : on lit la colonne 1.
        Le texte est tronque comme a l'entrainement pour rester coherent.
        """
        return float(self.pipeline.predict_proba([tronquer_mail(texte)])[0][1])

    # Decide phishing / legitime en comparant la probabilite au seuil.
    def est_phishing(self, texte: str) -> bool:
        """Decision binaire : vrai si la probabilite atteint le seuil (et pas forcement 0,5)."""
        return self.probabilite(texte) >= self.seuil


# Mesure la qualite d'un pipeline (precision, rappel, F1, matrice de confusion) a un seuil donne.
def evaluer(pipeline: Pipeline, textes: pd.Series, y: pd.Series, seuil: float = SEUIL_PAR_DEFAUT) -> dict:
    """Metriques au seuil donne (0,5 par defaut). `confusion_matrix` = [[TN, FP], [FN, TP]]."""
    # Probabilite de la classe phishing, puis binarisation au seuil (1 = phishing, 0 = legitime)
    prediction = (pipeline.predict_proba(textes)[:, 1] >= seuil).astype(int)
    return {
        "threshold": float(seuil),
        "precision": float(precision_score(y, prediction)),
        "recall": float(recall_score(y, prediction)),
        "f1": float(f1_score(y, prediction)),
        "confusion_matrix": confusion_matrix(y, prediction).tolist(),
    }


# Choisit le seuil le plus eleve qui garantit encore le rappel vise (peu de phishings manques).
def choisir_seuil(y_vrai: pd.Series, probabilites: np.ndarray, rappel_cible: float) -> float:
    """Plus grand seuil dont le rappel atteint `rappel_cible` : on perd le moins de precision possible."""
    _, rappel, seuils = precision_recall_curve(y_vrai, probabilites)
    retenus = seuils[rappel[:-1] >= rappel_cible]  # rappel[-1] = 0 n'a pas de seuil associe
    return float(retenus.max()) if len(retenus) else SEUIL_PAR_DEFAUT


# Tableau precision / rappel / faux positifs / faux negatifs pour plusieurs seuils.
def table_compromis(y_vrai: pd.Series, probabilites: np.ndarray, seuils: list[float]) -> list[dict]:
    """Precision / rappel / faux positifs / faux negatifs pour quelques seuils (affichage, slides)."""
    lignes = []
    for seuil in seuils:
        prediction = probabilites >= seuil  # tableau de booleens : True = predit phishing
        lignes.append({"threshold": seuil, "precision": float(precision_score(y_vrai, prediction)),
                       "recall": float(recall_score(y_vrai, prediction)),
                       "false_positives": int((prediction & (y_vrai == 0)).sum()),
                       "false_negatives": int((~prediction & (y_vrai == 1)).sum())})
    return lignes


# Enregistre le classifieur entraine dans un fichier joblib.
def sauvegarder(classifieur: Classifieur, chemin: Path = CHEMIN_MODELE) -> None:
    """Ecrit le classifieur (pipeline + seuil) sur disque, en creant le dossier si besoin."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifieur, chemin)


# Relit le classifieur depuis le disque, une seule fois par processus (cache).
@lru_cache(maxsize=1)
def charger(chemin: Path = CHEMIN_MODELE) -> Classifieur:
    """Charge le modele une seule fois par processus (jamais de reentrainement a la requete)."""
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable : lancez `python scripts/entrainer.py`.")
    return joblib.load(chemin)


# Raccourci : probabilite de phishing sans manipuler l'objet Classifieur.
def probabilite_phishing(texte: str) -> float:
    """Raccourci : probabilite de phishing avec le modele charge (en cache)."""
    return charger().probabilite(texte)


# Raccourci : decision phishing / legitime sans manipuler l'objet Classifieur.
def est_phishing(texte: str) -> bool:
    """Raccourci : decision phishing / legitime avec le modele charge (en cache)."""
    return charger().est_phishing(texte)
