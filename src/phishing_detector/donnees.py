"""Chargement et nettoyage des donnees."""
from pathlib import Path

import pandas as pd

from .configuration import DONNEES_BRUTES, TAILLE_MAX_MAIL


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme, retire textes vides et doublons exacts, tronque, ajoute la cible `y` (1 = phishing).

    Les doublons sont retires AVANT tout split : sinon un meme mail pourrait se trouver a la fois
    en apprentissage et en test (fuite de donnees).
    """
    df = df.rename(columns={"Email Text": "text", "Email Type": "label"})
    df = df.dropna(subset=["text"]).drop_duplicates(subset="text").copy()
    df["text"] = df["text"].str.slice(0, TAILLE_MAX_MAIL)
    df["y"] = (df["label"] == "Phishing Email").astype(int)
    return df.reset_index(drop=True)


def charger_jeu_de_donnees(chemin: Path = DONNEES_BRUTES) -> pd.DataFrame:
    return nettoyer(pd.read_csv(chemin, index_col=0))
