"""Experience classification n°2 : departager les modeles par validation croisee a 5 plis.

La validation croisee n'utilise que la partie apprentissage (80 %) : le jeu de test reste intact.
Usage : python scripts/comparer_modeles.py
"""
import json
import logging

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from phishing_detector import modele
from phishing_detector.configuration import CHEMIN_VALIDATION_CROISEE, GRAINE
from phishing_detector.donnees import charger_jeu_de_donnees

journal = logging.getLogger("comparer_modeles")
NB_PLIS = 5


def separer_apprentissage(df):
    """Meme premier split que train.py : on ne garde que l'apprentissage, le test n'est pas touche."""
    textes, _, y, _ = train_test_split(df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=GRAINE)
    return textes, y


def comparer(textes, y) -> dict:
    plis = StratifiedKFold(n_splits=NB_PLIS, shuffle=True, random_state=GRAINE)
    resultats = {}
    for nom, pipeline in modele.modeles_candidats().items():
        scores = cross_val_score(pipeline, textes, y, cv=plis, scoring="f1", n_jobs=-1)
        resultats[nom] = {"f1_moyen": float(scores.mean()), "f1_ecart_type": float(scores.std()),
                          "f1_par_pli": [float(s) for s in scores]}
        journal.info("%-24s F1 = %.4f ± %.4f", nom, scores.mean(), scores.std())
    return resultats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    textes, y = separer_apprentissage(charger_jeu_de_donnees())
    resultats = comparer(textes, y)
    CHEMIN_VALIDATION_CROISEE.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_VALIDATION_CROISEE.write_text(json.dumps({"nb_plis": NB_PLIS, "scoring": "f1", "modeles": resultats},
                                                  indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
