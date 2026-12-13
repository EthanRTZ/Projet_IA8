"""Documente le decalage de distribution : ce que le classifieur a vraiment appris.

Affiche les coefficients les plus extremes et compare l'exactitude sur le test (98 %) a celle sur nos
cas rediges a la main. Usage : python scripts/analyser_decalage.py   (necessite le modele entraine)
"""
import json
import logging

import numpy as np

from phishing_detector import modele
from phishing_detector.configuration import (
    CAS_ANNOTES,
    CHEMIN_DECALAGE,
    CHEMIN_METRIQUES,
)

journal = logging.getLogger("analyser_decalage")
NB_MOTS = 15


def coefficients_extremes(classifieur: modele.Classifieur) -> dict:
    """Mots qui poussent le plus vers « phishing » (coef > 0) et vers « legitime » (coef < 0)."""
    vectoriseur = classifieur.pipeline.named_steps["tfidf"]
    coefficients = classifieur.pipeline.named_steps["classifieur"].coef_[0]
    mots = np.array(vectoriseur.get_feature_names_out())
    ordre = np.argsort(coefficients)
    return {"phishing": [(str(mots[i]), round(float(coefficients[i]), 2)) for i in ordre[::-1][:NB_MOTS]],
            "legitime": [(str(mots[i]), round(float(coefficients[i]), 2)) for i in ordre[:NB_MOTS]]}


def exactitude_sur_cas(classifieur: modele.Classifieur) -> float:
    cas = json.loads(CAS_ANNOTES.read_text())
    justes = sum(("phishing" if classifieur.est_phishing(c["mail"]) else "legitimate") == c["verdict"] for c in cas)
    return justes / len(cas)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    classifieur = modele.charger()
    mots = coefficients_extremes(classifieur)
    f1_test = json.loads(CHEMIN_METRIQUES.read_text())["test"]["f1"]
    exactitude_cas = exactitude_sur_cas(classifieur)
    for categorie, liste in mots.items():
        journal.info("Mots les plus « %s » : %s", categorie, ", ".join(f"{m} ({c})" for m, c in liste))
    journal.info("F1 sur le test : %.3f | exactitude sur nos %d cas : %.1f %%", f1_test,
                 len(json.loads(CAS_ANNOTES.read_text())), 100 * exactitude_cas)
    CHEMIN_DECALAGE.write_text(json.dumps({"mots_extremes": mots, "f1_test": f1_test,
                                         "exactitude_cas_annotes": exactitude_cas}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
