"""Entraine, compare et enregistre le classifieur. Usage : python scripts/entrainer.py"""
import json
import logging
import time
from datetime import date

import sklearn
from sklearn.model_selection import train_test_split

from phishing_detector import modele
from phishing_detector.configuration import (
    CHEMIN_ERREURS,
    CHEMIN_METRIQUES,
    GRAINE,
    RAPPEL_CIBLE,
)
from phishing_detector.donnees import charger_jeu_de_donnees

journal = logging.getLogger("entrainer")
NB_ERREURS_AFFICHEES = 10
SEUILS_AFFICHES = [0.5, 0.4, 0.3, 0.2, 0.1]


def decouper(df):
    """Trois jeux : apprentissage, validation (choix du modele et du seuil) et test (utilise une fois)."""
    X_app_tout, X_test, y_app_tout, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=GRAINE)
    X_app, X_val, y_app, y_val = train_test_split(
        X_app_tout, y_app_tout, test_size=0.2, stratify=y_app_tout, random_state=GRAINE)
    return X_app_tout, X_test, y_app_tout, y_test, X_app, X_val, y_app, y_val


def comparer_candidats(candidats, X_app, y_app, X_val, y_val) -> dict:
    """Entraine chaque candidat et le mesure sur la validation, jamais sur le test."""
    validation = {}
    for nom, pipeline in candidats.items():
        pipeline.fit(X_app, y_app)
        validation[nom] = mesures = modele.evaluer(pipeline, X_val, y_val)
        journal.info("[validation] %-24s F1=%.4f rappel=%.4f precision=%.4f",
                     nom, mesures["f1"], mesures["recall"], mesures["precision"])
    return validation


def pires_erreurs(X_test, y_test, probabilites, seuil) -> list[dict]:
    """Les mails mal classes dont le modele etait le plus sur."""
    erreurs = X_test.to_frame("text").assign(y=y_test, proba=probabilites)
    erreurs = erreurs[(erreurs["proba"] >= seuil) != (erreurs["y"] == 1)]
    erreurs = erreurs.assign(ecart=(erreurs["proba"] - erreurs["y"]).abs()).sort_values("ecart", ascending=False)
    return [{"true": "phishing" if ligne.y else "legitimate", "proba": round(ligne.proba, 3),
             "text": ligne.text[:300]} for ligne in erreurs.head(NB_ERREURS_AFFICHEES).itertuples()]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    debut = time.time()
    df = charger_jeu_de_donnees()
    X_app_tout, X_test, y_app_tout, y_test, X_app, X_val, y_app, y_val = decouper(df)

    candidats = modele.modeles_candidats()
    validation = comparer_candidats(candidats, X_app, y_app, X_val, y_val)
    meilleur = max(validation, key=lambda nom: validation[nom]["f1"])

    # Seuil choisi sur la VALIDATION avec le modele ajuste sur X_app (avant le refit).
    probabilites_val = candidats[meilleur].predict_proba(X_val)[:, 1]
    seuil = modele.choisir_seuil(y_val, probabilites_val, RAPPEL_CIBLE)
    compromis = modele.table_compromis(y_val, probabilites_val, SEUILS_AFFICHES)
    journal.info("Seuil : %.3f (plus grand seuil avec rappel >= %.2f sur la validation)", seuil, RAPPEL_CIBLE)

    final = candidats[meilleur].fit(X_app_tout, y_app_tout)
    test_defaut = modele.evaluer(final, X_test, y_test)  # seuil 0,5
    test = modele.evaluer(final, X_test, y_test, seuil)  # le test n'est utilise qu'une fois
    modele.sauvegarder(modele.Classifieur(final, seuil))
    for nom, mesures in (("seuil 0,5", test_defaut), (f"seuil {seuil:.2f}", test)):
        journal.info("TEST %-10s F1=%.4f rappel=%.4f precision=%.4f | [[TN,FP],[FN,TP]]=%s", nom,
                     mesures["f1"], mesures["recall"], mesures["precision"], mesures["confusion_matrix"])

    pires = pires_erreurs(X_test, y_test, final.predict_proba(X_test)[:, 1], seuil)
    CHEMIN_ERREURS.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_ERREURS.write_text(json.dumps(pires, indent=2, ensure_ascii=False))
    duree = time.time() - debut
    CHEMIN_METRIQUES.write_text(json.dumps(
        {"selected_model": meilleur, "validation": validation, "threshold": seuil,
         "target_recall": RAPPEL_CIBLE, "threshold_tradeoff_validation": compromis,
         "test_threshold_0.5": test_defaut, "test": test, "n_mails": len(df),
         "reproductibilite": {"date": date.today().isoformat(), "graine": GRAINE,
                              "version_scikit_learn": sklearn.__version__, "duree_entrainement_s": round(duree)}},
        indent=2))
    journal.info("Termine en %.0f s", duree)


if __name__ == "__main__":
    main()
