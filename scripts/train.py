"""Entraine, compare et enregistre le classifieur. Usage : python scripts/train.py"""
import json
import logging

from sklearn.model_selection import train_test_split

from phishing_detector import model
from phishing_detector.config import ERRORS_PATH, METRICS_PATH, SEED
from phishing_detector.data import load_dataset

log = logging.getLogger("train")
N_ERRORS_SHOWN = 10


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = load_dataset()
    X_tr_all, X_test, y_tr_all, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_all, y_tr_all, test_size=0.2, stratify=y_tr_all, random_state=SEED)

    validation, candidates = {}, model.candidate_models()
    for name, pipe in candidates.items():  # le choix se fait sur la validation, jamais sur le test
        pipe.fit(X_tr, y_tr)
        validation[name] = m = model.evaluate(pipe, X_val, y_val)
        log.info("[validation] %-24s F1=%.4f rappel=%.4f precision=%.4f",
                 name, m["f1"], m["recall"], m["precision"])
    best = max(validation, key=lambda n: validation[n]["f1"])

    final = candidates[best].fit(X_tr_all, y_tr_all)
    test = model.evaluate(final, X_test, y_test)  # le test n'est utilise qu'une fois
    model.save(final)
    log.info("Retenu : %s | TEST F1=%.4f rappel=%.4f precision=%.4f | [[TN,FP],[FN,TP]]=%s",
             best, test["f1"], test["recall"], test["precision"], test["confusion_matrix"])

    # Analyse d'erreurs : les mails mal classes les plus "surs de leur erreur".
    proba = final.predict_proba(X_test)[:, 1]
    errors = X_test.to_frame("text").assign(y=y_test, proba=proba)
    errors = errors[(errors["proba"] >= 0.5) != (errors["y"] == 1)]
    errors = errors.assign(gap=(errors["proba"] - errors["y"]).abs()).sort_values("gap", ascending=False)
    worst = [{"true": "phishing" if r.y else "legitimate", "proba": round(r.proba, 3),
              "text": r.text[:300]} for r in errors.head(N_ERRORS_SHOWN).itertuples()]
    ERRORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ERRORS_PATH.write_text(json.dumps(worst, indent=2, ensure_ascii=False))
    METRICS_PATH.write_text(json.dumps(
        {"selected_model": best, "validation": validation, "test": test, "n_mails": len(df)}, indent=2))


if __name__ == "__main__":
    main()
