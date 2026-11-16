"""Pipeline d'entrainement : split, comparaison sur validation, test utilise UNE fois."""
import json

from sklearn.model_selection import train_test_split

from . import model
from .config import METRICS_PATH, SEED
from .data import load_dataset


def train_and_save() -> dict:
    df = load_dataset()
    X_tr_all, X_test, y_tr_all, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_all, y_tr_all, test_size=0.2, stratify=y_tr_all, random_state=SEED)

    validation = {}
    candidates = model.candidate_models()
    for name, pipe in candidates.items():  # le choix se fait sur la validation, jamais sur le test
        pipe.fit(X_tr, y_tr)
        validation[name] = model.evaluate(pipe, X_val, y_val)
    best = max(validation, key=lambda n: validation[n]["f1"])

    final = candidates[best]
    final.fit(X_tr_all, y_tr_all)
    test = model.evaluate(final, X_test, y_test)
    model.save(final)

    report = {"selected_model": best, "validation": validation, "test": test,
              "n_mails": len(df), "phishing_share": float(df["y"].mean())}
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    return report
