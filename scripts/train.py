"""Entraine, compare et enregistre le classifieur. Usage : python scripts/train.py"""
import json

from sklearn.model_selection import train_test_split

from phishing_detector import model
from phishing_detector.config import METRICS_PATH, SEED
from phishing_detector.data import load_dataset

df = load_dataset()
X_tr_all, X_test, y_tr_all, y_test = train_test_split(
    df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=SEED)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_tr_all, y_tr_all, test_size=0.2, stratify=y_tr_all, random_state=SEED)

validation, candidates = {}, model.candidate_models()
for name, pipe in candidates.items():  # le choix se fait sur la validation, jamais sur le test
    pipe.fit(X_tr, y_tr)
    validation[name] = model.evaluate(pipe, X_val, y_val)
    m = validation[name]
    print(f"[validation] {name:12s} F1={m['f1']:.4f} rappel={m['recall']:.4f} precision={m['precision']:.4f}")
best = max(validation, key=lambda n: validation[n]["f1"])

final = candidates[best].fit(X_tr_all, y_tr_all)
test = model.evaluate(final, X_test, y_test)  # le test n'est utilise qu'une fois
model.save(final)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.write_text(json.dumps({"selected_model": best, "validation": validation, "test": test,
                                    "n_mails": len(df)}, indent=2))
print(f"Retenu : {best} | TEST F1={test['f1']:.4f} rappel={test['recall']:.4f} "
      f"precision={test['precision']:.4f} | [[TN,FP],[FN,TP]]={test['confusion_matrix']}")
