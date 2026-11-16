"""Entraine, compare et enregistre le classifieur. Usage : python scripts/train.py"""
from phishing_detector.training import train_and_save

if __name__ == "__main__":
    r = train_and_save()
    print(f"{r['n_mails']} mails, {r['phishing_share']:.1%} de phishing")
    for name, m in r["validation"].items():
        print(f"[validation] {name:12s} F1={m['f1']:.4f} rappel={m['recall']:.4f} precision={m['precision']:.4f}")
    t = r["test"]
    print(f"Retenu : {r['selected_model']} | TEST F1={t['f1']:.4f} rappel={t['recall']:.4f} "
          f"precision={t['precision']:.4f} | [[TN,FP],[FN,TP]]={t['confusion_matrix']}")
