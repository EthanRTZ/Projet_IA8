"""Configuration centralisee : chemins du projet et parametres LLM (lus dans l'environnement)."""
import os
from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DONNEES_BRUTES = RACINE / "data" / "raw" / "Phishing_Email.csv"
CAS_ANNOTES = RACINE / "data" / "eval" / "annotated_cases.json"
CAS_RESERVES = RACINE / "data" / "eval" / "cas_reserves.json"
CHEMIN_MODELE = RACINE / "models" / "classifier.joblib"
CHEMIN_METRIQUES = RACINE / "reports" / "metrics.json"
CHEMIN_EVAL_AGENT = RACINE / "reports" / "agent_eval.json"
CHEMIN_ERREURS = RACINE / "reports" / "classifier_errors.json"
CHEMIN_VALIDATION_CROISEE = RACINE / "reports" / "validation_croisee.json"
CHEMIN_DECALAGE = RACINE / "reports" / "decalage_distribution.json"

GRAINE = 42
SEUIL_PAR_DEFAUT = 0.5
RAPPEL_CIBLE = 0.99  # un phishing manque coute plus cher qu'une fausse alerte
TAILLE_MAX_MAIL = 5000  # borne les mails (un exemple du jeu fait 17 M de caracteres)


@dataclass(frozen=True)
class ParametresLLM:
    url_base: str
    cle_api: str
    modele: str

    @classmethod
    def depuis_env(cls) -> "ParametresLLM":
        """Lit .env / variables d'environnement ; echoue explicitement si la cle manque."""
        from dotenv import load_dotenv

        load_dotenv(RACINE / ".env")
        cle = os.getenv("LLM_API_KEY")
        if not cle:
            raise RuntimeError("LLM_API_KEY absente : copiez .env.example en .env et renseignez-la.")
        return cls(os.getenv("LLM_BASE_URL", ""), cle, os.getenv("LLM_MODEL", ""))
