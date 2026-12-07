"""Configuration centralisee : chemins du projet et parametres LLM (lus dans l'environnement)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "Phishing_Email.csv"
ANNOTATED_CASES = ROOT / "data" / "eval" / "annotated_cases.json"
MODEL_PATH = ROOT / "models" / "classifier.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
AGENT_EVAL_PATH = ROOT / "reports" / "agent_eval.json"
ERRORS_PATH = ROOT / "reports" / "classifier_errors.json"

SEED = 42
MAX_MAIL_CHARS = 5000  # borne les mails (un exemple du jeu fait 17 M de caracteres)


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> "LLMSettings":
        """Lit .env / variables d'environnement ; echoue explicitement si la cle manque."""
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise RuntimeError("LLM_API_KEY absente : copiez .env.example en .env et renseignez-la.")
        return cls(os.getenv("LLM_BASE_URL", ""), key, os.getenv("LLM_MODEL", ""))
