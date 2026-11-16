"""Registre des outils : description JSON Schema (vue par le LLM) + fonction Python associee.

Un seul endroit relie nom, description, parametres et fonction : ajouter un outil = ajouter une entree.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .. import model
from .links import extract_links
from .sender import analyze_sender


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    param: str
    param_description: str
    func: Callable[[str], dict[str, Any]]

    def schema(self) -> dict:
        """Description au format `tools` de l'API (voir TP7, section 3)."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "required": [self.param],
                           "properties": {self.param: {"type": "string",
                                                       "description": self.param_description}}}}}


def classify_mail(text: str) -> dict:
    if not text.strip():
        raise ValueError("texte vide")
    p = model.phishing_probability(text)
    return {"phishing_probability": round(p, 3), "label": "phishing" if p >= 0.5 else "legitimate",
            "limitation": "modele entraine sur des mails anglais ; il lit le texte, pas les liens reels"}


def build_registry() -> dict[str, Tool]:
    tools = [
        Tool("classify_mail",
             "Classifieur entraine sur ~17 000 mails anglais : probabilite (0 a 1) que le mail soit "
             "du phishing. A appeler en premier avec le texte COMPLET du mail.",
             "text", "texte complet du corps du mail", classify_mail),
        Tool("extract_links",
             "Extrait les URL du mail et signale les indices suspects (IP, raccourcisseur, HTTP...), "
             "sans visiter les liens.", "text", "texte complet du corps du mail", extract_links),
        Tool("analyze_sender",
             "Analyse le domaine de l'expediteur (imitation de marque, extension suspecte). "
             "A appeler seulement si une adresse d'expediteur est fournie.",
             "sender", "adresse, par exemple 'Support <help@exemple.com>'", analyze_sender),
    ]
    return {t.name: t for t in tools}


def run_tool(registry: dict[str, Tool], name: str, raw_arguments: str) -> str:
    """Execute un outil demande par le LLM. Toute erreur est renvoyee comme texte (jamais d'exception)."""
    try:
        tool = registry[name]
        args = json.loads(raw_arguments)
        return json.dumps(tool.func(args[tool.param]), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001  le LLM lit l'erreur et peut se corriger
        return f"Erreur : {exc}"
