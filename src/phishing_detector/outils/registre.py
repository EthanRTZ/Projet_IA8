"""Registre des outils : description JSON Schema (vue par le LLM) + fonction Python associee.

Ajouter un outil = ajouter une entree dans `construire_registre`.
Les noms d'outils (`classify_mail`...) restent en anglais : ce sont ceux que voit le LLM.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .. import modele
from .expediteur import analyser_expediteur
from .liens import extraire_liens


@dataclass(frozen=True)
class Outil:
    nom: str
    description: str
    parametre: str
    description_parametre: str
    fonction: Callable[[str], dict[str, Any]]

    def schema(self) -> dict:
        """Description au format `tools` de l'API (voir TP7, section 3)."""
        return {"type": "function", "function": {
            "name": self.nom, "description": self.description,
            "parameters": {"type": "object", "required": [self.parametre],
                           "properties": {self.parametre: {"type": "string",
                                                           "description": self.description_parametre}}}}}


def classer_mail(texte: str) -> dict[str, Any]:
    if not texte.strip():
        raise ValueError("texte vide")
    classifieur = modele.charger()
    probabilite = classifieur.probabilite(texte)
    return {"phishing_probability": round(probabilite, 3), "decision_threshold": round(classifieur.seuil, 3),
            "label": "phishing" if probabilite >= classifieur.seuil else "legitimate",
            "limitation": "modele entraine sur des mails anglais ; seuil bas : privilegie le rappel, "
                          "donc des fausses alertes ; il lit le texte, pas les liens reels"}


def construire_registre() -> dict[str, Outil]:
    outils = [
        Outil("classify_mail",
              "Classifieur entraine sur ~17 000 mails anglais : probabilite (0 a 1) que le mail soit "
              "du phishing. A appeler en premier avec le texte COMPLET du mail.",
              "text", "texte complet du corps du mail", classer_mail),
        Outil("extract_links",
              "Extrait les URL du mail et signale les indices suspects (IP, raccourcisseur, HTTP...), "
              "sans visiter les liens.", "text", "texte complet du corps du mail", extraire_liens),
        Outil("analyze_sender",
              "Analyse le domaine de l'expediteur (imitation de marque, extension suspecte). "
              "A appeler seulement si une adresse d'expediteur est fournie.",
              "sender", "adresse, par exemple 'Support <help@exemple.com>'", analyser_expediteur),
    ]
    return {o.nom: o for o in outils}


def executer_outil(registre: dict[str, Outil], nom: str, arguments_bruts: str) -> str:
    """Execute un outil demande par le LLM. Toute erreur est renvoyee comme texte (jamais d'exception)."""
    try:
        outil = registre[nom]
        arguments = json.loads(arguments_bruts)
        return json.dumps(outil.fonction(arguments[outil.parametre]), ensure_ascii=False)
    except Exception as erreur:  # noqa: BLE001  le LLM lit l'erreur et peut se corriger
        return f"Erreur : {erreur}"
