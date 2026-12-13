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
    """Un outil appelable par le LLM : sa description (lue par le LLM) + la fonction Python qui l'execute.

    Chaque outil prend un seul argument texte. Le LLM choisit s'il l'appelle en lisant `description`.
    """

    nom: str  # identifiant que le LLM utilise pour demander l'outil (ex. "classify_mail")
    description: str  # quand et pourquoi l'utiliser : c'est ce qui guide le choix du LLM
    parametre: str  # nom de l'unique argument attendu (ex. "text", "sender")
    description_parametre: str  # explication de cet argument pour le LLM
    fonction: Callable[[str], dict[str, Any]]  # code Python reellement execute

    # Genere la description JSON de l'outil envoyee au LLM dans le parametre `tools`.
    def schema(self) -> dict:
        """Description au format `tools` de l'API (voir TP7, section 3).

        C'est ce JSON Schema qui est envoye au LLM a chaque requete ; le LLM ne voit jamais le code Python.
        """
        return {"type": "function", "function": {
            "name": self.nom, "description": self.description,
            "parameters": {"type": "object", "required": [self.parametre],
                           "properties": {self.parametre: {"type": "string",
                                                           "description": self.description_parametre}}}}}


# Code de l'outil classify_mail : appelle le classifieur et renvoie probabilite, label et limites.
def classer_mail(texte: str) -> dict[str, Any]:
    """Fonction derriere l'outil `classify_mail` : fait le pont entre le LLM et le classifieur sklearn.

    Renvoie un dict (serialise en JSON par `executer_outil`) avec la probabilite, le seuil, le label
    et une mise en garde sur les limites du modele, que le LLM doit prendre en compte.
    """
    if not texte.strip():
        # L'exception sera transformee en message « Erreur : ... » renvoye au LLM
        raise ValueError("texte vide")
    classifieur = modele.charger()  # modele charge une seule fois (cache)
    probabilite = classifieur.probabilite(texte)
    return {"phishing_probability": round(probabilite, 3), "decision_threshold": round(classifieur.seuil, 3),
            "label": "phishing" if probabilite >= classifieur.seuil else "legitimate",
            "limitation": "modele entraine sur des mails anglais ; seuil bas : privilegie le rappel, "
                          "donc des fausses alertes ; il lit le texte, pas les liens reels"}


# Declare les trois outils (classify_mail, extract_links, analyze_sender) et les indexe par nom.
def construire_registre() -> dict[str, Outil]:
    """Construit le registre {nom_outil: Outil} : la liste des outils mis a disposition de l'agent."""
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


# Execute l'outil demande par le LLM et renvoie son resultat (ou son erreur) sous forme de texte.
def executer_outil(registre: dict[str, Outil], nom: str, arguments_bruts: str) -> str:
    """Execute un outil demande par le LLM. Toute erreur est renvoyee comme texte (jamais d'exception).

    `arguments_bruts` est la chaine JSON produite par le LLM (ex. '{"text": "..."}').
    """
    try:
        outil = registre[nom]  # KeyError si le LLM invente un outil inexistant
        arguments = json.loads(arguments_bruts)  # JSON invalide possible : le LLM peut se tromper
        return json.dumps(outil.fonction(arguments[outil.parametre]), ensure_ascii=False)
    except Exception as erreur:  # noqa: BLE001  le LLM lit l'erreur et peut se corriger
        return f"Erreur : {erreur}"
