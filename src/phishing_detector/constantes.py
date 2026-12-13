"""Constantes et petites fonctions partagees entre plusieurs modules."""
from .configuration import TAILLE_MAX_MAIL

# Extensions de domaine frequentes dans le phishing (utilisees par liens.py et expediteur.py).
TLD_SUSPECTS = {"zip", "xyz", "top", "click", "country", "gq", "tk", "ml", "cf", "ga", "work", "support"}


def tronquer_mail(texte: str) -> str:
    """Borne la taille d'un mail : un seul endroit pour la regle, utilise par le modele et l'agent."""
    return texte[:TAILLE_MAX_MAIL]
