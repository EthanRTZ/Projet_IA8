"""Analyse du domaine de l'expediteur (heuristiques textuelles, pas de DNS ni SPF/DKIM)."""
import re
from typing import Any

from ..constantes import TLD_SUSPECTS

MARQUES = ["paypal", "apple", "microsoft", "amazon", "google", "netflix", "ebay", "dhl", "facebook"]
_RE_ADRESSE = re.compile(r"([\w.+-]+)@([\w.-]+\.[a-z]{2,})", re.IGNORECASE)
_CHIFFRES_EN_LETTRES = str.maketrans("01345", "oleas")  # paypa1 -> paypal


def analyser_expediteur(expediteur: str) -> dict[str, Any]:
    trouve = _RE_ADRESSE.search(expediteur or "")
    if not trouve:
        raise ValueError("aucune adresse e-mail valide dans l'expediteur")
    domaine = trouve.group(2).lower()
    nom_affiche = expediteur[: trouve.start()].lower()
    indices = []
    for marque in MARQUES:
        officiel = re.search(rf"(^|\.){marque}\.(com|fr|net|org)$", domaine) is not None
        if marque in nom_affiche and marque not in domaine:
            indices.append(f"le nom affiche evoque '{marque}' mais le domaine est {domaine}")
        if marque in domaine.translate(_CHIFFRES_EN_LETTRES) and marque not in domaine:
            indices.append(f"domaine imitant '{marque}' avec des chiffres")
        elif marque in domaine and not officiel:
            indices.append(f"contient '{marque}' sans etre le domaine officiel")
    extension = domaine.rsplit(".", 1)[-1]
    if extension in TLD_SUSPECTS:
        indices.append(f"extension .{extension} frequente dans le phishing")
    if domaine.count("-") >= 2:
        indices.append("nombreux tirets dans le domaine")
    if domaine.startswith("xn--") or ".xn--" in domaine:
        indices.append("domaine punycode")
    return {"address": f"{trouve.group(1).lower()}@{domaine}", "domain": domaine, "flags": indices,
            "limitation": "SPF, DKIM et DMARC non verifies"}
