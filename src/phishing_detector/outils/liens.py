"""Analyse des liens d'un mail, sans jamais les visiter. Fonctions pures (texte -> dict)."""
import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

from ..constantes import TLD_SUSPECTS

RACCOURCISSEURS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
_RE_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
NB_LIENS_MAX = 15


def _indices(url: str) -> tuple[str, list[str]]:
    analyse = urlparse(url if url.lower().startswith("http") else "http://" + url)
    domaine = (analyse.hostname or "").lower()
    indices = []
    try:
        ipaddress.ip_address(domaine)
        indices.append("adresse IP au lieu d'un nom de domaine")
    except ValueError:
        pass
    if domaine in RACCOURCISSEURS:
        indices.append("raccourcisseur d'URL (destination cachee)")
    if analyse.scheme == "http":
        indices.append("pas de HTTPS")
    if "@" in analyse.netloc:
        indices.append("identifiants dans l'URL (dissimulation)")
    if domaine.startswith("xn--") or ".xn--" in domaine:
        indices.append("domaine punycode (homoglyphes possibles)")
    if domaine.count(".") >= 4:
        indices.append("beaucoup de sous-domaines")
    extension = domaine.rsplit(".", 1)[-1]
    if extension in TLD_SUSPECTS:
        indices.append(f"extension .{extension} frequente dans le phishing")
    return domaine, indices


def extraire_liens(texte: str) -> dict[str, Any]:
    adresses = list(dict.fromkeys(_RE_URL.findall(texte or "")))  # sans doublon, ordre conserve
    liens = []
    for adresse in adresses[:NB_LIENS_MAX]:
        domaine, indices = _indices(adresse)
        liens.append({"url": adresse[:120], "domain": domaine, "flags": indices})
    return {"count": len(adresses), "links": liens}
