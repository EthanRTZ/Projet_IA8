"""Analyse des liens d'un mail, sans jamais les visiter. Fonctions pures (texte -> dict)."""
import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
SUSPICIOUS_TLDS = {"zip", "xyz", "top", "click", "country", "gq", "tk", "ml", "cf", "ga", "work", "support"}
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
MAX_LINKS = 15


def _flags(url: str) -> tuple[str, list[str]]:
    parsed = urlparse(url if url.lower().startswith("http") else "http://" + url)
    host = (parsed.hostname or "").lower()
    flags = []
    try:
        ipaddress.ip_address(host)
        flags.append("adresse IP au lieu d'un nom de domaine")
    except ValueError:
        pass
    if host in SHORTENERS:
        flags.append("raccourcisseur d'URL (destination cachee)")
    if parsed.scheme == "http":
        flags.append("pas de HTTPS")
    if "@" in parsed.netloc:
        flags.append("identifiants dans l'URL (dissimulation)")
    if host.startswith("xn--") or ".xn--" in host:
        flags.append("domaine punycode (homoglyphes possibles)")
    if host.count(".") >= 4:
        flags.append("beaucoup de sous-domaines")
    tld = host.rsplit(".", 1)[-1]
    if tld in SUSPICIOUS_TLDS:
        flags.append(f"extension .{tld} frequente dans le phishing")
    return host, flags


def extract_links(text: str) -> dict[str, Any]:
    urls = list(dict.fromkeys(_URL_RE.findall(text or "")))  # sans doublon, ordre conserve
    links = []
    for url in urls[:MAX_LINKS]:
        host, flags = _flags(url)
        links.append({"url": url[:120], "domain": host, "flags": flags})
    return {"count": len(urls), "links": links}
