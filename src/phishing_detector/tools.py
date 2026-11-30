"""Outils de l'agent, tous en LECTURE SEULE : ils analysent du texte, sans reseau ni ecriture.

Chaque outil = une fonction (texte -> dict) + sa description JSON Schema vue par le LLM.
"""
import ipaddress
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from . import model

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


def extract_links(text: str) -> dict:
    urls = list(dict.fromkeys(_URL_RE.findall(text or "")))  # sans doublon, ordre conserve
    links = []
    for url in urls[:MAX_LINKS]:
        host, flags = _flags(url)
        links.append({"url": url[:120], "domain": host, "flags": flags})
    return {"count": len(urls), "links": links}


BRANDS = ["paypal", "apple", "microsoft", "amazon", "google", "netflix", "ebay", "dhl", "facebook"]
_ADDR_RE = re.compile(r"([\w.+-]+)@([\w.-]+\.[a-z]{2,})", re.IGNORECASE)
_LEET = str.maketrans("01345", "oleas")  # paypa1 -> paypal


def analyze_sender(sender: str) -> dict:
    m = _ADDR_RE.search(sender or "")
    if not m:
        raise ValueError("aucune adresse e-mail valide dans l'expediteur")
    domain = m.group(2).lower()
    display = sender[: m.start()].lower()
    flags = []
    for brand in BRANDS:
        official = re.search(rf"(^|\.){brand}\.(com|fr|net|org)$", domain) is not None
        if brand in display and brand not in domain:
            flags.append(f"le nom affiche evoque '{brand}' mais le domaine est {domain}")
        if brand in domain.translate(_LEET) and brand not in domain:
            flags.append(f"domaine imitant '{brand}' avec des chiffres")
        elif brand in domain and not official:
            flags.append(f"contient '{brand}' sans etre le domaine officiel")
    tld = domain.rsplit(".", 1)[-1]
    if tld in SUSPICIOUS_TLDS:
        flags.append(f"extension .{tld} frequente dans le phishing")
    if domain.count("-") >= 2:
        flags.append("nombreux tirets dans le domaine")
    if domain.startswith("xn--") or ".xn--" in domain:
        flags.append("domaine punycode")
    return {"address": f"{m.group(1).lower()}@{domain}", "domain": domain, "flags": flags,
            "limitation": "SPF, DKIM et DMARC non verifies"}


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
