"""Analyse du domaine de l'expediteur (heuristiques textuelles, pas de DNS ni SPF/DKIM)."""
import re
from typing import Any

from .links import SUSPICIOUS_TLDS

BRANDS = ["paypal", "apple", "microsoft", "amazon", "google", "netflix", "ebay", "dhl", "facebook"]
_ADDR_RE = re.compile(r"([\w.+-]+)@([\w.-]+\.[a-z]{2,})", re.IGNORECASE)
_LEET = str.maketrans("01345", "oleas")  # paypa1 -> paypal


def analyze_sender(sender: str) -> dict[str, Any]:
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
