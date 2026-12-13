"""Extraction du verdict dans la reponse de l'agent."""
import re
from typing import Literal

Verdict = Literal["phishing", "legitimate", "unknown"]

_STRICTE = re.compile(r"VERDICT\s*:?\**\s*:?\s*\**\s*(PHISHING|SUSPECT|L[ÉE]GITIME)", re.IGNORECASE)
_SOUPLE = re.compile(r"\b(PHISHING|SUSPECT|L[ÉE]GITIME)\b", re.IGNORECASE)


def lire_verdict(reponse: str) -> Verdict:
    """Lit la ligne `VERDICT: ...` (repli : premier mot-cle trouve). SUSPECT compte comme phishing :
    en securite on prefere une fausse alerte a un phishing laisse passer."""
    trouve = _STRICTE.search(reponse) or _SOUPLE.search(reponse)
    if not trouve:
        return "unknown"
    return "legitimate" if trouve.group(1).upper().startswith("L") else "phishing"
