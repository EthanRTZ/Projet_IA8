"""Extraction du verdict dans la reponse de l'agent."""
import re
from typing import Literal

Verdict = Literal["phishing", "legitimate", "unknown"]

_STRICT = re.compile(r"VERDICT\s*:?\**\s*:?\s*\**\s*(PHISHING|SUSPECT|L[ÉE]GITIME)", re.IGNORECASE)
_LOOSE = re.compile(r"\b(PHISHING|SUSPECT|L[ÉE]GITIME)\b", re.IGNORECASE)


def parse_verdict(answer: str) -> Verdict:
    """Lit la ligne `VERDICT: ...` (repli : premier mot-cle trouve). SUSPECT compte comme phishing :
    en securite on prefere une fausse alerte a un phishing laisse passer."""
    m = _STRICT.search(answer) or _LOOSE.search(answer)
    if not m:
        return "unknown"
    return "legitimate" if m.group(1).upper().startswith("L") else "phishing"
