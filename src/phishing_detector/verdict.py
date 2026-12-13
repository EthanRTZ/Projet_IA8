"""Extraction du verdict dans la reponse de l'agent."""
import re
from typing import Literal

Verdict = Literal["phishing", "legitimate", "unknown"]

# Format attendu « VERDICT: PHISHING » (tolere le gras markdown et les espaces)
_STRICTE = re.compile(r"VERDICT\s*:?\**\s*:?\s*\**\s*(PHISHING|SUSPECT|L[ÉE]GITIME)", re.IGNORECASE)
# Repli : n'importe quel mot-cle isole dans la reponse, si le LLM n'a pas respecte le format
_SOUPLE = re.compile(r"\b(PHISHING|SUSPECT|L[ÉE]GITIME)\b", re.IGNORECASE)


# Convertit la reponse texte du LLM en verdict exploitable : phishing, legitimate ou unknown.
def lire_verdict(reponse: str) -> Verdict:
    """Lit la ligne `VERDICT: ...` (repli : premier mot-cle trouve). SUSPECT compte comme phishing :
    en securite on prefere une fausse alerte a un phishing laisse passer."""
    trouve = _STRICTE.search(reponse) or _SOUPLE.search(reponse)
    if not trouve:
        return "unknown"  # aucun verdict exploitable dans la reponse
    # Seul « LEGITIME » (premiere lettre L) donne legitimate ; PHISHING et SUSPECT donnent phishing
    return "legitimate" if trouve.group(1).upper().startswith("L") else "phishing"
