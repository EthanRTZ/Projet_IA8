"""Interface Gradio : on colle un mail (ou on choisit un cas annote) et on lit le verdict de l'agent.

Lancer : python app/appli_gradio.py
"""
import json
import logging
from functools import lru_cache

import gradio as gr
import openai

from phishing_detector.agent import AgentPhishing
from phishing_detector.configuration import CAS_ANNOTES

journal = logging.getLogger("appli")
CAS = json.loads(CAS_ANNOTES.read_text())
# Le verdict attendu n'est volontairement pas affiche : il gacherait la demo devant la classe.
CHOIX_CAS = {f"Cas {c['id']} : {c['mail'][:60]}...": c for c in CAS}


@lru_cache(maxsize=1)
def obtenir_agent() -> AgentPhishing:
    return AgentPhishing.depuis_env()


def charger_cas(choix: str) -> tuple[str, str]:
    """Remplit les deux champs avec le cas choisi dans la liste deroulante."""
    cas = CHOIX_CAS.get(choix)
    return (cas["mail"], cas.get("sender", "")) if cas else ("", "")


def message_erreur(erreur: Exception) -> str:
    """Message lisible pour l'utilisateur ; le detail technique reste dans le journal."""
    if isinstance(erreur, openai.RateLimitError):
        return "Quota de l'API atteint. Patientez une minute ou changez de fournisseur dans le fichier .env."
    if isinstance(erreur, openai.APIStatusError) and erreur.status_code >= 500:
        return "Le service LLM est sature. Reessayez dans un instant ou changez de fournisseur dans .env."
    if isinstance(erreur, openai.APIConnectionError):
        return "Impossible de joindre le service LLM : verifiez votre connexion et LLM_BASE_URL dans .env."
    if isinstance(erreur, (RuntimeError, FileNotFoundError)):
        return str(erreur)  # cle absente ou modele non entraine : le message est deja explicite
    return "Erreur inattendue pendant l'analyse (voir le terminal)."


def analyser(mail: str, expediteur: str) -> str:
    """Analyse un mail et ajoute la trace des appels d'outils sous la reponse."""
    if not mail.strip():
        return "Collez le texte d'un mail ou choisissez un cas dans la liste."
    try:
        resultat = obtenir_agent().analyser(mail, expediteur)
    except Exception as erreur:  # noqa: BLE001  l'appli ne doit jamais planter devant l'utilisateur
        journal.exception("echec de l'analyse")
        return f"**Erreur** : {message_erreur(erreur)}"
    trace = "\n\n".join(
        f"<details><summary><code>{e['outil']}</code></summary>\n\n```json\n{e['resultat']}\n```\n</details>"
        for e in resultat.trace)
    return f"{resultat.reponse}\n\n---\n**Appels d'outils**\n\n{trace}"


with gr.Blocks(title="Detecteur de phishing") as demo:
    gr.Markdown("# Detecteur de mails d'hameconnage")
    liste_cas = gr.Dropdown(list(CHOIX_CAS), label="Exemples (cas annotes, dont l'injection de prompt)")
    champ_expediteur = gr.Textbox(label="Expediteur (optionnel)")
    champ_mail = gr.Textbox(label="Mail a analyser", lines=8, placeholder="Collez le texte du mail")
    bouton = gr.Button("Analyser", variant="primary")
    sortie = gr.Markdown()
    liste_cas.change(charger_cas, liste_cas, [champ_mail, champ_expediteur])
    bouton.click(analyser, [champ_mail, champ_expediteur], sortie)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo.launch()
