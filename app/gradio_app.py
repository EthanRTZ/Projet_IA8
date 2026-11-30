"""Interface Gradio : un chat ou l'on colle un mail. Lancer : python app/gradio_app.py"""
from functools import lru_cache

import gradio as gr

from phishing_detector.agent import PhishingAgent

EXAMPLE_MAIL = ("Dear customer, your account has been limited. Verify immediately at "
                "http://192.168.4.7/paypal/login or your account will be closed within 24 hours.")
EXAMPLE_SENDER = "Support PayPal <security@paypa1-verify.xyz>"


@lru_cache(maxsize=1)
def get_agent() -> PhishingAgent:
    return PhishingAgent.from_env()


def chat_fn(message: str, history: list, sender: str) -> str:
    """Un message = un mail a analyser ; la trace des outils est ajoutee sous la reponse."""
    try:
        result = get_agent().analyze(message, sender)
    except Exception as exc:  # noqa: BLE001  erreur affichee a l'utilisateur
        return f"Erreur : {exc}"
    trace = "\n\n".join(
        f"<details><summary><code>{s['tool']}</code></summary>\n\n```json\n{s['result']}\n```\n</details>"
        for s in result.trace)
    return f"{result.answer}\n\n---\n**Appels d'outils**\n\n{trace}"


with gr.Blocks(title="Detecteur de phishing") as demo:
    gr.Markdown("# Detecteur de mails d'hameconnage")
    sender_in = gr.Textbox(label="Expediteur (optionnel)", value=EXAMPLE_SENDER)
    gr.ChatInterface(chat_fn, additional_inputs=[sender_in], examples=[[EXAMPLE_MAIL, EXAMPLE_SENDER]],
                     textbox=gr.Textbox(placeholder="Collez le texte du mail a analyser"))

if __name__ == "__main__":
    demo.launch()
