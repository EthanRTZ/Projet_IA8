"""Interface Gradio (couche mince : aucune logique metier ici). Lancer : python app/gradio_app.py"""
import json
from functools import lru_cache

import gradio as gr

from phishing_detector.agent import PhishingAgent
from phishing_detector.config import AGENT_EVAL_PATH, METRICS_PATH
from phishing_detector.tools.registry import build_registry, run_tool

EXAMPLE_MAIL = ("Dear customer, your account has been limited. Verify immediately at "
                "http://192.168.4.7/paypal/login or your account will be closed within 24 hours.")
EXAMPLE_SENDER = "Support PayPal <security@paypa1-verify.xyz>"


@lru_cache(maxsize=1)
def get_agent() -> PhishingAgent:
    return PhishingAgent.from_env()


def chat_fn(message: str, history: list, sender: str) -> str:
    """Un message = un mail a analyser. La trace des outils est ajoutee sous la reponse."""
    try:
        result = get_agent().analyze(message, sender)
    except Exception as exc:  # noqa: BLE001  erreur affichee a l'utilisateur
        return f"Erreur : {exc}"
    trace = "\n\n".join(
        f"<details><summary><code>{s['tool']}</code></summary>\n\n```json\n{s['result']}\n```\n</details>"
        for s in result.trace)
    return f"{result.answer}\n\n---\n**Appels d'outils**\n\n{trace}"


def run_tools_only(text: str, sender: str) -> str:
    if not text.strip():
        return "Collez un mail."
    registry = build_registry()
    parts = [run_tool(registry, "classify_mail", json.dumps({"text": text})),
             run_tool(registry, "extract_links", json.dumps({"text": text}))]
    if sender.strip():
        parts.append(run_tool(registry, "analyze_sender", json.dumps({"sender": sender})))
    return "\n\n".join(parts)


def read_results() -> str:
    out = []
    for path in (METRICS_PATH, AGENT_EVAL_PATH):
        out.append(path.read_text() if path.exists() else f"{path.name} absent : lancez les scripts.")
    return "\n\n".join(out)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Detecteur de phishing") as demo:
        gr.Markdown("# Detecteur de mails d'hameconnage")
        with gr.Tab("Agent"):
            sender_in = gr.Textbox(label="Expediteur (optionnel)", value=EXAMPLE_SENDER)
            gr.ChatInterface(chat_fn, additional_inputs=[sender_in],
                             examples=[[EXAMPLE_MAIL, EXAMPLE_SENDER]],
                             textbox=gr.Textbox(placeholder="Collez le texte du mail a analyser"))
        with gr.Tab("Outils seuls"):
            gr.Markdown("Les outils sans LLM : ce que l'agent voit reellement.")
            t_in = gr.Textbox(label="Mail", lines=6)
            s_in = gr.Textbox(label="Expediteur")
            out = gr.Textbox(label="Resultats", lines=14)
            gr.Button("Lancer les outils").click(run_tools_only, [t_in, s_in], out)
        with gr.Tab("Resultats des experiences"):
            res = gr.Textbox(label="metrics.json et agent_eval.json", lines=25)
            demo.load(read_results, None, res)
    return demo


if __name__ == "__main__":
    build_app().launch()
