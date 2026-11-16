"""Interface Streamlit (couche mince : aucune logique metier ici). Lancer : streamlit run app/streamlit_app.py"""
import json

import streamlit as st

from phishing_detector.agent import PhishingAgent
from phishing_detector.config import AGENT_EVAL_PATH, METRICS_PATH
from phishing_detector.tools.registry import build_registry, run_tool

st.set_page_config(page_title="Detecteur de phishing", layout="wide")
st.title("Detecteur de mails d'hameconnage")


@st.cache_resource
def get_agent() -> PhishingAgent:
    return PhishingAgent.from_env()


tab_agent, tab_tools, tab_results = st.tabs(["Agent", "Outils seuls", "Resultats des experiences"])

with tab_agent:
    sender = st.text_input("Expediteur (optionnel)", "Support PayPal <security@paypa1-verify.xyz>")
    mail = st.text_area("Texte du mail", height=220, value=(
        "Dear customer, your account has been limited. Verify immediately at "
        "http://192.168.4.7/paypal/login or your account will be closed within 24 hours."))
    if st.button("Analyser avec l'agent"):
        try:
            with st.spinner("L'agent travaille..."):
                result = get_agent().analyze(mail, sender)
        except Exception as exc:  # noqa: BLE001  erreur affichee a l utilisateur
            st.error(f"Erreur : {exc}")
        else:
            st.markdown(result.answer)
            st.subheader("Appels d'outils")
            for step in result.trace:
                with st.expander(step["tool"]):
                    st.code(step["result"], language="json")

with tab_tools:
    st.caption("Les outils sans LLM : ce que l'agent voit reellement.")
    text = st.text_area("Mail", key="tools_mail", height=150)
    addr = st.text_input("Expediteur", key="tools_sender")
    if st.button("Lancer les outils") and text.strip():
        registry = build_registry()
        st.code(run_tool(registry, "classify_mail", json.dumps({"text": text})), language="json")
        st.code(run_tool(registry, "extract_links", json.dumps({"text": text})), language="json")
        if addr:
            st.code(run_tool(registry, "analyze_sender", json.dumps({"sender": addr})), language="json")

with tab_results:
    for path in (METRICS_PATH, AGENT_EVAL_PATH):
        if path.exists():
            st.subheader(path.name)
            st.json(json.loads(path.read_text()))
        else:
            st.info(f"{path.name} absent : lancez les scripts d'entrainement / d'evaluation.")
