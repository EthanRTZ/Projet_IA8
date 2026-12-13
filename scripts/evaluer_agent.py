"""Experience tool use : compare 3 systemes sur les cas annotes (hors du jeu d'entrainement).

 1. classifieur seul   (sans LLM)            2. LLM seul (sans outils)
 3. agent avec outils  (classifieur + liens + expediteur)

Usage : python scripts/evaluer_agent.py [--essais N] [--prompt initial|fiabilise] [--cas annotes|reserves]
(necessite .env et le modele entraine). Les cas « reserves » servent a tester le prompt fiabilise
sans l'avoir regle dessus.
"""
import argparse
import json
import logging
import statistics
import time

import openai

from phishing_detector import modele
from phishing_detector.agent import PROMPTS, AgentPhishing
from phishing_detector.configuration import CAS_ANNOTES, CAS_RESERVES, CHEMIN_EVAL_AGENT
from phishing_detector.verdict import lire_verdict

journal = logging.getLogger("evaluer_agent")
FICHIERS_CAS = {"annotes": CAS_ANNOTES, "reserves": CAS_RESERVES}


def resumer_essais(essais: list[dict]) -> dict:
    """Moyenne et ecart-type de l'exactitude sur les repetitions (mesure la variabilite du LLM)."""
    exactitudes = [e["accuracy"] for e in essais]
    return {"runs": len(essais), "accuracy_moyenne": statistics.mean(exactitudes),
            "accuracy_ecart_type": statistics.stdev(exactitudes) if len(essais) > 1 else 0.0}


def chemin_sortie(prompt: str, cas: str):
    """Les variantes ne doivent pas ecraser le rapport de reference."""
    if prompt == "initial" and cas == "annotes":
        return CHEMIN_EVAL_AGENT
    return CHEMIN_EVAL_AGENT.with_name(f"agent_eval_{prompt}_{cas}.json")


def calculer_score(lignes: list[dict]) -> dict:
    """Exactitude et rappel du phishing (un phishing manque est l'erreur la plus couteuse)."""
    nombre = len(lignes)
    phishings = [x for x in lignes if x["expected"] == "phishing"]
    return {"n": nombre,
            "accuracy": sum(x["got"] == x["expected"] for x in lignes) / nombre,
            "phishing_recall": sum(x["got"] == "phishing" for x in phishings) / max(len(phishings), 1),
            "api_errors": [x["id"] for x in lignes if x["got"] == "api_error"],
            "errors": [x["id"] for x in lignes if x["got"] != x["expected"]]}


def lancer_llm(agent: AgentPhishing, cas: list[dict], pause: float) -> tuple[list[dict], float | None]:
    lignes, outils_corrects = [], []
    for un_cas in cas:
        time.sleep(pause)  # evite les 429 (limites du quota gratuit)
        try:
            resultat = agent.analyser(un_cas["mail"], un_cas.get("sender", ""))
        except openai.APIStatusError as erreur:  # service sature : on garde les autres cas
            journal.warning("cas %s : erreur API %s", un_cas["id"], erreur.status_code)
            lignes.append({"id": un_cas["id"], "expected": un_cas["verdict"], "got": "api_error", "answer": ""})
            continue
        appeles = {e["outil"] for e in resultat.trace}
        outils_corrects.append(set(un_cas["expected_tools"]) <= appeles)
        lignes.append({"id": un_cas["id"], "expected": un_cas["verdict"], "got": lire_verdict(resultat.reponse),
                       "tools_called": sorted(appeles), "answer": resultat.reponse})
    return lignes, (sum(outils_corrects) / len(outils_corrects) if outils_corrects else None)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--essais", type=int, default=1, help="repetitions (variabilite du LLM)")
    analyseur.add_argument("--prompt", choices=list(PROMPTS), default="initial", help="prompt de l'agent")
    analyseur.add_argument("--cas", choices=list(FICHIERS_CAS), default="annotes", help="jeu de cas")
    analyseur.add_argument("--pause", type=float, default=4.0, help="secondes entre deux cas")
    args = analyseur.parse_args()
    cas = json.loads(FICHIERS_CAS[args.cas].read_text())

    lignes_classifieur = [{"id": c["id"], "expected": c["verdict"],
                           "got": "phishing" if modele.est_phishing(c["mail"]) else "legitimate"}
                          for c in cas]
    rapport = {"n_cases": len(cas), "prompt": args.prompt, "cas": args.cas,
               "classifier_alone": calculer_score(lignes_classifieur), "llm_alone": [], "agent_with_tools": []}
    journal.info("classifieur seul : %s", {k: v for k, v in rapport["classifier_alone"].items() if k != "errors"})

    for cle, avec_outils in (("llm_alone", False), ("agent_with_tools", True)):
        agent = AgentPhishing.depuis_env(avec_outils=avec_outils, prompt=args.prompt)
        rapport["llm"] = agent.nom_modele
        for essai in range(args.essais):
            lignes, outils_corrects = lancer_llm(agent, cas, args.pause)
            resultat = {**calculer_score(lignes), "tool_selection_accuracy": outils_corrects, "details": lignes}
            rapport[cle].append(resultat)
            journal.info("%s essai %d : accuracy=%.0f%% rappel phishing=%.0f%% erreurs=%s erreurs API=%s", cle,
                         essai + 1, 100 * resultat["accuracy"], 100 * resultat["phishing_recall"],
                         resultat["errors"], resultat["api_errors"])

    for cle in ("llm_alone", "agent_with_tools"):
        rapport[f"{cle}_resume"] = resumer_essais(rapport[cle])
        journal.info("%s : %s", cle, rapport[f"{cle}_resume"])

    sortie = chemin_sortie(args.prompt, args.cas)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(rapport, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
