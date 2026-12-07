"""Experience tool use : compare 3 systemes sur les cas annotes (hors du jeu d'entrainement).

 1. classifieur seul   (sans LLM)            2. LLM seul (sans outils)
 3. agent avec outils  (classifieur + liens + expediteur)

Usage : python scripts/evaluate_agent.py [--runs N]   (necessite .env et le modele entraine)
"""
import argparse
import json
import logging
import time

import openai

from phishing_detector import model
from phishing_detector.agent import PhishingAgent
from phishing_detector.config import AGENT_EVAL_PATH, ANNOTATED_CASES
from phishing_detector.verdict import parse_verdict

log = logging.getLogger("evaluate_agent")


def score(rows: list[dict]) -> dict:
    """Exactitude et rappel du phishing (un phishing manque est l'erreur la plus couteuse)."""
    n = len(rows)
    phish = [r for r in rows if r["expected"] == "phishing"]
    return {"n": n,
            "accuracy": sum(r["got"] == r["expected"] for r in rows) / n,
            "phishing_recall": sum(r["got"] == "phishing" for r in phish) / max(len(phish), 1),
            "api_errors": [r["id"] for r in rows if r["got"] == "api_error"],
            "errors": [r["id"] for r in rows if r["got"] != r["expected"]]}


def run_llm(agent: PhishingAgent, cases: list[dict], pause: float) -> tuple[list[dict], float | None]:
    rows, tools_ok = [], []
    for case in cases:
        time.sleep(pause)  # evite les 429 (limites du quota gratuit)
        try:
            res = agent.analyze(case["mail"], case.get("sender", ""))
        except openai.APIStatusError as exc:  # service sature : on garde les autres cas
            log.warning("cas %s : erreur API %s", case["id"], exc.status_code)
            rows.append({"id": case["id"], "expected": case["verdict"], "got": "api_error", "answer": ""})
            continue
        called = {t["tool"] for t in res.trace}
        tools_ok.append(set(case["expected_tools"]) <= called)
        rows.append({"id": case["id"], "expected": case["verdict"], "got": parse_verdict(res.answer),
                     "tools_called": sorted(called), "answer": res.answer})
    return rows, (sum(tools_ok) / len(tools_ok) if tools_ok else None)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1, help="repetitions (variabilite du LLM)")
    parser.add_argument("--pause", type=float, default=4.0, help="secondes entre deux cas")
    args = parser.parse_args()
    cases = json.loads(ANNOTATED_CASES.read_text())

    clf_rows = [{"id": c["id"], "expected": c["verdict"],
                 "got": "phishing" if model.phishing_probability(c["mail"]) >= 0.5 else "legitimate"}
                for c in cases]
    report = {"n_cases": len(cases), "classifier_alone": score(clf_rows), "llm_alone": [],
              "agent_with_tools": []}
    log.info("classifieur seul : %s", {k: v for k, v in report["classifier_alone"].items() if k != "errors"})

    for key, use_tools in (("llm_alone", False), ("agent_with_tools", True)):
        agent = PhishingAgent.from_env(use_tools=use_tools)
        report["llm"] = agent.model_name
        for run in range(args.runs):
            rows, tools_ok = run_llm(agent, cases, args.pause)
            result = {**score(rows), "tool_selection_accuracy": tools_ok, "details": rows}
            report[key].append(result)
            log.info("%s run %d : accuracy=%.0f%% rappel phishing=%.0f%% erreurs=%s erreurs API=%s", key, run + 1,
                     100 * result["accuracy"], 100 * result["phishing_recall"], result["errors"],
                     result["api_errors"])

    AGENT_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGENT_EVAL_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
