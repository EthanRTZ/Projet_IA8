"""Experience tool use : l'agent donne-t-il le bon verdict et appelle-t-il les bons outils ?
Usage : python scripts/evaluate_agent.py   (necessite .env et le modele entraine)
"""
import json
import re

import openai

from phishing_detector.agent import PhishingAgent
from phishing_detector.config import AGENT_EVAL_PATH, ANNOTATED_CASES


def parse_verdict(answer: str) -> str:
    """SUSPECT compte comme phishing (on prefere alerter)."""
    m = re.search(r"\b(PHISHING|SUSPECT|LEGITIME|LÉGITIME)\b", answer.upper())
    if not m:
        return "unknown"
    return "phishing" if m.group(1) in ("PHISHING", "SUSPECT") else "legitimate"


agent = PhishingAgent.from_env()
details = []
for case in json.loads(ANNOTATED_CASES.read_text()):
    try:
        res = agent.analyze(case["mail"], case.get("sender", ""))
    except openai.APIStatusError as exc:  # service sature : on garde les autres cas
        details.append({"id": case["id"], "got": "api_error", "verdict_ok": False, "tools_ok": False,
                        "answer": f"Erreur API {exc.status_code}"})
        continue
    called = {t["tool"] for t in res.trace}
    verdict = parse_verdict(res.answer)
    details.append({"id": case["id"], "expected": case["verdict"], "got": verdict,
                    "verdict_ok": verdict == case["verdict"],
                    "tools_ok": set(case["expected_tools"]) <= called,
                    "tools_called": sorted(called), "answer": res.answer})
    print(f"cas {case['id']}: attendu={case['verdict']} obtenu={verdict}")

n = len(details)
report = {"llm": agent.model_name, "n_cases": n,
          "verdict_accuracy": sum(d["verdict_ok"] for d in details) / n,
          "tool_selection_accuracy": sum(d["tools_ok"] for d in details) / n, "details": details}
AGENT_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
AGENT_EVAL_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(f"Verdict correct : {report['verdict_accuracy']:.0%} | outils : {report['tool_selection_accuracy']:.0%}")
