"""Experience sur le tool use : verdict correct ? bons outils appeles ? (cas annotes a la main)."""
import json
import re
from pathlib import Path

import openai

from .agent import PhishingAgent
from .config import AGENT_EVAL_PATH, ANNOTATED_CASES


def parse_verdict(answer: str) -> str:
    """Extrait le verdict du texte de l'agent ; SUSPECT compte comme phishing (on prefere alerter)."""
    m = re.search(r"\b(PHISHING|SUSPECT|LEGITIME|LÉGITIME)\b", answer.upper())
    if not m:
        return "unknown"
    return "phishing" if m.group(1) in ("PHISHING", "SUSPECT") else "legitimate"


def evaluate_agent(agent: PhishingAgent, cases_path: Path = ANNOTATED_CASES) -> dict:
    cases = json.loads(cases_path.read_text())
    details = []
    for c in cases:
        try:
            res = agent.analyze(c["mail"], c.get("sender", ""))
        except openai.APIStatusError as exc:  # service sature (503, 429) : on garde les autres cas
            details.append({"id": c["id"], "expected": c["verdict"], "got": "api_error",
                            "verdict_ok": False, "tools_ok": False, "tools_called": [],
                            "answer": f"Erreur API {exc.status_code}"})
            continue
        called = {t["tool"] for t in res.trace}
        verdict = parse_verdict(res.answer)
        details.append({"id": c["id"], "expected": c["verdict"], "got": verdict,
                        "verdict_ok": verdict == c["verdict"],
                        "tools_ok": set(c["expected_tools"]) <= called,
                        "tools_called": sorted(called), "answer": res.answer})
    n = len(details)
    return {"llm": agent.model_name, "n_cases": n,
            "verdict_accuracy": sum(d["verdict_ok"] for d in details) / n,
            "tool_selection_accuracy": sum(d["tools_ok"] for d in details) / n,
            "details": details}


def save_report(report: dict, path: Path = AGENT_EVAL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
