"""Evalue l'agent sur data/eval/annotated_cases.json (necessite .env et le modele entraine)."""
from phishing_detector.agent import PhishingAgent
from phishing_detector.evaluation import evaluate_agent, save_report

if __name__ == "__main__":
    report = evaluate_agent(PhishingAgent.from_env())
    save_report(report)
    for d in report["details"]:
        print(f"cas {d['id']}: attendu={d['expected']} obtenu={d['got']} outils_ok={d['tools_ok']}")
    print(f"Verdict correct : {report['verdict_accuracy']:.0%} | choix des outils : "
          f"{report['tool_selection_accuracy']:.0%}")
