import json

from phishing_detector.agent import PhishingAgent
from phishing_detector.evaluation import parse_verdict
from phishing_detector.tools.registry import Tool, run_tool
from tests.conftest import FakeCall, FakeMessage


def _registry():
    t = Tool("echo", "d", "text", "d", lambda text: {"echo": text})
    return {"echo": t}


def test_run_tool_ok_and_errors():
    reg = _registry()
    assert json.loads(run_tool(reg, "echo", '{"text": "x"}')) == {"echo": "x"}
    assert run_tool(reg, "inconnu", "{}").startswith("Erreur")
    assert run_tool(reg, "echo", "pas du json").startswith("Erreur")


def test_agent_calls_tool_then_answers(fake_client):
    client = fake_client([
        FakeMessage(tool_calls=[FakeCall("1", "echo", '{"text": "hi"}')]),
        FakeMessage(content="Verdict : PHISHING"),
    ])
    res = PhishingAgent(client, "m", registry=_registry()).analyze("mail")
    assert res.answer == "Verdict : PHISHING"
    assert [t["tool"] for t in res.trace] == ["echo"]


def test_agent_stops_after_max_steps(fake_client):
    loop = [FakeMessage(tool_calls=[FakeCall(str(i), "echo", '{"text": "x"}')]) for i in range(5)]
    res = PhishingAgent(fake_client(loop), "m", registry=_registry(), max_steps=3).analyze("mail")
    assert "maximal" in res.answer and len(res.trace) == 3


def test_parse_verdict():
    assert parse_verdict("Verdict : LEGITIME") == "legitimate"
    assert parse_verdict("verdict suspect") == "phishing"
    assert parse_verdict("???") == "unknown"
