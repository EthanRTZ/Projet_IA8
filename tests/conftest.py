import pytest


class FakeFunction:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class FakeCall:
    def __init__(self, id, name, arguments):
        self.id, self.function = id, FakeFunction(name, arguments)

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content, self.tool_calls = content, tool_calls


class FakeClient:
    """Faux client OpenAI qui rejoue des messages scriptes : tests deterministes, sans reseau."""

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        msg = self._scripted.pop(0)
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()


@pytest.fixture
def fake_client():
    return FakeClient
