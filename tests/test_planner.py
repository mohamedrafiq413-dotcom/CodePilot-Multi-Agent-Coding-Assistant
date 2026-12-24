import json

import pytest

from codepilot import agents, ollama
from codepilot.planner import PLAN_SCHEMA, parse_plan

VALID = {"steps": ["Implement"], "module": "solution.py", "test_module": "test_solution.py"}


def test_planner_request(monkeypatch):
    async def capture(payload):
        assert payload["format"] == PLAN_SCHEMA
        assert set(payload["format"]["required"]) == set(VALID)
        assert payload["format"]["additionalProperties"] is False
        return json.dumps(VALID)

    monkeypatch.setattr(ollama, "infer", capture)
    raw = ollama.OllamaLLM().generate(agents.PLANNER, "task", json_mode=True)
    assert parse_plan(raw) == VALID


@pytest.mark.parametrize("raw", [
    "{}", "[]", "null", "{", "text " + json.dumps(VALID),
    json.dumps(VALID) + " extra", "```" + json.dumps(VALID) + "```",
    '{"module":"bad.py",' + json.dumps(VALID)[1:],
    json.dumps({"steps": [{"module": "solution.py"}]}),
    *(json.dumps({k: v for k, v in VALID.items() if k != missing}) for missing in VALID),
    *(json.dumps({**VALID, "steps": steps}) for steps in
      (None, [], [" "], ["ok", 3], "implement", [{"code": "x"}])),
    *(json.dumps({**VALID, **change}) for change in [
        {"extra": True}, {"module": "../x.py"}, {"module": "a..b.py"},
        {"module": "x.py\n"}, {"module": 3}, {"module": "test_solution.py"},
        {"test_module": "other.py"}, {"test_module": "test_../x.py"},
        {"test_module": "test_x.py.exe"}, {"module": "C:\\x.py"},
    ]),
])
def test_reject_invalid_plan(raw):
    with pytest.raises(ValueError):
        parse_plan(raw)
