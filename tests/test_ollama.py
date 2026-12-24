import asyncio


import pytest

from codepilot import llm, ollama


def test_selection(monkeypatch):
    monkeypatch.delenv("CODEPILOT_MOCK", raising=False)
    monkeypatch.delenv("CODEPILOT_LLM", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert isinstance(llm.get_llm(), llm.MockLLM)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    assert isinstance(llm.get_llm(), llm.GeminiLLM)
    monkeypatch.setenv("CODEPILOT_LLM", "ollama")
    assert isinstance(llm.get_llm(), ollama.OllamaLLM)
    monkeypatch.setenv("CODEPILOT_MOCK", "1")
    assert isinstance(llm.get_llm(), llm.MockLLM)


def test_local_request(monkeypatch):
    monkeypatch.setattr(ollama, "available_mb", lambda: 5000)

    async def fake(client, payload):
        assert client.trust_env is False and not client.follow_redirects
        assert ollama.URL == "http://127.0.0.1:11434/api/generate"
        assert payload["model"] == "phi3.5:3.8b"
        assert payload["format"] == "json" and payload["keep_alive"] == 0
        assert payload["options"]["num_ctx"] == 2048
        assert payload["options"]["num_predict"] == 512
        return {"done": True, "response": "{}"}

    monkeypatch.setattr(ollama, "post", fake)
    assert llm.get_llm("ollama").generate("system", "prompt", True) == "{}"
    with pytest.raises(ValueError):
        llm.get_llm("ollama").generate("system", "x" * 6000)


def test_memory_stop(monkeypatch):
    readings = iter([100, 5000, 100])
    monkeypatch.setattr(ollama, "available_mb", lambda: next(readings))
    calls = []

    async def fake(client, payload):
        calls.append(payload)
        if "prompt" in payload:
            await asyncio.sleep(10)

    monkeypatch.setattr(ollama, "post", fake)
    model = llm.get_llm("ollama")
    with pytest.raises(RuntimeError, match="RAM"):
        model.generate("", "")
    assert not calls
    with pytest.raises(RuntimeError, match="RAM"):
        model.generate("", "")
    assert calls[1] == {"model": ollama.MODEL, "keep_alive": 0}
