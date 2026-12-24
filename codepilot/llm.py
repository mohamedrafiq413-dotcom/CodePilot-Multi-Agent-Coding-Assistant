"""Local Ollama, Gemini REST client and deterministic offline mock."""
from __future__ import annotations
import json, os, urllib.error, urllib.request

class GeminiLLM:
    def __init__(self, key=None, model=None):
        self.key = key or os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise ValueError("GEMINI_API_KEY is not configured. Copy .env.example to .env and add your key.")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, **({"responseMimeType": "application/json"} if json_mode else {})}}
        request = urllib.request.Request(url, json.dumps(body).encode(),
            {"Content-Type": "application/json", "x-goog-api-key": self.key})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:1000]
            raise RuntimeError(f"Gemini API returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Gemini API: {exc}") from exc
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Gemini response: {json.dumps(data)[:1000]}") from exc

class MockLLM:
    def generate(self, system: str, prompt: str, json_mode: bool = False) -> str:
        if "PLANNER" in system:
            return json.dumps({"steps": ["Implement requested function", "Write pytest tests", "Run tests"], "module": "solution.py", "test_module": "test_solution.py"})
        if "CODER" in system:
            if "test_solution.py" in prompt:
                return "```python\nfrom solution import is_palindrome\ndef test_palindrome():\n    assert is_palindrome('A man, a plan, a canal: Panama')\n    assert not is_palindrome('hello')\ndef test_empty():\n    assert is_palindrome('')\n```"
            return "```python\nimport re\ndef is_palindrome(s: str) -> bool:\n    normalized = re.sub(r'[^a-z0-9]', '', s.lower())\n    return normalized == normalized[::-1]\n```"
        if "REVIEWER" in system:
            passed = "exit_code=0" in prompt and ("passed" in prompt.lower() or "no tests ran" not in prompt.lower())
            return json.dumps({"approved": passed, "feedback": "Tests passed." if passed else "Inspect and fix the test output."})
        return "{}" if json_mode else ""

def selected_mode():
    if os.environ.get("CODEPILOT_MOCK") == "1":
        return "mock"
    mode = os.getenv("CODEPILOT_LLM", "auto").strip().lower()
    if mode == "auto":
        return "gemini" if os.getenv("GEMINI_API_KEY") else "mock"
    if mode not in ("mock", "gemini", "ollama"):
        raise ValueError("Unknown CODEPILOT_LLM")
    return mode


def get_llm(mode=None):
    if mode is None:
        mode = selected_mode()
    if mode == "mock":
        return MockLLM()
    if mode == "ollama":
        from codepilot.ollama import OllamaLLM
        return OllamaLLM()
    if mode == "gemini" and os.getenv("CODEPILOT_MOCK") != "1":
        return GeminiLLM()
    raise ValueError("Unknown or disabled LLM mode")
