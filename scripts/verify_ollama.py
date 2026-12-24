"""Optional real inference smoke test. Run from the repository root as a module."""
import tempfile
import time
from pathlib import Path

from codepilot.agents import CODER, _code
from codepilot.llm import get_llm
from codepilot.ollama import available_mb
from codepilot.sandbox import run_pytest_in_docker

TESTS = """
import pytest
from solution import is_palindrome

@pytest.mark.parametrize("value, expected", [
    ("", True), ("!!!", True), ("A man, a plan, a canal: Panama", True),
    ("hello", False), ("0P", False), ("1 a 1", True),
])
def test_palindrome(value, expected):
    assert is_palindrome(value) is expected
"""


def main():
    print("Available MiB:", available_mb())
    start = time.perf_counter()
    try:
        raw = get_llm("ollama").generate(
            CODER, "FILE: solution.py\nImplement only is_palindrome(s: str) -> bool. "
            "Ignore case and non-alphanumeric characters. Empty strings are palindromes. "
            "No tests or examples."
        )
    finally:
        print(f"Inference: {time.perf_counter() - start:.2f}s")
    code = _code(raw)
    print(ascii(code))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "input"
        root.mkdir()
        root.chmod(0o755)
        (root / "solution.py").write_text(code, encoding="utf-8")
        (root / "test_solution.py").write_text(TESTS, encoding="utf-8")
        for source in root.iterdir():
            source.chmod(0o644)
        start = time.perf_counter()
        status, output = run_pytest_in_docker(root, timeout=60)
        print(f"Docker: {time.perf_counter() - start:.2f}s", output)
        return status or int("6 passed" not in output)


if __name__ == "__main__":
    raise SystemExit(main())
