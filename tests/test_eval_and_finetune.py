import json
import subprocess
from pathlib import Path

import pytest

from evalkit.core import Case, evaluate, score_case, compare, to_markdown, load_cases
from finetune.prepare_data import build_examples, validate, split

class FakeJudge:
    def generate(self, s, p, json_mode=False): return json.dumps({"score": 0.9, "reason": "ok"})

def test_metrics():
    assert score_case(Case("a", "q", "exact", "144"), " 144 ")[0] == 1
    assert score_case(Case("a", "q", "contains", "paris"), "It is Paris.")[0] == 1
    assert score_case(Case("a", "q", "regex", r"\d+"), "x 42")[0] == 1
    assert score_case(Case("a", "q", "judge", "r"), "x", FakeJudge())[0] == 0.9

def test_code_tests_use_docker_sandbox(monkeypatch, tmp_path):
    commands = []

    def run(command, timeout):
        commands.append(command)
        assert timeout == 30
        return 0, "1 passed in 0.01s\n"

    monkeypatch.setattr("codepilot.sandbox._run_limited_output", run)
    c = Case("c", "q", "code_tests", "from solution import add\ndef test_a():\n    assert add(1,2)==3\n")
    marker = tmp_path / "host-executed"
    source = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')"
    score, detail = score_case(c, f"```python\n{source}\n```")
    assert score == 1
    assert detail.startswith("1 passed in ")
    assert commands[0][0:2] == ["docker", "run"]
    assert "--network" in commands[0] and "none" in commands[0]
    assert "--pull=never" in commands[0]
    assert "--read-only" in commands[0] and "--cap-drop" in commands[0]
    assert commands[0][commands[0].index("--user") + 1] == "65534:65534"
    tmpfs = [commands[0][index + 1] for index, value in enumerate(commands[0]) if value == "--tmpfs"]
    assert any(option.startswith("/work:") and "size=64m" in option for option in tmpfs)
    assert any(option.startswith("/tmp:") and "size=32m" in option for option in tmpfs)
    mount = commands[0][commands[0].index("-v") + 1]
    assert mount.endswith(":/input:ro")
    assert not (tmp_path / "host-executed").exists()
    assert not Path(mount.rpartition(":/input:ro")[0]).exists()


def test_code_tests_fail_closed_when_docker_is_unavailable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr("codepilot.sandbox._run_limited_output", unavailable)
    score, detail = score_case(
        Case("c", "q", "code_tests", "def test_ok(): assert True"),
        "```python\nraise RuntimeError('must not execute on host')\n```",
    )
    assert score == 0
    assert "sandbox unavailable" in detail


def test_code_tests_fail_closed_when_sandbox_returns_nonzero(monkeypatch):
    monkeypatch.setattr(
        "codepilot.sandbox._run_limited_output",
        lambda command, timeout: (125, "image unavailable"),
    )
    score, detail = score_case(Case("c", "q", "code_tests", "def test_ok(): assert True"), "x = 1")
    assert score == 0
    assert "exit code 125" in detail


def test_code_tests_stop_container_after_timeout(monkeypatch):
    calls = []

    def run(command, timeout):
        calls.append(command)
        cid_file = Path(command[command.index("--cidfile") + 1])
        cid_file.write_text("container-123", encoding="utf-8")
        raise subprocess.TimeoutExpired(command, timeout=timeout)

    monkeypatch.setattr("codepilot.sandbox._run_limited_output", run)
    monkeypatch.setattr(
        "codepilot.sandbox.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, "container-123", ""
        ),
    )
    score, detail = score_case(Case("c", "q", "code_tests", "def test_ok(): assert True"), "x = 1")
    assert score == 0
    assert "timed out" in detail
    assert "container stopped" in detail
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("exit_code", "output"),
    [
        (0, ""),
        (0, "Interrupted: KeyboardInterrupt"),
        (0, "os._exit(0)"),
        (0, "no tests ran in 0.01s"),
        (0, "1 failed in 0.01s"),
        (0, "1 error in 0.01s"),
        (1, "1 failed in 0.01s"),
        (1, "1 error in 0.01s"),
    ],
)
def test_code_tests_reject_zero_exit_without_verified_passes(monkeypatch, exit_code, output):
    monkeypatch.setattr(
        "codepilot.sandbox._run_limited_output",
        lambda command, timeout: (exit_code, output),
    )
    score, _ = score_case(
        Case("c", "q", "code_tests", "def test_ok(): assert True"),
        "x = 1",
    )
    assert score == 0


def test_code_tests_accept_valid_summary_with_multiple_counts(monkeypatch):
    monkeypatch.setattr(
        "codepilot.sandbox._run_limited_output",
        lambda command, timeout: (0, "1 passed, 1 skipped, 1 warning in 0.02s\n"),
    )
    score, _ = score_case(
        Case("c", "q", "code_tests", "def test_ok(): assert True"),
        "x = 1",
    )
    assert score == 1


def test_benchmark_good_vs_bad_system(monkeypatch):
    monkeypatch.setattr(
        "codepilot.sandbox._run_limited_output",
        lambda command, timeout: (0, "1 passed in 0.01s\n"),
    )
    cases = load_cases("evalkit/benchmark.jsonl")
    answers = {
        "depot-shift": "19",
        "printer-status": "Printer M",
        "shelf-count": "def shelves(n): return (n + 3) // 4",
        "scan-changes": "def changes(scans): return sum(a != b for a, b in zip(scans, scans[1:]))",
        "lost-reply": "Check the queue by job ID. A retry could duplicate an accepted label.",
    }
    assert {case.id for case in cases} == answers.keys()
    good = {case.prompt: answers[case.id] for case in cases}
    g = evaluate(lambda p: good[p], cases, judge=FakeJudge())
    b = evaluate(lambda p: (_ for _ in ()).throw(RuntimeError("boom")), cases, judge=FakeJudge())
    assert g["pass_rate"] == 1.0 and b["pass_rate"] == 0 and b["errors"] == 5
    assert compare(b, g)["pass_rate_delta"] == 1.0 and "Pass rate: 100%" in to_markdown(g)

def test_finetune_data():
    ex = build_examples(); assert len(ex) >= 4 and all(not validate(e) for e in ex)
    tr, va = split(ex); assert len(tr) + len(va) == len(ex) and va
    assert validate({"messages": []})

def test_judge_garbage_does_not_crash():
    class Bad:
        def generate(self, s, p, json_mode=False): return "not json"
    assert score_case(Case("a", "q", "judge", "r"), "x", Bad())[0] == 0.0
