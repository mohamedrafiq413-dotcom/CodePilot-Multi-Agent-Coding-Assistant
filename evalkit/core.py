"""Project 3: LLM/agent evaluation system. Runs a system under test over a benchmark, scores with
deterministic metrics + optional LLM-as-judge, and writes JSON + Markdown reports."""
import json, re, statistics, sys, tempfile, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

from codepilot.sandbox import pytest_succeeded, run_pytest_in_docker


@dataclass
class Case:
    id: str
    prompt: str
    metric: str                      # exact | contains | regex | code_tests | judge
    expected: str = ""               # answer / pattern / pytest source / rubric
    tags: list[str] = field(default_factory=list)

@dataclass
class Result:
    id: str; output: str; score: float; passed: bool; latency_s: float; detail: str = ""; error: str = ""

def load_cases(path: str | Path) -> list[Case]:
    return [Case(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]

def _strip_fence(t: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip()


def _run_code_tests(source: str, test_source: str) -> tuple[float, str]:
    """Run generated code only in the prebuilt, network-isolated Docker image."""
    with tempfile.TemporaryDirectory(prefix="codepilot-eval-") as directory:
        workdir = Path(directory).resolve()
        (workdir / "solution.py").write_text(source + "\n", encoding="utf-8")
        (workdir / "test_solution.py").write_text(test_source, encoding="utf-8")
        exit_code, output = run_pytest_in_docker(workdir, timeout=30)
        if exit_code == 127:
            return 0.0, f"sandbox unavailable: {output}"
        if exit_code == 124:
            return 0.0, f"sandbox timed out: {output}"
        if exit_code != 0:
            return 0.0, f"sandbox failed with exit code {exit_code}: {output[-300:]}"
        if not pytest_succeeded(exit_code, output):
            return 0.0, f"sandbox did not report completed passing tests: {output[-300:]}"
        return 1.0, output[-300:]


def score_case(c: Case, out: str, judge=None) -> tuple[float, str]:
    if c.metric == "exact":
        return float(out.strip().lower() == c.expected.strip().lower()), ""
    if c.metric == "contains":
        return float(c.expected.lower() in out.lower()), ""
    if c.metric == "regex":
        return float(re.search(c.expected, out, re.S) is not None), ""
    if c.metric == "code_tests":
        return _run_code_tests(_strip_fence(out), c.expected)
    if c.metric == "judge":
        if judge is None:
            raise ValueError("judge metric needs a judge LLM")
        raw = judge.generate("You are a strict grader. Reply ONLY JSON {\"score\": 0-1 float, \"reason\": str}.",
                             f"Rubric: {c.expected}\nQuestion: {c.prompt}\nAnswer: {out}", json_mode=True)
        try:
            j = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip())
            return max(0.0, min(1.0, float(j["score"]))), str(j.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            return 0.0, "judge returned unparseable output"
    raise ValueError(f"unknown metric {c.metric}")

def evaluate(system: Callable[[str], str], cases: list[Case], judge=None, threshold: float = 0.5) -> dict:
    results = []
    for c in cases:
        t = time.perf_counter(); out = err = ""
        try: out = system(c.prompt)
        except Exception as e: err = f"{type(e).__name__}: {e}"
        lat = time.perf_counter() - t
        sc, detail = (0.0, "") if err else score_case(c, out, judge)
        results.append(Result(c.id, out, sc, sc >= threshold, lat, detail, err))
    by_tag: dict[str, list[float]] = {}
    for c, r in zip(cases, results):
        for tag in c.tags or ["untagged"]: by_tag.setdefault(tag, []).append(r.score)
    return {"n": len(results), "pass_rate": sum(r.passed for r in results) / max(len(results), 1),
            "mean_score": statistics.fmean(r.score for r in results) if results else 0.0,
            "mean_latency_s": statistics.fmean(r.latency_s for r in results) if results else 0.0,
            "errors": sum(bool(r.error) for r in results),
            "by_tag": {k: statistics.fmean(v) for k, v in by_tag.items()},
            "results": [asdict(r) for r in results]}

def compare(a: dict, b: dict) -> dict:
    return {"pass_rate_delta": b["pass_rate"] - a["pass_rate"], "mean_score_delta": b["mean_score"] - a["mean_score"]}

def to_markdown(rep: dict, title="Evaluation report") -> str:
    L = [f"# {title}", "", f"- Cases: {rep['n']}", f"- Pass rate: {rep['pass_rate']:.0%}",
         f"- Mean score: {rep['mean_score']:.2f}", f"- Mean latency: {rep['mean_latency_s']:.2f}s",
         f"- Errors: {rep['errors']}", "", "| Tag | Mean score |", "|---|---|"]
    L += [f"| {k} | {v:.2f} |" for k, v in sorted(rep["by_tag"].items())]
    L += ["", "| Case | Pass | Score |", "|---|---|---|"]
    L += [f"| {r['id']} | {'✅' if r['passed'] else '❌'} | {r['score']:.2f} |" for r in rep["results"]]
    return "\n".join(L)

if __name__ == "__main__":
    # Usage: python -m evalkit.core evalkit/benchmark.jsonl   (uses Gemini if key set, else mock)
    from codepilot.llm import get_llm
    llm = get_llm()
    sysfn = lambda p: llm.generate("You are a helpful assistant. For coding tasks reply with one python code block.", p)
    rep = evaluate(sysfn, load_cases(sys.argv[1]), judge=llm)
    Path("eval_report.json").write_text(json.dumps(rep, indent=2)); Path("eval_report.md").write_text(to_markdown(rep))
    print(to_markdown(rep))
