"""Shared Docker-only runner for untrusted pytest code."""
from __future__ import annotations

import re
import subprocess
import tempfile
import threading
from pathlib import Path

SANDBOX_IMAGE = "codepilot-sandbox:latest"
_SUMMARY_LINE = re.compile(
    r"^(?P<counts>\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|reruns?)(?:,\s*\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|reruns?))*)\s+in\s+\d+(?:\.\d+)?s$"
)
_COUNT = re.compile(
    r"(?P<count>\d+)\s+(?P<kind>passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|reruns?)"
)
MAX_CAPTURED_OUTPUT = 128 * 1024


def pytest_summary(output: str) -> dict[str, int] | None:
    """Parse a complete pytest terminal summary; arbitrary exit codes are insufficient."""
    for line in reversed(output.splitlines()):
        match = _SUMMARY_LINE.fullmatch(line.strip())
        if match:
            counts = {name: 0 for name in (
                "passed", "failed", "error", "skipped", "xfailed",
                "xpassed", "warning", "deselected", "rerun",
            )}
            for count_match in _COUNT.finditer(match.group("counts")):
                kind = count_match.group("kind")
                if kind in {"errors", "error"}:
                    kind = "error"
                elif kind in {"warnings", "warning"}:
                    kind = "warning"
                elif kind in {"reruns", "rerun"}:
                    kind = "rerun"
                counts[kind] += int(count_match.group("count"))
            return counts
    return None


def pytest_succeeded(exit_code: int, output: str) -> bool:
    summary = pytest_summary(output)
    return bool(
        exit_code == 0
        and summary
        and summary["passed"] > 0
        and summary["failed"] == 0
        and summary["error"] == 0
    )


def _stop_container(cid_file: Path) -> str:
    try:
        container_id = cid_file.read_text(encoding="utf-8").strip()
    except OSError:
        return "container cleanup could not be confirmed"
    if not container_id:
        return "container cleanup could not be confirmed"

    try:
        result = subprocess.run(
            ["docker", "stop", "--time", "1", container_id],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return "container cleanup failed"
    if result.returncode != 0:
        return "container cleanup failed"
    return "container stopped"


def _run_limited_output(command: list[str], timeout: int) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = bytearray()

    def drain_output() -> None:
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(8192)
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > MAX_CAPTURED_OUTPUT:
                del output[: len(output) - MAX_CAPTURED_OUTPUT]

    reader = threading.Thread(target=drain_output, daemon=True)
    reader.start()
    try:
        return_code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        reader.join(timeout=5)
        raise
    reader.join(timeout=5)
    if reader.is_alive():
        raise OSError("Docker output stream did not close")
    return return_code, output.decode("utf-8", errors="replace")


def run_pytest_in_docker(workspace: str | Path, timeout: int) -> tuple[int, str]:
    """Run pytest against a read-only workspace copy in a size-limited tmpfs."""
    workdir = Path(workspace).resolve()
    with tempfile.TemporaryDirectory(prefix="codepilot-container-") as temporary:
        cid_file = Path(temporary) / "container-id"
        command = [
            "docker", "run", "--rm", "--pull=never", "--cidfile", str(cid_file),
            "--network", "none", "--memory", "512m", "--cpus", "1",
            "--pids-limit", "64", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--read-only",
            "--user", "65534:65534",
            "--tmpfs", "/work:rw,noexec,nosuid,size=64m,uid=65534,gid=65534,mode=0777",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m,uid=65534,gid=65534,mode=1777",
            "-v", f"{workdir}:/input:ro", "-w", "/work",
            SANDBOX_IMAGE,
        ]
        try:
            return_code, output = _run_limited_output(command, timeout)
        except FileNotFoundError:
            return 127, "Docker is required to execute generated code safely."
        except subprocess.TimeoutExpired:
            cleanup = _stop_container(cid_file)
            return 124, f"Sandboxed test execution exceeded {timeout} seconds; {cleanup}."
        except OSError as exc:
            return 126, f"Docker sandbox could not be started: {exc}"

        if return_code != 0:
            return return_code, output
        if not pytest_succeeded(return_code, output):
            return 125, f"Pytest did not produce a valid passing summary.\n{output}"
        return return_code, output
