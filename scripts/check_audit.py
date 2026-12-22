"""Run an unsuppressed pip-audit and apply the temporary CodePilot policy."""
import json
import subprocess
import sys
from datetime import date, datetime, timezone


def check(report, today):
    packages = report["dependencies"]
    names = {p["name"].lower() for p in packages}
    if not {"pytest", "sentence-transformers", "mcp", "numpy"} <= names:
        raise ValueError("Incomplete or incorrect CodePilot environment")
    failed = False
    for package in packages:
        name = package["name"].lower()
        if "skip_reason" in package or name in {"chromadb", "orjson"}:
            print("Skipped or disallowed dependency", name)
            failed = True
        for finding in package["vulns"]:
            temporary = (
                name == "pillow"
                and package["version"] == "13.0.0"
                and finding["id"] == "CVE-2026-137940"
                and today < date(2026, 12, 29)
            )
            print(name, package["version"], finding["id"],
                  "temporary exception until 2026-12-29 UTC" if temporary else "blocked")
            failed |= not temporary
    print("Packages scanned", len(packages))
    return not failed


if __name__ == "__main__":
    result = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--strict", "--path", sys.argv[1],
         "--format", "json", "--progress-spinner", "off"],
        stdout=subprocess.PIPE, text=True,
    )
    if result.returncode not in (0, 1):
        sys.exit(result.returncode)
    report = json.loads(result.stdout)
    if bool(result.returncode) != any(p["vulns"] for p in report["dependencies"]):
        sys.exit("Scanner status and findings disagree")
    sys.exit(0 if check(report, datetime.now(timezone.utc).date()) else 1)
