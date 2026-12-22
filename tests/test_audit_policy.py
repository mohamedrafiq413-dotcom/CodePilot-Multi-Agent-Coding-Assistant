from datetime import date

import pytest

from scripts.check_audit import check


def report():
    packages = [{"name": name, "vulns": []}
                for name in ("pytest", "sentence-transformers", "mcp", "numpy")]
    packages.append({"name": "pillow", "version": "13.0.0",
                     "vulns": [{"id": "CVE-2026-137940"}]})
    return {"dependencies": packages}


def test_exception_expires_at_start_of_december_29_utc():
    assert check(report(), date(2026, 12, 28))
    assert not check(report(), date(2026, 12, 29))


@pytest.mark.parametrize("change", [
    {"name": "another-package"}, {"version": "13.0.1"},
    {"vulns": [{"id": "CVE-2026-137940"}, {"id": "other"}]},
    {"name": "orjson", "vulns": []}, {"name": "chromadb", "vulns": []},
    {"skip_reason": "unknown package"},
])
def test_exception_is_narrow(change):
    data = report()
    data["dependencies"][-1].update(change)
    assert not check(data, date(2026, 12, 28))


def test_incomplete_scan_fails_closed():
    with pytest.raises(ValueError):
        check({"dependencies": []}, date(2026, 12, 28))
