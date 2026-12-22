import pytest

from sandbox.runner import MAX_FILE_BYTES, MAX_FILES, MAX_TOTAL_BYTES, copy_workspace


def test_runner_copies_only_bounded_regular_files(tmp_path, monkeypatch):
    source = tmp_path / "input"
    destination = tmp_path / "work"
    source.mkdir()
    (source / "solution.py").write_text("print('safe')", encoding="utf-8")
    (source / "test_solution.py").write_text("def test_ok(): assert True", encoding="utf-8")

    count, size = copy_workspace(source, destination)

    assert count == 2
    assert size == (source / "solution.py").stat().st_size + (source / "test_solution.py").stat().st_size
    assert (destination / "solution.py").read_text(encoding="utf-8") == "print('safe')"
    assert (destination / "test_solution.py").exists()
    assert MAX_FILE_BYTES <= MAX_TOTAL_BYTES
    assert MAX_FILES > 0


def test_runner_rejects_input_file_over_limit(tmp_path, monkeypatch):
    source = tmp_path / "input"
    destination = tmp_path / "work"
    source.mkdir()
    (source / "large.py").write_bytes(b"x" * 8)
    monkeypatch.setattr("sandbox.runner.MAX_FILE_BYTES", 4)

    with pytest.raises(ValueError, match="exceeds"):
        copy_workspace(source, destination)


def test_runner_rejects_total_input_over_limit(tmp_path, monkeypatch):
    source = tmp_path / "input"
    destination = tmp_path / "work"
    source.mkdir()
    (source / "one.py").write_bytes(b"123")
    (source / "two.py").write_bytes(b"456")
    monkeypatch.setattr("sandbox.runner.MAX_FILE_BYTES", 4)
    monkeypatch.setattr("sandbox.runner.MAX_TOTAL_BYTES", 5)

    with pytest.raises(ValueError, match="workspace grew|workspace exceeds"):
        copy_workspace(source, destination)


def test_runner_rejects_too_many_input_files(tmp_path, monkeypatch):
    source = tmp_path / "input"
    destination = tmp_path / "work"
    source.mkdir()
    (source / "one.py").write_text("x", encoding="utf-8")
    (source / "two.py").write_text("y", encoding="utf-8")
    monkeypatch.setattr("sandbox.runner.MAX_FILES", 1)

    with pytest.raises(ValueError, match="files"):
        copy_workspace(source, destination)
