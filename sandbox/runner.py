"""Copy bounded task input into tmpfs, then replace this process with pytest."""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

INPUT = Path("/input")
WORK = Path("/work")
MAX_FILES = 256
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024


def copy_workspace(source: Path = INPUT, destination: Path = WORK) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    source = source.resolve()
    destination = destination.resolve()

    for root, directories, filenames in os.walk(source, followlinks=False):
        root_path = Path(root)
        directories[:] = [
            name for name in directories
            if not (root_path / name).is_symlink()
        ]
        relative = root_path.relative_to(source)
        target_directory = destination / relative
        target_directory.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            input_path = root_path / filename
            if input_path.is_symlink():
                continue
            try:
                file_stat = input_path.stat(follow_symlinks=False)
            except OSError:
                continue
            if not stat.S_ISREG(file_stat.st_mode):
                continue
            if file_stat.st_size > MAX_FILE_BYTES:
                raise ValueError(f"input file exceeds {MAX_FILE_BYTES} bytes")
            count += 1
            if count > MAX_FILES:
                raise ValueError(f"workspace exceeds {MAX_FILES} files")
            if total_bytes + file_stat.st_size > MAX_TOTAL_BYTES:
                raise ValueError(f"workspace exceeds {MAX_TOTAL_BYTES} bytes")

            output_path = target_directory / filename
            with input_path.open("rb") as input_file, output_path.open("xb") as output_file:
                copied_size = 0
                while True:
                    chunk = input_file.read(64 * 1024)
                    if not chunk:
                        break
                    copied_size += len(chunk)
                    total_bytes += len(chunk)
                    if copied_size > MAX_FILE_BYTES or total_bytes > MAX_TOTAL_BYTES:
                        raise ValueError("workspace grew beyond the configured input size limit")
                    output_file.write(chunk)
            output_path.chmod(0o666)

    return count, total_bytes


def main() -> int:
    try:
        copy_workspace()
    except (OSError, ValueError) as exc:
        print(f"Sandbox workspace setup failed: {exc}", file=sys.stderr)
        return 125

    if not any(WORK.rglob("test_*.py")):
        print("No pytest test files found.", file=sys.stderr)
        return 5

    os.execv(
        sys.executable,
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
    )
    return 125


if __name__ == "__main__":
    raise SystemExit(main())
