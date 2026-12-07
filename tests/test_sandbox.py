"""Tests for skcompose.sandbox.run_bash.

Commands are built from `sys.executable` running a small script file
instead of relying on shell builtins (except for the one plain `echo`
smoke test), so these tests behave the same on Windows and on Linux.
"""

from __future__ import annotations

import sys
import time

import pytest

from skcompose.sandbox import run_bash


def test_echo_hi_succeeds(tmp_path):
    result = run_bash("echo hi", cwd=str(tmp_path))
    assert result["rc"] == 0
    assert "hi" in result["stdout"]
    assert result["timed_out"] is False


def test_nonzero_exit_writes_stderr(tmp_path):
    script = tmp_path / "exit3.py"
    script.write_text(
        "import sys\n"
        "sys.stderr.write('boom-on-stderr')\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    command = f'{sys.executable} "{script}"'

    result = run_bash(command, cwd=str(tmp_path))

    assert result["rc"] == 3
    assert "boom-on-stderr" in result["stderr"]
    assert result["timed_out"] is False


def test_timeout_is_reported_and_bounded(tmp_path):
    script = tmp_path / "sleep5.py"
    script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    command = f'{sys.executable} "{script}"'

    wall_start = time.monotonic()
    result = run_bash(command, cwd=str(tmp_path), timeout=1)
    wall_elapsed = time.monotonic() - wall_start

    assert result["timed_out"] is True
    assert result["rc"] == -1
    # Generous bound: this box also serves two models, so a 1s timeout can
    # overshoot to several seconds of scheduler latency. The property under test
    # is "bounded, not hung", not a tight latency budget.
    assert result["wallclock_s"] < 10
    assert wall_elapsed < 4


def test_output_is_truncated_keeping_true_tail(tmp_path):
    # 50 unique 4-char blocks -> 200 unique, non-periodic characters, so the
    # kept tail cannot accidentally contain the discarded head.
    content = "".join(f"{i:04d}" for i in range(50))
    assert len(content) == 200

    script = tmp_path / "emit.py"
    script.write_text(f"import sys\nsys.stdout.write({content!r})\n", encoding="utf-8")
    command = f'{sys.executable} "{script}"'

    result = run_bash(command, cwd=str(tmp_path), max_output=50)

    assert len(result["stdout"]) < len(content)
    assert result["stdout"].endswith(content[-50:])
    assert content[:10] not in result["stdout"]


def test_missing_cwd_raises_file_not_found(tmp_path):
    missing_dir = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        run_bash("echo hi", cwd=str(missing_dir))
