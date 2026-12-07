"""Tests for the single-writer run-directory lock."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from skcompose.config import AgentConfig
from skcompose.runner import ExperimentRunner, RunLock, RunPaths


def test_acquire_creates_file_with_pid(tmp_path: Path) -> None:
    lock = RunLock(tmp_path)
    lock.acquire()
    try:
        path = tmp_path / ".lock"
        assert path.is_file()
        assert f"pid={os.getpid()}" in path.read_text(encoding="utf-8")
    finally:
        lock.release()


def test_second_acquire_raises(tmp_path: Path) -> None:
    first = RunLock(tmp_path)
    first.acquire()
    try:
        second = RunLock(tmp_path)
        with pytest.raises(RuntimeError) as excinfo:
            second.acquire()
        assert str(tmp_path / ".lock") in str(excinfo.value)
        second.release()  # must not remove the first holder's lock
        assert (tmp_path / ".lock").is_file()
    finally:
        first.release()


def test_release_removes_and_is_idempotent(tmp_path: Path) -> None:
    lock = RunLock(tmp_path)
    lock.acquire()
    lock.release()
    assert not (tmp_path / ".lock").exists()
    lock.release()
    assert not (tmp_path / ".lock").exists()
    # can be re-acquired after release
    lock.acquire()
    lock.release()
    assert not (tmp_path / ".lock").exists()


def test_stale_lock_raises_with_contents(tmp_path: Path) -> None:
    stale = tmp_path / ".lock"
    stale.write_text("pid=99999\nacquired=2020-01-01T00:00:00+00:00\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as excinfo:
        RunLock(tmp_path).acquire()
    msg = str(excinfo.value)
    assert "pid=99999" in msg
    assert "2020-01-01" in msg
    assert stale.is_file()  # never auto-removed


def test_context_manager_releases_on_exception(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        with RunLock(tmp_path):
            assert (tmp_path / ".lock").is_file()
            raise ValueError("boom")
    assert not (tmp_path / ".lock").exists()


def _runner(tmp_path: Path) -> ExperimentRunner:
    paths = RunPaths(
        results=tmp_path / "results.jsonl",
        trajectories=tmp_path / "trajectories",
        workspaces=tmp_path / "workspaces",
    )
    return ExperimentRunner(client=None, agent_config=AgentConfig(), paths=paths,
                            model_name="mock", run_id="r")


def test_run_grid_is_noop_when_locked(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    with RunLock(tmp_path):
        summary = runner.run_grid(grid=[], registry={}, injection_fn=lambda c: "")
    assert summary == {"ran": 0, "skipped": 0, "errors": 0, "successes": 0,
                       "wallclock_s": 0.0, "lock_held": True}


def test_run_grid_releases_lock_on_normal_exit(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    summary = runner.run_grid(grid=[], registry={}, injection_fn=lambda c: "")
    assert "lock_held" not in summary
    assert not (tmp_path / ".lock").exists()
    # sequential re-run must still work
    summary2 = runner.run_grid(grid=[], registry={}, injection_fn=lambda c: "")
    assert "lock_held" not in summary2
