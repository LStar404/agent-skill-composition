"""Final-solution capture on Rollout (solution_files / solution_truncated).

The model, the sandbox, the verifier and the probes are replaced with in-test
fakes so these tests exercise only the agent loop's bookkeeping; grading itself
is covered elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pytest

from skcompose import agent as agent_mod
from skcompose.agent import SOLUTION_CAPTURE_MAX_CHARS, AgentRunner
from skcompose.config import AgentConfig
from skcompose.runner import ExperimentRunner, RunPaths
from skcompose.types import Condition, Rollout, Task

RUN_ID = "r1"


class ScriptedClient:
    """Replies BASH once, then SUBMIT forever."""

    def __init__(self) -> None:
        self.replies = ["BASH", "SUBMIT"]

    def complete(self, messages, **kwargs):
        return self.replies.pop(0) if self.replies else "SUBMIT"


def _task(lang: str = "python") -> Task:
    files = {
        "solution.py": "def answer():\n    raise NotImplementedError\n",
        "solution_test.py": ("from solution import answer\n\n"
                             "def test_a():\n    assert answer() == 42\n"),
    }
    return Task(
        id="t1", source="test", statement="return 42", files=files,
        test_path="solution_test.py", solution_path="solution.py",
        gold_files={"solution.py": "def answer():\n    return 42\n"},
        tokens_estimate=10, lang=lang,
    )


def _condition() -> Condition:
    return Condition(name="c0", skill_ids=(), factors={}, injected_tokens=0)


def _cfg() -> AgentConfig:
    return AgentConfig.from_dict({})


@pytest.fixture
def patched(monkeypatch):
    """Patch model-facing pieces; returns a setter for the bash edit action."""
    state: dict[str, Callable[[Path], None]] = {"edit": lambda ws: None}

    def fake_parse(text):
        return ("bash", "edit") if text == "BASH" else ("submit", None)

    def fake_bash(payload, cwd=None, timeout=None, **kw):
        state["edit"](Path(cwd))
        return {"rc": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(agent_mod, "parse_action", fake_parse)
    monkeypatch.setattr(agent_mod.sandbox, "run_bash", fake_bash)
    monkeypatch.setattr(agent_mod.tasks, "verify", lambda task, ws, timeout: (True, "ok"))
    monkeypatch.setattr(agent_mod.probes, "compute",
                        lambda task, traj, workspace=None: {})

    def set_edit(fn: Callable[[Path], None]) -> None:
        state["edit"] = fn

    return set_edit


def _run(tmp_path: Path, task: Task) -> tuple[Rollout, Path]:
    runner = AgentRunner(ScriptedClient(), _cfg(), "fake-model")
    cond = _condition()
    r = runner.run(task, cond, 0, tmp_path / "ws", RUN_ID, "", tmp_path / "traj")
    return r, tmp_path / "ws" / f"{RUN_ID}__{task.id}__{cond.name}"


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def test_solution_captured_byte_identical(tmp_path, patched):
    content = "def answer():\r\n    return 42  # note\r\n\n"
    patched(lambda ws: _write(ws / "solution.py", content))
    r, ws = _run(tmp_path, _task())
    assert r.error is None
    assert r.success is True
    assert r.solution_files["solution.py"] == content
    assert (ws / "solution.py").read_bytes() == r.solution_files["solution.py"].encode("utf-8")
    assert r.solution_truncated == 0


def test_missing_solution_file_is_not_an_error(tmp_path, patched):
    patched(lambda ws: (ws / "solution.py").unlink())
    r, _ = _run(tmp_path, _task())
    assert r.error is None
    assert r.stopped_reason == "submit"
    assert r.solution_files == {}
    assert r.solution_truncated == 0


def test_oversized_file_truncated_and_counted(tmp_path, patched):
    big = "x" * (SOLUTION_CAPTURE_MAX_CHARS + 5000)
    patched(lambda ws: _write(ws / "solution.py", big))
    r, _ = _run(tmp_path, _task())
    assert SOLUTION_CAPTURE_MAX_CHARS == 20000
    assert len(r.solution_files["solution.py"]) == 20000
    assert r.solution_files["solution.py"] == big[:20000]
    assert r.solution_truncated == 1


def test_python_helper_captured_tests_excluded(tmp_path, patched):
    def edit(ws: Path) -> None:
        _write(ws / "solution.py", "from helper import h\n\ndef answer():\n    return h()\n")
        _write(ws / "helper.py", "def h():\n    return 42\n")
        _write(ws / "test_extra.py", "def test_x():\n    pass\n")
        _write(ws / "other_test.py", "def test_y():\n    pass\n")

    patched(edit)
    r, _ = _run(tmp_path, _task())
    assert set(r.solution_files) == {"solution.py", "helper.py"}
    assert r.solution_files["helper.py"] == "def h():\n    return 42\n"


def test_non_python_captures_only_solution_path(tmp_path, patched):
    def edit(ws: Path) -> None:
        _write(ws / "solution.py", "x = 1\n")
        _write(ws / "helper.py", "y = 2\n")

    patched(edit)
    r, _ = _run(tmp_path, _task(lang="go"))
    assert set(r.solution_files) == {"solution.py"}


def test_jsonl_round_trips_new_fields(tmp_path, patched):
    content = "def answer():\n    return 42\n"
    patched(lambda ws: _write(ws / "solution.py", content))
    run_dir = tmp_path / "run"
    paths = RunPaths(results=run_dir / "results.jsonl",
                     trajectories=run_dir / "trajectories",
                     workspaces=run_dir / "workspaces")
    er = ExperimentRunner(ScriptedClient(), _cfg(), paths, "fake-model", RUN_ID)
    summary = er.run_grid(grid=[(_task(), _condition(), 0)], registry={},
                          injection_fn=lambda c: "", workers=1)
    assert summary["errors"] == 0
    lines = [ln for ln in paths.results.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    raw = json.loads(lines[0])
    assert raw["solution_files"] == {"solution.py": content}
    assert raw["solution_truncated"] == 0
    back = Rollout.from_json(lines[0])
    assert back.solution_files == {"solution.py": content}
    assert back.solution_truncated == 0
    assert Rollout.from_json(back.to_json()) == back
