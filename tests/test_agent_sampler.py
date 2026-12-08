"""The config is authoritative for the sampler, and the seed is derived from the cell."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import skcompose.agent as agent_mod
from skcompose.agent import AgentRunner, derive_rollout_seed
from skcompose.config import AgentConfig
from skcompose.types import Condition, Task


class RecordingLLM:
    """Duck-typed stand-in for MockLLM that records every kwargs dict."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = fail

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("server down")
        return {"text": "<action>submit</action>",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "truncated": True}


def _task() -> Task:
    return Task(id="t1", source="test", statement="do it",
                files={"sol.py": "", "test_sol.py": "def test_x():\n    pass\n"},
                test_path="test_sol.py", solution_path="sol.py",
                gold_files={}, tokens_estimate=10)


def _cond(name: str) -> Condition:
    return Condition(name=name, skill_ids=(), factors={}, injected_tokens=0)


def _cfg() -> AgentConfig:
    return AgentConfig(max_turns=1, temperature=0.3, top_p=0.9, top_k=7, min_p=0.05,
                       max_completion_tokens=123, enable_thinking=False)


@pytest.fixture(autouse=True)
def _stub_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_materialize(task: Task, workspace: Any) -> None:
        ws = Path(workspace)
        ws.mkdir(parents=True, exist_ok=True)
        for rel, content in task.files.items():
            (ws / rel).write_text(content, encoding="utf-8")

    monkeypatch.setattr(agent_mod.tasks, "materialize", fake_materialize)
    monkeypatch.setattr(agent_mod.tasks, "verify",
                        lambda task, ws, timeout: (True, "x" * 5000))
    monkeypatch.setattr(agent_mod.probes, "compute", lambda *a, **k: {})
    monkeypatch.setattr(agent_mod, "_write_files", lambda files, ws: None)


def _run(tmp_path: Path, client: Any, cond: str = "c1", seed: int = 0, sub: str = "a"):
    runner = AgentRunner(client, _cfg(), "mock")
    return runner.run(task=_task(), condition=_cond(cond), seed=seed,
                      workspace_root=tmp_path / sub / "ws", run_id="r",
                      injection="", trajectory_dir=tmp_path / sub / "traj")


def test_run_passes_config_sampler(tmp_path: Path) -> None:
    client = RecordingLLM()
    rollout = _run(tmp_path, client)
    assert client.calls, "client was never called"
    kw = client.calls[0]
    assert kw["temperature"] == 0.3
    assert kw["top_p"] == 0.9
    assert kw["top_k"] == 7
    assert kw["min_p"] == 0.05
    assert kw["max_tokens"] == 123
    assert kw["chat_template_kwargs"] == {"enable_thinking": False}
    assert kw["seed"] == derive_rollout_seed("t1", "c1", 0)

    assert rollout.error is None
    assert rollout.sampler == {"temperature": 0.3, "top_p": 0.9, "top_k": 7, "min_p": 0.05,
                               "max_tokens": 123, "enable_thinking": False,
                               "seed": kw["seed"], "provider": "vllm"}
    assert rollout.n_truncated == 1
    assert len(rollout.verify_output) == 2000


def test_seed_is_stable_per_cell(tmp_path: Path) -> None:
    a, b, c = RecordingLLM(), RecordingLLM(), RecordingLLM()
    _run(tmp_path, a, cond="c1", sub="a")
    _run(tmp_path, b, cond="c1", sub="b")
    _run(tmp_path, c, cond="c2", sub="c")
    assert a.calls[0]["seed"] == b.calls[0]["seed"]
    assert a.calls[0]["seed"] != c.calls[0]["seed"]
    assert derive_rollout_seed("t1", "c1", 0) == derive_rollout_seed("t1", "c1", 0)
    assert derive_rollout_seed("t1", "c1", 0) != derive_rollout_seed("t1", "c1", 1)
    assert 0 <= derive_rollout_seed("t1", "c1", 0) < 2**31 - 1


def test_sampler_recorded_on_error_path(tmp_path: Path) -> None:
    client = RecordingLLM(fail=True)
    rollout = _run(tmp_path, client)
    assert rollout.error is not None
    assert rollout.stopped_reason == "error"
    assert rollout.sampler["seed"] == derive_rollout_seed("t1", "c1", 0)
    assert rollout.sampler["top_k"] == 7
    assert rollout.sampler["enable_thinking"] is False
    assert rollout.verify_output == ""
