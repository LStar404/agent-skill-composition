"""Protocol fixes: the one-shot no-op submit guard and the preamble's content rules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from skcompose import agent as agent_mod
from skcompose.agent import SUBMIT_REJECTED, AgentRunner
from skcompose.prompts import SYSTEM_PREAMBLE, build_system_prompt

STUB = "def encode(plain_text, a, b):\n    pass\n"
SOLVED = "def encode(plain_text, a, b):\n    return plain_text\n"


class FakeClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, messages, **kwargs):
        self.calls.append(list(messages))
        text = self.replies.pop(0) if self.replies else "<action>submit</action>"
        return text, {"prompt_tokens": 1, "completion_tokens": 1}


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        max_turns=10, bash_timeout=5, max_observation_chars=4000,
        token_cap=10**9, verify_timeout=5,
        sampling_params=lambda: {"temperature": 0.7, "top_p": 0.8},
        extra_body=lambda: {"chat_template_kwargs": {"enable_thinking": False}},
    )


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        id="affine-cipher", statement="Implement encode.",
        test_path="affine_cipher_test.py", solution_path="affine_cipher.py",
        files={"affine_cipher.py": STUB,
               "affine_cipher_test.py": "from affine_cipher import encode\n"},
    )


@pytest.fixture
def patched(monkeypatch):
    """Replace the filesystem/sandbox/grading seams with in-process fakes."""

    def materialize(task, workspace):
        ws = Path(workspace)
        ws.mkdir(parents=True, exist_ok=True)
        for rel, content in task.files.items():
            (ws / rel).write_text(content, encoding="utf-8", newline="\n")

    def run_bash(cmd, cwd, timeout):
        if "WRITE" in cmd:
            (Path(cwd) / "affine_cipher.py").write_text(SOLVED, encoding="utf-8", newline="\n")
        return {"rc": 0, "stdout": "ok", "stderr": ""}

    monkeypatch.setattr(agent_mod.tasks, "materialize", materialize)
    monkeypatch.setattr(agent_mod.tasks, "verify", lambda task, ws, timeout: (False, "x"))
    monkeypatch.setattr(agent_mod.probes, "compute", lambda task, traj, workspace=None: {})
    monkeypatch.setattr(agent_mod.sandbox, "run_bash", run_bash)
    monkeypatch.setattr(agent_mod, "_write_files", lambda files, ws: None)


def _run(tmp_path: Path, replies: list[str]):
    client = FakeClient(replies)
    runner = AgentRunner(client, _config(), "fake-model")
    condition = SimpleNamespace(name="c_empty", injected_tokens=0)
    rollout = runner.run(_task(), condition, 0, tmp_path / "ws", "run0", "",
                         tmp_path / "traj")
    assert getattr(rollout, "error", None) is None, rollout.error
    traj_path = Path(rollout.trajectory_path)
    traj = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines()]
    kinds = [r["action_kind"] for r in traj if r["role"] == "assistant"]
    return rollout, traj, kinds, client


def test_first_action_submit_rejected_then_later_submit_ends(patched, tmp_path):
    rollout, traj, kinds, client = _run(tmp_path, [
        "Here is my code: def encode(...) <action>submit</action>",
        "<action>echo WRITE</action>",
        "<action>submit</action>",
    ])
    assert kinds == ["submit_rejected", "bash", "submit"]
    assert rollout.stopped_reason == "submit"
    assert rollout.turns == 3
    assert rollout.probes["submit_rejected"] == 1
    # The rejection was fed back to the model as the next user message.
    assert client.calls[1][-1] == {"role": "user", "content": SUBMIT_REJECTED}


def test_rejected_when_unchanged_even_after_bash(patched, tmp_path):
    rollout, traj, kinds, _ = _run(tmp_path, [
        "<action>ls</action>",
        "<action>submit</action>",
        "<action>echo WRITE</action>",
        "<action>submit</action>",
    ])
    assert kinds == ["bash", "submit_rejected", "bash", "submit"]
    assert rollout.stopped_reason == "submit"
    assert rollout.probes["submit_rejected"] == 1


def test_guard_fires_at_most_once(patched, tmp_path):
    rollout, traj, kinds, _ = _run(tmp_path, [
        "<action>submit</action>",
        "<action>submit</action>",
    ])
    assert kinds == ["submit_rejected", "submit"]
    assert rollout.stopped_reason == "submit"
    assert rollout.turns == 2
    assert rollout.probes["submit_rejected"] == 1


def test_rejection_recorded_in_trajectory(patched, tmp_path):
    _, traj, _, _ = _run(tmp_path, ["<action>submit</action>", "<action>submit</action>"])
    rejected = [r for r in traj if r["action_kind"] == "submit_rejected"]
    assert len(rejected) == 1
    assert rejected[0]["observation"] == SUBMIT_REJECTED
    assert rejected[0]["role"] == "assistant"


def test_genuine_submit_not_rejected(patched, tmp_path):
    rollout, _, kinds, _ = _run(tmp_path, [
        "<action>echo WRITE</action>",
        "<action>submit</action>",
    ])
    assert kinds == ["bash", "submit"]
    assert rollout.stopped_reason == "submit"
    assert rollout.probes["submit_rejected"] == 0


def test_preamble_states_grading_facts():
    p = SYSTEM_PREAMBLE
    assert "Only the files on disk are graded." in p
    assert "ends the episode" in p and "immediately" in p
    assert "never saved and never executed" in p
    assert "The provided stub does not pass the tests." in p
    assert "keep those names and their signatures" in p
    assert "Submitting without changing the workspace can only score zero." in p
    assert build_system_prompt("") == SYSTEM_PREAMBLE


def test_preamble_contains_no_strategy_advice():
    low = SYSTEM_PREAMBLE.lower()
    # "first" and "test(s)" adjacent, in either order.
    assert not re.search(r"\bfirst\W+tests?\b", low)
    assert not re.search(r"\btests?\W+first\b", low)
    for phrase in ("write the test", "run the tests before", "run the test before",
                   "run pytest before", "read the test", "plan before", "before coding",
                   "before submitting", "step by step", "you should", "make sure to"):
        assert phrase not in low, phrase
