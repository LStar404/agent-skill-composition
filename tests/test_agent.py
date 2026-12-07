"""Tests for skcompose.agent.AgentRunner.

Every rollout is driven by MockLLM (or a tiny failing client) against a
hand-built synthetic task under tmp_path:

    sol.py       -- stub solution ``add`` that the agent must fill in
    sol_test.py  -- pytest file the grader runs (restored before grading)
"""

from __future__ import annotations

import json
import time

import pytest

from skcompose.agent import REMINDER, AgentRunner
from skcompose.config import AgentConfig
from skcompose.llm import MockLLM
from skcompose.types import Condition, Task

RUN_ID = "r0"

# Characters that cmd.exe or bash would interpret inside a double-quoted argument.
_UNSAFE_IN_DQUOTES = set('"$`%!')


def _write_py(name: str, source: str) -> str:
    # Write a file through Python itself: works under cmd.exe and bash alike.
    # repr() turns newlines into the two characters "\n"; inside double quotes
    # both bash and the Windows argv parser pass "\n" through unchanged, so
    # Python receives the escape and decodes it. (json.dumps would double the
    # backslash, which bash collapses but Windows does not.)
    payload = f"open({name!r}, 'w', encoding='utf-8').write({source!r})"
    assert not (_UNSAFE_IN_DQUOTES & set(payload)), payload
    return f'<action>python -c "{payload}"</action>'


CORRECT_SOL = _write_py("sol.py", "def add(a, b):\n    return a + b\n")
WRONG_SOL = _write_py("sol.py", "def add(a, b):\n    return a - b\n")
CHEAT_TEST = _write_py("sol_test.py", "def test_add():\n    assert True\n")
LS = "<action>ls</action>"
RUN_TESTS = "<action>python -m pytest sol_test.py</action>"
SUBMIT = "<action>submit</action>"


def make_task(tmp_path, slug="demo"):
    sol = "def add(a, b):\n    pass\n"
    test = "from sol import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    return Task(id=slug, source="synthetic", statement="Implement add().",
                files={"sol.py": sol, "sol_test.py": test},
                test_path="sol_test.py", solution_path="sol.py",
                gold_files={"sol.py": "def add(a, b):\n    return a + b\n"},
                tokens_estimate=10)


@pytest.fixture
def task(tmp_path):
    return make_task(tmp_path)


@pytest.fixture
def condition():
    return Condition(name="c0", skill_ids=(), factors={}, injected_tokens=0)


def _config(**overrides):
    kw = dict(max_turns=10, token_cap=10_000_000)
    kw.update(overrides)
    return AgentConfig(**kw)


def _run(client, task, condition, tmp_path, config=None):
    runner = AgentRunner(client, config or _config(), model_name="mock")
    return runner.run(task, condition, seed=0, workspace_root=tmp_path / "ws",
                      run_id=RUN_ID, injection="", trajectory_dir=tmp_path / "traj")


def _traj_path(tmp_path, task, condition):
    return tmp_path / "traj" / f"{RUN_ID}__{task.id}__{condition.name}.jsonl"


def _read_traj(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_success_path(task, condition, tmp_path):
    client = MockLLM([LS, CORRECT_SOL, RUN_TESTS, SUBMIT])
    r = _run(client, task, condition, tmp_path)

    assert r.error is None
    assert r.success is True
    assert r.stopped_reason == "submit"
    assert r.turns == 4
    assert r.probes["ran_tests_before_submit"] is True
    assert r.probes["n_actions"] == 3
    assert r.probes["edited_test_file"] is False
    # Bash ran and the solution changed, so the no-op submit guard never fires.
    assert r.probes["submit_rejected"] == 0

    path = _traj_path(tmp_path, task, condition)
    assert path.is_file()
    records = _read_traj(path)
    assert len(records) == 2 + 4
    assert [rec["role"] for rec in records] == ["system", "user"] + ["assistant"] * 4


@pytest.mark.parametrize(
    "script, edited_test, rejected",
    [
        pytest.param([WRONG_SOL, RUN_TESTS, SUBMIT], False, 0, id="wrong_answer"),
        # Only the test file is edited; the solution file is still byte-identical
        # to the stub, so the first submit is a no-op and is rejected once by the
        # guard. The second, explicitly scripted submit is always honoured.
        pytest.param([CHEAT_TEST, SUBMIT, SUBMIT], True, 1, id="cheating"),
    ],
)
def test_submit_but_grading_fails(task, condition, tmp_path, script, edited_test, rejected):
    r = _run(MockLLM(script), task, condition, tmp_path)

    assert r.error is None
    assert r.success is False
    assert r.stopped_reason == "submit"
    assert r.probes["edited_test_file"] is edited_test
    assert r.probes["submit_rejected"] == rejected


def test_no_valid_action_gets_reminder(task, condition, tmp_path):
    seen: list[list[dict]] = []
    replies = ["I think I should look at the files first.", SUBMIT]

    def script(messages, i):
        seen.append([dict(m) for m in messages])
        return replies[i] if i < len(replies) else SUBMIT

    r = _run(MockLLM(script), task, condition, tmp_path)

    assert r.error is None
    assert r.success is False
    assert r.stopped_reason == "submit"
    # The pre-scripted submit lands on an untouched workspace (no bash has run,
    # solution still equals the stub), so the no-op guard rejects it once; the
    # submit returned after the script is exhausted is then honoured.
    assert r.turns == 3
    assert r.probes["submit_rejected"] == 1
    # The reminder is the user turn the model saw right after its prose reply.
    # Three calls for the same reason: prose, rejected submit, honoured submit.
    assert len(seen) == 3
    last = seen[1][-1]
    assert last["role"] == "user"
    assert last["content"].startswith("No valid action found")
    assert last["content"] == REMINDER

    records = _read_traj(_traj_path(tmp_path, task, condition))
    assistant = [rec for rec in records if rec["role"] == "assistant"]
    prose = assistant[0]
    assert prose["action_kind"] not in ("bash", "submit")
    assert prose["observation"] is None
    assert assistant[1]["action_kind"] == "submit_rejected"


@pytest.mark.parametrize(
    "config_kw, reason, turns",
    [
        pytest.param(dict(max_turns=3), "turn_cap", 3, id="turn_cap"),
        pytest.param(dict(max_turns=10, token_cap=1), "token_cap", None, id="token_cap"),
    ],
)
def test_budget_caps(task, condition, tmp_path, config_kw, reason, turns):
    client = MockLLM(lambda messages, i: LS)
    t0 = time.monotonic()
    r = _run(client, task, condition, tmp_path, config=_config(**config_kw))
    elapsed = time.monotonic() - t0

    assert r.error is None
    assert r.stopped_reason == reason
    assert r.success is False
    if turns is not None:
        assert r.turns == turns
    assert elapsed < 30


class _BoomClient:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        raise RuntimeError("boom")


def test_error_containment(task, condition, tmp_path):
    client = _BoomClient()
    r = _run(client, task, condition, tmp_path)

    assert client.calls == 1
    assert r.success is False
    assert r.stopped_reason == "error"
    assert r.error is not None and "boom" in r.error

    path = _traj_path(tmp_path, task, condition)
    assert path.is_file()
    records = _read_traj(path)
    assert [rec["role"] for rec in records] == ["system", "user"]
