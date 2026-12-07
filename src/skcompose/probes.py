"""Behavioural probes computed from one agent trajectory.

Why this module exists: a skill document can fail in two different ways.
(a) The model ignored it: no plan, no test-first behaviour, it edited straight
away. (b) The model followed it and it still did not help. Success rate alone
cannot tell these apart, so a null result would mean nothing. The probes
measure *compliance* (did the behaviour the skill prescribes happen?)
separately from *outcome* (did the tests pass?). With both, a null result can
be read as "not adopted" or "adopted but ineffective".

Each probe is isolated: a failure yields ``None`` instead of raising. Every key
is always present in the result, so downstream analysis never has to guess
whether a missing column means "false" or "not computed".
"""

from __future__ import annotations

import difflib
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

PROBE_KEYS: tuple[str, ...] = (
    "made_plan",
    "edited_test_file",
    "n_actions",
    "n_bash_errors",
    "first_test_turn",
    "ran_tests_before_submit",
    "first_source_edit_turn",
    "test_first_delta",
    "read_files_before_edit",
    "diff_stats",
)

_NUMBERED_RE = re.compile(r"^\s*\d+[.)]", re.MULTILINE)
_PLAN_RE = re.compile(r"\bplan\b", re.IGNORECASE)
_ACTION_OPEN_RE = re.compile(r"<action>", re.IGNORECASE)
_RC_RE = re.compile(r"rc=(-?\d+)")
_TEST_RE = re.compile(r"\b(?:pytest|unittest)\b")
_READ_RE = re.compile(r"(?:^|[\s;&|(])(?:cat|head|grep)\b|\bsed\s+-n\b")
# Redirections that do not write files. Removing them keeps e.g.
# `cat sol.py 2>&1` from counting as an edit of the solution.
_BENIGN_REDIRECT_RE = re.compile(r"\d?>&\d|\d?>\s*/dev/null")
# Shell write syntax plus Python-level writes (`python -c "open(..).write(..)"`,
# `Path(..).write_text(..)`), which work without any shell redirection.
_WRITE_TOKENS: tuple[str, ...] = (
    ">>", ">", "tee", "cat >", "python - <<", "sed -i", ".write(", "write_text(",
)


def _payload_turns(trajectory: list[dict]) -> list[dict]:
    """Assistant turns that carried a bash payload, i.e. real actions."""
    return [
        t for t in trajectory
        if t.get("role") == "assistant" and t.get("action_payload")
    ]


def _made_plan(trajectory: list[dict]) -> bool:
    """Planning counts only if it appears before the first action.

    A plan written after acting is a rationalisation, not the behaviour a
    skill prescribes.
    """
    for t in trajectory:
        if t.get("role") != "assistant":
            continue
        content = t.get("content") or ""
        pre = _ACTION_OPEN_RE.split(content, maxsplit=1)[0]
        return bool(_NUMBERED_RE.search(pre) or _PLAN_RE.search(pre))
    return False


def _is_source_edit(payload: str, solution_path: str) -> bool:
    if solution_path not in payload:
        return False
    cleaned = _BENIGN_REDIRECT_RE.sub(" ", payload)
    return any(tok in cleaned for tok in _WRITE_TOKENS)


def _first_turn(turns: list[dict], pred: Callable[[str], bool]) -> int | None:
    for t in turns:
        if pred(t["action_payload"]):
            return int(t["turn"])
    return None


def _n_bash_errors(turns: list[dict]) -> int:
    n = 0
    for t in turns:
        m = _RC_RE.search(t.get("observation") or "")
        if m and int(m.group(1)) != 0:
            n += 1
    return n


def _ran_tests_before_submit(trajectory: list[dict], first_test: int | None) -> bool:
    """True if a test ran, and it ran before the submit (when there was one)."""
    if first_test is None:
        return False
    submits = [int(t["turn"]) for t in trajectory
               if t.get("role") == "assistant" and t.get("action_kind") == "submit"]
    return not submits or first_test < submits[0]


def _read_before_edit(turns: list[dict], edit_turn: int | None) -> int:
    return sum(
        1 for t in turns
        if (edit_turn is None or int(t["turn"]) < edit_turn)
        and _READ_RE.search(t["action_payload"])
    )


def _diff_stats(files: dict[str, str], workspace: str | os.PathLike[str]) -> dict[str, Any]:
    """Line-level churn against the pristine files.

    Comment density shows whether a skill that asks for explanation ends up in
    the code itself or only in the chat.
    """
    added = deleted = comment_added = 0
    root = Path(workspace)
    for rel, original in files.items():
        path = root / rel
        if not path.is_file():
            continue  # missing file: treated as an empty diff
        new = path.read_text(encoding="utf-8", errors="replace")
        a, b = original.splitlines(), new.splitlines()
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("replace", "delete"):
                deleted += i2 - i1
            if op in ("replace", "insert"):
                added += j2 - j1
                comment_added += sum(1 for ln in b[j1:j2] if ln.lstrip().startswith("#"))
    return {
        "added": added,
        "deleted": deleted,
        "comment_density": comment_added / max(added, 1),
    }


def compute(
    task: Any,
    trajectory: list[dict],
    workspace: str | os.PathLike[str] | None = None,
    extra_probes: dict[str, Callable[[list, str | None], Any]] | None = None,
) -> dict[str, Any]:
    """Compute all probes for one rollout. Never raises; failed probes are ``None``.

    ``edited_test_file`` requires a write to ``task.test_path``: running the
    tests (e.g. ``pytest sol_test.py``) merely mentions the file and is not an edit.
    """
    out: dict[str, Any] = {k: None for k in PROBE_KEYS}
    ws = str(workspace) if workspace is not None else None

    def safe(name: str, fn: Callable[[], Any]) -> None:
        try:
            out[name] = fn()
        except Exception:
            logger.warning("probe %s failed", name, exc_info=True)
            out[name] = None

    try:
        turns = _payload_turns(trajectory or [])
    except Exception:
        logger.warning("could not index trajectory", exc_info=True)
        turns = []

    safe("made_plan", lambda: _made_plan(trajectory or []))
    # Naming the test file is not enough (running pytest on it is not editing it);
    # the payload must also contain a write token.
    safe("edited_test_file",
         lambda: any(_is_source_edit(t["action_payload"], task.test_path) for t in turns))
    safe("n_actions", lambda: len(turns))
    safe("n_bash_errors", lambda: _n_bash_errors(turns))
    safe("first_test_turn",
         lambda: _first_turn(turns, lambda p: bool(_TEST_RE.search(p))))
    safe("ran_tests_before_submit",
         lambda: _ran_tests_before_submit(trajectory or [], out["first_test_turn"]))
    safe("first_source_edit_turn",
         lambda: _first_turn(turns, lambda p: _is_source_edit(p, task.solution_path)))
    safe("test_first_delta",
         lambda: None if out["first_source_edit_turn"] is None or out["first_test_turn"] is None
         else out["first_source_edit_turn"] - out["first_test_turn"])
    safe("read_files_before_edit",
         lambda: _read_before_edit(turns, out["first_source_edit_turn"]))
    if ws is not None:
        safe("diff_stats", lambda: _diff_stats(task.files, ws))

    for name, fn in (extra_probes or {}).items():
        safe(name, lambda fn=fn: fn(trajectory, ws))
    return out
