"""Loading OpenAI HumanEval as a second task source for the harness.

Why this module exists: the task pool limits statistical power. The
polyglot Python track gives only 33 valid exercises, about 5-9x too few to
detect the skill-composition effects we care about. HumanEval adds 164
Python tasks and needs no extra toolchain, so it reuses the same verifier
(pytest in the workspace) and the same `Task` record.

HumanEval tasks are function completions. The model gets a signature plus
docstring (`prompt`) and must write the body. Correctness is decided by a
hidden `check(candidate)` function full of asserts. Upstream, HumanEval's own
harness calls `check(entry_point)` from outside the module. Our verifier
instead runs pytest inside the agent workspace and only trusts pytest's exit
code. So the call has to be written out as a real pytest test function. That
is why this module *generates* a `<entry_point>_test.py` per task: the
record's `test` text is copied verbatim (so `check` keeps its exact asserts),
followed by a `def test_humaneval()` that calls it.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

from .types import Task

logger = logging.getLogger(__name__)

SELFCHECK_NOTE = """\
HumanEval tasks are function completions. The agent sees a stub (signature +
docstring) and must write the body. Correctness is judged by the record's
hidden `check(candidate)` asserts. Unlike the polyglot loader, whose test files
come from upstream as-is, the pytest file for each HumanEval task is GENERATED
by this harness (the record's `test` text plus a wrapper that calls
`check(<entry_point>)`). A bug in that generation, such as a bad import, a test
pytest cannot collect, or a wrapper that never calls `check`, would not show up
as an error. It would quietly give every agent the same wrong verdict. The
verifier self-check (gold solution = prompt + canonical_solution must PASS, the
pristine stub must FAIL) is therefore the ONLY thing between us and a silently
broken verifier for this source. Run `tasks.selfcheck` on HumanEval tasks
before any analysis and drop every task it marks invalid.
"""

_REQUIRED_KEYS: tuple[str, ...] = ("task_id", "prompt", "canonical_solution", "test", "entry_point")
_DEFAULT_RELPATHS: tuple[str, ...] = ("data/HumanEval.jsonl.gz", "HumanEval.jsonl.gz")


def _resolve_path(path: str | os.PathLike[str]) -> Path | None:
    """Accept either the .jsonl(.gz) file itself or the human-eval repo root.

    The dispatcher passes a single `root` for every source, so a directory is
    allowed here and searched for the dataset at its usual location.
    """
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        for rel in _DEFAULT_RELPATHS:
            cand = p / rel
            if cand.is_file():
                return cand
    return None


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects one line at a time. Bad lines are logged and skipped."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("%s:%d: invalid JSON (%s); skipping", path.name, lineno, exc)
                continue
            if not isinstance(rec, dict):
                logger.warning("%s:%d: record is not an object; skipping", path.name, lineno)
                continue
            yield rec


def _make_id(task_id: str) -> str | None:
    """'HumanEval/12' -> 'he12'. Returns None if the id does not have that shape."""
    parts = task_id.split("/")
    if len(parts) != 2 or not parts[1]:
        return None
    return "he" + parts[1]


def _sort_key(task_id: str) -> tuple[int, int, str]:
    """Sort numerically (he2 before he10) so the order is the same on every run and machine."""
    suffix = task_id[2:]
    return (0, int(suffix), "") if suffix.isdigit() else (1, 0, suffix)


def generate_test_file(entry_point: str, test: str) -> str:
    """Turn a HumanEval `test` body into a pytest-collectable module.

    The record's `test` text is kept verbatim. Only an import line is added
    before it and a test function that calls `check` after it.
    """
    body = test if test.endswith("\n") else test + "\n"
    return (
        "# Generated from the HumanEval record; do not edit.\n"
        f"from {entry_point} import {entry_point}\n"
        f"{body}"
        "\n\n"
        "def test_humaneval() -> None:\n"
        f"    check({entry_point})\n"
    )


def load_humaneval(path: str | os.PathLike[str], ids: Iterable[str] | None = None) -> list[Task]:
    """Load HumanEval records as `Task`s in a fixed order (by numeric index).

    Each task's workspace holds the stub `<entry_point>.py` (the prompt) and
    a generated `<entry_point>_test.py`. `gold_files` holds prompt +
    canonical_solution. Like the polyglot loader, it is used only by the
    verifier self-check and is never written into an agent workspace. Records
    missing a required key are skipped. Duplicate entry points are dropped
    (first one by index wins), because two tasks writing the same module name
    would be confusing.
    """
    resolved = _resolve_path(path)
    if resolved is None:
        logger.warning("HumanEval data not found at %s", path)
        return []
    wanted = set(ids) if ids is not None else None

    candidates: list[tuple[str, dict[str, Any]]] = []
    for rec in _iter_records(resolved):
        missing = [k for k in _REQUIRED_KEYS if not isinstance(rec.get(k), str)]
        if missing:
            logger.warning(
                "HumanEval record %r missing/invalid keys %s; skipping", rec.get("task_id"), missing
            )
            continue
        tid = _make_id(rec["task_id"])
        if tid is None:
            logger.warning("unexpected task_id %r; skipping", rec["task_id"])
            continue
        if not rec["entry_point"].isidentifier():
            logger.warning("%s: entry_point %r is not an identifier; skipping", tid, rec["entry_point"])
            continue
        candidates.append((tid, rec))
    candidates.sort(key=lambda c: _sort_key(c[0]))

    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    seen_ids: set[str] = set()
    seen_eps: dict[str, str] = {}
    tasks: list[Task] = []
    for tid, rec in candidates:
        ep: str = rec["entry_point"]
        if tid in seen_ids:
            logger.warning("duplicate task id %s; keeping the first", tid)
            continue
        if ep in seen_eps:
            logger.warning("%s: entry_point %r collides with %s; skipping", tid, ep, seen_eps[ep])
            continue
        seen_ids.add(tid)
        seen_eps[ep] = tid
        if wanted is not None and tid not in wanted:
            continue
        if ep in stdlib:
            # The workspace is first on sys.path, so this module would shadow the stdlib one.
            logger.warning("%s: entry_point %r shadows a stdlib module", tid, ep)
        prompt: str = rec["prompt"]
        test: str = rec["test"]
        sol_name, test_name = f"{ep}.py", f"{ep}_test.py"
        tasks.append(
            Task(
                id=tid,
                source=f"humaneval/{ep}",
                statement=prompt,
                files={sol_name: prompt, test_name: generate_test_file(ep, test)},
                test_path=test_name,
                solution_path=sol_name,
                gold_files={sol_name: prompt + rec["canonical_solution"]},
                # Same rough 4-chars-per-token estimate as polyglot; only used for stratification.
                tokens_estimate=(len(prompt) + len(test)) // 4,
            )
        )
    if wanted is not None:
        missing_ids = wanted - {t.id for t in tasks}
        if missing_ids:
            logger.warning("requested ids not loaded: %s", sorted(missing_ids))
    logger.info("loaded %d HumanEval tasks from %s", len(tasks), resolved)
    return tasks
