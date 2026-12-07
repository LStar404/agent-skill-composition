"""Loading, materialising and verifying the harness's Python tasks.

There are two task sources: polyglot-style exercises (loaded here) and
OpenAI HumanEval (see `humaneval.py`). `load_tasks` picks between them.

The experiment only holds up if the verifier is trustworthy: the gold
solution must pass and the untouched stub must fail. `selfcheck` enforces
this. Without it, a "success" could come from a broken test rather than from
the agent's fix.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from .types import Task

logger = logging.getLogger(__name__)

_TAIL_CHARS = 4000

SUPPORTED_SOURCES: tuple[str, ...] = ("polyglot", "humaneval")


def _read(path: Path) -> str:
    # Use explicit UTF-8 so Windows and Ubuntu read identical bytes.
    return path.read_text(encoding="utf-8")


def _write_files(files: dict[str, str], dest: Path) -> None:
    """Write files under `dest`, keeping content byte-exact (newline='')."""
    root = dest.resolve()
    for rel, content in files.items():
        target = (dest / rel).resolve()
        if root != target and root not in target.parents:
            raise ValueError(f"refusing to write outside workspace: {rel!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)


def _resolve_names(slug_dir: Path) -> tuple[str, str, str] | None:
    """Return (solution, test, example) paths relative to the exercise dir.

    config.json is the authority. Globbing is only a fallback, so the harness
    never guesses wrong when an exercise uses unusual file names.
    """
    cfg_path = slug_dir / ".meta" / "config.json"
    example = ".meta/example.py"
    if cfg_path.is_file():
        try:
            files = json.loads(_read(cfg_path)).get("files", {})
            sol, test = files["solution"][0], files["test"][0]
            example = (files.get("example") or [example])[0]
            return sol, test, example
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("%s: bad config.json (%s); falling back to glob", slug_dir.name, exc)
    tests = sorted(p.name for p in slug_dir.glob("*_test.py"))
    stubs = sorted(p.name for p in slug_dir.glob("*.py") if p.name not in tests)
    if len(tests) != 1 or len(stubs) != 1:
        logger.warning("%s: ambiguous files tests=%s stubs=%s; skipping", slug_dir.name, tests, stubs)
        return None
    return stubs[0], tests[0], example


def load_polyglot(
    root: str | os.PathLike[str], lang: str = "python", ids: Iterable[str] | None = None
) -> list[Task]:
    """Load exercises in a fixed order (sorted by slug).

    The fixed order means the same task gets the same index on every run and
    machine, which seed-to-task pairing depends on. Exercises without a gold
    solution are skipped, because they cannot pass `selfcheck`.
    """
    base = Path(root) / lang / "exercises" / "practice"
    if not base.is_dir():
        logger.warning("exercise directory not found: %s", base)
        return []
    wanted = set(ids) if ids is not None else None
    tasks: list[Task] = []
    for slug_dir in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name):
        slug = slug_dir.name
        if wanted is not None and slug not in wanted:
            continue
        names = _resolve_names(slug_dir)
        if names is None:
            continue
        sol_rel, test_rel, example_rel = names
        example_path = slug_dir / example_rel
        if not example_path.is_file():
            example_path = slug_dir / ".meta" / "example.py"
        if not example_path.is_file():
            logger.info("%s: no example solution; skipping", slug)
            continue
        sol_path, test_path = slug_dir / sol_rel, slug_dir / test_rel
        if not sol_path.is_file() or not test_path.is_file():
            logger.warning("%s: missing stub or test file; skipping", slug)
            continue
        docs = slug_dir / ".docs"
        parts = [_read(docs / "instructions.md").strip()] if (docs / "instructions.md").is_file() else []
        if (docs / "instructions.append.md").is_file():
            parts.append(_read(docs / "instructions.append.md").strip())
        statement = "\n\n".join(parts)
        sol_name, test_name = Path(sol_rel).name, Path(test_rel).name
        files = {sol_name: _read(sol_path), test_name: _read(test_path)}
        # Rough 4-chars-per-token estimate. It is only used to stratify tasks by size.
        tokens = (len(statement) + sum(len(v) for v in files.values())) // 4
        tasks.append(
            Task(
                id=slug,
                source=f"polyglot/{lang}",
                statement=statement,
                files=files,
                test_path=test_name,
                solution_path=sol_name,
                gold_files={sol_name: _read(example_path)},
                tokens_estimate=tokens,
            )
        )
    if wanted is not None:
        missing = wanted - {t.id for t in tasks}
        if missing:
            logger.warning("requested ids not loaded: %s", sorted(missing))
    logger.info("loaded %d tasks from %s", len(tasks), base)
    return tasks


def load_tasks(
    source: str,
    root: str | os.PathLike[str],
    ids: Iterable[str] | None = None,
    lang: str = "python",
) -> list[Task]:
    """Load tasks from a named source. Every source returns the same `Task` record.

    Having one entry point lets runners pool sources (to raise statistical
    power) without special-casing each one. `lang` applies only to polyglot.
    HumanEval is Python-only. `humaneval` is imported lazily so the module
    graph has no cycles and stays cheap for polyglot-only runs.
    """
    if source == "polyglot":
        return load_polyglot(root, lang=lang, ids=ids)
    if source == "humaneval":
        from . import humaneval

        return humaneval.load_humaneval(root, ids=ids)
    raise ValueError(f"unknown task source {source!r}; supported: {', '.join(SUPPORTED_SOURCES)}")


def materialize(task: Task, dest_dir: str | os.PathLike[str], clean: bool = True) -> None:
    """Write the agent-visible files into a fresh workspace.

    The workspace is wiped first by default, so nothing from an earlier
    attempt (edits or caches) carries over between rollouts.
    """
    dest = Path(dest_dir)
    if clean:
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    _write_files(task.files, dest)


def _tail(text: str | bytes | None) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-_TAIL_CHARS:]


def verify(task: Task, workspace: str | os.PathLike[str], timeout: int = 120) -> tuple[bool, str]:
    """Run the task's tests. Success means pytest exited with code 0.

    Only the exit code decides success, so the agent's own output cannot fake
    a pass. Any other code counts as failure, including 5 (no tests
    collected), as does a timeout.
    """
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", task.test_path]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.run(
            cmd, cwd=str(workspace), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired as exc:  # subprocess.run kills the child before raising
        msg = f"TIMEOUT: pytest exceeded {timeout}s\n" + _tail(exc.output)
        logger.warning("%s: verify timed out after %ss", task.id, timeout)
        return False, msg[-_TAIL_CHARS:]
    except OSError as exc:
        logger.error("%s: could not launch pytest: %s", task.id, exc)
        return False, f"ERROR: could not run pytest: {exc}"
    return proc.returncode == 0, _tail(proc.stdout)


def selfcheck(
    tasks: Iterable[Task], workspace_root: str | os.PathLike[str], timeout: int = 120
) -> list[dict]:
    """Check each verifier: the gold solution must PASS and the stub must FAIL.

    A task that fails either check cannot tell a correct fix from an
    incorrect one, so it is marked invalid (and `task.invalid` is set) and
    should be left out of analysis.
    """
    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for task in tasks:
        gold_dir = Path(tempfile.mkdtemp(prefix=f"{task.id}__gold_", dir=root))
        stub_dir = Path(tempfile.mkdtemp(prefix=f"{task.id}__stub_", dir=root))
        try:
            materialize(task, gold_dir)
            _write_files(task.gold_files, gold_dir)
            gold_ok, gold_out = verify(task, gold_dir, timeout)
            materialize(task, stub_dir)
            stub_ok, stub_out = verify(task, stub_dir, timeout)
        finally:
            shutil.rmtree(gold_dir, ignore_errors=True)
            shutil.rmtree(stub_dir, ignore_errors=True)
        valid = gold_ok and not stub_ok
        task.invalid = not valid
        if not gold_ok:
            logger.warning("%s: gold solution FAILED its tests:\n%s", task.id, gold_out[-1000:])
        if stub_ok:
            logger.warning("%s: pristine stub PASSED; the tests do not discriminate", task.id)
        results.append({"task_id": task.id, "gold_ok": gold_ok, "stub_ok": stub_ok, "valid": valid})
    n_valid = sum(r["valid"] for r in results)
    logger.info("selfcheck: %d/%d tasks valid", n_valid, len(results))
    return results
