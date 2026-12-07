"""Loading, materialising and verifying the harness's tasks (python/go/rust).

There are two task sources: polyglot-style exercises (loaded here) and
OpenAI HumanEval (see `humaneval.py`). `load_tasks` picks between them.

The experiment only holds up if the verifier is trustworthy: the gold
solution must pass and the untouched stub must fail. `selfcheck` enforces
this. Without it, a "success" could come from a broken test rather than from
the agent's fix. For compiled languages this is extended into a 3x gold gate
(see `_selfcheck_compiled`) because a flaky or skip-masking verifier is far
more likely there than in pytest.

Language-specific process/verifier mechanics (what command to run, how to
parse a pass count, how to strip skip markers) live in `langs.py`. This
module is only about which files belong to a task and how a `Task` gets
judged pass/fail.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Iterable

from . import langs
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
    never guesses wrong when an exercise uses unusual file names. This is the
    Python-only resolver; go/rust always require config.json (see
    `_load_compiled_task`) because their layout (go.mod, Cargo.toml, nested
    src/tests dirs) does not fit a flat glob.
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


def _load_python_task(slug_dir: Path) -> Task | None:
    """Load one Python exercise. Unchanged behaviour: stub + test file, flat."""
    slug = slug_dir.name
    names = _resolve_names(slug_dir)
    if names is None:
        return None
    sol_rel, test_rel, example_rel = names
    example_path = slug_dir / example_rel
    if not example_path.is_file():
        example_path = slug_dir / ".meta" / "example.py"
    if not example_path.is_file():
        logger.info("%s: no example solution; skipping", slug)
        return None
    sol_path, test_path = slug_dir / sol_rel, slug_dir / test_rel
    if not sol_path.is_file() or not test_path.is_file():
        logger.warning("%s: missing stub or test file; skipping", slug)
        return None
    docs = slug_dir / ".docs"
    parts = [_read(docs / "instructions.md").strip()] if (docs / "instructions.md").is_file() else []
    if (docs / "instructions.append.md").is_file():
        parts.append(_read(docs / "instructions.append.md").strip())
    statement = "\n\n".join(parts)
    sol_name, test_name = Path(sol_rel).name, Path(test_rel).name
    files = {sol_name: _read(sol_path), test_name: _read(test_path)}
    # Rough 4-chars-per-token estimate. It is only used to stratify tasks by size.
    tokens = (len(statement) + sum(len(v) for v in files.values())) // 4
    return Task(
        id=slug,
        source="polyglot/python",
        statement=statement,
        files=files,
        test_path=test_name,
        solution_path=sol_name,
        gold_files={sol_name: _read(example_path)},
        tokens_estimate=tokens,
    )


def _load_compiled_task(slug_dir: Path, lang: str) -> Task | None:
    """Load one go/rust exercise.

    Unlike Python, the whole exercise directory (minus `.meta/`) is
    materialised, recursively, preserving relative paths — go.mod,
    cases_test.go, Cargo.toml, src/, tests/ all have to travel together for
    the toolchain to work. `.meta/config.json` is mandatory here (no glob
    fallback): it is the only authority for which file is the solution, the
    test, and the gold example.
    """
    slug = slug_dir.name
    cfg_path = slug_dir / ".meta" / "config.json"
    if not cfg_path.is_file():
        logger.warning("%s: missing .meta/config.json; skipping", slug)
        return None
    try:
        files_cfg = json.loads(_read(cfg_path)).get("files", {})
        sol_rel = files_cfg["solution"][0]
        test_rel = files_cfg["test"][0]
        example_rel = files_cfg["example"][0]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("%s: bad config.json (%s); skipping", slug, exc)
        return None

    example_path = slug_dir / example_rel
    if not example_path.is_file():
        logger.info("%s: no example solution; skipping", slug)
        return None

    # Materialise every file except anything under .meta/, recursively.
    files: dict[str, str] = {}
    for p in sorted(slug_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(slug_dir)
        if rel.parts and rel.parts[0] == ".meta":
            continue
        rel_str = PurePosixPath(rel.as_posix()).as_posix()
        try:
            files[rel_str] = _read(p)
        except (UnicodeDecodeError, OSError) as exc:
            logger.warning("%s: could not read %s as text (%s); skipping file", slug, rel_str, exc)
            continue

    sol_path_rel = PurePosixPath(sol_rel).as_posix()
    test_path_rel = PurePosixPath(test_rel).as_posix()
    if sol_path_rel not in files:
        logger.warning("%s: solution path %s not materialised; skipping", slug, sol_path_rel)
        return None

    # Apply skip-marker rewrites to what the agent sees, not only at verify
    # time, so the agent and the verifier always look at the same tests.
    profile = langs.get_profile(lang)
    files, rewrite_counts = langs.apply_skip_rewrites(files, profile)
    for rel_str in sorted(rewrite_counts):
        logger.info("%s: applied %d skip rewrite(s) to %s", slug, rewrite_counts[rel_str], rel_str)

    docs = slug_dir / ".docs"
    parts = [_read(docs / "instructions.md").strip()] if (docs / "instructions.md").is_file() else []
    if (docs / "instructions.append.md").is_file():
        parts.append(_read(docs / "instructions.append.md").strip())
    statement = "\n\n".join(parts)

    gold_content = _read(example_path)
    tokens = (len(statement) + sum(len(v) for v in files.values())) // 4

    return Task(
        id=slug,
        source=f"polyglot/{lang}",
        statement=statement,
        files=files,
        test_path=test_path_rel,
        solution_path=sol_path_rel,
        gold_files={sol_path_rel: gold_content},
        tokens_estimate=tokens,
        lang=lang,
    )


def load_polyglot(
    root: str | os.PathLike[str], lang: str = "python", ids: Iterable[str] | None = None
) -> list[Task]:
    """Load exercises in a fixed order (sorted by slug).

    The fixed order means the same task gets the same index on every run and
    machine, which seed-to-task pairing depends on. Exercises without a gold
    solution are skipped, because they cannot pass `selfcheck`.

    `lang="python"` keeps the original flat stub+test layout. `lang` in
    {"go", "rust"} materialises the full exercise directory (minus `.meta/`)
    and runs skip-marker rewrites on the test files at load time.
    """
    base = Path(root) / lang / "exercises" / "practice"
    if not base.is_dir():
        logger.warning("exercise directory not found: %s", base)
        return []
    if lang not in langs.SUPPORTED_LANGS:
        raise ValueError(f"unsupported language {lang!r}; supported: {', '.join(langs.SUPPORTED_LANGS)}")
    wanted = set(ids) if ids is not None else None
    tasks: list[Task] = []
    for slug_dir in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name):
        slug = slug_dir.name
        if wanted is not None and slug not in wanted:
            continue
        if lang == "python":
            task = _load_python_task(slug_dir)
        else:
            task = _load_compiled_task(slug_dir, lang)
        if task is not None:
            tasks.append(task)
    if wanted is not None:
        missing = wanted - {t.id for t in tasks}
        if missing:
            logger.warning("requested ids not loaded: %s", sorted(missing))
    tasks.sort(key=lambda t: t.id)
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
    attempt (edits or caches) carries over between rollouts. Works the same
    for python's flat layout and go/rust's nested layout, since `_write_files`
    creates parent directories as needed.
    """
    dest = Path(dest_dir)
    if clean:
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    _write_files(task.files, dest)


def verify(task: Task, workspace: str | os.PathLike[str], timeout: int | None = None) -> tuple[bool, str]:
    """Run the task's tests and judge pass/fail via the task's language profile.

    For Python this reproduces the historical behaviour exactly (pytest exit
    code decides, `task.test_path` is passed on the command line). For go/rust
    `test_path` is not passed — the verify command does not take a path — and
    `task.expected_tests` (set by `selfcheck`) is passed through so a run that
    passes fewer tests than the gold is judged a failure, not a success.
    """
    profile = langs.get_profile(task.lang)
    test_path = task.test_path if task.lang == "python" else None
    res = langs.run_verify(profile, workspace, test_path=test_path, timeout=timeout,
                           expected=task.expected_tests)
    msg = res["reason"] + "\n" + res["output"]
    return res["ok"], msg[-_TAIL_CHARS:]


def _selfcheck_python(task: Task, root: Path, timeout: int | None) -> dict:
    """Unchanged python selfcheck: gold must pass, pristine stub must fail."""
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
    reason = None
    if not gold_ok:
        logger.warning("%s: gold solution FAILED its tests:\n%s", task.id, gold_out[-1000:])
        reason = "gold solution failed its tests"
    if stub_ok:
        logger.warning("%s: pristine stub PASSED; the tests do not discriminate", task.id)
        reason = (reason + "; " if reason else "") + "pristine stub passed; the tests do not discriminate"
    return {
        "task_id": task.id,
        "gold_ok": gold_ok,
        "stub_ok": stub_ok,
        "valid": valid,
        "lang": task.lang,
        "gold_counts": None,
        "reason": reason,
        "excluded_reason": None if valid else reason,
    }


def _selfcheck_compiled(task: Task, root: Path, timeout: int | None) -> dict:
    """Go/rust selfcheck: the 3x gold gate.

    Writes the gold solution over the stub and runs the verifier three times,
    requiring all three to pass with the *same* parsed pass count
    (`gold_counts`). A flaky pass, or a pass count that drifts between runs
    (e.g. a test being nondeterministically skipped), invalidates the task
    just as surely as an outright failure — both look identical to a
    masked-skip harness bug if left unchecked.

    On the first successful gold run, `task.expected_tests` is pinned to the
    parsed count. Mutating the Task here is intentional: `verify()` reads
    `task.expected_tests` afterwards to fail any run (gold or agent) that
    passes fewer tests than the gold did.

    Finally, a fresh workspace with the pristine stub (post skip-rewrites)
    must fail, exactly as in the Python path.
    """
    profile = langs.get_profile(task.lang)
    gold_counts: list[int | None] = []
    gold_ok = True
    gold_reason: str | None = None

    for i in range(3):
        gold_dir = Path(tempfile.mkdtemp(prefix=f"{task.id}__gold{i}_", dir=root))
        try:
            materialize(task, gold_dir)
            _write_files(task.gold_files, gold_dir)
            res = langs.run_verify(profile, gold_dir, test_path=None, timeout=timeout)
        finally:
            shutil.rmtree(gold_dir, ignore_errors=True)
        gold_counts.append(res["passed"])
        if not res["ok"]:
            gold_ok = False
            gold_reason = f"gold run {i + 1}/3 failed: {res['reason']}"
            logger.warning(
                "%s: gold run %d/3 FAILED (%s); first 500 chars of output:\n%s",
                task.id, i + 1, res["reason"], (res["output"] or "")[:500],
            )
            break
        if task.expected_tests is None:
            task.expected_tests = res["passed"]

    if gold_ok and len(set(gold_counts)) != 1:
        gold_ok = False
        gold_reason = f"gold pass counts differ across runs: {gold_counts}"
        logger.warning("%s: gold pass counts differ across runs: %s", task.id, gold_counts)

    stub_dir = Path(tempfile.mkdtemp(prefix=f"{task.id}__stub_", dir=root))
    try:
        materialize(task, stub_dir)
        stub_res = langs.run_verify(profile, stub_dir, test_path=None, timeout=timeout)
    finally:
        shutil.rmtree(stub_dir, ignore_errors=True)
    stub_ok = stub_res["ok"]
    stub_reason: str | None = None
    if stub_ok:
        stub_reason = "pristine stub passed; the tests do not discriminate"
        logger.warning("%s: pristine stub PASSED; the tests do not discriminate", task.id)

    valid = gold_ok and not stub_ok
    task.invalid = not valid
    reason = gold_reason or stub_reason

    return {
        "task_id": task.id,
        "gold_ok": gold_ok,
        "stub_ok": stub_ok,
        "valid": valid,
        "lang": task.lang,
        "gold_counts": gold_counts,
        "reason": reason,
        "excluded_reason": None if valid else (reason or "invalid"),
    }


def selfcheck(
    tasks: Iterable[Task], workspace_root: str | os.PathLike[str], timeout: int | None = None
) -> list[dict]:
    """Check each verifier: the gold solution must PASS and the stub must FAIL.

    A task that fails either check cannot tell a correct fix from an
    incorrect one, so it is marked invalid (`task.invalid` is set) and should
    be left out of analysis. Python tasks use the original single-run check.
    Go/rust tasks go through the 3x gold gate (`_selfcheck_compiled`) because
    a flaky or skip-masking verifier is a real, measured risk there.

    Existing record keys (`task_id, gold_ok, stub_ok, valid`) are unchanged;
    `lang`, `gold_counts`, `reason`, `excluded_reason` are new fields on
    every record (including Python's, where `gold_counts` is always None).
    """
    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    by_lang: dict[str, list[bool]] = {}
    for task in tasks:
        if task.lang == "python":
            result = _selfcheck_python(task, root, timeout)
        else:
            result = _selfcheck_compiled(task, root, timeout)
        results.append(result)
        by_lang.setdefault(task.lang, []).append(result["valid"])
    n_valid = sum(r["valid"] for r in results)
    logger.info("selfcheck: %d/%d tasks valid", n_valid, len(results))
    for lang in sorted(by_lang):
        flags = by_lang[lang]
        logger.info("lang=%s: %d/%d valid", lang, sum(flags), len(flags))
    return results
