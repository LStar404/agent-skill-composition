"""Per-language verifier profiles for polyglot exercises (python, go, rust).

Research rationale: a verifier that reports exit 0 while skipping tests is
worse than having no verifier. It turns "the agent fixed nothing" into a
recorded success and quietly corrupts every downstream statistic. Each
profile below encodes behaviour we measured, not behaviour we assumed:

* **Go works offline.** With `.meta/example.go` written over the stub,
  `GOPROXY=off GOTOOLCHAIN=local go test -count=1 ./...` printed
  `ok alphametics 1.091s` and exited 0. Go's summary has no reliable pass
  count, so the exit code decides success and `parse_pass_count("go", ...)`
  returns None.
* **Rust silently under-tests.** In `accumulate`, 11 of 12 tests carry
  `#[ignore]`. With the gold solution, plain `cargo test --offline --tests`
  printed `1 passed; 0 failed; 11 ignored` and *exited 0*. With
  `-- --include-ignored` it printed `12 passed; 0 failed`. So the Rust
  verifier (a) passes `--include-ignored`, (b) also strips `#[ignore]` from
  the test sources, and (c) requires a parsed pass count. A Rust run that
  exits 0 with no parsed count is a FAILURE, because that is what masked
  skips look like.
* **Python** runs `sys.executable -m pytest -x -q -p no:cacheprovider
  <test_path>` and takes the count from `(\\d+) passed`.

Standard library only. Nothing is printed.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SUPPORTED_LANGS: tuple[str, ...] = ("python", "go", "rust")

TEST_PATH_PLACEHOLDER = "<test_path>"
WORKSPACE_PLACEHOLDER = "<workspace>"

_OUTPUT_LIMIT = 8000
_DRAIN_TIMEOUT_S = 5
_MAX_REWRITE_PASSES = 1000

# Removes a `#[ignore]` / `#[ignore = "reason"]` attribute line and keeps the
# preceding newline and indentation, so line structure is preserved.
RUST_IGNORE_REWRITE: tuple[str, str] = (
    r'(\n\s*)#\[ignore(?:\s*=\s*"[^"]*")?\][ \t]*\r?\n',
    r"\1\n",
)

_RUST_COUNT_RE = r"^test result: ok\. (\d+) passed"
_PY_COUNT_RE = r"(\d+) passed"


@dataclass
class LangProfile:
    """How to verify one language's exercise workspace.

    `verify_cmd` may contain `<test_path>`. Values in `extra_env` may contain
    `<workspace>`. `skip_rewrites` are (pattern, replacement) regex pairs
    applied to test files before verification, to defeat skip markers.
    `expected_count_regex` is empty when the language has no reliable count.
    """

    name: str
    verify_cmd: list[str]
    extra_env: dict[str, str] = field(default_factory=dict)
    skip_rewrites: list[tuple[str, str]] = field(default_factory=list)
    expected_count_regex: str = ""
    timeout: int = 120


def _profiles() -> dict[str, LangProfile]:
    return {
        "python": LangProfile(
            name="python",
            verify_cmd=[sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
                        TEST_PATH_PLACEHOLDER],
            extra_env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"},
            skip_rewrites=[],
            expected_count_regex=_PY_COUNT_RE,
            timeout=120,
        ),
        "go": LangProfile(
            name="go",
            verify_cmd=["go", "test", "-count=1", "./..."],
            # Measured: works fully offline with these two settings.
            extra_env={"GOPROXY": "off", "GOTOOLCHAIN": "local"},
            skip_rewrites=[],
            expected_count_regex="",
            timeout=300,
        ),
        "rust": LangProfile(
            name="rust",
            # `--include-ignored` is mandatory. Without it, 11 of 12 accumulate
            # tests are skipped and the run exits 0.
            verify_cmd=["cargo", "test", "--offline", "--tests", "--", "--include-ignored"],
            extra_env={
                "CARGO_TARGET_DIR": f"{WORKSPACE_PLACEHOLDER}/target",
                "CARGO_TERM_COLOR": "never",
            },
            skip_rewrites=[RUST_IGNORE_REWRITE],
            expected_count_regex=_RUST_COUNT_RE,
            timeout=600,
        ),
    }


def get_profile(lang: str) -> LangProfile:
    """Return a fresh profile for `lang`. Raise ValueError naming the supported set."""
    profiles = _profiles()
    if lang not in profiles:
        raise ValueError(f"unsupported language {lang!r}; supported: {', '.join(SUPPORTED_LANGS)}")
    return profiles[lang]


def build_cmd(profile: LangProfile, test_path: str | None = None) -> list[str]:
    """Substitute `<test_path>`. If `test_path` is None, drop the placeholder token
    (e.g. pytest then discovers tests in cwd)."""
    out: list[str] = []
    for tok in profile.verify_cmd:
        if tok == TEST_PATH_PLACEHOLDER:
            if test_path is not None:
                out.append(str(test_path))
            continue
        if TEST_PATH_PLACEHOLDER in tok:
            tok = tok.replace(TEST_PATH_PLACEHOLDER, str(test_path or ""))
        out.append(tok)
    return out


def build_env(profile: LangProfile, workspace: str | os.PathLike[str]) -> dict[str, str]:
    """Build the full process environment: os.environ plus the profile's extras,
    with `<workspace>` (e.g. in CARGO_TARGET_DIR) resolved to an absolute path."""
    ws = str(Path(workspace).resolve())
    env = dict(os.environ)
    for key, value in profile.extra_env.items():
        if WORKSPACE_PLACEHOLDER in value:
            value = os.path.normpath(value.replace(WORKSPACE_PLACEHOLDER, ws))
        env[key] = value
    return env


def _is_test_file(rel: str, lang: str) -> bool:
    p = PurePosixPath(rel.replace("\\", "/"))
    name = p.name
    parents = p.parts[:-1]
    if name.endswith(("_test.go", "_test.py", "_test.rs")):
        return True
    if name.endswith(".rs") and "tests" in parents:
        return True
    if lang == "rust" and "tests" in parents:
        return True
    return False


def apply_skip_rewrites(
    files: dict[str, str], profile: LangProfile
) -> tuple[dict[str, str], dict[str, int]]:
    """Strip skip markers from test files. Returns (rewritten files, per-file count).

    Rewrites apply only to files that look like tests (`*_test.go`,
    `tests/*.rs`, `*_test.py`, `*_test.rs`, and for rust any file under
    `tests/`). Each rewrite is repeated until nothing changes, so stacked
    attributes are all removed.

    Measured consequence of not doing this: in Rust `accumulate`, 11 of 12
    tests are `#[ignore]`d. `cargo test` then runs one test, prints
    `1 passed; 0 failed; 11 ignored`, and exits 0. The verifier would call
    an almost untested workspace a success.
    """
    out = dict(files)
    counts: dict[str, int] = {}
    if not profile.skip_rewrites:
        return out, counts
    compiled = [(re.compile(pat), rep) for pat, rep in profile.skip_rewrites]
    for rel, content in files.items():
        if not _is_test_file(rel, profile.name):
            continue
        total = 0
        text = content
        for rx, rep in compiled:
            for _ in range(_MAX_REWRITE_PASSES):
                text, n = rx.subn(rep, text)
                total += n
                if n == 0:
                    break
        if total:
            out[rel] = text
            counts[rel] = total
    return out, counts


def parse_pass_count(lang: str, output: str) -> int | None:
    """Parse the number of passed tests, or None if there is no reliable count.

    rust: sum of every `test result: ok. N passed` line (one per test binary).
    python: the last `N passed`. go: always None (only the exit code counts).
    """
    get_profile(lang)  # validates lang
    text = output or ""
    if lang == "go":
        return None
    if lang == "rust":
        hits = re.findall(_RUST_COUNT_RE, text, flags=re.MULTILINE)
        return sum(int(h) for h in hits) if hits else None
    hits = re.findall(_PY_COUNT_RE, text)
    return int(hits[-1]) if hits else None


def verify_success(
    lang: str, returncode: int | None, output: str, expected: int | None
) -> tuple[bool, str]:
    """Decide pass/fail. The goal is that a skipped test can never count as a pass.

    Non-zero exit fails. A parsed count that differs from `expected` fails.
    Rust with exit 0 but no parsed count fails (masked skips). Go with exit 0
    and no count passes (exit code authoritative). Python with exit 0 and no
    count fails. A parsed count of 0, or any nonzero Rust `ignored` count,
    also fails.
    """
    get_profile(lang)
    if returncode is None:
        return False, "process did not complete"
    if returncode != 0:
        return False, f"exit code {returncode}"
    count = parse_pass_count(lang, output)
    if expected is not None and count is not None and count != expected:
        return False, f"passed {count}, expected {expected}"
    if lang == "rust":
        ignored = [int(n) for n in re.findall(r"(\d+) ignored", output or "")]
        if any(n > 0 for n in ignored):
            return False, f"exit 0 but {sum(ignored)} tests ignored — masked skips"
    if count is None:
        if lang == "rust":
            return False, "exit 0 but no test count parsed — masked skips"
        if lang == "go":
            return True, "exit 0 (go: exit code is authoritative; no count)"
        return False, "exit 0 but no pytest pass count parsed"
    if count == 0:
        return False, "exit 0 but 0 tests passed"
    return True, f"exit 0, {count} passed"


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the process and all of its descendants. Best effort."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    elif hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            os.killpg(os.getpgid(proc.pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _to_text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def run_verify(
    profile: LangProfile,
    workspace: str | os.PathLike[str],
    test_path: str | None = None,
    timeout: int | None = None,
    expected: int | None = None,
) -> dict:
    """Run the profile's verifier in `workspace` and judge it with `verify_success`.

    Returns {'ok','rc','output','passed','reason','timed_out','wallclock_s'}.
    The count is parsed from the full output. The stored output keeps only the
    last 8000 chars. On timeout the whole process tree is killed (cargo/go
    spawn children that would otherwise survive), and the post-kill drain is
    capped at 5 s.
    """
    limit = profile.timeout if timeout is None else timeout
    cmd = build_cmd(profile, test_path)
    env = build_env(profile, workspace)
    resolved = shutil.which(cmd[0], path=env.get("PATH")) if cmd else None
    if resolved:
        cmd = [resolved] + cmd[1:]
    popen_kw: dict = {}
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kw["start_new_session"] = True

    start = time.monotonic()
    result = {"ok": False, "rc": None, "output": "", "passed": None,
              "reason": "", "timed_out": False, "wallclock_s": 0.0}
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(workspace), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", **popen_kw,
        )
    except OSError as exc:
        result["reason"] = f"could not launch {cmd[0] if cmd else '<empty>'}: {exc}"
        result["wallclock_s"] = time.monotonic() - start
        return result

    timed_out = False
    try:
        out, _ = proc.communicate(timeout=limit)
        output = _to_text(out)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        partial = _to_text(exc.output)
        _kill_tree(proc)
        try:
            out, _ = proc.communicate(timeout=_DRAIN_TIMEOUT_S)
            output = _to_text(out) or partial
        except (subprocess.TimeoutExpired, OSError, ValueError):
            output = partial
            for stream in (proc.stdout,):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
    wall = time.monotonic() - start

    passed = parse_pass_count(profile.name, output)
    result["passed"] = passed
    result["output"] = output[-_OUTPUT_LIMIT:]
    result["wallclock_s"] = wall
    result["timed_out"] = timed_out
    if timed_out:
        result["rc"] = proc.returncode
        result["reason"] = f"TIMEOUT after {limit}s"
        return result
    result["rc"] = proc.returncode
    ok, reason = verify_success(profile.name, proc.returncode, output, expected)
    result["ok"] = ok
    result["reason"] = reason
    return result


def count_for_task(
    profile: LangProfile, workspace: str | os.PathLike[str], test_path: str | None = None
) -> int | None:
    """Run once and return the parsed pass count. Used to pin the expected count
    from the gold solution. Returns None unless the run exited 0 without timing
    out, so a broken gold run never sets the expectation."""
    res = run_verify(profile, workspace, test_path=test_path)
    if res["timed_out"] or res["rc"] != 0:
        return None
    return res["passed"]
