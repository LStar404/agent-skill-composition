"""Run a shell command in its own process group and capture its output.

Why the process-group kill matters: a rollout is driven by a model that we
do not fully trust to terminate cleanly. `shell=True` starts a shell which
may itself spawn further children (pipelines, backgrounded jobs, build
tools that fork workers, ...). If a rollout hangs and we only terminate the
immediate `proc` (the shell), those grandchildren can be reparented and
keep running forever, invisibly, after the harness has already moved on and
believes the sandbox is clean -- a hung rollout must never be allowed to
leak a child process. Starting the process in a new session
(`start_new_session=True`) makes it the leader of a brand-new process
group, so a single `os.killpg` on that group id reaches the whole tree in
one shot. `os.killpg` is POSIX-only, so on Windows the tree is killed with
`taskkill /F /T /PID <pid>` instead (`/T` walks and kills the whole child
tree, `/F` forces termination). `proc.kill()` is kept only as a last-resort
fallback when neither tree-kill mechanism is available or succeeds. After
the kill, draining the pipes is itself bounded by a timeout, so even a
pathological survivor still holding the pipes can never hang the harness.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Any


def _truncate(text: str, max_output: int) -> str:
    """Keep the tail of `text` if it exceeds `max_output` chars.

    The head is what gets cut, because the tail of a command's output is
    almost always the part that matters (the final error, the final
    assertion, the final summary line).
    """
    if text is None:
        text = ""
    if len(text) <= max_output:
        return text
    omitted = len(text) - max_output
    tail = text[-max_output:] if max_output > 0 else ""
    return f"... [truncated {omitted} chars]\n{tail}"


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill `proc` and every process it spawned, as reliably as possible.

    POSIX: SIGKILL the whole process group (the child is a session leader).
    Windows: `taskkill /F /T` the process tree rooted at `proc.pid`.
    If the tree-kill path is unavailable or fails, fall back to
    `proc.kill()` so at least the immediate child is terminated.
    """
    killed = False
    if hasattr(os, "killpg"):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
        except Exception:
            killed = False
    elif os.name == "nt":
        try:
            result = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
            killed = result.returncode == 0
        except Exception:
            killed = False
    if not killed:
        try:
            proc.kill()
        except Exception:
            pass


def run_bash(
    command: str,
    cwd: str,
    timeout: float = 60,
    max_output: int = 8000,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run `command` in a shell under `cwd` and return its captured result.

    Returns a dict with keys `rc`, `stdout`, `stderr`, `timed_out`,
    `wallclock_s`. Never raises for a non-zero return code or for a
    timeout -- those are data the caller inspects, not exceptional control
    flow. The only exception this function raises itself is
    `FileNotFoundError`, and only when `cwd` does not exist as a directory;
    everything else (bad command, missing executable, permission errors)
    surfaces as a non-zero `rc` plus shell-produced stderr, exactly as a
    human running the same command at a terminal would see it.
    """
    if not os.path.isdir(cwd):
        raise FileNotFoundError(f"run_bash: cwd is not a directory: {cwd!r}")

    run_env = dict(os.environ)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    run_env["PYTHONIOENCODING"] = "utf-8"
    if env:
        run_env.update(env)

    start = time.monotonic()
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        env=run_env,
    )

    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        except Exception:
            stdout, stderr = "", ""
        rc = -1

    wallclock_s = time.monotonic() - start

    return {
        "rc": rc,
        "stdout": _truncate(stdout, max_output),
        "stderr": _truncate(stderr, max_output),
        "timed_out": timed_out,
        "wallclock_s": wallclock_s,
    }
