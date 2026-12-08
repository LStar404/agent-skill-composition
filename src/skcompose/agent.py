"""The agent loop: one rollout of one model on one task under one condition.

Research constraints this loop enforces:
- Conditions differ only in the injected skill block. Budgets, sampling and
  the protocol come from one shared ``AgentConfig``, so any difference in
  outcome comes from the skill and not from the harness. The config is
  authoritative for the sampler: every sampler field and the thinking flag
  are sent explicitly, so nothing falls back to the server's
  ``generation_config.json`` defaults.
- Every rollout is seeded with a seed derived from the cell identity
  ``(task, condition, seed)``, so re-running or resuming the same cell
  reproduces the same sampler state.
- Grading cannot be gamed. Before verification, the original test files are
  written back, so a model that edits the tests gains nothing.
- Failures are data. Every exception still produces a ``Rollout`` and a
  trajectory file, so crashes are counted instead of silently dropped. A
  silent drop would bias success rates toward conditions that crash less.
  Truncated completions are counted too, for the same reason.

One-shot no-op submit guard:
- If the model submits when (a) no bash action has run yet in this rollout,
  or (b) the solution file is byte-identical to the stub it started with,
  the submit is rejected ONCE: the episode continues and the model gets
  ``SUBMIT_REJECTED`` as an observation. A second submit is always honoured,
  so the guard can never trap the agent in a rollout it cannot end.
- Why: a first-action submit on an untouched workspace is never a
  legitimate solution attempt. Honouring it measures the model's
  misunderstanding of the protocol rather than its capability, and it would
  add a constant offset to every condition that no skill could move. The
  guard applies identically to every condition, so it cannot confound the
  comparison. Each rejection is recorded in the trajectory
  (``action_kind="submit_rejected"``) and counted in
  ``probes["submit_rejected"]``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any

from . import probes, sandbox, tasks
from .config import AgentConfig
from .prompts import build_system_prompt, build_user_prompt, parse_action
from .tasks import _write_files  # deliberate: used to restore pristine tests before grading
from .types import Condition, Rollout, Task

logger = logging.getLogger(__name__)

REMINDER: str = (
    "No valid action found. Reply with exactly one <action>...</action> block "
    "containing bash commands, or <action>submit</action> to finish."
)

SUBMIT_REJECTED: str = (
    "<observation>submit rejected: the workspace has not changed since the episode started,\n"
    "so the tests cannot pass. Make a change to the solution file first, then submit again.\n"
    "</observation>"
)

VERIFY_OUTPUT_CAP: int = 2000

# Final-solution capture bounds. The code-size follow-up (analysis/size.py)
# measures the comment-stripped token count of the agent's final solution
# against the gold, so the source has to be logged. The caps keep one
# pathological run from bloating the results file; an over-cap file is stored
# truncated and COUNTED in Rollout.solution_truncated, never silently cut.
SOLUTION_CAPTURE_MAX_CHARS: int = 20000
SOLUTION_CAPTURE_MAX_FILES: int = 20


def _read_bytes(path: Path) -> bytes | None:
    """Return the file's bytes, or None if it is missing or unreadable."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def _norm_rel(rel: str) -> str:
    """Normalise a workspace-relative path to posix form for comparison."""
    return PurePosixPath(str(rel).replace("\\", "/")).as_posix()


def _is_python_test_file(rel: str, test_path: str) -> bool:
    """True for the graded test file and conventional test modules/conftest."""
    name = PurePosixPath(rel).name
    if _norm_rel(rel) == _norm_rel(test_path):
        return True
    return (name.startswith("test_") or name.endswith("_test.py")
            or name == "conftest.py")


def _read_capped(path: Path) -> tuple[str, bool] | None:
    """Read text exactly as stored (utf-8, no newline translation), capped.

    Returns (content, truncated), or None when the file is missing or not
    valid utf-8. newline="" keeps CRLF byte-identical to what was graded.
    """
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            data = fh.read(SOLUTION_CAPTURE_MAX_CHARS + 1)
    except (OSError, UnicodeDecodeError) as exc:
        logger.debug("solution capture: cannot read %s: %s", path, exc)
        return None
    if len(data) > SOLUTION_CAPTURE_MAX_CHARS:
        return data[:SOLUTION_CAPTURE_MAX_CHARS], True
    return data, False


def _capture_solution(task: Task, workspace: Path) -> tuple[dict[str, str], int]:
    """Collect the final solution source from the workspace. Never raises.

    Which files: always `task.solution_path`. For a Python task, other
    non-test `.py` files in the solution's directory are included too, since
    a Python solution can legitimately be split across modules; the graded
    test file, `test_*.py`, `*_test.py` and `conftest.py` are excluded so the
    measurement is of the agent's code and not the harness's.
    """
    files: dict[str, str] = {}
    truncated = 0
    try:
        if not workspace.is_dir():
            return files, truncated
        sol_rel = _norm_rel(task.solution_path)
        candidates: list[str] = [sol_rel]
        if getattr(task, "lang", "python") == "python":
            sol_dir = (workspace / sol_rel).parent
            if sol_dir.is_dir():
                for p in sorted(sol_dir.glob("*.py")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(workspace).as_posix()
                    if rel == sol_rel or _is_python_test_file(rel, task.test_path):
                        continue
                    candidates.append(rel)
        for rel in candidates[:SOLUTION_CAPTURE_MAX_FILES]:
            path = workspace / rel
            if not path.is_file():
                logger.debug("solution capture: %s absent", path)
                continue
            got = _read_capped(path)
            if got is None:
                continue
            content, cut = got
            files[rel] = content
            if cut:
                truncated += 1
    except Exception:
        logger.warning("solution capture failed for task %s",
                       getattr(task, "id", "?"), exc_info=True)
    return files, truncated


def _read_bytes(path: Path) -> bytes | None:
    """Return the file's bytes, or None if it is missing or unreadable."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def _with_guard_probe(probe_vals: Any, n_rejected: int,
                      n_empty_reasoning: int = 0, n_reasoning_truncated: int = 0) -> dict:
    """Add the protocol-guard counts to the probe dict.

    ``empty_answer_reasoning_only`` counts turns where a hosted reasoning model
    returned no answer at all because the trace consumed the completion budget;
    ``reasoning_truncated`` counts turns that hit ``finish_reason == "length"``.
    Both are mechanical failures of the harness budget, not wrong answers, so
    they are recorded per rollout and can be excluded or reported per condition
    instead of silently depressing the success rate of whatever cell happened to
    make the model think longest.
    """
    out = dict(probe_vals or {})
    out["submit_rejected"] = int(n_rejected)
    out["empty_answer_reasoning_only"] = int(n_empty_reasoning)
    out["reasoning_truncated"] = int(n_reasoning_truncated)
    return out


def _with_cost_probe(probe_vals: dict, client: Any, pt_total: int, ct_total: int) -> dict:
    """Record what this rollout actually cost, when the client can price it.

    Hosted providers bill per token, so the budget argument in the paper needs
    a per-rollout dollar figure that came from the run rather than from an
    estimate made afterwards. The local vLLM client has no ``spent_usd``, in
    which case the key is simply absent rather than recorded as 0.00 (which
    would be indistinguishable from a free rollout).
    """
    spent = getattr(client, "spent_usd", None)
    if spent is not None:
        try:
            probe_vals["cost_usd"] = float(spent)
        except (TypeError, ValueError):
            pass
    probe_vals["prompt_tokens"] = int(pt_total)
    probe_vals["completion_tokens"] = int(ct_total)
    return probe_vals


def derive_rollout_seed(task_id: str, condition_name: str, seed: int) -> int:
    """Return a stable sampler seed for one logical cell of the grid.

    An unseeded run cannot be reproduced. And the *same* logical cell must
    get the same seed every time it is re-run (including on resume), which
    requires deriving it from the cell identity ``(task, condition, seed)``
    rather than from wall clock or queue order. SHA-256 is used instead of
    ``hash()`` because Python's string hash is randomised per process.
    """
    digest = hashlib.sha256(f"{task_id}|{condition_name}|{seed}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _unpack(resp: Any) -> tuple[str, int, int]:
    """Read text and token usage from whatever shape the client returns
    (str, (text, usage) tuple, dict, or an object with .text/.usage)."""
    if isinstance(resp, str):
        return resp, 0, 0
    if isinstance(resp, (tuple, list)):
        text = resp[0] if resp else ""
        usage = resp[1] if len(resp) > 1 else None
    else:
        text = _field(resp, "text")
        if text is None:
            text = _field(resp, "content")
        usage = _field(resp, "usage") or resp
    pt = _field(usage, "prompt_tokens") or 0
    ct = _field(usage, "completion_tokens") or 0
    return str(text or ""), int(pt), int(ct)


def _is_truncated(resp: Any) -> bool:
    """True if the completion was cut off at the completion-token cap.

    Reads an explicit ``truncated`` flag when the client provides one and
    otherwise falls back to an OpenAI-style ``finish_reason == "length"``.
    """
    if resp is None or isinstance(resp, str):
        return False
    if isinstance(resp, (tuple, list)):
        if len(resp) > 2 and isinstance(resp[2], bool):
            return resp[2]
        usage = resp[1] if len(resp) > 1 else None
        return bool(_field(usage, "truncated"))
    flag = _field(resp, "truncated")
    if flag is not None:
        return bool(flag)
    return _field(resp, "finish_reason") == "length"


def _make_rollout(**kw: Any) -> Rollout:
    """Build a Rollout using only the fields it declares.

    Extra keys are dropped with a debug log rather than raising, so this file
    keeps working when the record schema changes.
    """
    if dataclasses.is_dataclass(Rollout):
        names = {f.name for f in dataclasses.fields(Rollout)}
    else:
        names = set(inspect.signature(Rollout).parameters)
    dropped = sorted(set(kw) - names)
    if dropped:
        logger.debug("Rollout does not take fields: %s", dropped)
    return Rollout(**{k: v for k, v in kw.items() if k in names})


def _write_trajectory(path: Path, trajectory: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in trajectory:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _turn(turn: int, role: str, content: str, kind: str | None = None,
          payload: str | None = None, observation: str | None = None) -> dict:
    return {"turn": turn, "role": role, "content": content, "action_kind": kind,
            "action_payload": payload, "observation": observation}


class AgentRunner:
    """Drives a model through the bash-action protocol for one rollout at a time."""

    def __init__(self, client: Any, config: AgentConfig, model_name: str) -> None:
        self.client = client
        self.config = config
        self.model_name = model_name

    def _observation(self, res: dict[str, Any]) -> str:
        block = (f"<observation>\nrc={res.get('rc')}\nstdout:\n{res.get('stdout', '')}\n"
                 f"stderr:\n{res.get('stderr', '')}\n</observation>")
        cap = self.config.max_observation_chars
        if len(block) > cap:
            block = block[:cap] + "\n... [observation truncated]\n</observation>"
        return block

    def run(self, task: Task, condition: Condition, seed: int, workspace_root: str | Path,
            run_id: str, injection: str, trajectory_dir: str | Path,
            layer: str = "real") -> Rollout:
        """Execute one rollout and return its record. Never raises.

        `layer` names which row of the control ladder this rollout was run
        at (e.g. "real", "generic"); it is stamped onto the returned
        Rollout alongside the skill's actual injected-token cost
        (`condition.injected_tokens`), on both the success and error paths,
        so the cost/control axis is never silently lost from the log.

        Sampling: the config is authoritative. `cfg.sampling_params()` and
        the thinking flag from `cfg.extra_body()` are sent on every call, so
        no sampler field is left to the server's `generation_config.json`.
        The request seed is derived from `(task.id, condition.name, seed)`:
        an unseeded run cannot be reproduced, and the same logical cell must
        get the same seed every time it is re-run (including on resume),
        which requires deriving it from the cell identity rather than from
        wall clock or queue order.
        """
        cfg = self.config
        t0 = time.monotonic()
        name = f"{run_id}__{task.id}__{condition.name}"
        workspace = Path(workspace_root) / name
        traj_path = Path(trajectory_dir) / f"{name}.jsonl"
        trajectory: list[dict] = []
        pt_total = ct_total = 0
        n_turns = 0
        n_truncated = 0
        n_submit_rejected = 0
        n_empty_reasoning = 0
        n_reasoning_truncated = 0

        rollout_seed = derive_rollout_seed(task.id, condition.name, seed)
        params = cfg.sampling_params()
        chat_kwargs = cfg.extra_body().get("chat_template_kwargs")
        # Hosted reasoning providers return {} from extra_body(): there is no
        # chat_template_kwargs to send and no thinking flag to flip.
        sampler_record = dict(params)
        sampler_record["enable_thinking"] = bool((chat_kwargs or {}).get("enable_thinking", False))
        sampler_record["seed"] = rollout_seed
        sampler_record["provider"] = getattr(cfg, "provider", "vllm")
        # Per-rollout spend accounting starts at zero for every episode, so the
        # guard bounds one rollout rather than the whole run.
        reset_spend = getattr(self.client, "reset_spend", None)
        if callable(reset_spend):
            reset_spend()

        base = dict(run_id=run_id, task_id=task.id, condition=condition.name,
                    condition_name=condition.name, seed=seed, model=self.model_name,
                    model_name=self.model_name, trajectory_path=str(traj_path),
                    workspace=str(workspace), injected_tokens=condition.injected_tokens,
                    layer=layer)
        try:
            tasks.materialize(task, workspace)
            listing = sorted(p.name for p in workspace.iterdir())
            solution_file = workspace / task.solution_path
            # Snapshot the stub exactly as materialized, so the comparison is
            # byte-for-byte against what the agent started with.
            stub_bytes = _read_bytes(solution_file)
            system = build_system_prompt(injection or "")
            user = build_user_prompt(task, listing)
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            trajectory += [_turn(-1, "system", system), _turn(-1, "user", user)]

            stopped = "turn_cap"
            bash_executed = False
            guard_used = False
            for turn in range(cfg.max_turns):
                n_turns = turn + 1
                resp = self.client.complete(
                    list(messages), seed=rollout_seed,
                    chat_template_kwargs=(dict(chat_kwargs) if chat_kwargs else None),
                    **params,
                )
                text, pt, ct = _unpack(resp)
                truncated = _is_truncated(resp)
                if truncated:
                    n_truncated += 1
                # A hosted reasoning model can spend the whole completion budget
                # on its trace and return no answer at all. That is a mechanical
                # failure of the harness budget, not a wrong answer, so it is
                # counted separately per condition.
                if isinstance(resp, dict):
                    if resp.get("empty_answer_reasoning_only"):
                        n_empty_reasoning += 1
                    if resp.get("finish_reason") == "length":
                        n_reasoning_truncated += 1
                pt_total += pt
                ct_total += ct
                messages.append({"role": "assistant", "content": text})
                kind, payload = parse_action(text)
                rec = _turn(turn, "assistant", text, kind, payload)
                rec["truncated"] = truncated
                trajectory.append(rec)
                if kind == "submit":
                    no_op = (not bash_executed) or _read_bytes(solution_file) == stub_bytes
                    if no_op and not guard_used:
                        guard_used = True
                        n_submit_rejected += 1
                        rec["action_kind"] = "submit_rejected"
                        rec["observation"] = SUBMIT_REJECTED
                        messages.append({"role": "user", "content": SUBMIT_REJECTED})
                        logger.info("%s: no-op submit rejected at turn %d", name, turn)
                    else:
                        stopped = "submit"
                        break
                elif kind == "bash":
                    res = sandbox.run_bash(payload, cwd=str(workspace), timeout=cfg.bash_timeout)
                    bash_executed = True
                    obs = self._observation(res)
                    rec["observation"] = obs
                    messages.append({"role": "user", "content": obs})
                else:
                    messages.append({"role": "user", "content": REMINDER})
                if pt_total + ct_total > cfg.token_cap:
                    stopped = "token_cap"
                    break
            logger.info("%s: stopped=%s turns=%d tokens=%d truncated=%d submit_rejected=%d",
                        name, stopped, n_turns, pt_total + ct_total, n_truncated,
                        n_submit_rejected)

            # Write back the pristine tests (not the stub, which would erase
            # the agent's solution) so that editing tests cannot produce a pass.
            restore = {k: v for k, v in task.files.items() if k != task.solution_path}
            _write_files(restore, workspace)
            ok, out = tasks.verify(task, workspace, cfg.verify_timeout)
            probe_vals = _with_guard_probe(
                probes.compute(task, trajectory, workspace=workspace), n_submit_rejected,
                n_empty_reasoning, n_reasoning_truncated)
            probe_vals = _with_cost_probe(probe_vals, self.client, pt_total, ct_total)
            # Capture last, after grading, so it reads exactly what was graded.
            sol_files, sol_trunc = _capture_solution(task, workspace)
            _write_trajectory(traj_path, trajectory)
            return _make_rollout(
                **base, success=bool(ok), stopped_reason=stopped, turns=n_turns,
                prompt_tokens=pt_total, completion_tokens=ct_total,
                wallclock_s=time.monotonic() - t0, probes=probe_vals,
                verify_output=str(out or "")[:VERIFY_OUTPUT_CAP], error=None,
                n_truncated=n_truncated, sampler=dict(sampler_record),
                solution_files=sol_files, solution_truncated=sol_trunc)
        except Exception:
            err = traceback.format_exc()
            logger.error("%s: rollout error\n%s", name, err)
            try:
                _write_trajectory(traj_path, trajectory)
            except Exception:
                logger.exception("%s: could not write trajectory", name)
            try:
                probe_vals = probes.compute(
                    task, trajectory, workspace=workspace if workspace.is_dir() else None)
            except Exception:
                logger.exception("%s: probes failed on error path", name)
                probe_vals = {}
            probe_vals = _with_guard_probe(probe_vals, n_submit_rejected,
                                           n_empty_reasoning, n_reasoning_truncated)
            probe_vals = _with_cost_probe(probe_vals, self.client, pt_total, ct_total)
            sol_files, sol_trunc = _capture_solution(task, workspace)
            return _make_rollout(
                **base, success=False, stopped_reason="error", turns=n_turns,
                prompt_tokens=pt_total, completion_tokens=ct_total,
                wallclock_s=time.monotonic() - t0, probes=probe_vals,
                verify_output="", error=err,
                n_truncated=n_truncated, sampler=dict(sampler_record),
                solution_files=sol_files, solution_truncated=sol_trunc)
