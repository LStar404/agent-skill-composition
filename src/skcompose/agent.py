"""The agent loop: one rollout of one model on one task under one condition.

Research constraints this loop enforces:
- Conditions differ only in the injected skill block. Budgets, sampling and
  the protocol come from one shared ``AgentConfig``, so any difference in
  outcome comes from the skill and not from the harness.
- Grading cannot be gamed. Before verification, the original test files are
  written back, so a model that edits the tests gains nothing.
- Failures are data. Every exception still produces a ``Rollout`` and a
  trajectory file, so crashes are counted instead of silently dropped. A
  silent drop would bias success rates toward conditions that crash less.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import time
import traceback
from pathlib import Path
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
        """
        cfg = self.config
        t0 = time.monotonic()
        name = f"{run_id}__{task.id}__{condition.name}"
        workspace = Path(workspace_root) / name
        traj_path = Path(trajectory_dir) / f"{name}.jsonl"
        trajectory: list[dict] = []
        pt_total = ct_total = 0
        n_turns = 0
        base = dict(run_id=run_id, task_id=task.id, condition=condition.name,
                    condition_name=condition.name, seed=seed, model=self.model_name,
                    model_name=self.model_name, trajectory_path=str(traj_path),
                    workspace=str(workspace), injected_tokens=condition.injected_tokens,
                    layer=layer)
        try:
            tasks.materialize(task, workspace)
            listing = sorted(p.name for p in workspace.iterdir())
            system = build_system_prompt(injection or "")
            user = build_user_prompt(task, listing)
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            trajectory += [_turn(-1, "system", system), _turn(-1, "user", user)]

            stopped = "turn_cap"
            for turn in range(cfg.max_turns):
                n_turns = turn + 1
                resp = self.client.complete(list(messages), temperature=cfg.temperature,
                                            max_tokens=cfg.max_completion_tokens, seed=seed)
                text, pt, ct = _unpack(resp)
                pt_total += pt
                ct_total += ct
                messages.append({"role": "assistant", "content": text})
                kind, payload = parse_action(text)
                rec = _turn(turn, "assistant", text, kind, payload)
                trajectory.append(rec)
                if kind == "submit":
                    stopped = "submit"
                    break
                if kind == "bash":
                    res = sandbox.run_bash(payload, cwd=str(workspace), timeout=cfg.bash_timeout)
                    obs = self._observation(res)
                    rec["observation"] = obs
                    messages.append({"role": "user", "content": obs})
                else:
                    messages.append({"role": "user", "content": REMINDER})
                if pt_total + ct_total > cfg.token_cap:
                    stopped = "token_cap"
                    break
            logger.info("%s: stopped=%s turns=%d tokens=%d", name, stopped, n_turns,
                        pt_total + ct_total)

            # Write back the pristine tests (not the stub, which would erase
            # the agent's solution) so that editing tests cannot produce a pass.
            restore = {k: v for k, v in task.files.items() if k != task.solution_path}
            _write_files(restore, workspace)
            ok, out = tasks.verify(task, workspace, cfg.verify_timeout)
            probe_vals = probes.compute(task, trajectory, workspace=workspace)
            _write_trajectory(traj_path, trajectory)
            return _make_rollout(
                **base, success=bool(ok), stopped_reason=stopped, turns=n_turns,
                prompt_tokens=pt_total, completion_tokens=ct_total,
                wallclock_s=time.monotonic() - t0, probes=probe_vals,
                verify_output=out, error=None)
        except Exception:
            err = traceback.format_exc()
            logger.error("%s: rollout error\n%s", name, err)
            try:
                _write_trajectory(traj_path, trajectory)
            except Exception:
                logger.exception("%s: could not write trajectory", name)
            probe_vals = probes.compute(
                task, trajectory, workspace=workspace if workspace.is_dir() else None)
            return _make_rollout(
                **base, success=False, stopped_reason="error", turns=n_turns,
                prompt_tokens=pt_total, completion_tokens=ct_total,
                wallclock_s=time.monotonic() - t0, probes=probe_vals,
                verify_output="", error=err)
