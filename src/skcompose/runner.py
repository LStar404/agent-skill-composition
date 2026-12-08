"""Resumable experiment runner: execute and persist rollouts as they complete.

Research constraints this runner enforces:
- Completed work is never lost. Results are appended to JSONL as each
  rollout finishes, with fsync to ensure the write is durable. A crash
  loses at most the in-flight rollouts, and resume skips all completed
  triples by reading the results file.
- Deterministic grid order. The grid is sorted by (task, condition, seed),
  so a resume knows exactly which triples have been attempted. If the order
  varied between runs, the skip logic would not know which triples to skip.
- Truncated JSONL lines are tolerated. A crash mid-write can produce a
  partial last line; the reader ignores it rather than failing, so one
  corrupted line never poisons the entire results file.
- One writer per run directory. Resume is only correct if a single process
  reads ``done_keys()`` and then writes the remaining rows; two concurrent
  runners would both see the same gaps and both fill them (observed: 47
  rows where 32 were expected). ``RunLock`` enforces that.

Layer precedence (per-condition control layers):
- Each condition carries ``Condition.layer`` (default ``"real"``, set from a
  design's ``condition_layers``). The CLI ``--layer`` is a run-wide override.
- ``--layer real`` (the default): each condition's own layer decides.
- ``--layer X`` with X != "real": X wins for every condition whose own layer
  is "real" or X.
- Both non-"real" and different: the run is refused -- the two requests
  contradict each other and silently picking one would mislabel cells.
- The resolved layer is what is injected, what the token cost is computed
  from, and what is recorded on each logged rollout (``Rollout.layer``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import skills, tasks
from .agent import AgentRunner
from .config import AgentConfig, load_config
from .design import assign_seeds, full_factorial, load_design, single_skill_conditions
from .injection import available_layers, build_injection_for_condition, resolve_kind
from .llm import LLMClient, MockLLM
from .types import Condition, Rollout, Task

logger = logging.getLogger(__name__)

LOCK_NAME = ".lock"


def condition_layer(condition: Condition) -> str:
    """Return the condition's own layer (``"real"`` when unset)."""
    return getattr(condition, "layer", "real") or "real"


def resolve_condition_layer(
    cli_layer: str, cond_layer: str, condition_name: str | None = None
) -> str:
    """Resolve the effective layer for one condition.

    - ``cli_layer == "real"``: the condition's own layer wins.
    - ``cond_layer == "real"`` or equal to ``cli_layer``: ``cli_layer`` wins.
    - both non-"real" and different: raise ``ValueError`` naming both.
    """
    cli_layer = cli_layer or "real"
    cond_layer = cond_layer or "real"
    if cli_layer == "real":
        return cond_layer
    if cond_layer == "real" or cond_layer == cli_layer:
        return cli_layer
    where = f"condition {condition_name!r}" if condition_name else "condition"
    raise ValueError(
        f"refusing to run: --layer={cli_layer!r} conflicts with {where}'s per-condition "
        f"layer {cond_layer!r} (from condition_layers). Use --layer real to honour the "
        f"per-condition layers, or remove the conflicting condition_layers entry."
    )


def resolve_effective_layers(conditions: list[Condition], cli_layer: str) -> dict[str, str]:
    """Map each condition name to its effective layer; raises on any conflict."""
    return {
        c.name: resolve_condition_layer(cli_layer, condition_layer(c), c.name)
        for c in conditions
    }


class RunLock:
    """Exclusive lock on a run directory, implemented as ``<run_dir>/.lock``.

    The lock exists because correctness of resume depends on a single
    writer: resume reads the completed triples once and then appends the
    rest, so a second concurrent writer would duplicate rows. It is not a
    performance device.

    The lock file is created atomically with ``O_CREAT | O_EXCL`` and holds
    the holder's pid and acquisition time. A stale lock (left by a killed
    process) is never removed automatically: ``acquire()`` raises with the
    previous holder's contents so a human can check and delete it
    deliberately.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / LOCK_NAME
        self._fd: int | None = None
        self._owned = False

    @property
    def held(self) -> bool:
        return self._owned

    def acquire(self) -> None:
        if self._owned:
            raise RuntimeError(f"run lock {self.path} is already held by this RunLock")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                previous = self.path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError as exc:
                previous = f"<unreadable: {exc}>"
            raise RuntimeError(
                f"run directory is locked: {self.path} already exists "
                f"(previous holder: {previous!r}). If no runner is still using this "
                f"directory, delete the lock file deliberately and relaunch."
            ) from None
        self._fd = fd
        self._owned = True
        try:
            stamp = _dt.datetime.now(_dt.timezone.utc).isoformat()
            os.write(fd, f"pid={os.getpid()}\nacquired={stamp}\n".encode("utf-8"))
            try:
                os.fsync(fd)
            except OSError:
                pass
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Close and remove the lock file. Idempotent; never raises."""
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                logger.debug("closing lock fd failed", exc_info=True)
        if self._owned:
            self._owned = False
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("could not remove run lock %s", self.path, exc_info=True)

    def __enter__(self) -> "RunLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.release()
        return False


@dataclass
class RunPaths:
    """The directory structure for one experimental run."""

    results: Path
    trajectories: Path
    workspaces: Path


class ExperimentRunner:
    """Execute a grid of rollouts, writing results as they complete."""

    def __init__(
        self,
        client: Any,
        agent_config: AgentConfig,
        paths: RunPaths,
        model_name: str,
        run_id: str,
    ) -> None:
        self.client = client
        self.agent_config = agent_config
        self.paths = paths
        self.model_name = model_name
        self.run_id = run_id
        self._write_lock = threading.Lock()

    @property
    def run_dir(self) -> Path:
        return Path(self.paths.results).parent

    def done_keys(self) -> set[tuple[str, str, int]]:
        """Read the results JSONL and return the set of completed (task, condition, seed) triples.

        A truncated last line (from a crash mid-write) is silently skipped
        rather than raising. This keeps one corrupted line from poisoning
        the entire results file and blocking resume.
        """
        if not self.paths.results.is_file():
            return set()
        done: set[tuple[str, str, int]] = set()
        with open(self.paths.results, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    task_id = data.get("task_id")
                    condition = data.get("condition")
                    seed = data.get("seed")
                    if task_id and condition is not None and seed is not None:
                        done.add((task_id, condition, int(seed)))
                except json.JSONDecodeError:
                    logger.warning(
                        "results line %d: malformed JSON, skipping (likely a truncated last line)",
                        line_no,
                    )
        logger.info("found %d completed triples in %s", len(done), self.paths.results)
        return done

    def run_grid(
        self,
        grid: list[tuple[Task, Condition, int]],
        registry: dict[str, Any],
        injection_fn: Callable[[Condition], str],
        layer: str = "real",
        workers: int = 4,
        limit: int | None = None,
        progress_every: int = 25,
        layer_fn: Callable[[Condition], str] | None = None,
    ) -> dict[str, Any]:
        """Execute the grid, skipping completed triples, writing results as they finish.

        Returns a summary dict with keys: ran, skipped, errors, successes, wallclock_s.

        `layer` is recorded on every rollout unless `layer_fn` is given, in
        which case `layer_fn(condition)` (the per-condition effective layer)
        is recorded instead.

        Why results are written as they complete: a crash mid-run loses at
        most the in-flight rollouts. If results were written only at the
        end, a crash would lose hours of work. The write lock ensures that
        concurrent threads do not corrupt the JSONL file.

        Why the run-directory lock: correctness of resume depends on a
        single writer. The lock is held for the whole run (including the
        ``done_keys()`` read) and released in a ``finally``. If another
        runner holds it, this call logs an error and returns a no-op
        summary with ``lock_held: True`` instead of raising, so a second
        launch is a clean no-op rather than a crash.
        """
        lock = RunLock(self.run_dir)
        try:
            lock.acquire()
        except RuntimeError as exc:
            logger.error("not running: %s", exc)
            return {
                "ran": 0,
                "skipped": 0,
                "errors": 0,
                "successes": 0,
                "wallclock_s": 0.0,
                "lock_held": True,
            }
        try:
            return self._run_grid_locked(
                grid, registry, injection_fn, layer, workers, limit, progress_every, layer_fn
            )
        finally:
            lock.release()

    def _run_grid_locked(
        self,
        grid: list[tuple[Task, Condition, int]],
        registry: dict[str, Any],
        injection_fn: Callable[[Condition], str],
        layer: str,
        workers: int,
        limit: int | None,
        progress_every: int,
        layer_fn: Callable[[Condition], str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        done = self.done_keys()
        to_run: list[tuple[Task, Condition, int]] = []
        for task, condition, seed in grid:
            if (task.id, condition.name, seed) in done:
                continue
            to_run.append((task, condition, seed))
            if limit is not None and len(to_run) >= limit:
                break

        logger.info(
            "grid: %d total, %d done, %d to run (limit=%s)",
            len(grid),
            len(done),
            len(to_run),
            limit,
        )
        if not to_run:
            return {
                "ran": 0,
                "skipped": len(grid),
                "errors": 0,
                "successes": 0,
                "wallclock_s": 0.0,
            }

        self.paths.results.parent.mkdir(parents=True, exist_ok=True)
        self.paths.trajectories.mkdir(parents=True, exist_ok=True)
        self.paths.workspaces.mkdir(parents=True, exist_ok=True)

        runner = AgentRunner(self.client, self.agent_config, self.model_name)
        successes = 0
        errors = 0
        completed = 0

        def _run_one(item: tuple[Task, Condition, int]) -> Rollout:
            task, condition, seed = item
            injection = injection_fn(condition)
            rollout_layer = layer_fn(condition) if layer_fn is not None else layer
            return runner.run(
                task=task,
                condition=condition,
                seed=seed,
                workspace_root=str(self.paths.workspaces),
                run_id=self.run_id,
                injection=injection,
                trajectory_dir=str(self.paths.trajectories),
                layer=rollout_layer,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_one, item): item for item in to_run}
            for future in concurrent.futures.as_completed(futures):
                item = futures[future]
                task, condition, seed = item
                try:
                    rollout = future.result()
                    with self._write_lock:
                        with open(
                            self.paths.results, "a", encoding="utf-8", newline="\n"
                        ) as fh:
                            fh.write(rollout.to_json() + "\n")
                            fh.flush()
                            os.fsync(fh.fileno())
                    if rollout.success:
                        successes += 1
                    if rollout.error:
                        errors += 1
                except Exception:
                    logger.exception(
                        "executor error for task=%s condition=%s seed=%d",
                        task.id,
                        condition.name,
                        seed,
                    )
                    errors += 1
                completed += 1
                if completed % progress_every == 0 or completed == len(to_run):
                    logger.info(
                        "progress: %d/%d (%.1f%%), successes=%d, errors=%d",
                        completed,
                        len(to_run),
                        100.0 * completed / len(to_run),
                        successes,
                        errors,
                    )

        wallclock = time.monotonic() - t0
        return {
            "ran": len(to_run),
            "skipped": len(done),
            "errors": errors,
            "successes": successes,
            "wallclock_s": wallclock,
        }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the experiment runner."""
    parser = argparse.ArgumentParser(
        description="Run a grid of skill-composition experiments"
    )
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--run-dir", required=True, help="output directory for this run")
    parser.add_argument("--run-id", required=True, help="unique run identifier")
    parser.add_argument("--workers", type=int, default=4, help="concurrent rollouts")
    parser.add_argument("--limit", type=int, help="stop after N rollouts (for testing)")
    parser.add_argument(
        "--dry-run", action="store_true", help="use MockLLM instead of a real model"
    )
    parser.add_argument(
        "--layer",
        default="real",
        help=(
            "run-wide layer override. 'real' (default) honours each condition's own "
            "layer (design condition_layers); any other value applies to every "
            "condition whose own layer is 'real' or the same value; a condition with "
            "a different non-real layer makes the run refuse to start"
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    try:
        cfg_data = load_config(args.config)
        agent_config = AgentConfig.from_dict(cfg_data.get("agent"))
        logger.info("sampler: %s", json.dumps(agent_config.sampling_params(), sort_keys=True))

        corpus_root = cfg_data.get("corpus_root", "data/corpus/pstack")
        logger.info("loading skills from %s", corpus_root)
        skill_registry = skills.load_skills(corpus_root)
        control_registry = skills.load_controls(corpus_root)
        logger.info("loaded %d skills, %d with controls", len(skill_registry), len(control_registry))

        design_path = cfg_data.get("design_path")
        if not design_path:
            raise ValueError("config must specify 'design_path'")
        factors, custom_conditions = load_design(design_path)
        if custom_conditions is not None:
            conditions = custom_conditions
        else:
            design_type = cfg_data.get("design_type", "factorial")
            if design_type == "factorial":
                conditions = full_factorial(factors, skill_registry)
            elif design_type == "ablation":
                conditions = single_skill_conditions(factors, skill_registry)
            else:
                raise ValueError(f"unknown design_type: {design_type}")

        # Resolve each condition's effective layer (CLI --layer vs the
        # condition's own layer). A contradiction refuses the run here,
        # before anything is written.
        effective_layers = resolve_effective_layers(conditions, args.layer)

        def layer_for(condition: Condition) -> str:
            return effective_layers[condition.name]

        non_real = sorted(
            (name, layer) for name, layer in effective_layers.items() if layer != "real"
        )
        logger.info(
            "--layer=%s; %d/%d condition(s) run at a non-real layer",
            args.layer, len(non_real), len(conditions),
        )
        for name, layer in non_real:
            logger.info("condition %s: effective layer=%s", name, layer)

        # Report layers that the corpus does not provide at all, and -- per
        # condition -- active factors with no control document at that
        # condition's effective layer, so a mis-specified layer cannot
        # silently produce real-skill cells while claiming to be controls.
        available = available_layers(control_registry)
        for layer in sorted(set(effective_layers.values())):
            if layer not in available:
                logger.warning(
                    "layer=%s is not among the available layers %s derived from the corpus; "
                    "every factor at this layer will fall back to its real skill text",
                    layer, available,
                )
        fallback_factor_names = sorted(
            {
                factor.name
                for factor in factors
                if resolve_kind(factor.kind, args.layer) != "real"
                and resolve_kind(factor.kind, args.layer)
                not in control_registry.get(factor.skill_id, {})
            }
        )
        logger.info(
            "CLI layer=%s resolved (available layers: %s); %d/%d factor(s) have no matching "
            "control document at that layer and would fall back to the real skill text: %s",
            args.layer, available, len(fallback_factor_names), len(factors), fallback_factor_names,
        )
        for condition in sorted(conditions, key=lambda c: c.name):
            layer = effective_layers[condition.name]
            missing = sorted(
                f"{factor.name}({resolve_kind(factor.kind, layer)})"
                for factor in factors
                if factor.skill_id in condition.skill_ids
                and resolve_kind(factor.kind, layer) != "real"
                and resolve_kind(factor.kind, layer)
                not in control_registry.get(factor.skill_id, {})
            )
            if missing:
                logger.warning(
                    "condition %s (effective layer=%s): no control document for active "
                    "factor(s) %s; these will inject the REAL skill text",
                    condition.name, layer, missing,
                )

        # `condition.injected_tokens` as produced by full_factorial /
        # single_skill_conditions / load_design is computed from the *real*
        # skills. Recompute it from the text actually injected at each
        # condition's effective layer -- the cost axis must track what was
        # actually injected, not what the real skill would have cost.
        for condition in conditions:
            _, resolved_tokens = build_injection_for_condition(
                condition, factors, skill_registry, control_registry,
                layer=layer_for(condition),
            )
            condition.injected_tokens = resolved_tokens

        tasks_root = cfg_data.get("tasks_root")
        if not tasks_root:
            raise ValueError("config must specify 'tasks_root'")
        lang = cfg_data.get("lang", "python")
        task_ids = cfg_data.get("task_ids")
        logger.info("loading tasks from %s (%s)", tasks_root, lang)
        all_tasks = tasks.load_polyglot(tasks_root, lang=lang, ids=task_ids)
        logger.info("loaded %d tasks", len(all_tasks))

        seeds = cfg_data.get("seeds", 1)
        grid = assign_seeds(all_tasks, conditions, seeds)

        run_dir = Path(args.run_dir)
        paths = RunPaths(
            results=run_dir / "results.jsonl",
            trajectories=run_dir / "trajectories",
            workspaces=run_dir / "workspaces",
        )

        if args.dry_run:
            client = MockLLM([])
            model_name = "mock"
        else:
            base_url = cfg_data.get("base_url")
            model = cfg_data.get("model")
            if not base_url or not model:
                raise ValueError("config must specify 'base_url' and 'model' for real runs")
            client = LLMClient(base_url=base_url, model=model,
                               provider=getattr(agent_config, "provider", "vllm"),
                               agent_config=agent_config)
            model_name = model

        def injection_fn(condition: Condition) -> str:
            """Inject the variant selected for the condition's effective layer.

            Delegates to `build_injection_for_condition`, which resolves
            each active factor's control kind against the condition's
            effective layer and falls back (with a warning) to the real
            skill text when the requested control is missing.
            """
            text, _ = build_injection_for_condition(
                condition, factors, skill_registry, control_registry,
                layer=layer_for(condition),
            )
            return text

        runner = ExperimentRunner(
            client=client,
            agent_config=agent_config,
            paths=paths,
            model_name=model_name,
            run_id=args.run_id,
        )
        summary = runner.run_grid(
            grid=grid,
            registry=skill_registry,
            injection_fn=injection_fn,
            layer=args.layer,
            workers=args.workers,
            limit=args.limit,
            layer_fn=layer_for,
        )
        print(json.dumps(summary, indent=2))
        if summary.get("lock_held"):
            return 2
        return 0 if summary["errors"] == 0 else 1

    except Exception:
        logger.exception("runner failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
