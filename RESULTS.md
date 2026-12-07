# Results

**Status: no experimental results yet.** This file stays empty of numbers until there are rollouts to report. Every number that ever appears here is generated from `results/` by `src/skcompose/analysis/`, with the run id and git commit recorded next to it. Nothing is typed by hand.

What *has* been measured so far is infrastructure validity, not a scientific finding:

| Check | Result | Where |
|---|---|---|
| Verifier self-check (gold passes, stub fails) | 33 / 34 polyglot Python tasks valid; `paasio` excluded | `results/task_selfcheck.json`, [EXPERIMENTS.md](EXPERIMENTS.md#e0--task-suite-verification-measured-run-2026-12-07) |
| Möbius ↔ interaction-contrast identity | agreement to 1e-9 on a synthetic 2×2 design | `tests/test_agent.py` + manual check, [THEORY.md](THEORY.md#1-the-harness-as-a-set-function) |
| Pipeline resume / corruption tolerance | zero duplicated rows on re-run; survives a truncated final line | `tests/test_runner_e2e.py` |
| Test suite | 43 passing | `python -m pytest -q` |
| Model serving | Qwen3-30B-A3B 4-bit not servable on this stack; dense fallback in progress | [FAILURES.md](FAILURES.md#f1) |

## Planned reporting format

For each experiment, one table per claim, with:

- $n$ rollouts, number of tasks, number of seeds;
- effect in **pp** with a 95% CI clustered on task (not row), plus the log-odds refit as a scale check;
- the equivalence margin for any "no effect" claim, and the TOST result;
- the run id and git commit;
- the failure counts by type (turn cap, token cap, verifier timeout, infrastructure error), because a skill that "helps" by shortening rollouts is a different claim from one that raises pass rate.

## Anti-patterns this file will not contain

- A success-rate number without its CI and n.
- A p-value from a per-pair test presented without noting that 28 pairs were tested (pooled τ, mean interaction and the permutation test are the primary statistics precisely to avoid this).
- Any comparison whose conditions differed in more than the injected skill block.
- Any number produced by a run whose config is not in `configs/` and whose raw log is not in `results/`.
