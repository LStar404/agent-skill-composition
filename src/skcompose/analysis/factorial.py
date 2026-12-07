"""Primary pre-registered estimator (PREREGISTRATION Appendix B): the factorial contrast.

This module decides the paper's single confirmatory claim, so it is written to
be exact, to state its assumptions, and to REFUSE (``est=None`` plus ``notes``)
rather than produce a number the data cannot support.

ESTIMATOR (task-level, not per-rollout)
---------------------------------------
* Unit of inference = task. For each task t and each cell c of the full 2^k
  factorial (condition ``c<bits>``, bit i counted from the RIGHT = ``factors[i]``,
  same convention as ``stats.py``), ``ybar[t][c]`` is the mean outcome over that
  cell's seeds. Seeds only reduce noise inside a cell; they are never treated
  as independent observations.
* ``D_t = sum_c a_c * ybar[t][c]``; ``est = mean_t(D_t)``;
  ``se = sd(D_t, ddof=1) / sqrt(n_tasks)``; CIs use the Student t reference
  with ``n_tasks - 1`` df (90%: t_{n-1,0.95}; 95%: t_{n-1,0.975}). Because the
  contrast is formed inside each task, task difficulty and any replica/shard
  offset (shards are split by task) cancel exactly.
* Every task is weighted equally, whatever its seed counts.

WEIGHTS
-------
Appendix B writes ``a_c = (k_c - 2) / 2^k`` with ``k_c`` = popcount of the
condition mask. That expression is a proper contrast (sum a_c = 0,
sum a_c^2 = 1/2^k) only at k = 4. The main experiment runs k = 4 precisely so
that this literal formula applies. For any other k the literal expression is
NOT a contrast (at k = 3 the weights sum to -0.5, so the estimate absorbs
-0.5 x baseline success and cannot recover a planted effect), so we apply the
generalisation

    a_c = 4 * (k_c - k/2) / (k * 2^k),

which equals ``(k_c - 2)/2^k`` exactly at k = 4 and, for every k, equals the
mean over skills of the per-skill main contrasts (``per_skill_contrasts``).
If ``p_c = base_t + delta * (k_c - k/2)`` then ``sum_c a_c p_c = delta``.
Its sum of squares is ``4 / (k * 2^k)`` (= 1/2^k only at k = 4; 1/6 at k = 3).
Both the applied and the literal-formula targets are checked and recorded, and
for k != 4 a note flags the generalisation as a preregistration deviation that
must be reported.

EQUIVALENCE (TOST)
------------------
Margin 0.05 is in SUCCESS-PROBABILITY units (0.05 = 5 percentage points).
Two one-sided t tests at alpha = 0.05 with the same t(n-1) reference;
equivalence <=> both p < 0.05 <=> the 90% CI lies strictly inside
(-margin, +margin).

DATA HYGIENE
------------
Errored rollouts (infrastructure failures) are excluded, following
``stats.filter_rollouts``; the count is reported. Duplicate
(task_id, condition, seed) keys, unparseable conditions, non-numeric outcomes,
tasks that lose all rows, fewer than 3 tasks, or any task missing any cell all
cause a refusal. A partial task set is never used silently.
"""

from __future__ import annotations

import logging
import math
import numbers
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Hashable, Sequence

import numpy as np
from scipy import stats

from .stats import filter_rollouts, load_rollouts

logger = logging.getLogger(__name__)

PP = 100.0
TOST_MARGIN = 0.05  # success-probability units: 0.05 == 5 percentage points
TOST_ALPHA = 0.05
MIN_TASKS = 3
EMPTY_CONDITION = "c_empty"
ESTIMATOR_NAME = "Appendix B factorial contrast, weights (k_c-2)/2^k, task-level t interval"
D6_LABEL = "D6 non-degenerate tasks (secondary, conditional)"
D6_ESTIMAND = ("the average effect among tasks that were not deterministically unsolved "
               "or solved under every condition in this design")

_COND_RE = re.compile(r"^c([01]+)$")


def load_run(paths: Sequence[str | Path] | str | Path) -> list[dict]:
    """Read and concatenate one or more ``results.jsonl`` files (e.g. the two shards).

    Malformed lines are skipped with a warning (via ``stats.load_rollouts``) so
    that a truncated final line does not hide completed rollouts. Each record is
    tagged with ``_source`` (its file) so that a duplicate key can be traced to
    the writers that produced it.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows: list[dict] = []
    for p in paths:
        recs = load_rollouts(p)
        for r in recs:
            r.setdefault("_source", str(p))
        rows.extend(recs)
    logger.info("load_run: %d rows from %d file(s)", len(rows), len(paths))
    return rows


def _key(r: dict) -> tuple[str, str, Any]:
    return (str(r.get("task_id")), str(r.get("condition", "")), r.get("seed"))


def _skey(k: tuple) -> tuple:
    return tuple(str(x) for x in k)


def validate_grid(rows: Sequence[dict], expected_cells: int, expected_seeds: int,
                  *, expected_tasks: Sequence[str] | None = None) -> dict:
    """Check that merged rows form a complete design; report, never repair.

    Duplicate (task_id, condition, seed) keys are listed with their count and
    source files and are NEVER deduped: a duplicate means two writers touched
    the same cell, which would silently double-weight it.
    """
    rows = list(rows)
    notes: list[str] = []
    counts = Counter(_key(r) for r in rows)
    sources: dict[tuple, set[str]] = defaultdict(set)
    for r in rows:
        if r.get("_source") is not None:
            sources[_key(r)].add(str(r["_source"]))
    duplicates = [
        {"task_id": t, "condition": c, "seed": s, "count": n, "sources": sorted(sources[(t, c, s)])}
        for (t, c, s), n in sorted(counts.items(), key=lambda kv: _skey(kv[0])) if n > 1
    ]

    tasks = sorted({k[0] for k in counts})
    conds = sorted({k[1] for k in counts})
    seeds_obs = sorted({k[2] for k in counts}, key=str)

    width = expected_cells.bit_length() - 1 if expected_cells > 0 else -1
    unexpected: list[str] = []
    if width >= 1 and 2 ** width == expected_cells and conds and all(_COND_RE.match(c) for c in conds):
        exp_conds = [f"c{m:0{width}b}" for m in range(expected_cells)]
        unexpected = [c for c in conds if c not in exp_conds]
        if unexpected:
            notes.append(f"unexpected condition(s) for a {width}-factor design: {unexpected}")
    else:
        exp_conds = conds
        if len(conds) != expected_cells:
            notes.append(f"observed {len(conds)} condition(s), expected {expected_cells}")

    if all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < expected_seeds for s in seeds_obs):
        exp_seeds: list[Any] = list(range(expected_seeds))
    else:
        exp_seeds = seeds_obs
        notes.append(f"seed values {seeds_obs} are not all ints in [0, {expected_seeds}); "
                     "checking against the observed seed set")

    task_universe = tasks
    task_mismatch = False
    if expected_tasks is not None:
        exp_t = sorted({str(t) for t in expected_tasks})
        absent = sorted(set(exp_t) - set(tasks))
        extra = sorted(set(tasks) - set(exp_t))
        if absent:
            notes.append(f"expected task(s) with no rows at all: {absent}")
        if extra:
            notes.append(f"task(s) not in the expected list: {extra}")
        task_mismatch = bool(absent or extra)
        task_universe = sorted(set(exp_t) | set(tasks))

    missing = [{"task_id": t, "condition": c, "seed": s}
               for t in task_universe for c in exp_conds for s in exp_seeds
               if (t, c, s) not in counts]

    n_cells = len(conds)
    n_seeds = len(seeds_obs)
    complete = (not missing and not duplicates and not unexpected and not task_mismatch
                and n_cells == expected_cells and n_seeds == expected_seeds)
    if duplicates:
        logger.warning("validate_grid: %d duplicate key(s) -- two writers?", len(duplicates))
    if missing:
        logger.warning("validate_grid: %d missing (task, condition, seed) key(s)", len(missing))
    return {"n_rows": len(rows), "n_tasks": len(tasks), "n_cells": n_cells, "n_seeds": n_seeds,
            "missing": missing, "duplicates": duplicates, "complete": bool(complete), "notes": notes}


def _as_outcome(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, numbers.Real):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _cell_table(rows: Sequence[dict], parse: Callable[[str], Hashable | None], outcome: str
                ) -> tuple[dict[str, dict[Hashable, list[float]]], list[str], int, bool]:
    """Group outcomes by task and cell. Returns (cells, notes, n_used, ok)."""
    rows = list(rows)
    notes: list[str] = []
    ok = True
    kept = filter_rollouts(rows)
    n_err = len(rows) - len(kept)
    if n_err:
        notes.append(f"{n_err} errored rollout(s) excluded as infrastructure failures")
    counts = Counter(_key(r) for r in kept)
    dups = sorted((k for k, n in counts.items() if n > 1), key=_skey)
    if dups:
        ok = False
        notes.append(f"{len(dups)} duplicate (task_id, condition, seed) key(s), e.g. {dups[:3]}; "
                     "refusing (duplicates double-weight cells; run validate_grid)")
    bad_cond: Counter = Counter()
    bad_out = 0
    cells: dict[str, dict[Hashable, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in kept:
        t, c, _ = _key(r)
        cell = parse(c)
        if cell is None:
            bad_cond[c] += 1
            continue
        y = _as_outcome(r.get(outcome))
        if y is None:
            bad_out += 1
            continue
        cells[t][cell].append(y)
    if bad_cond:
        ok = False
        notes.append(f"unparseable/unexpected condition(s) {dict(bad_cond)}; refusing (wrong file merged?)")
    if bad_out:
        ok = False
        notes.append(f"{bad_out} non-error row(s) with missing or non-numeric {outcome!r}; refusing")
    lost = sorted({str(r.get("task_id")) for r in rows} - set(cells))
    if lost and not bad_cond and not bad_out:
        ok = False
        notes.append(f"task(s) with no usable rows after error filtering: {lost}; refusing "
                     "(would silently shrink the task set)")
    n_used = sum(len(v) for d in cells.values() for v in d.values())
    return {t: dict(d) for t, d in cells.items()}, notes, n_used, ok


def _factorial_parser(k: int) -> Callable[[str], int | None]:
    def parse(cond: str) -> int | None:
        m = _COND_RE.match(cond)
        if m is None or len(m.group(1)) != k:
            return None
        return int(m.group(1), 2)
    return parse


def _cond_name(mask: int, k: int) -> str:
    return f"c{mask:0{k}b}"


def _popcount(m: int) -> int:
    return bin(m).count("1")


def _prepare_factorial(rows: Sequence[dict], factors: Sequence[str], outcome: str
                       ) -> tuple[dict[str, dict[int, float]] | None, list[str], int]:
    """Per-task cell means ``ybar[t][mask]`` over the full 2^k grid, or None + notes."""
    k = len(factors)
    n_cells = 2 ** k
    cells, notes, n_used, ok = _cell_table(rows, _factorial_parser(k), outcome)
    if not ok:
        return None, notes, n_used
    tasks = sorted(cells)
    if len(tasks) < MIN_TASKS:
        notes.append(f"only {len(tasks)} task(s) (< {MIN_TASKS}); a task-level t interval is unsupported")
        return None, notes, n_used
    missing = []
    for t in tasks:
        miss = [m for m in range(n_cells) if not cells[t].get(m)]
        if miss:
            missing.append(f"task {t!r} missing {len(miss)} of {n_cells} cell(s): "
                           + ", ".join(_cond_name(m, k) for m in miss))
    if missing:
        notes.extend(missing)
        notes.append("refusing: every task must contribute every cell; a partial task set is never used")
        return None, notes, n_used
    seed_n = [len(cells[t][m]) for t in tasks for m in range(n_cells)]
    if min(seed_n) != max(seed_n):
        notes.append(f"unequal seeds per cell (min {min(seed_n)}, max {max(seed_n)}); "
                     "cell means still used, tasks still equally weighted")
    ybar = {t: {m: float(np.mean(cells[t][m])) for m in range(n_cells)} for t in tasks}
    return ybar, notes, n_used


def _t_summary(values: Sequence[float]) -> dict:
    d = np.asarray(values, dtype=float)
    n = d.size
    est = float(d.mean())
    se = float(d.std(ddof=1)) / math.sqrt(n)
    df = n - 1
    q90 = float(stats.t.ppf(0.95, df))
    q95 = float(stats.t.ppf(0.975, df))
    return {"est": est, "se": se, "df": df,
            "ci90": [est - q90 * se, est + q90 * se],
            "ci95": [est - q95 * se, est + q95 * se]}


def _tost(est: float, se: float, df: int, margin: float = TOST_MARGIN, alpha: float = TOST_ALPHA) -> dict:
    """Two one-sided t tests; equivalent <=> 90% CI strictly inside (-margin, +margin)."""
    if se > 0:
        p_lower = float(stats.t.sf((est + margin) / se, df))   # H0: theta <= -margin
        p_upper = float(stats.t.cdf((est - margin) / se, df))  # H0: theta >= +margin
    else:
        p_lower = 0.0 if est > -margin else 1.0
        p_upper = 0.0 if est < margin else 1.0
    return {"margin": margin, "alpha": alpha, "df": df, "p_lower": p_lower, "p_upper": p_upper,
            "equivalent": bool(max(p_lower, p_upper) < alpha),
            "units": "success probability (0.05 = 5 pp)"}


def _empty_tost(margin: float) -> dict:
    return {"margin": margin, "alpha": TOST_ALPHA, "df": None, "p_lower": None, "p_upper": None,
            "equivalent": None, "units": "success probability (0.05 = 5 pp)"}


def factorial_weights(k: int) -> dict[int, float]:
    """Applied pooled weights ``a_c = 4 (k_c - k/2) / (k 2^k)`` (== (k_c-2)/2^k at k=4)."""
    return {m: 4.0 * (_popcount(m) - k / 2.0) / (k * 2 ** k) for m in range(2 ** k)}


def factorial_contrast(rows: Sequence[dict], factors: list[str], outcome: str = "success",
                       *, margin: float = TOST_MARGIN,
                       task_subset: Sequence[str] | None = None) -> dict:
    """The PRIMARY confirmatory estimate: average marginal effect of adding one skill.

    See the module docstring for the weights (and why the literal Appendix B
    expression is generalised for k != 4), the task-level t interval, and the
    TOST equivalence test (margin in success-probability units; 0.05 = 5 pp).
    Returns ``est=None`` with explanatory ``notes`` when fewer than 3 tasks are
    available, any task lacks any cell, or the rows are otherwise unusable.

    ``task_subset`` (default None = every task; the primary analysis always
    passes None) restricts the identical estimator to the named tasks. It is
    the single code path used by ``factorial_contrast_subset`` (D6). A subset
    naming a task with no rows, or an empty subset, is refused.
    """
    k = len(factors)
    res: dict[str, Any] = {
        "estimator": ESTIMATOR_NAME, "factors": list(factors), "outcome": outcome,
        "est": None, "se": None, "ci90": None, "ci95": None, "df": None,
        "n_tasks": 0, "n_rollouts": 0, "n_cells": 2 ** k if k else 0,
        "weight_sum_squares": None, "expected_weight_sum_squares": None, "weight_sum": None,
        "weights": {}, "per_task_D": {}, "tost": _empty_tost(margin), "task_subset": None,
        "notes": [],
    }
    notes: list[str] = res["notes"]
    if k < 1:
        notes.append("no factors given")
        return res
    w = factorial_weights(k)
    wss = float(sum(a * a for a in w.values()))
    wsum = float(sum(w.values()))
    expected = 4.0 / (k * 2 ** k)
    res.update(weight_sum_squares=wss, expected_weight_sum_squares=expected, weight_sum=wsum,
               weights={_cond_name(m, k): a for m, a in w.items()})
    if not math.isclose(wss, expected, rel_tol=1e-12) or abs(wsum) > 1e-12:
        notes.append(f"weight check failed (sum a^2={wss}, expected {expected}; sum a={wsum})")
        return res
    if k == 4:
        if not math.isclose(wss, 1.0 / 2 ** k, rel_tol=1e-12):
            notes.append("weight check failed against literal Appendix B (sum a^2 != 1/2^k)")
            return res
    else:
        literal_sum = sum((_popcount(m) - 2) / 2 ** k for m in range(2 ** k))
        notes.append(
            f"PREREGISTRATION DEVIATION (report it): literal Appendix B weights (k_c-2)/2^k are a "
            f"contrast only for k=4; at k={k} they sum to {literal_sum:+.3f} and load the baseline. "
            f"Applied 4(k_c-k/2)/(k*2^k) (identical at k=4; = mean of per-skill main contrasts), "
            f"sum a^2 = {expected:.6g} rather than 1/2^k = {1.0 / 2 ** k:.6g}.")
    if task_subset is not None:
        wanted = sorted({str(t) for t in task_subset})
        res["task_subset"] = wanted
        if not wanted:
            notes.append("task subset is empty; refusing (nothing to estimate)")
            return res
        present = {str(r.get("task_id")) for r in rows}
        absent = sorted(set(wanted) - present)
        if absent:
            notes.append(f"task subset names task(s) with no rows: {absent}; refusing")
            return res
        keep = set(wanted)
        rows = [r for r in rows if str(r.get("task_id")) in keep]
        notes.append(f"restricted to a pre-specified subset of {len(wanted)} of {len(present)} task(s)")
    ybar, prep_notes, n_used = _prepare_factorial(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        logger.warning("factorial_contrast refused: %s", "; ".join(notes))
        return res
    per_task = {t: float(sum(w[m] * ybar[t][m] for m in w)) for t in sorted(ybar)}
    s = _t_summary(list(per_task.values()))
    res.update(est=s["est"], se=s["se"], ci90=s["ci90"], ci95=s["ci95"], df=s["df"],
               n_tasks=len(per_task), per_task_D=per_task,
               tost=_tost(s["est"], s["se"], s["df"], margin))
    return res


def _responsiveness(rows: Sequence[dict], n_cells: int, outcome: str = "success") -> dict[str, list[str]]:
    """Classify each task by its outcomes pooled over ALL cells and seeds.

    Only rows whose condition parses as a cell of the 2^k design implied by
    ``n_cells`` count (when ``n_cells`` is a power of two >= 2); errored rows are
    excluded exactly as in the estimator. A rollout counts as containing a
    success if y > 0 and a failure if y < 1 (for binary outcomes: y == 1 / y == 0).
    """
    rows = list(rows)
    all_tasks = sorted({str(r.get("task_id")) for r in rows})
    parse: Callable[[str], int | None] | None = None
    if n_cells >= 2 and (n_cells & (n_cells - 1)) == 0:
        parse = _factorial_parser(n_cells.bit_length() - 1)
    else:
        logger.warning("_responsiveness: n_cells=%r is not a power of two >= 2; pooling all conditions",
                       n_cells)
    has_s: dict[str, bool] = defaultdict(bool)
    has_f: dict[str, bool] = defaultdict(bool)
    n_obs: Counter = Counter()
    for r in filter_rollouts(rows):
        t, c, _ = _key(r)
        if parse is not None and parse(c) is None:
            continue
        y = _as_outcome(r.get(outcome))
        if y is None:
            continue
        n_obs[t] += 1
        if y > 0:
            has_s[t] = True
        if y < 1:
            has_f[t] = True
    out: dict[str, list[str]] = {"floor": [], "ceiling": [], "non_degenerate": [], "no_data": []}
    for t in all_tasks:
        if not n_obs[t]:
            out["no_data"].append(t)
        elif not has_s[t]:
            out["floor"].append(t)
        elif not has_f[t]:
            out["ceiling"].append(t)
        else:
            out["non_degenerate"].append(t)
    if out["no_data"]:
        logger.warning("_responsiveness: task(s) with no usable rows: %s", out["no_data"])
    return out


def non_degenerate_tasks(rows: Sequence[dict], n_cells: int, outcome: str = "success"
                         ) -> tuple[list[str], list[str]]:
    """D6 task split: (non_degenerate, degenerate), both sorted.

    A task is NON-DEGENERATE iff, pooling ALL its rollouts across every cell and
    every seed, it has at least one success AND at least one failure. Tasks with
    0/N successes (floor) or N/N (ceiling), or with no usable rows, are degenerate.

    The selection is NEVER made on the baseline/empty cell alone: that cell is
    part of the contrast, and selecting on it would bias the estimate through
    regression to the mean. Selection uses only each task's pooled total.

    Validity: under the null the cell labels are exchangeable within a task, so
    conditional on a task's total successes D_t is symmetric about zero, and
    selecting on the pooled total does not inflate the type-I error rate. Under
    the alternative the estimand is conditional on responsiveness and must be
    described as "the average effect among tasks that were not deterministically
    unsolved or solved under every condition in this design" -- never as "the
    effect on moderate-difficulty tasks".
    """
    cls = _responsiveness(rows, n_cells, outcome)
    degenerate = sorted(cls["floor"] + cls["ceiling"] + cls["no_data"])
    return list(cls["non_degenerate"]), degenerate


def degenerate_counts(rows: Sequence[dict], n_cells: int, outcome: str = "success") -> dict:
    """Always-report descriptives of floor / ceiling / non-degenerate tasks (pooled over all cells)."""
    cls = _responsiveness(rows, n_cells, outcome)
    n = sum(len(v) for v in cls.values())
    return {"n_tasks": n, "n_floor": len(cls["floor"]), "n_ceiling": len(cls["ceiling"]),
            "n_non_degenerate": len(cls["non_degenerate"]),
            "floor_tasks": list(cls["floor"]), "ceiling_tasks": list(cls["ceiling"]),
            "n_no_data": len(cls["no_data"]), "no_data_tasks": list(cls["no_data"])}


def factorial_contrast_subset(rows: Sequence[dict], factors: list[str], task_subset: Sequence[str],
                              outcome: str = "success", *, margin: float = TOST_MARGIN,
                              subset_label: str = D6_LABEL) -> dict:
    """D6 SECONDARY analysis: the identical D_t estimator, SE and t(m-1) interval on a subset.

    Delegates to ``factorial_contrast(..., task_subset=task_subset)`` so the
    estimator is never duplicated; ``n_tasks`` reflects the subset (m tasks,
    df = m - 1). Intended subset: ``non_degenerate_tasks(rows, 2**k)[0]``.

    Validity: under the null the cell labels are exchangeable within a task, so
    conditional on a task's total successes D_t is symmetric about zero and
    selecting on the pooled total does not inflate the type-I error rate. Under
    the alternative the estimand is conditional on responsiveness: describe it
    as "the average effect among tasks that were not deterministically unsolved
    or solved under every condition in this design", never as "the effect on
    moderate-difficulty tasks".
    """
    if task_subset is None:
        raise ValueError("task_subset is required; use factorial_contrast for the full task set")
    res = factorial_contrast(rows, factors, outcome, margin=margin, task_subset=task_subset)
    res["subset_label"] = subset_label
    res["estimand"] = D6_ESTIMAND
    return res


def per_skill_contrasts(rows: Sequence[dict], factors: list[str], outcome: str = "success") -> dict:
    """EXPLORATORY per-skill main contrasts (not confirmatory, per the preregistration).

    For factor j the weights are ``+1/2^(k-1)`` where bit j is set and
    ``-1/2^(k-1)`` where it is clear, so each estimate is mean(success | j present)
    minus mean(success | j absent) -- the effect of skill j AVERAGED OVER THE
    OTHER SKILLS' CONFIGURATIONS, not its effect in isolation.
    """
    k = len(factors)
    res: dict[str, Any] = {"exploratory": True, "factors": {}, "weight_sum_squares": None,
                           "n_tasks": 0, "n_rollouts": 0, "notes": []}
    notes: list[str] = res["notes"]
    blank = {"est": None, "se": None, "ci90": None, "ci95": None, "n_tasks": 0, "per_task_D": {}}
    if k < 1:
        notes.append("no factors given")
        return res
    half = 2 ** (k - 1)
    weights = {f: {m: (1.0 if (m >> j) & 1 else -1.0) / half for m in range(2 ** k)}
               for j, f in enumerate(factors)}
    wss = float(sum(a * a for a in weights[factors[0]].values()))
    res["weight_sum_squares"] = wss
    res["factors"] = {f: dict(blank) for f in factors}
    if not math.isclose(wss, 4.0 / 2 ** k, rel_tol=1e-12):
        notes.append(f"weight check failed (sum a^2={wss}, expected {4.0 / 2 ** k})")
        return res
    ybar, prep_notes, n_used = _prepare_factorial(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        return res
    tasks = sorted(ybar)
    res["n_tasks"] = len(tasks)
    for f in factors:
        w = weights[f]
        per_task = {t: float(sum(w[m] * ybar[t][m] for m in w)) for t in tasks}
        s = _t_summary(list(per_task.values()))
        res["factors"][f] = {"est": s["est"], "se": s["se"], "ci90": s["ci90"], "ci95": s["ci95"],
                             "n_tasks": len(tasks), "per_task_D": per_task}
    return res


def _ablation_parser(cond: str) -> str | None:
    if cond == EMPTY_CONDITION or (cond.startswith("c_") and len(cond) > 2):
        return cond
    return None


def single_block_contrasts(real_rows: Sequence[dict], control_rows: Sequence[dict], label: str,
                           outcome: str = "success") -> dict:
    """Real skill vs its placebo/inverted control, compared WITHIN TASK.

    The two row sets come from separate runs (different layers) with ablation
    conditions ``c_empty`` and ``c_<factor>``. For each factor the per-task
    difference ``ybar_real[t][c_<f>] - ybar_control[t][c_<f>]`` is formed, so
    task difficulty cancels, then averaged over tasks with a t(n-1) interval.
    """
    real, rnotes, _, rok = _cell_table(real_rows, _ablation_parser, outcome)
    ctrl, cnotes, _, cok = _cell_table(control_rows, _ablation_parser, outcome)
    factors = sorted({c[2:] for arm in (real, ctrl) for d in arm.values() for c in d
                      if c != EMPTY_CONDITION})
    if not factors:
        logger.warning("single_block_contrasts[%s]: no c_<factor> conditions found", label)
        return {}
    shared = [f"[{label}] real arm: {n}" for n in rnotes] + [f"[{label}] control arm: {n}" for n in cnotes]

    def refused(extra: list[str], n_tasks: int = 0) -> dict:
        return {"label": label, "diff": None, "se": None, "ci90": None, "ci95": None,
                "n_tasks": n_tasks, "per_task_diff": {}, "notes": shared + extra}

    if not (rok and cok):
        return {f: refused(["refusing: an arm's rows are unusable"]) for f in factors}
    if set(real) != set(ctrl):
        only_r = sorted(set(real) - set(ctrl))
        only_c = sorted(set(ctrl) - set(real))
        msg = (f"refusing: arms cover different tasks (real only: {only_r}; control only: {only_c}); "
               "a within-task comparison needs identical task sets")
        logger.warning("single_block_contrasts[%s]: %s", label, msg)
        return {f: refused([msg]) for f in factors}
    tasks = sorted(real)
    out: dict[str, dict] = {}
    for f in factors:
        cell = f"c_{f}"
        miss = [t for t in tasks if not real[t].get(cell) or not ctrl[t].get(cell)]
        if miss:
            out[f] = refused([f"refusing: cell {cell} missing in at least one arm for task(s) {miss}"])
            continue
        if len(tasks) < MIN_TASKS:
            out[f] = refused([f"only {len(tasks)} task(s) (< {MIN_TASKS})"], len(tasks))
            continue
        per_task = {t: float(np.mean(real[t][cell]) - np.mean(ctrl[t][cell])) for t in tasks}
        s = _t_summary(list(per_task.values()))
        out[f] = {"label": label, "diff": s["est"], "se": s["se"], "ci90": s["ci90"],
                  "ci95": s["ci95"], "n_tasks": len(tasks), "per_task_diff": per_task,
                  "notes": list(shared)}
    return out


def primary_analysis(rows: Sequence[dict], factors: list[str], outcome: str = "success") -> dict:
    """Confirmatory contrast plus the exploratory per-skill table under ``'per_skill'``."""
    res = factorial_contrast(rows, factors, outcome)
    res["per_skill"] = per_skill_contrasts(rows, factors, outcome)
    return res


def _pp(x: float | None, sign: bool = True) -> str:
    if x is None:
        return "NA"
    return f"{x * PP:{'+' if sign else ''}.2f}"


def _ci(ci: Sequence[float] | None) -> str:
    return "[NA]" if not ci else f"[{_pp(ci[0])}, {_pp(ci[1])}]"


def _p(x: float | None) -> str:
    return "NA" if x is None else f"{x:.4f}"


def format_report(result: dict) -> str:
    """Copy-paste-clean text report in percentage points (pp) for RESULTS.md."""
    k = len(result.get("factors") or [])
    L: list[str] = ["PRIMARY CONFIRMATORY ESTIMATE (PREREGISTRATION Appendix B)",
                    f"Estimator: {ESTIMATOR_NAME} "
                    "(one contrast D_t per task, df = n_tasks - 1; NOT a per-rollout regression)"]
    if k and k != 4:
        L.append(f"  weights as applied for k={k}: 4(k_c-k/2)/(k*2^k), identical to (k_c-2)/2^k at k=4 "
                 "(preregistration deviation, see notes)")
    wss = result.get("weight_sum_squares")
    L.append(f"Factors: {', '.join(result.get('factors') or [])}; tasks: {result.get('n_tasks')}; "
             f"rollouts: {result.get('n_rollouts')}; sum a_c^2 = {wss if wss is None else f'{wss:.6g}'}")
    L.append("")
    if result.get("est") is None:
        L.append("NOT ESTIMATED -- the data cannot support the confirmatory number:")
    else:
        L.append(f"Pooled per-skill effect: {_pp(result['est'])} pp (se {_pp(result['se'], sign=False)} pp)")
        L.append(f"  90% CI {_ci(result['ci90'])} pp   (t_{result['df']}, 0.95)")
        L.append(f"  95% CI {_ci(result['ci95'])} pp   (t_{result['df']}, 0.975)")
        t = result.get("tost") or {}
        m = t.get("margin", TOST_MARGIN)
        verdict = ("EQUIVALENT (90% CI inside the margin)" if t.get("equivalent")
                   else "NOT EQUIVALENT (cannot exclude an effect at the margin)")
        L.append(f"TOST equivalence, margin +/-{m * PP:.2f} pp (success-probability units), alpha "
                 f"{t.get('alpha', TOST_ALPHA)}: p_lower={_p(t.get('p_lower'))}, "
                 f"p_upper={_p(t.get('p_upper'))} -> {verdict}")
    ps = result.get("per_skill")
    if ps:
        L.append("")
        L.append("Per-skill main contrasts (EXPLORATORY; each averaged over the other skills' configurations):")
        L.append(f"  {'skill':<20s} {'est pp':>8s} {'se pp':>7s}  {'90% CI pp':<18s} {'95% CI pp':<18s}")
        for f, v in (ps.get("factors") or {}).items():
            L.append(f"  {f:<20s} {_pp(v.get('est')):>8s} {_pp(v.get('se'), sign=False):>7s}  "
                     f"{_ci(v.get('ci90')):<18s} {_ci(v.get('ci95')):<18s}")
        for n in ps.get("notes") or []:
            if n not in (result.get("notes") or []):
                L.append(f"  note: {n}")
    notes = result.get("notes") or []
    if notes:
        L.append("")
        L.append("Notes:")
        L.extend(f"  - {n}" for n in notes)
    return "\n".join(L)
