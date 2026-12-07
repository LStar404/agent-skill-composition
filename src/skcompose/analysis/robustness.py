"""Robustness analyses for the main confirmatory result (reproducible versions of ad hoc checks).

WHY THIS MODULE EXISTS
----------------------
The main confirmatory result is a tight null on the per-document estimand.
Whether it stands depends on two reviewer questions:

1. Does the mid-run concurrency change confound condition? If some cells of a
   task ran before the change and others after it, a regime effect could leak
   into the within-task contrast. ``regime_sensitivity`` recomputes the primary
   contrast separately inside each regime. Every retained task's within-task
   contrast is built only from rollouts of a single regime.
2. Is there any selection-free evidence of per-skill heterogeneity? Naming the
   largest and smallest of four noisy per-skill estimates is post-hoc
   selection. ``heterogeneity_test`` asks whether the k per-skill effects differ
   at all (Hotelling's T^2 on successive differences of the per-task per-skill
   contrast vectors) before any pair is named. ``pairwise_contrast`` is the
   post-hoc selected follow-up and is labelled as such.

These two analyses answer exactly those questions and nothing else. They use
the estimator helpers of ``factorial.py`` (cell means, weights, the task-level
t summary) and never re-implement the estimator.

CONVENTIONS
-----------
Same as ``factorial.py``: the unit of inference is the task, cell means are
taken over seeds, condition ``c<bits>`` has bit i (counted from the right) =
``factors[i]``, CIs use t(n_tasks - 1), errored rollouts are excluded, and any
unusable input leads to a refusal (``est=None`` / ``p=None`` plus notes),
never a silent repair.
"""

from __future__ import annotations

import logging
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

from .factorial import (
    MIN_TASKS,
    _as_outcome,
    _cond_name,
    _factorial_parser,
    _prepare_factorial,
    _t_summary,
    factorial_weights,
)
from .stats import filter_rollouts, load_rollouts

logger = logging.getLogger(__name__)

REGIMES = ("pre", "post")
COND_LIMIT = 1e12
ZERO_VAR_TOL = 1e-12

REGIME_ASSUMPTION = (
    "Regime is assigned by record order: the first cut[path] parsed records of each append-only "
    "results file are 'pre', the rest 'post'. Records carry no timestamp, so this ASSUMES append "
    "order equals production order, which the single-writer lock guarantees. Malformed lines "
    "skipped by the loader do not count toward the cut.")


def _norm_path(p: Any) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _complete_tasks(rows: Sequence[dict], k: int, outcome: str) -> tuple[list[str], list[str]]:
    """(tasks with every one of the 2^k cells present among usable rows, all other tasks)."""
    parse = _factorial_parser(k)
    n_cells = 2 ** k
    seen = {str(r.get("task_id")) for r in rows}
    present: dict[str, set[int]] = defaultdict(set)
    for r in filter_rollouts(list(rows)):
        m = parse(str(r.get("condition", "")))
        if m is None or _as_outcome(r.get(outcome)) is None:
            continue
        present[str(r.get("task_id"))].add(m)
    complete = sorted(t for t in seen if len(present[t]) == n_cells)
    partial = sorted(seen - set(complete))
    return complete, partial


def _blank_regime() -> dict:
    return {"n_tasks": 0, "est": None, "se": None, "ci90": None, "ci95": None, "df": None,
            "tasks": [], "excluded_incomplete_tasks": [], "n_rollouts": 0, "per_task_D": {},
            "note": "", "notes": []}


def _contrast_on_complete(rows: Sequence[dict], factors: list[str], outcome: str, label: str) -> dict:
    """The factorial.py task-level contrast, restricted to tasks complete within ``rows``."""
    k = len(factors)
    res = _blank_regime()
    notes: list[str] = res["notes"]
    complete, partial = _complete_tasks(rows, k, outcome)
    res["tasks"] = complete
    res["excluded_incomplete_tasks"] = partial
    res["n_tasks"] = len(complete)
    if partial:
        notes.append(f"{len(partial)} task(s) lack at least one cell inside regime {label!r} and "
                     f"are excluded: {partial}")
    if len(complete) < MIN_TASKS:
        notes.append(f"refusing: only {len(complete)} complete task(s) in regime {label!r} "
                     f"(< {MIN_TASKS}); a task-level t interval is unsupported")
        res["note"] = "; ".join(notes)
        return res
    keep = set(complete)
    sub = [r for r in rows if str(r.get("task_id")) in keep]
    ybar, prep_notes, n_used = _prepare_factorial(sub, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        notes.append(f"refusing: rows of regime {label!r} are unusable (see notes)")
        res["note"] = "; ".join(notes)
        return res
    w = factorial_weights(k)
    per_task = {t: float(sum(w[m] * ybar[t][m] for m in w)) for t in sorted(ybar)}
    s = _t_summary(list(per_task.values()))
    res.update(est=s["est"], se=s["se"], ci90=s["ci90"], ci95=s["ci95"], df=s["df"],
               n_tasks=len(per_task), per_task_D=per_task)
    res["note"] = "; ".join(notes)
    return res


def regime_sensitivity(results_paths: Sequence[str], factors: list[str], cut: dict[str, int],
                       outcome: str = "success") -> dict:
    """Primary factorial contrast computed separately before and after the concurrency change.

    ``cut`` maps each results-file path to the number of leading records (by
    line order in the append-only file) produced under the pre-change regime;
    later records are post-change. Line order is the only available proxy for
    regime because the records carry no timestamp, so this ASSUMES that append
    order equals production order. The single-writer lock guarantees that.
    """
    if isinstance(results_paths, (str, Path)):
        results_paths = [results_paths]
    factors = [str(f) for f in factors]
    if not factors:
        raise ValueError("no factors given")
    k = len(factors)
    norm_cut: dict[str, tuple[Any, int]] = {}
    for key, v in cut.items():
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"cut[{key!r}] must be an int record count, got {v!r}")
        norm_cut[_norm_path(key)] = (key, v)
    used: set[str] = set()
    rows: list[dict] = []
    files: list[dict] = []
    for p in results_paths:
        np_ = _norm_path(p)
        if np_ not in norm_cut:
            raise ValueError(f"no cut given for results file {str(p)!r}")
        used.add(np_)
        n_pre = norm_cut[np_][1]
        recs = load_rollouts(p)
        if not 0 <= n_pre <= len(recs):
            raise ValueError(f"cut for {str(p)!r} is {n_pre}, outside [0, {len(recs)}] records")
        for i, r in enumerate(recs):
            r.setdefault("_source", str(p))
            r["_line"] = i
            r["_regime"] = "pre" if i < n_pre else "post"
        rows.extend(recs)
        files.append({"path": str(p), "n_records": len(recs), "n_pre": n_pre,
                      "n_post": len(recs) - n_pre})
    unused = [norm_cut[n][0] for n in norm_cut if n not in used]
    if unused:
        raise ValueError(f"cut names file(s) not in results_paths: {unused}")

    by_regime = {g: [r for r in rows if r["_regime"] == g] for g in REGIMES}
    out: dict[str, Any] = {g: _contrast_on_complete(by_regime[g], factors, outcome, g) for g in REGIMES}
    out["all"] = _contrast_on_complete(rows, factors, outcome, "all")
    tasks_in = {g: {str(r.get("task_id")) for r in by_regime[g]} for g in REGIMES}
    split = sorted(tasks_in["pre"] & tasks_in["post"])
    overlap = sorted(set(out["pre"]["tasks"]) & set(out["post"]["tasks"]))
    out["n_split_tasks"] = len(split)
    out["split_tasks"] = split
    out["files"] = files

    parts = [REGIME_ASSUMPTION,
             f"pre: {out['pre']['n_tasks']} complete task(s); post: {out['post']['n_tasks']}; "
             f"all: {out['all']['n_tasks']}; {len(split)} task(s) straddle the change"]
    if split:
        parts.append(f"split task(s) {split} contribute to a per-regime estimate only where all of "
                     "their cells fall inside that regime")
    if overlap:
        parts.append(f"task(s) {overlap} are complete in BOTH regimes (rerun?) and enter both "
                     "per-regime estimates")
    if k != 4:
        parts.append(f"k={k}: weights are the generalised 4(k_c-k/2)/(k*2^k) of factorial.py "
                     "(identical to (k_c-2)/2^k only at k=4)")
    for g in REGIMES:
        if out[g]["est"] is None:
            parts.append(f"{g}: NOT ESTIMATED ({out[g]['note']})")
    out["note"] = "; ".join(parts)
    return out


def _skill_signs(k: int) -> np.ndarray:
    """k x 2^k matrix of s_jc / 2^(k-1), with s_jc = +1 if bit j of c is set else -1."""
    half = 2 ** (k - 1)
    return np.array([[1.0 if (m >> j) & 1 else -1.0 for m in range(2 ** k)] for j in range(k)]) / half


def _skill_matrix(rows: Sequence[dict], factors: list[str], outcome: str
                  ) -> tuple[list[str], np.ndarray | None, list[str], int]:
    """Per-task per-skill contrast matrix E (n_tasks x k), or None plus notes."""
    k = len(factors)
    ybar, notes, n_used = _prepare_factorial(rows, factors, outcome)
    if ybar is None:
        return [], None, notes, n_used
    tasks = sorted(ybar)
    W = _skill_signs(k)
    Y = np.array([[ybar[t][m] for m in range(2 ** k)] for t in tasks], dtype=float)
    return tasks, Y @ W.T, notes, n_used


def _corr(E: np.ndarray) -> list[list[float | None]]:
    k = E.shape[1]
    cov = np.atleast_2d(np.cov(E, rowvar=False, ddof=1))
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    out: list[list[float | None]] = []
    for i in range(k):
        row: list[float | None] = []
        for j in range(k):
            if sd[i] > 0 and sd[j] > 0:
                row.append(float(cov[i, j] / (sd[i] * sd[j])))
            else:
                row.append(None)
        out.append(row)
    return out


def heterogeneity_test(rows: Sequence[dict], factors: list[str], outcome: str = "success") -> dict:
    """Selection-free test of H0: all k per-skill effects are equal (Hotelling's T^2).

    Per task t, ``E_tj = (1/2^(k-1)) sum_c s_jc ybar_tc``, with s_jc = +1 if
    skill j is present in cell c and -1 otherwise. C is the (k-1) x k
    successive-difference matrix (row i: +1 at column i, -1 at column i+1).
    ``X = E C^T``, n tasks, p = k-1, m = mean(X), S = cov(X, ddof=1),
    ``T^2 = n m^T S^-1 m`` and ``F = (n-p)/(p(n-1)) T^2 ~ F(p, n-p)``.

    The test involves NO selection. It asks whether the k effects differ at
    all, before any pair is named. It refuses (``p=None``) with fewer than
    k+2 tasks, or when S is singular or numerically zero. It never returns a
    p-value from a pseudo-inverse.
    """
    factors = [str(f) for f in factors]
    k = len(factors)
    res: dict[str, Any] = {
        "test": "Hotelling T^2 on successive differences of per-task per-skill contrasts "
                "(H0: all per-skill effects equal; selection-free)",
        "factors": factors, "k": k, "T2": None, "F": None, "df1": None, "df2": None, "p": None,
        "cond": None, "per_skill_mean": {}, "per_skill_se": {}, "corr": None,
        "n_tasks": 0, "n_rollouts": 0, "notes": []}
    notes: list[str] = res["notes"]
    if k < 2:
        notes.append("refusing: heterogeneity needs at least 2 factors")
        return res
    if len(set(factors)) != k:
        notes.append(f"refusing: duplicate factor names {factors}")
        return res
    tasks, E, prep_notes, n_used = _skill_matrix(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if E is None:
        notes.append("refusing: per-task cell means unavailable (see notes)")
        return res
    n = len(tasks)
    res["n_tasks"] = n
    for j, f in enumerate(factors):
        s = _t_summary(E[:, j])
        res["per_skill_mean"][f] = s["est"]
        res["per_skill_se"][f] = s["se"]
    res["corr"] = _corr(E)
    if n < k + 2:
        notes.append(f"refusing: {n} task(s) < k+2 = {k + 2}; Hotelling T^2 is unsupported")
        return res
    p = k - 1
    C = np.zeros((p, k))
    for i in range(p):
        C[i, i] = 1.0
        C[i, i + 1] = -1.0
    X = E @ C.T
    mvec = X.mean(axis=0)
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    if not np.all(np.isfinite(S)):
        notes.append("refusing: covariance of the successive differences is not finite")
        return res
    scale = max(1.0, float(np.abs(X).max()))
    if float(np.diag(S).max()) <= (ZERO_VAR_TOL * scale) ** 2:
        notes.append("refusing: covariance of the successive differences is numerically zero "
                     "(no between-task variation); no p-value from a degenerate S")
        return res
    try:
        with np.errstate(all="ignore"):
            cond = float(np.linalg.cond(S))
    except np.linalg.LinAlgError as e:
        notes.append(f"refusing: covariance is singular ({e})")
        return res
    res["cond"] = cond if math.isfinite(cond) else None
    if not math.isfinite(cond) or cond > COND_LIMIT:
        notes.append(f"refusing: covariance is singular or ill-conditioned (cond={cond:.3g} > "
                     f"{COND_LIMIT:.0e}); no pseudo-inverse is used")
        return res
    try:
        sol = np.linalg.solve(S, mvec)
    except np.linalg.LinAlgError as e:
        notes.append(f"refusing: covariance is singular ({e})")
        return res
    T2 = max(0.0, float(n * mvec @ sol))
    F = (n - p) / (p * (n - 1)) * T2
    res.update(T2=T2, F=float(F), df1=p, df2=n - p, p=float(stats.f.sf(F, p, n - p)))
    return res


def pairwise_contrast(rows: Sequence[dict], factors: list[str], a: str, b: str,
                      outcome: str = "success") -> dict:
    """Within-task difference of two per-skill effects, ``E_ta - E_tb``.

    This is the POST-HOC SELECTED contrast: (a, b) is usually picked after
    looking at the per-skill estimates (e.g. max vs min). Its unadjusted p-value
    and t(n-1) CIs do not account for that selection. The caller must disclose
    the selection, should first report ``heterogeneity_test``, and must confirm
    the contrast on a fresh task set before calling it a finding.
    """
    factors = [str(f) for f in factors]
    a, b = str(a), str(b)
    if a not in factors or b not in factors:
        raise ValueError(f"a={a!r} and b={b!r} must both be in factors {factors}")
    if a == b:
        raise ValueError("a and b must differ")
    res: dict[str, Any] = {
        "a": a, "b": b, "selected_post_hoc": True,
        "est": None, "se": None, "ci90": None, "ci95": None, "df": None, "t": None, "p": None,
        "n_tasks": 0, "n_rollouts": 0, "per_task_diff": {},
        "notes": ["POST-HOC SELECTED contrast: p-value and CIs are unadjusted for selection; "
                  "disclose the selection and confirm on a fresh task set"]}
    notes: list[str] = res["notes"]
    tasks, E, prep_notes, n_used = _skill_matrix(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if E is None:
        notes.append("refusing: per-task cell means unavailable (see notes)")
        return res
    ia, ib = factors.index(a), factors.index(b)
    d = E[:, ia] - E[:, ib]
    s = _t_summary(d)
    res.update(est=s["est"], se=s["se"], ci90=s["ci90"], ci95=s["ci95"], df=s["df"],
               n_tasks=len(tasks), per_task_diff={t: float(v) for t, v in zip(tasks, d)})
    if s["se"] > 0:
        tstat = s["est"] / s["se"]
        res["t"] = float(tstat)
        res["p"] = float(2.0 * stats.t.sf(abs(tstat), s["df"]))
    else:
        notes.append("se is zero; no p-value reported")
    return res


__all__ = ["regime_sensitivity", "heterogeneity_test", "pairwise_contrast", "REGIME_ASSUMPTION",
           "_cond_name"]
