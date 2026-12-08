"""Turn-budget analysis: max_turns=16 (main run) vs max_turns=48 (turn-cap run).

WHAT THIS IS -- AND IS NOT
--------------------------
This is a QUASI-EXPERIMENT, NOT A RANDOMISED ONE. The two turn caps come from
two different runs, at different times, with different replica states. They are
not arms randomised within one run. Run-level shifts of 5-8 pp have been measured
in this harness before. A raw "cap 48 minus cap 16" difference in success
therefore mixes the turn-budget effect with any run-level offset.

So the empty condition ``c0000`` (no documents) serves as a run-level anchor.
The PRIMARY quantity is the difference-in-differences

    DiD = (raised_c1111 - raised_c0000) - (base_c1111 - base_c0000),

computed per task and summarised across tasks. It asks whether the skill effect
(c1111 - c0000) differs between the two caps. A run-level offset that shifts
both conditions equally cancels in it. The per-condition cap differences
(raised - base) are reported too; they are secondary because they do NOT cancel
such an offset.

A within-run, randomised comparison would need the turn cap as a per-condition
setting, so that cap-16 and cap-48 cells could be interleaved in one run. The
harness has no such setting yet. Until it does, this module is the honest best.

Functions
---------
``load_runs(base_cap_paths, raised_cap_paths)``
    ``{cap_label: run}``. Each ``run`` carries ``screen.load_screen``'s nested
    dict (``tasks``, ``n_errors``) so errored rows are handled identically, plus
    ``stopped_reason`` counts, the per-row ``rows`` records and the input paths.
``cap_table(rows)``
    Per cap: n, submits, P(submit), successes, P(success), P(success|submit),
    P(success|no submit), mean turns, and the stop-reason breakdown.
``paired_cells(base_rows, raised_rows, conditions=("c0000", "c1111"))``
    Paired (task, condition) cap differences, task-level t summaries, and the
    DiD. Refuses (``est is None`` + ``note``) when a condition is missing from
    either run or fewer than ``MIN_PAIRED_TASKS`` tasks pair up.
``main(argv)``
    CLI. Exit 0, or 2 on refusal.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import screen

MIN_PAIRED_TASKS: int = 3
DEFAULT_CONDITIONS: tuple[str, str] = ("c0000", "c1111")
CI_LEVEL: float = 0.90
SUBMIT_REASONS: frozenset[str] = frozenset({"submit", "submitted", "submission"})
TURN_KEYS: tuple[str, ...] = ("turns", "n_turns", "num_turns", "turns_used")


# --------------------------------------------------------------------------- #
# Student t quantile (no scipy dependency)
# --------------------------------------------------------------------------- #
def _betacf(a: float, b: float, x: float) -> float:
    maxit, eps, fpmin = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def _t_quantile(p: float, df: float) -> float:
    """Upper quantile t such that P(T <= t) = p, for p in (0.5, 1)."""
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _t_summary(values: Sequence[float]) -> dict:
    """Task-level t summary: n, mean, sd, se, df, t_crit and the 90 % CI."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "df": None,
                "t_crit": None, "ci90": None}
    mean = math.fsum(vals) / n
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "se": None, "df": None,
                "t_crit": None, "ci90": None}
    sd = statistics.stdev(vals)
    se = sd / math.sqrt(n)
    df = n - 1
    tq = _t_quantile(1.0 - (1.0 - CI_LEVEL) / 2.0, df)
    return {"n": n, "mean": mean, "sd": sd, "se": se, "df": df, "t_crit": tq,
            "ci90": [mean - tq * se, mean + tq * se]}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _submitted(row: Mapping[str, Any]) -> bool:
    v = row.get("submitted")
    if isinstance(v, bool):
        return v
    sr = row.get("stopped_reason")
    return sr is not None and str(sr).lower() in SUBMIT_REASONS


def _turns(row: Mapping[str, Any]) -> float | None:
    for k in TURN_KEYS:
        v = row.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _read_records(paths: Sequence[str | Path]) -> list[dict]:
    """Per-row records, skipping exactly the rows ``screen.load_screen`` skips."""
    records: list[dict] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if screen._is_errored(row):
                    continue
                y = screen._outcome(row)
                if y is None:
                    continue
                sr = row.get("stopped_reason")
                records.append({
                    "task_id": str(row.get("task_id")),
                    "condition": str(row.get("condition")),
                    "success": int(y),
                    "submitted": _submitted(row),
                    "stopped_reason": "unknown" if sr is None else str(sr),
                    "turns": _turns(row),
                })
    return records


def _load_run(paths: Sequence[str | Path] | str | Path) -> dict:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = list(paths)
    loaded = screen.load_screen(paths)
    records = _read_records(paths)
    n_loaded = sum(len(v) for c in loaded["tasks"].values() for v in c.values())
    if n_loaded != len(records):
        raise RuntimeError(
            f"row filter mismatch with screen.load_screen: {n_loaded} vs {len(records)}"
        )
    stopped = Counter(r["stopped_reason"] for r in records)
    return {
        "tasks": loaded["tasks"],
        "n_errors": loaded["n_errors"],
        "stopped_reason": dict(sorted(stopped.items())),
        "rows": records,
        "paths": [str(p) for p in paths],
    }


def load_runs(
    base_cap_paths: Sequence[str | Path] | str | Path,
    raised_cap_paths: Sequence[str | Path] | str | Path,
) -> dict:
    """``{"base": run, "raised": run}``; each run has load_screen keys plus extras."""
    return {"base": _load_run(base_cap_paths), "raised": _load_run(raised_cap_paths)}


# --------------------------------------------------------------------------- #
# Cap table
# --------------------------------------------------------------------------- #
def _ratio(a: int, b: int) -> float | None:
    return (a / b) if b else None


def _cap_stats(records: Sequence[Mapping[str, Any]]) -> dict:
    recs = list(records)
    n = len(recs)
    submits = sum(1 for r in recs if r["submitted"])
    successes = sum(int(r["success"]) for r in recs)
    succ_sub = sum(int(r["success"]) for r in recs if r["submitted"])
    succ_nosub = successes - succ_sub
    turns = [float(r["turns"]) for r in recs if r.get("turns") is not None]
    stopped = Counter(str(r.get("stopped_reason", "unknown")) for r in recs)
    return {
        "n": n,
        "submits": submits,
        "p_submit": _ratio(submits, n),
        "successes": successes,
        "p_success": _ratio(successes, n),
        "successes_given_submit": succ_sub,
        "p_success_given_submit": _ratio(succ_sub, submits),
        "p_success_given_no_submit": _ratio(succ_nosub, n - submits),
        "n_turns_known": len(turns),
        "mean_turns": (math.fsum(turns) / len(turns)) if turns else None,
        "stopped_reason": dict(sorted(stopped.items())),
    }


def _records_of(v: Any) -> Sequence[Mapping[str, Any]]:
    if isinstance(v, Mapping) and "rows" in v:
        return v["rows"]
    return v


def cap_table(rows: Any) -> dict:
    """Per-cap submission/success table.

    ``rows`` is either ``{cap_label: records-or-run}`` (as from ``load_runs``),
    which returns ``{cap_label: stats}``, or a flat list of records, which
    returns one stats dict.
    """
    if isinstance(rows, Mapping):
        return {str(label): _cap_stats(_records_of(v)) for label, v in rows.items()}
    return _cap_stats(list(rows))


# --------------------------------------------------------------------------- #
# Paired cells and DiD
# --------------------------------------------------------------------------- #
def _unwrap(run: Any) -> Mapping[str, Mapping[str, Sequence[int]]]:
    if isinstance(run, Mapping) and isinstance(run.get("tasks"), Mapping):
        return run["tasks"]
    return run


def paired_cells(
    base_rows: Any,
    raised_rows: Any,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
) -> dict:
    """Pair (task, condition) cells across the two caps and compute the DiD.

    ``base_rows`` / ``raised_rows`` are load_screen-style dicts, either the full
    dict or its ``"tasks"`` mapping. ``conditions[0]`` is the anchor (c0000) and
    ``conditions[1]`` the treated cell (c1111).

    Returns ``cells`` (each cell present in BOTH runs), ``per_condition`` t
    summaries of the cap differences, ``did`` (per-cap treated-minus-anchor
    summaries and their contrast over fully-paired tasks), ``est`` (the DiD
    contrast mean -- the primary quantity), ``n_tasks_paired``, ``note`` and
    ``notes`` (ignored cells).

    Refusal: ``est`` is None, ``did`` is None and ``note`` gives the reason.
    """
    base = _unwrap(base_rows)
    raised = _unwrap(raised_rows)
    conds = tuple(str(c) for c in conditions)
    notes: list[str] = []
    out: dict[str, Any] = {
        "conditions": list(conds),
        "cells": [],
        "per_condition": {},
        "did": None,
        "est": None,
        "n_tasks_paired": 0,
        "note": "",
        "notes": notes,
    }

    if len(conds) != 2 or conds[0] == conds[1]:
        out["note"] = f"refused: need exactly two distinct conditions, got {list(conds)}"
        return out

    missing: list[str] = []
    for c in conds:
        for label, run in (("base", base), ("raised", raised)):
            if not any(run[t].get(c) for t in run):
                missing.append(f"condition {c!r} absent from the {label} run")

    all_tasks = sorted(set(base) | set(raised))
    cellmap: dict[tuple[str, str], dict] = {}
    diffs: dict[str, list[float]] = {c: [] for c in conds}
    for t in all_tasks:
        for c in conds:
            b = list(base.get(t, {}).get(c) or [])
            r = list(raised.get(t, {}).get(c) or [])
            if b and r:
                p_b = sum(b) / len(b)
                p_r = sum(r) / len(r)
                cell = {"task_id": t, "condition": c, "p_base": p_b, "p_raised": p_r,
                        "n_base": len(b), "n_raised": len(r), "diff": p_r - p_b}
                cellmap[(t, c)] = cell
                out["cells"].append(cell)
                diffs[c].append(p_r - p_b)
            elif b or r:
                side = "base" if b else "raised"
                notes.append(f"ignored ({t}, {c}): present only in the {side} run")

    others = sorted({c for run in (base, raised) for t in run for c in run[t]} - set(conds))
    if others:
        notes.append(f"ignored conditions not under comparison: {others}")

    if missing:
        out["note"] = "refused: " + "; ".join(missing)
        return out

    full = [t for t in all_tasks if all((t, c) in cellmap for c in conds)]
    out["n_tasks_paired"] = len(full)
    if len(full) < MIN_PAIRED_TASKS:
        out["note"] = (
            f"refused: fewer than {MIN_PAIRED_TASKS} tasks pair up across both runs "
            f"and both conditions ({len(full)} found)"
        )
        return out

    out["per_condition"] = {c: _t_summary(diffs[c]) for c in conds}

    lo, hi = conds
    base_dd = [cellmap[(t, hi)]["p_base"] - cellmap[(t, lo)]["p_base"] for t in full]
    raised_dd = [cellmap[(t, hi)]["p_raised"] - cellmap[(t, lo)]["p_raised"] for t in full]
    contrast = [r - b for r, b in zip(raised_dd, base_dd)]
    did = {
        "anchor": lo,
        "treated": hi,
        "tasks": full,
        "base": _t_summary(base_dd),
        "raised": _t_summary(raised_dd),
        "contrast": _t_summary(contrast),
    }
    out["did"] = did
    out["est"] = did["contrast"]["mean"]
    out["note"] = (
        f"quasi-experimental: DiD = ({hi} - {lo})_raised - ({hi} - {lo})_base over "
        f"{len(full)} tasks; per-condition cap differences do not cancel run-level offsets"
    )
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _f(x: Any, pct: bool = False) -> str:
    if x is None:
        return "   n/a"
    return f"{100 * x:6.1f}%" if pct else f"{x:7.3f}"


def _fmt_summary(s: Mapping[str, Any] | None) -> str:
    if not s or s.get("mean") is None:
        return "n/a"
    ci = s.get("ci90")
    ci_s = f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] pp" if ci else "n/a"
    se_s = f"{100 * s['se']:.2f}" if s.get("se") is not None else "n/a"
    return (f"mean {100 * s['mean']:+.2f} pp, se {se_s}, 90% CI {ci_s}, "
            f"df {s.get('df')}, n {s['n']}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``--base PATH... --raised PATH... --json-out PATH``. Exit 0, or 2 on refusal."""
    args_list = list(sys.argv[1:]) if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        prog="turncap",
        description="Turn-budget quasi-experiment: base cap vs raised cap, DiD on c0000/c1111.",
    )
    parser.add_argument("--base", nargs="+", required=True, help="base-cap results.jsonl file(s)")
    parser.add_argument("--raised", nargs="+", required=True, help="raised-cap results.jsonl file(s)")
    parser.add_argument("--json-out", required=True, help="path to write the JSON report")
    parser.add_argument("--conditions", nargs=2, default=list(DEFAULT_CONDITIONS),
                        metavar=("ANCHOR", "TREATED"))
    args = parser.parse_args(args_list)

    runs = load_runs(args.base, args.raised)
    table = cap_table(runs)
    paired = paired_cells(runs["base"], runs["raised"], conditions=tuple(args.conditions))

    print(f"{'cap':<8s} {'n':>5s} {'submit':>7s} {'P(sub)':>7s} {'succ':>5s} "
          f"{'P(succ)':>7s} {'P(s|sub)':>8s} {'turns':>7s}  errors")
    for label, s in table.items():
        print(f"{label:<8s} {s['n']:>5d} {s['submits']:>7d} {_f(s['p_submit'], True)} "
              f"{s['successes']:>5d} {_f(s['p_success'], True)}  {_f(s['p_success_given_submit'], True)} "
              f"{_f(s['mean_turns'])}  {runs[label]['n_errors']}")
        print(f"         stopped_reason: {runs[label]['stopped_reason']}")
    print()
    print(f"paired tasks: {paired['n_tasks_paired']}")
    for c, s in paired["per_condition"].items():
        print(f"  {c} raised - base: {_fmt_summary(s)}")
    if paired["did"] is not None:
        d = paired["did"]
        print(f"  ({d['treated']} - {d['anchor']}) base:   {_fmt_summary(d['base'])}")
        print(f"  ({d['treated']} - {d['anchor']}) raised: {_fmt_summary(d['raised'])}")
        print(f"  DiD (primary):          {_fmt_summary(d['contrast'])}")
    print(f"note: {paired['note']}")
    for n in paired["notes"]:
        print(f"  - {n}")

    report = {
        "cap_table": table,
        "n_errors": {k: v["n_errors"] for k, v in runs.items()},
        "stopped_reason": {k: v["stopped_reason"] for k, v in runs.items()},
        "paths": {k: v["paths"] for k, v in runs.items()},
        "paired": paired,
    }
    Path(args.json_out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0 if paired["est"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
