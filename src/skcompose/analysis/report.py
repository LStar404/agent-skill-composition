"""Driver that produces the paper's numbers (thin CLI; no new statistics).

Order of operations (``build_report``): load shards -> validate the grid and
REFUSE if it is incomplete -> primary factorial contrast -> exploratory
per-skill contrasts -> floor/ceiling descriptives -> D6 secondary contrast on
the non-degenerate tasks -> a verdict derived strictly from the primary 95% CI
(excludes 0 or not) and the primary TOST result. No thresholds beyond the
pre-registered ones (95% CI, TOST at the given margin) are introduced.

Usage:
    python -m skcompose.analysis.report --results shard0.jsonl --results shard1.jsonl \
        --factors a,b,c,d [--tasks tasks.txt] [--cells 16] [--seeds 3] [--margin 0.05] \
        [--json-out report.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from .factorial import (
    D6_ESTIMAND,
    PP,
    TOST_ALPHA,
    TOST_MARGIN,
    _ci,
    _p,
    _pp,
    degenerate_counts,
    factorial_contrast,
    factorial_contrast_subset,
    format_report,
    load_run,
    non_degenerate_tasks,
    per_skill_contrasts,
    validate_grid,
)

logger = logging.getLogger(__name__)

TEXT_SIGNIFICANT = (
    "supports: the average marginal effect of adding one of these four documents differs from zero. "
    "does NOT support: that document content rather than presence explains it (the placebo/inverted "
    "arms are exploratory), that every skill helps, that stacking skills accumulates, or "
    "generalisation beyond this model, harness and task population.")
TEXT_EQUIVALENT = (
    "supports: the average marginal effect is smaller than the 5 pp pre-registered margin "
    "(equivalence). does NOT support: that each skill individually is inert (per-skill contrasts "
    "are exploratory), nor an effect smaller than the margin.")
TEXT_INCONCLUSIVE = (
    "inconclusive: the 95% CI includes zero but the 90% CI is not inside ±5 pp, so neither a "
    "difference nor equivalence at the margin can be claimed.")
TEXT_SIGNIFICANT_AND_EQUIVALENT = (
    "supports: the average marginal effect differs from zero (95% CI excludes zero) and is smaller "
    "than the 5 pp pre-registered margin (90% CI inside ±5 pp). does NOT support: that document "
    "content rather than presence explains it (the placebo/inverted arms are exploratory), that "
    "every skill helps or that each is inert (per-skill contrasts are exploratory), that stacking "
    "skills accumulates, or generalisation beyond this model, harness and task population.")
TEXT_NOT_ESTIMATED = (
    "no claim: the primary contrast was not estimated (see the notes in the PRIMARY block), so "
    "neither a difference nor equivalence can be claimed.")

MAX_PROBLEMS = 5


def _grid_problems(grid: dict) -> list[str]:
    probs: list[str] = []
    for m in grid.get("missing") or []:
        probs.append(f"missing key (task_id={m['task_id']!r}, condition={m['condition']!r}, "
                     f"seed={m['seed']!r})")
    for d in grid.get("duplicates") or []:
        probs.append(f"duplicate key (task_id={d['task_id']!r}, condition={d['condition']!r}, "
                     f"seed={d['seed']!r}) x{d['count']} from {d['sources']}")
    probs.extend(grid.get("notes") or [])
    if not probs:
        probs.append(f"observed {grid.get('n_cells')} cell(s) and {grid.get('n_seeds')} seed(s), "
                     "which does not match the expected design")
    return probs


def _verdict(primary: dict, margin: float) -> dict:
    est, ci95, ci90, se = primary.get("est"), primary.get("ci95"), primary.get("ci90"), primary.get("se")
    tost = primary.get("tost") or {}
    if est is None or not ci95 or not ci90 or se is None:
        return {"significant": False, "direction": "null", "equivalent_5pp": False,
                "estimated": False,
                "mde_note": "primary contrast not estimated; no resolution statement is possible"}
    lo, hi = ci95
    significant = bool(lo > 0 or hi < 0)
    direction = ("positive" if lo > 0 else "negative") if significant else "null"
    half95 = (hi - lo) / 2.0
    half90 = (ci90[1] - ci90[0]) / 2.0
    mde_note = (f"95% CI half-width {half95 * PP:.2f} pp and 90% CI half-width {half90 * PP:.2f} pp "
                f"(se {se * PP:.2f} pp, t_{primary.get('df')}): an average effect is distinguishable "
                f"from zero only if it is larger than roughly the 95% half-width, and equivalence at "
                f"+/-{margin * PP:.2f} pp requires the whole 90% CI inside the margin.")
    return {"significant": significant, "direction": direction,
            "equivalent_5pp": bool(tost.get("equivalent")), "estimated": True, "mde_note": mde_note}


def _conclusion(verdict: dict) -> str:
    if not verdict.get("estimated", True):
        return TEXT_NOT_ESTIMATED
    sig, eq = verdict["significant"], verdict["equivalent_5pp"]
    if sig and not eq:
        return TEXT_SIGNIFICANT
    if eq and not sig:
        return TEXT_EQUIVALENT
    if sig and eq:
        return TEXT_SIGNIFICANT_AND_EQUIVALENT
    return TEXT_INCONCLUSIVE


def build_report(result_paths: Sequence[str], factors: list[str],
                 expected_tasks: Sequence[str] | None = None, expected_cells: int | None = None,
                 expected_seeds: int = 3, margin: float = TOST_MARGIN) -> dict:
    """Load, validate (refuse if incomplete), estimate, and assemble the paper's numbers.

    Raises RuntimeError naming the first problems when ``expected_cells`` is
    given and the grid is not complete: analysing an incomplete grid is exactly
    the failure mode the lock and validator exist to prevent.
    """
    factors = [str(f) for f in factors]
    if not factors:
        raise ValueError("no factors given")
    if isinstance(result_paths, (str, Path)):
        result_paths = [result_paths]
    n_cells = 2 ** len(factors)
    if expected_cells is not None and expected_cells != n_cells:
        raise ValueError(f"expected_cells={expected_cells} but {len(factors)} factor(s) imply "
                         f"2^{len(factors)} = {n_cells} cells")
    rows = load_run(list(result_paths))

    if expected_cells is not None:
        grid = validate_grid(rows, expected_cells, expected_seeds, expected_tasks=expected_tasks)
        grid["checked"] = True
        if not grid["complete"]:
            probs = _grid_problems(grid)
            head = probs[:MAX_PROBLEMS]
            more = len(probs) - len(head)
            msg = (f"grid incomplete ({len(grid.get('missing') or [])} missing key(s), "
                   f"{len(grid.get('duplicates') or [])} duplicate key(s)); refusing to analyse: "
                   + "; ".join(head) + (f"; ... and {more} more problem(s)" if more > 0 else ""))
            logger.error(msg)
            raise RuntimeError(msg)
    else:
        grid = {"checked": False, "complete": None, "n_rows": len(rows),
                "missing": [], "duplicates": [],
                "notes": ["grid NOT validated (expected_cells not given); the estimator still "
                          "refuses any task missing a cell"]}
        if expected_tasks is not None:
            grid["notes"].append("expected_tasks ignored because expected_cells was not given")

    primary = factorial_contrast(rows, factors, margin=margin)
    per_skill = per_skill_contrasts(rows, factors)
    degenerate = degenerate_counts(rows, n_cells)
    nondeg, _ = non_degenerate_tasks(rows, n_cells)
    d6 = factorial_contrast_subset(rows, factors, nondeg, margin=margin)
    verdict = _verdict(primary, margin)
    return {"grid": grid, "primary": primary, "per_skill": per_skill, "degenerate": degenerate,
            "d6": d6, "verdict": verdict}


def _grid_block(grid: dict) -> list[str]:
    L = ["GRID VALIDATION"]
    if grid.get("checked"):
        L.append(f"  complete: {grid.get('complete')}; rows {grid.get('n_rows')}; tasks "
                 f"{grid.get('n_tasks')}; cells {grid.get('n_cells')}; seeds {grid.get('n_seeds')}; "
                 f"missing keys {len(grid.get('missing') or [])}; duplicate keys "
                 f"{len(grid.get('duplicates') or [])}")
    else:
        L.append(f"  not validated; rows {grid.get('n_rows')}")
    L.extend(f"  - {n}" for n in grid.get("notes") or [])
    return L


def _d6_block(d6: dict, deg: dict, primary_notes: Sequence[str]) -> list[str]:
    m = len(d6.get("task_subset") or [])
    L = ["SECONDARY ANALYSIS (pre-registered deviation D6) -- CONDITIONAL, NOT CONFIRMATORY",
         f"Estimand: {D6_ESTIMAND}.",
         f"Same estimator and code path as the primary, restricted to the {m} non-degenerate task(s) "
         f"of {deg.get('n_tasks')} (selected on each task's outcome pooled over all cells and seeds, "
         "never on the baseline cell).", ""]
    if d6.get("est") is None:
        L.append("NOT ESTIMATED -- the subset cannot support the secondary number.")
    else:
        L.append(f"D6 per-skill effect: {_pp(d6['est'])} pp (se {_pp(d6['se'], sign=False)} pp); "
                 f"tasks: {d6.get('n_tasks')}; rollouts: {d6.get('n_rollouts')}")
        L.append(f"  90% CI {_ci(d6['ci90'])} pp   (t_{d6['df']}, 0.95)")
        L.append(f"  95% CI {_ci(d6['ci95'])} pp   (t_{d6['df']}, 0.975)")
        t = d6.get("tost") or {}
        eq = "EQUIVALENT" if t.get("equivalent") else "NOT EQUIVALENT"
        L.append(f"  TOST margin +/-{t.get('margin', TOST_MARGIN) * PP:.2f} pp, alpha "
                 f"{t.get('alpha', TOST_ALPHA)}: p_lower={_p(t.get('p_lower'))}, "
                 f"p_upper={_p(t.get('p_upper'))} -> {eq}")
    extra = [n for n in d6.get("notes") or [] if n not in primary_notes]
    L.extend(f"  - {n}" for n in extra)
    return L


def _degenerate_block(deg: dict) -> list[str]:
    L = ["TASK RESPONSIVENESS (always reported; pooled over every cell and seed)",
         f"  tasks: {deg.get('n_tasks')}; non-degenerate: {deg.get('n_non_degenerate')}",
         f"  floor (no success in any rollout): {deg.get('n_floor')} {deg.get('floor_tasks')}",
         f"  ceiling (no failure in any rollout): {deg.get('n_ceiling')} {deg.get('ceiling_tasks')}"]
    if deg.get("n_no_data"):
        L.append(f"  no usable rows: {deg.get('n_no_data')} {deg.get('no_data_tasks')}")
    return L


def _per_skill_block(ps: dict, primary_notes: Sequence[str]) -> list[str]:
    L = ["PER-SKILL MAIN CONTRASTS (EXPLORATORY; not confirmatory; each averaged over the other "
         "skills' configurations)",
         f"  {'skill':<20s} {'est pp':>8s} {'se pp':>7s}  {'90% CI pp':<18s} {'95% CI pp':<18s}"]
    for f, v in (ps.get("factors") or {}).items():
        L.append(f"  {f:<20s} {_pp(v.get('est')):>8s} {_pp(v.get('se'), sign=False):>7s}  "
                 f"{_ci(v.get('ci90')):<18s} {_ci(v.get('ci95')):<18s}")
    L.extend(f"  note: {n}" for n in ps.get("notes") or [] if n not in primary_notes)
    return L


def format_full_report(report: dict) -> str:
    """Copy-paste-clean text for RESULTS.md (pp units)."""
    primary = report.get("primary") or {}
    pnotes = primary.get("notes") or []
    v = report.get("verdict") or {}
    margin = (primary.get("tost") or {}).get("margin", TOST_MARGIN)
    sep = "=" * 78
    L: list[str] = [sep]
    L.extend(_grid_block(report.get("grid") or {}))
    L += [sep, format_report(primary), sep]
    L.extend(_d6_block(report.get("d6") or {}, report.get("degenerate") or {}, pnotes))
    L.append(sep)
    L.extend(_degenerate_block(report.get("degenerate") or {}))
    L.append(sep)
    L.extend(_per_skill_block(report.get("per_skill") or {}, pnotes))
    L += [sep, "WHAT THIS SUPPORTS / WHAT IT DOES NOT",
          f"  verdict (primary only): significant at 95% = {v.get('significant')}; direction = "
          f"{v.get('direction')}; equivalent within +/-{margin * PP:.2f} pp (TOST) = "
          f"{v.get('equivalent_5pp')}",
          f"  resolution: {v.get('mde_note')}", "", _conclusion(v), sep]
    return "\n".join(L)


def _emit(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        sys.stdout.write(text.encode(enc, errors="replace").decode(enc) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m skcompose.analysis.report",
                                 description="Produce the pre-registered numbers for RESULTS.md.")
    ap.add_argument("--results", action="append", required=True, metavar="JSONL",
                    help="results.jsonl shard (repeat once per shard)")
    ap.add_argument("--factors", required=True, help="comma-separated factor names (bit 0 first)")
    ap.add_argument("--tasks", default=None, help="file with one expected task id per line")
    ap.add_argument("--cells", type=int, default=None, help="expected cells (default 2^len(factors))")
    ap.add_argument("--seeds", type=int, default=3, help="expected seeds per cell (default 3)")
    ap.add_argument("--margin", type=float, default=TOST_MARGIN,
                    help="TOST margin in success-probability units (default 0.05 = 5 pp)")
    ap.add_argument("--json-out", default=None, help="optional path for the raw report dict")
    args = ap.parse_args(list(argv) if argv is not None else None)

    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    expected_tasks = None
    if args.tasks:
        try:
            text = Path(args.tasks).read_text(encoding="utf-8")
        except OSError as e:
            print(f"ERROR: cannot read --tasks file: {e}", file=sys.stderr)
            return 2
        expected_tasks = [ln.strip() for ln in text.splitlines()
                          if ln.strip() and not ln.strip().startswith("#")]
    cells = args.cells if args.cells is not None else 2 ** len(factors)
    try:
        report = build_report(args.results, factors, expected_tasks=expected_tasks,
                              expected_cells=cells, expected_seeds=args.seeds, margin=args.margin)
    except RuntimeError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    _emit(format_full_report(report))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
