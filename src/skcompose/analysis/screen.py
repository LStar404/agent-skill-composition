"""Screening analysis for the follow-up experiment's 91-task pool.

PRIMARY PURPOSE (read this before touching anything below)
------------------------------------------------------------
The three-condition screening run (c_empty / c_allreal / c_allctrl) exists
SOLELY to select which tasks are worth spending confirmatory seeds on. It is
run with few seeds on purpose, and its arms are therefore far too noisy to
support a real/control comparison: a clean-looking 2/0 split on 2 rollouts per
arm is statistically indistinguishable from noise, and selecting tasks BY that
split and then reporting the same split as an "effect" would be circular
(selection-induced bias, the same failure mode as regression to the mean). For
that reason this module REFUSES, with a ``ValueError``, to compute or emit
anything that is or resembles a real-vs-control content contrast on screening
data: no ``content_effect``, no ``delta``, no ``allreal_minus_allctrl`` (or
``allreal-allctrl``, ``content-diff``), under any name, in any field, ever. It
reports only selection bookkeeping (counts, successes per arm, which band a
task falls in) and, optionally, a clearly labelled *simulation* of what the
confirmatory study's precision would look like under an assumed effect --
never a number derived from this data that could be mistaken for an estimate
of the real content effect.

If a future edit would add such a field, ``_assert_no_content_effect`` is
called on every value this module returns and will raise before the value ever
leaves the module.

Functions
---------
``load_screen(paths)``
    Reads one or more ``results.jsonl`` files into
    ``{"tasks": {task_id: {condition: [0/1, ...]}}, "n_errors": int}``.
    Errored rows are skipped and counted.
``screen_table(rows, arms, ref, band)``
    Per-task selection record.
``selection_summary(table, band, simulate=False, ...)``
    Selection bookkeeping, plus (only with ``simulate=True``) a simulated
    confirmatory precision figure.
``write_selected(table, path, band=None)``
    Writes the selected task ids, one per line, sorted, with a header.
``main(argv)``
    CLI entry point.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

# Substrings that must never appear anywhere in this module's output. These
# are checked against the JSON-serialized form of every value returned, so
# renaming a field to dodge an exact key match does not help.
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "allreal-allctrl",
    "allreal_minus_allctrl",
    "content_effect",
    "content-diff",
)

# Exact field names never allowed, even if the substring check would miss them.
FORBIDDEN_KEY_NAMES: frozenset[str] = frozenset(
    {"delta", "content_effect", "allreal_minus_allctrl", "allreal-allctrl", "content-diff"}
)

DEFAULT_ARMS: tuple[str, str] = ("c_allreal", "c_allctrl")
DEFAULT_REF: str = "c_empty"
DEFAULT_BAND: tuple[int, int] = (1, 3)


def _assert_no_content_effect(obj: Any) -> None:
    """Raise ValueError if ``obj`` contains anything resembling a content contrast.

    Checked two ways: the forbidden substrings against the JSON-serialized
    form of the whole object, and forbidden exact key names walked recursively
    through dicts/lists/tuples.
    """
    serialized = json.dumps(obj, default=str)
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in serialized:
            raise ValueError(
                f"screen.py refuses to emit a content contrast: forbidden substring {bad!r} "
                "found in output. The screening run is too noisy to support a real-vs-control "
                "estimate and selecting on it then reporting it would be circular."
            )

    def _walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k) in FORBIDDEN_KEY_NAMES:
                    raise ValueError(
                        f"screen.py refuses to emit a content contrast: forbidden field name "
                        f"{k!r} would encode a real-vs-control difference computed from "
                        "screening data."
                    )
                _walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                _walk(v)

    _walk(obj)


def _is_errored(row: Mapping[str, Any]) -> bool:
    if row.get("error"):
        return True
    if str(row.get("status", "")).lower() == "error":
        return True
    return False


def _outcome(row: Mapping[str, Any]) -> int | None:
    """Extract a 0/1 outcome from a results row, or None if unusable."""
    for key in ("success", "outcome", "score", "passed"):
        if key in row and row[key] is not None:
            v = row[key]
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, (int, float)) and float(v) in (0.0, 1.0):
                return int(round(float(v)))
    return None


def load_screen(paths: Sequence[str | Path] | str | Path) -> dict:
    """Read one or more results.jsonl files into a nested per-task/condition dict.

    Returns ``{"tasks": {task_id: {condition: [0/1, ...]}}, "n_errors": n}``.
    A row is skipped and counted if its line does not parse as JSON, if it is
    flagged as an infrastructure error, or if it carries no usable binary
    outcome.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    tasks: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    n_errors = 0

    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    n_errors += 1
                    continue
                if _is_errored(row):
                    n_errors += 1
                    continue
                y = _outcome(row)
                if y is None:
                    n_errors += 1
                    continue
                task_id = str(row.get("task_id"))
                condition = str(row.get("condition"))
                tasks[task_id][condition].append(y)

    return {"tasks": {t: dict(c) for t, c in tasks.items()}, "n_errors": n_errors}


def validate_band(band: tuple[int, int], k: int) -> tuple[int, int]:
    """Validate a selection band ``(lo, hi)`` on ``s`` against the observed ``k``.

    ``s`` ranges over ``0..k``. A usable screening band must have ``lo <= hi``,
    stay within ``0..k``, and exclude both the true floor (``s == 0``) and the
    true ceiling (``s == k``) -- a band reaching either extreme screens nothing.

    Raises ``ValueError`` on any violation; otherwise returns ``(lo, hi)``.
    """
    lo, hi = int(band[0]), int(band[1])
    if lo > hi:
        raise ValueError(f"band {band!r} invalid: lower bound exceeds upper bound")
    if lo < 0 or hi > k:
        raise ValueError(f"band {band!r} exceeds the observed k={k} (s ranges over 0..{k})")
    if lo < 1 or hi > k - 1:
        raise ValueError(
            f"band {band!r} is unreachable as a screening band at k={k}: it must exclude the "
            f"true floor (s=0) and true ceiling (s={k}), otherwise it screens nothing"
        )
    return (lo, hi)


def screen_table(
    rows: Mapping[str, Mapping[str, Sequence[int]]],
    arms: tuple[str, str] = DEFAULT_ARMS,
    ref: str = DEFAULT_REF,
    band: tuple[int, int] = DEFAULT_BAND,
) -> list[dict]:
    """Build the per-task screening/selection table.

    ``rows`` is the ``"tasks"`` mapping produced by ``load_screen``. For each
    task: ``n_R``/``n_C`` rollout counts, ``R``/``C`` successes, ``s = R + C``,
    ``k = n_R + n_C``, ``RC = (R, C)`` kept as a tuple (so a "noisy 1/1" task
    can be told apart from a "clean 2/0" one sharing the same ``s``),
    ``empty_rate`` under ``ref``, and ``selected = band[0] <= s <= band[1]``
    validated against this task's own ``k`` (``k == 0`` is never selected).

    This function computes ONLY selection bookkeeping. It never computes -- and
    is guarded against ever emitting -- a real-vs-control contrast such as
    ``R - C`` as a rate difference, or any field resembling ``content_effect``,
    ``delta`` or ``allreal_minus_allctrl``. ``R`` and ``C`` are reported as raw
    counts so a reader can see what happened, not to invite subtracting them.
    """
    arm_r, arm_c = arms
    records: list[dict] = []

    for task_id in sorted(rows):
        conditions = rows[task_id]
        r_list = list(conditions.get(arm_r, []))
        c_list = list(conditions.get(arm_c, []))
        n_r, n_c = len(r_list), len(c_list)
        R = int(sum(r_list))
        C = int(sum(c_list))
        s = R + C
        k = n_r + n_c

        if k:
            band_v = validate_band(band, k)
            selected = band_v[0] <= s <= band_v[1]
        else:
            band_v = (int(band[0]), int(band[1]))
            selected = False

        ref_list = list(conditions.get(ref, []))
        empty_rate = (sum(ref_list) / len(ref_list)) if ref_list else None

        records.append(
            {
                "task_id": task_id,
                "n_R": n_r,
                "n_C": n_c,
                "R": R,
                "C": C,
                "s": s,
                "k": k,
                "RC": (R, C),
                "band": band_v,
                "empty_rate": empty_rate,
                "selected": selected,
            }
        )

    _assert_no_content_effect(records)
    return records


def selection_summary(
    table: Sequence[dict],
    band: tuple[int, int],
    *,
    simulate: bool = False,
    assumed_effect: float = 0.10,
    confirm_seeds: int = 3,
    rng_seed: int = 0,
) -> dict:
    """Summarize a ``screen_table()`` result: counts, pattern breakdown, rate band.

    Always returns ``n_total``, ``n_selected``, ``n_excluded``,
    ``selected_pattern_counts`` (``(R, C)`` pattern -> count among selected),
    ``band``, ``k``, ``implied_per_arm_rate_band`` and ``confirm_seeds``
    (echoed back, not computed from these data).

    ``simulated_se`` and ``expected_mde`` appear ONLY when ``simulate=True``.
    They are a SIMULATION of what the confirmatory follow-up's precision would
    look like IF the selected tasks' control-arm rates were real and an effect
    of ``assumed_effect`` (success-probability units) were added on top -- NOT
    an estimate of any effect from this screening data. ``simulation_note``
    states that in the returned dict itself, not just here.
    """
    lo, hi = int(band[0]), int(band[1])
    k = table[0]["k"] if table else None
    n_per_arm = (k // 2) if k else None

    selected = [r for r in table if r["selected"]]
    excluded = [r for r in table if not r["selected"]]
    pattern_counts = Counter(r["RC"] for r in selected)

    implied_per_arm_rate_band = (lo / k, hi / k) if k else None

    out: dict[str, Any] = {
        "n_total": len(table),
        "n_selected": len(selected),
        "n_excluded": len(excluded),
        "selected_pattern_counts": {
            f"{rc[0]}/{rc[1]}": n for rc, n in sorted(pattern_counts.items())
        },
        "band": (lo, hi),
        "k": k,
        "implied_per_arm_rate_band": implied_per_arm_rate_band,
        "confirm_seeds": confirm_seeds,
    }

    if simulate:
        simulated_se: float | None = None
        expected_mde: float | None = None
        if n_per_arm and n_per_arm > 0 and len(selected) >= 2:
            rng = random.Random(rng_seed)
            d_values: list[float] = []
            for r in selected:
                p_ctrl = r["C"] / n_per_arm
                p_real = min(1.0, max(0.0, p_ctrl + assumed_effect))
                real_succ = sum(1 for _ in range(n_per_arm) if rng.random() < p_real)
                ctrl_succ = sum(1 for _ in range(n_per_arm) if rng.random() < p_ctrl)
                d_values.append((real_succ - ctrl_succ) / n_per_arm)
            if len(d_values) >= 2:
                sd = statistics.stdev(d_values)
                if confirm_seeds and confirm_seeds > 0:
                    simulated_se = sd / math.sqrt(confirm_seeds)
                    expected_mde = 2.0 * simulated_se
        out["simulated_se"] = simulated_se
        out["expected_mde"] = expected_mde
        out["simulation_note"] = (
            f"simulated_se and expected_mde are a SIMULATION under an assumed per-task effect "
            f"of {assumed_effect:+.3f} (success-probability units) added to the selected tasks' "
            f"observed control-arm rates, over {confirm_seeds} confirmatory seed(s). They are "
            "NOT an estimate of any effect computed from this screening data."
        )

    _assert_no_content_effect(out)
    return out


def write_selected(
    table: Sequence[dict], path: str | Path, band: tuple[int, int] | None = None
) -> None:
    """Write the selected task ids, one per line, sorted, with a header comment.

    The header states the band used and the date, since this file is what the
    follow-up confirmatory study's config will pin as its task list.
    """
    if band is None:
        band = table[0]["band"] if table else None

    ids = sorted(r["task_id"] for r in table if r["selected"])
    lines = [
        f"# screen.py selected task ids -- band={band} -- generated {date.today().isoformat()}",
        f"# {len(ids)} of {len(table)} screened tasks selected",
    ]
    lines.extend(ids)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_table(table: Sequence[dict], n_errors: int) -> None:
    print(f"{len(table)} task(s), {n_errors} errored rollout(s) skipped")
    print(f"{'task_id':<30s} {'R':>3s} {'C':>3s} {'s':>3s}  selected")
    for r in table:
        print(f"{r['task_id']:<30s} {r['R']:>3d} {r['C']:>3d} {r['s']:>3d}  {r['selected']}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``--results PATH... --band LO:HI --tasks-out PATH --json-out PATH``.

    Exit 0 on success; exit 2 if ``--band`` is malformed or impossible for the
    observed ``k``.
    """
    args_list = list(sys.argv[1:]) if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        prog="screen",
        description="Screening analysis: selects survivor tasks only, never a content contrast.",
    )
    parser.add_argument("--results", nargs="+", required=True, help="results.jsonl file(s)")
    parser.add_argument("--band", default="1:3", help="selection band on s, as LO:HI")
    parser.add_argument("--tasks-out", required=True, help="path to write the selected task ids")
    parser.add_argument("--json-out", required=True, help="path to write the full JSON report")
    parser.add_argument("--arms", nargs=2, default=list(DEFAULT_ARMS), metavar=("ARM_R", "ARM_C"))
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--assumed-effect", type=float, default=0.10)
    parser.add_argument("--confirm-seeds", type=int, default=3)
    args = parser.parse_args(args_list)

    try:
        lo_s, hi_s = args.band.split(":")
        band = (int(lo_s), int(hi_s))
    except ValueError:
        print(f"error: invalid --band {args.band!r}; expected LO:HI", file=sys.stderr)
        return 2

    loaded = load_screen(args.results)
    rows = loaded["tasks"]
    n_errors = loaded["n_errors"]

    try:
        table = screen_table(rows, arms=tuple(args.arms), ref=args.ref, band=band)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    summary = selection_summary(
        table,
        band,
        simulate=args.simulate,
        assumed_effect=args.assumed_effect,
        confirm_seeds=args.confirm_seeds,
    )

    _print_table(table, n_errors)
    print()
    print(json.dumps(summary, indent=2, default=str))

    write_selected(table, args.tasks_out, band=band)
    Path(args.json_out).write_text(
        json.dumps(
            {"band": band, "n_errors": n_errors, "table": table, "summary": summary},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
