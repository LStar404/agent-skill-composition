"""Submission-gate audit of the public SkillsBench trials.

WHAT THIS IS
------------
This is a REANALYSIS OF PUBLISHED PUBLIC DATA, NOT A NEW EXPERIMENT. No rollout
is run, no trial is invented, and every number comes from the CSV it is given.

Data source: repository https://github.com/rrrrr4788/skillsbench-lift-reanalysis
(MIT licence), file ``data/provenance_tables/S02/normalized_trials.csv``. When
read for this project it had 9,421 rows, 8,769 with
``included_in_standard == True``. Pairing is derived from the trial rows.

WHY
---
SkillsBench reports that curated agent skills raise pass rates by 16.6 pp.
Zhang & Long (arXiv:2611.33943) audited it at source level and report the mean
lift is 15.3 pp after grader defects are corrected. Both figures are as reported
by those sources. In this project's own 1,200-rollout factorial, most agentic
rollouts never reached a graded answer, and success depended mostly on whether a
submission happened. The published SkillsBench analysis scores timeouts as 0.
Under that rule, a lift in mean reward can come from finishing more often (the
"gate") as well as from answering better. This module measures how much of the
lift goes through each path.

WHAT IT CANNOT DO
-----------------
It CANNOT establish WHY a run timed out: a turn cap, a wall-clock limit, a
harness crash and a model that loops are all candidates, and ``is_timeout`` is
the flag recorded in the released data. "Completed" here means only "not flagged
as a timeout" -- not that the answer was correct, and not that the grader ran
without error.

ANALYSES
--------
* ``gate_table``: P(timeout) per ``normalized_mode`` with Wilson 95 % intervals,
  and the with-minus-without difference with a pooled two-proportion z test,
  computed on all parseable rows (primary) and on ``included_in_standard``.
* ``decompose``: an accounting identity for the pooled mean-reward lift.
* ``answering_lift``: lift among completed trials only, clustered by task.
* ``paired_cell_lift``: per (harness, model, config_id, task) cell difference,
  which is the unit SkillsBench uses.

MALFORMED ROWS
--------------
``load_trials`` drops nothing. Every row carries a ``_problems`` list. Each
analysis excludes only rows whose problems touch a field it needs, and reports
how many and why. An unparseable reward is never coerced to a number.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats

WITH = "with"
WITHOUT = "without"
MODES = (WITH, WITHOUT)
MIN_UNITS = 3
Z95 = float(stats.norm.ppf(0.975))
PP = 100.0

REQUIRED_COLUMNS = ("harness", "model", "config_id", "task", "normalized_mode",
                    "reward_float", "is_timeout", "included_in_standard")

_TRUE = {"true", "t", "1", "yes", "y"}
_FALSE = {"false", "f", "0", "no", "n"}

_NEED_GATE = frozenset({"bad_mode", "bad_is_timeout", "extra_fields"})
_NEED_REWARD = _NEED_GATE | {"bad_reward"}
_NEED_TASK_REWARD = _NEED_REWARD | {"missing_task"}

DATA_SOURCE = ("https://github.com/rrrrr4788/skillsbench-lift-reanalysis (MIT), "
               "data/provenance_tables/S02/normalized_trials.csv")
SCOPE_LINE = ("Reanalysis of published public data, not a new experiment. 'completed' = not "
              "flagged is_timeout; this audit cannot establish why a run timed out.")


def _parse_bool(v: Any) -> bool | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def _parse_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _clean_str(v: Any) -> str:
    return "" if v is None else str(v).strip()


def load_trials(path: str) -> list[dict]:
    """Parse the normalised trial CSV. Every data row is returned.

    Each dict keeps the original columns plus ``_mode``, ``_timeout``,
    ``_included``, ``_reward``, ``_task``, ``_line`` and ``_problems`` (empty
    means clean). Booleans are read leniently. A blank, non-numeric or non-finite
    reward is flagged ``bad_reward`` and never coerced. Raises ``ValueError`` if a
    required column is missing from the header.
    """
    out: list[dict] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"required column(s) missing from {path}: {missing}")
        for line, raw in enumerate(reader, start=2):
            rec: dict[str, Any] = {k: raw.get(k) for k in header}
            problems: list[str] = []
            if raw.get(None):
                problems.append("extra_fields")
            mode = _clean_str(raw.get("normalized_mode")).lower()
            if mode not in MODES:
                problems.append("bad_mode")
                mode_v: str | None = None
            else:
                mode_v = mode
            to = _parse_bool(raw.get("is_timeout"))
            if to is None:
                problems.append("bad_is_timeout")
            inc = _parse_bool(raw.get("included_in_standard"))
            if inc is None:
                problems.append("bad_included_in_standard")
            rew = _parse_float(raw.get("reward_float"))
            if rew is None:
                problems.append("bad_reward")
            task = _clean_str(raw.get("task"))
            if not task:
                problems.append("missing_task")
            rec.update(_line=line, _mode=mode_v, _timeout=to, _included=inc, _reward=rew,
                       _task=task or None, _problems=problems)
            out.append(rec)
    return out


def malformed_summary(trials: Sequence[dict]) -> dict:
    """Count rows with any problem, and each reason (one row can have several)."""
    reasons: Counter = Counter()
    n_bad = 0
    for r in trials:
        p = r.get("_problems") or []
        if p:
            n_bad += 1
            reasons.update(p)
    return {"n_rows": len(trials), "n_clean": len(trials) - n_bad, "n_with_problems": n_bad,
            "reasons": dict(sorted(reasons.items()))}


def _usable(trials: Iterable[dict], needs: frozenset, standard_only: bool = False
            ) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    reasons: Counter = Counter()
    n_excl = 0
    n_out = 0
    for r in trials:
        hit = [p for p in (r.get("_problems") or ()) if p in needs]
        if hit:
            n_excl += 1
            reasons.update(hit)
            continue
        if standard_only:
            inc = r.get("_included")
            if inc is None:
                n_excl += 1
                reasons["bad_included_in_standard"] += 1
                continue
            if not inc:
                n_out += 1
                continue
        kept.append(r)
    info = {"n_excluded": n_excl, "excluded_reasons": dict(sorted(reasons.items())),
            "n_outside_standard": n_out if standard_only else None,
            "scope": "included_in_standard" if standard_only else "all parseable rows"}
    return kept, info


def _excl_note(info: dict) -> list[str]:
    notes = []
    if info["n_excluded"]:
        notes.append(f"{info['n_excluded']} row(s) excluded as malformed for this analysis: "
                     f"{info['excluded_reasons']}")
    if info.get("n_outside_standard"):
        notes.append(f"{info['n_outside_standard']} row(s) outside included_in_standard "
                     "not used in this scope")
    return notes


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    """Wilson score interval for k successes in n; None when n == 0."""
    if n <= 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _t_summary(values: Sequence[float]) -> dict:
    d = np.asarray(values, dtype=float)
    n = int(d.size)
    est = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    df = n - 1
    q = float(stats.t.ppf(0.975, df))
    if se > 0:
        t = est / se
        p = float(min(1.0, 2.0 * stats.t.sf(abs(t), df)))
    else:
        t = None
        p = None
    return {"est": est, "sd": sd, "se": se, "df": df, "t": t, "p": p,
            "ci95_t": [est - q * se, est + q * se]}


def _gate_one(rows: Sequence[dict], info: dict) -> dict:
    tab: dict[str, Any] = {"n": len(rows), **info, "notes": _excl_note(info)}
    for m in MODES:
        sub = [r for r in rows if r["_mode"] == m]
        n = len(sub)
        k = sum(1 for r in sub if r["_timeout"])
        tab[m] = {"n": n, "timeouts": k, "completed": n - k,
                  "p_timeout": (k / n) if n else None, "wilson95": wilson(k, n)}
    a, b = tab[WITH], tab[WITHOUT]
    diff: dict[str, Any] = {"est": None, "z": None, "p": None, "n_with": a["n"],
                            "n_without": b["n"],
                            "test": "two-proportion z, pooled variance, two-sided; "
                                    "diff = p_timeout(with) - p_timeout(without)"}
    if a["n"] == 0 or b["n"] == 0:
        tab["notes"].append("refusing difference: a mode has no rows "
                            f"(n_with={a['n']}, n_without={b['n']})")
    else:
        est = a["p_timeout"] - b["p_timeout"]
        pool = (a["timeouts"] + b["timeouts"]) / (a["n"] + b["n"])
        se = math.sqrt(pool * (1 - pool) * (1 / a["n"] + 1 / b["n"]))
        diff["est"] = est
        if se > 0:
            z = est / se
            diff["z"] = z
            diff["p"] = float(2.0 * stats.norm.sf(abs(z)))
        else:
            tab["notes"].append("pooled timeout rate is 0 or 1 (se = 0); z undefined")
    tab["diff"] = diff
    return tab


def gate_table(trials: Sequence[dict]) -> dict:
    """P(timeout) per mode with Wilson 95 % CIs, and the with - without difference.

    ``all`` (primary) uses every row with a parseable mode and timeout flag,
    timeouts included. ``standard`` restricts to ``included_in_standard``. The
    reward is not needed, so a row with only a bad reward still counts.
    """
    rows_all, info_all = _usable(trials, _NEED_GATE)
    rows_std, info_std = _usable(trials, _NEED_GATE, standard_only=True)
    return {"all": _gate_one(rows_all, info_all), "standard": _gate_one(rows_std, info_std)}


def decompose(trials: Sequence[dict], standard_only: bool = False) -> dict:
    """Accounting decomposition of the pooled mean-reward lift.

    With P = P(completed), E_c = mean reward among completed trials, and timed-out
    trials scored 0 (the published convention)::

        mean_with - mean_without = dP * E_c,without      (gate term)
                                 + P_without * dE_c      (answering term)
                                 + dP * dE_c             (interaction term)

    THIS IS AN ACCOUNTING IDENTITY, NOT A CAUSAL DECOMPOSITION. A nonzero gate
    term means the conditions differ in how often they finish at all; it does not
    say why and does not say the skills caused it. If some timed-out rows carry a
    nonzero recorded reward, that appears as a separate ``timeout_reward`` term so
    the identity still closes. ``residual`` = direct difference - sum of terms.
    ``share`` is each term over the direct difference. Means are pooled over
    harness/model/config, so composition differences enter here; the matched
    comparison is ``paired_cell_lift``.
    """
    rows, info = _usable(trials, _NEED_REWARD, standard_only)
    res: dict[str, Any] = {"n": len(rows), **info, "by_mode": {}, "terms": None, "total": None,
                           "sum_of_terms": None, "residual": None, "share": None,
                           "gate_share": None, "notes": _excl_note(info),
                           "identity": "accounting identity, not causal"}
    for m in MODES:
        sub = [r for r in rows if r["_mode"] == m]
        comp = [r["_reward"] for r in sub if not r["_timeout"]]
        tout = [r["_reward"] for r in sub if r["_timeout"]]
        n = len(sub)
        res["by_mode"][m] = {
            "n": n, "n_completed": len(comp), "n_timeout": len(tout),
            "p_complete": len(comp) / n if n else None,
            "mean_completed": (sum(comp) / len(comp)) if comp else None,
            "mean_timeout": (sum(tout) / len(tout)) if tout else None,
            "n_timeout_nonzero_reward": sum(1 for x in tout if x != 0.0),
            "mean_reward": (sum(r["_reward"] for r in sub) / n) if n else None}
    bw, bo = res["by_mode"][WITH], res["by_mode"][WITHOUT]
    if bw["n"] == 0 or bo["n"] == 0:
        res["notes"].append(f"refusing: a mode has no usable rows (n_with={bw['n']}, "
                            f"n_without={bo['n']})")
        return res
    if bw["n_completed"] == 0 or bo["n_completed"] == 0:
        res["notes"].append("refusing: a mode has no completed trial, so E_c is undefined")
        return res
    pw, po = bw["p_complete"], bo["p_complete"]
    ew, eo = bw["mean_completed"], bo["mean_completed"]
    dP, dE = pw - po, ew - eo
    gate = dP * eo
    ans = po * dE
    inter = dP * dE
    tw = (1 - pw) * (bw["mean_timeout"] or 0.0)
    to = (1 - po) * (bo["mean_timeout"] or 0.0)
    tterm = tw - to
    direct = bw["mean_reward"] - bo["mean_reward"]
    s = gate + ans + inter + tterm
    res.update(terms={"gate": gate, "answering": ans, "interaction": inter,
                      "timeout_reward": tterm},
               delta_p_complete=dP, delta_e_completed=dE,
               total=direct, sum_of_terms=s, residual=direct - s)
    nz = bw["n_timeout_nonzero_reward"] + bo["n_timeout_nonzero_reward"]
    if nz:
        res["notes"].append(f"{nz} timed-out row(s) carry a nonzero recorded reward; their "
                            "contribution is the separate timeout_reward term")
    if abs(res["residual"]) > 1e-9:
        res["notes"].append(f"identity residual {res['residual']:.3g} exceeds 1e-9 "
                            "(numerical problem)")
    if abs(direct) < 1e-12:
        res["notes"].append("total lift is ~0; shares are undefined")
    else:
        res["share"] = {k: v / direct for k, v in res["terms"].items()}
        res["gate_share"] = res["share"]["gate"]
    return res


def answering_lift(trials: Sequence[dict], n_boot: int = 2000, seed: int = 0,
                   standard_only: bool = False) -> dict:
    """Lift among completed (non-timeout) trials only, clustered by task.

    Per task with at least one completed trial in BOTH modes, diff = mean
    reward(with, completed) - mean reward(without, completed). The estimate is the
    mean over tasks with a t interval (n_tasks - 1 df) and a percentile interval
    from a task-cluster bootstrap. Conditioning on completion means conditioning
    on a post-treatment variable, so this is descriptive, not causal. Refuses when
    fewer than 3 tasks are paired.
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive int, got {n_boot!r}")
    rows, info = _usable(trials, _NEED_TASK_REWARD, standard_only)
    res: dict[str, Any] = {"est": None, "se": None, "df": None, "t": None, "p": None,
                           "ci95_t": None, "ci95_boot": None, "n_boot": n_boot, "seed": seed,
                           "n_tasks": 0, "n_tasks_unpaired": 0,
                           "n_trials_completed": 0, "n_trials_timeout_ignored": 0,
                           "per_task": {}, **info, "notes": _excl_note(info),
                           "units": "reward difference (with - without) among completed trials"}
    comp = [r for r in rows if not r["_timeout"]]
    res["n_trials_completed"] = len(comp)
    res["n_trials_timeout_ignored"] = len(rows) - len(comp)
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: {WITH: [], WITHOUT: []})
    for r in comp:
        by[r["_task"]][r["_mode"]].append(r["_reward"])
    all_tasks = sorted({r["_task"] for r in rows})
    paired = [t for t in sorted(by) if by[t][WITH] and by[t][WITHOUT]]
    unpaired = [t for t in all_tasks if t not in paired]
    res["n_tasks_unpaired"] = len(unpaired)
    if unpaired:
        res["notes"].append(f"{len(unpaired)} task(s) lack a completed trial in one or both "
                            "modes and are excluded")
    for t in paired:
        mw = float(np.mean(by[t][WITH]))
        mo = float(np.mean(by[t][WITHOUT]))
        res["per_task"][t] = {"mean_with": mw, "mean_without": mo, "diff": mw - mo,
                              "n_with": len(by[t][WITH]), "n_without": len(by[t][WITHOUT])}
    res["n_tasks"] = len(paired)
    if len(paired) < MIN_UNITS:
        res["notes"].append(f"refusing: only {len(paired)} paired task(s) (< {MIN_UNITS})")
        return res
    d = np.array([res["per_task"][t]["diff"] for t in paired], dtype=float)
    s = _t_summary(d)
    if s["se"] == 0:
        res["notes"].append("all per-task differences identical (se = 0); intervals degenerate")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    bm = d[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    res.update(est=s["est"], se=s["se"], df=s["df"], t=s["t"], p=s["p"],
               ci95_t=s["ci95_t"], ci95_boot=[float(lo), float(hi)])
    return res


def paired_cell_lift(trials: Sequence[dict], completed_only: bool = False,
                     standard_only: bool = False) -> dict:
    """Mean of per-cell differences, cell = (harness, model, config_id, task).

    A cell enters only when both modes are present; single-mode cells are excluded
    and counted. By default timeouts are kept and scored with their recorded
    reward (the published convention). The t interval over cells treats cells as
    independent, but cells sharing a task are not, so it is likely too narrow.
    Refuses when fewer than 3 cells are formed.
    """
    rows, info = _usable(trials, _NEED_TASK_REWARD, standard_only)
    res: dict[str, Any] = {"est": None, "se": None, "df": None, "t": None, "p": None,
                           "ci95_t": None, "n_cells": 0, "n_cells_excluded": 0,
                           "n_trials": 0, "completed_only": completed_only, "per_cell": [],
                           **info, "notes": _excl_note(info),
                           "unit": "(harness, model, config_id, task)"}
    if completed_only:
        rows = [r for r in rows if not r["_timeout"]]
    res["n_trials"] = len(rows)
    by: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: {WITH: [], WITHOUT: []})
    for r in rows:
        key = (_clean_str(r.get("harness")), _clean_str(r.get("model")),
               _clean_str(r.get("config_id")), r["_task"])
        by[key][r["_mode"]].append(r["_reward"])
    cells = [k for k in sorted(by) if by[k][WITH] and by[k][WITHOUT]]
    excluded = [k for k in sorted(by) if k not in cells]
    res["n_cells_excluded"] = len(excluded)
    if excluded:
        res["notes"].append(f"{len(excluded)} cell(s) excluded because only one mode is present")
    diffs = []
    for k in cells:
        mw = float(np.mean(by[k][WITH]))
        mo = float(np.mean(by[k][WITHOUT]))
        diffs.append(mw - mo)
        res["per_cell"].append({"harness": k[0], "model": k[1], "config_id": k[2], "task": k[3],
                                "mean_with": mw, "mean_without": mo, "diff": mw - mo,
                                "n_with": len(by[k][WITH]), "n_without": len(by[k][WITHOUT])})
    res["n_cells"] = len(cells)
    res["n_tasks"] = len({k[3] for k in cells})
    if len(cells) < MIN_UNITS:
        res["notes"].append(f"refusing: only {len(cells)} paired cell(s) (< {MIN_UNITS})")
        return res
    s = _t_summary(diffs)
    if s["se"] == 0:
        res["notes"].append("all per-cell differences identical (se = 0); interval degenerate")
    res.update(est=s["est"], se=s["se"], df=s["df"], t=s["t"], p=s["p"], ci95_t=s["ci95_t"])
    return res


def run_audit(trials: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Run every analysis. Primary scope is all parseable rows; ``standard`` is the companion."""
    return {
        "data_source": DATA_SOURCE,
        "load": malformed_summary(trials),
        "gate": gate_table(trials),
        "decompose": {"all": decompose(trials), "standard": decompose(trials, standard_only=True)},
        "answering_lift": {"all": answering_lift(trials, n_boot, seed),
                           "standard": answering_lift(trials, n_boot, seed, standard_only=True)},
        "paired_cell_lift": {
            "all": paired_cell_lift(trials),
            "standard": paired_cell_lift(trials, standard_only=True),
            "all_completed_only": paired_cell_lift(trials, completed_only=True)},
    }


def refusals(res: dict) -> list[str]:
    out = []
    if res["gate"]["all"]["diff"]["est"] is None:
        out.append("gate")
    if res["decompose"]["all"]["total"] is None:
        out.append("decompose")
    if res["answering_lift"]["all"]["est"] is None:
        out.append("answering_lift")
    if res["paired_cell_lift"]["all"]["est"] is None:
        out.append("paired_cell_lift")
    return out


def _pct(x: float | None) -> str:
    return "NA" if x is None else f"{x * PP:6.2f}%"


def _pp(x: float | None) -> str:
    return "NA" if x is None else f"{x * PP:+.2f} pp"


def _ci(ci: Sequence[float] | None) -> str:
    return "NA" if not ci else f"[{ci[0] * PP:+.2f}, {ci[1] * PP:+.2f}] pp"


def _wci(ci: Sequence[float] | None) -> str:
    return "NA" if not ci else f"[{ci[0] * PP:.2f}%, {ci[1] * PP:.2f}%]"


def _num(x: float | None, fmt: str = "{:.4g}") -> str:
    return "NA" if x is None else fmt.format(x)


def _notes(L: list[str], notes: Sequence[str]) -> None:
    L.extend(f"    note: {n}" for n in notes)


def format_report(res: dict) -> str:
    L = ["SKILLSBENCH SUBMISSION-GATE AUDIT", f"source: {res['data_source']}", SCOPE_LINE,
         f"rows: {res['load']['n_rows']} (clean {res['load']['n_clean']}, with problems "
         f"{res['load']['n_with_problems']}: {res['load']['reasons']})", "",
         "TABLE 1 -- P(timeout) by mode (timeouts kept)"]
    for scope in ("all", "standard"):
        g = res["gate"][scope]
        L.append(f"  [{scope}] n={g['n']}")
        for m in MODES:
            r = g[m]
            L.append(f"    {m:<8s} n={r['n']:<6d} timeouts={r['timeouts']:<6d} "
                     f"p_timeout={_pct(r['p_timeout'])}  Wilson95 {_wci(r['wilson95'])}")
        d = g["diff"]
        L.append(f"    with - without: {_pp(d['est'])}  z={_num(d['z'])}  p={_num(d['p'])}  "
                 f"(n_with={d['n_with']}, n_without={d['n_without']})")
        _notes(L, g["notes"])
    L += ["", "TABLE 2 -- decomposition of mean-reward lift (accounting identity, not causal)"]
    for scope in ("all", "standard"):
        d = res["decompose"][scope]
        L.append(f"  [{scope}] n={d['n']}")
        for m in MODES:
            b = d["by_mode"].get(m, {})
            L.append(f"    {m:<8s} n={b.get('n')} completed={b.get('n_completed')} "
                     f"P_complete={_pct(b.get('p_complete'))} "
                     f"E_c={_num(b.get('mean_completed'))} mean={_num(b.get('mean_reward'))}")
        if d["terms"] is not None:
            sh = d["share"] or {}
            for k, v in d["terms"].items():
                L.append(f"    {k:<15s} {_pp(v):>12s}  share={_num(sh.get(k), '{:.3f}')}")
            L.append(f"    total (direct) {_pp(d['total']):>12s}  residual={d['residual']:.2e}")
        _notes(L, d["notes"])
    L += ["", "TABLE 3 -- lift among completed trials, clustered by task"]
    for scope in ("all", "standard"):
        a = res["answering_lift"][scope]
        L.append(f"  [{scope}] n_tasks={a['n_tasks']} (unpaired {a['n_tasks_unpaired']}), "
                 f"completed trials={a['n_trials_completed']}: est {_pp(a['est'])}  "
                 f"t95 {_ci(a['ci95_t'])}  boot95 {_ci(a['ci95_boot'])}")
        _notes(L, a["notes"])
    L += ["", "TABLE 4 -- paired-cell lift, cell = (harness, model, config_id, task)"]
    for scope in ("all", "standard", "all_completed_only"):
        c = res["paired_cell_lift"][scope]
        L.append(f"  [{scope}] n_cells={c['n_cells']} (excluded {c['n_cells_excluded']}), "
                 f"trials={c['n_trials']}: est {_pp(c['est'])}  t95 {_ci(c['ci95_t'])}")
        _notes(L, c["notes"])
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Submission-gate audit of public SkillsBench trials "
                                             "(reanalysis of published data).")
    ap.add_argument("--trials", required=True, help="path to normalized_trials.csv")
    ap.add_argument("--json-out", default=None, help="write full results as JSON")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        trials = load_trials(a.trials)
    except (OSError, ValueError) as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    res = run_audit(trials, a.n_boot, a.seed)
    ref = refusals(res)
    res["refused"] = ref
    print(format_report(res))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
    if ref:
        print(f"refused: {ref}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
