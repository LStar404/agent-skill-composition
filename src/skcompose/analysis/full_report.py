"""One command that regenerates EVERY number reported for this study.

Nothing in the write-up should be copied from an ad hoc script. This module
adds no new statistics. It calls the existing estimators and prints what they
return:

1. ``report.build_report`` / ``report.format_full_report``: grid validation,
   primary, D6, responsiveness, per-skill and the conclusion paragraph. The
   text is printed unchanged.
2. ``deep.dose_response``: success by number of documents switched on, the
   quadratic contrast, all-on minus none, the additive prediction and the
   departure from additivity.
3. ``deep.contrast_correlations`` (+ ``deep.pair_interaction`` for every pair):
   the across-task SDs against the binomial expectation, the pair
   correlations, and the Delta-bar SD ratio.
4. ``probes_block``: the behavioural probes (EXPLORATORY). Each probe is
   written to a private top-level key on a flattened copy of the rows and fed
   to ``factorial.factorial_contrast`` / ``factorial.per_skill_contrasts``
   unchanged; the only quantity added here is the two-sided t p-value derived
   from the estimator's own est/se/df, and the Bonferroni level over the probes
   actually tested.
5. ``factorial.single_block_contrasts``: the matched-control arms
   (EXPLORATORY). Only runs when ``--arm`` is given.
6. ``robustness.regime_sensitivity``: the pre/post concurrency change. Only
   runs when ``--cut`` is given.
7. PROVENANCE: the function and input files behind each block.

Usage:
    python -m skcompose.analysis.full_report \
        --main results/main/shard0.jsonl --main results/main/shard1.jsonl \
        --factors prove,root,subtract,tester \
        --tasks results/test_tasks.txt --cells 16 --seeds 3 --margin 0.05 \
        [--probes made_plan,ran_tests_before_submit,read_files_before_edit] \
        [--arm generic:<path>[,<path>...]] [--arm inverted:<path>[,<path>...]] \
        [--cut <path>:<n_records>]... [--json-out report.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import numbers
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as _sst

from .deep import contrast_correlations, dose_response, pair_interaction
from .factorial import (
    PP,
    TOST_MARGIN,
    _as_outcome,
    _ci,
    _cond_name,
    _p,
    _pp,
    _t_summary,
    factorial_contrast,
    load_run,
    per_skill_contrasts,
    single_block_contrasts,
)
from .report import _emit, build_report, format_full_report
from .robustness import regime_sensitivity
from .stats import filter_rollouts

logger = logging.getLogger(__name__)

EMPTY_CONDITION = "c_empty"
SEP = "=" * 78

DEPARTURE_NOTE = (
    "consequence: in (all-on minus none) - k * Delta-bar every main effect cancels and every "
    "pair (two-way) interaction term cancels, so the departure from additivity measures "
    "three-way-and-higher structure only; it is silent about pair interactions (see the "
    "pair-interaction table for those).")
ARM_EXPLORATORY = (
    "EXPLORATORY: the matched-control arms are not pre-registered as confirmatory; intervals are "
    "uncorrected for multiplicity and must not be reported as confirmatory evidence.")
SINGLE_TASK_CAVEAT = (
    "caveat: an estimate whose se equals its absolute value is a single-task contrast; it has no "
    "meaningful interval.")
IDENTITY_CAVEAT = (
    "caveat: real - empty = (other - empty) + (real - other) is an arithmetic identity, not "
    "independent evidence; the three differences cannot be counted as three findings.")

PROBE_KEY = "__probe__"
PROBE_FAMILY_ALPHA = 0.05
PROBE_CEILING = 0.95
PROBE_FLOOR = 0.05
PROBE_DEGENERATE_TOL = 1e-12
PROBES_COLUMNS = ("probe", "unit (prob/count)", "mean", "contrast", "90 % CI", "p", "headroom")
PROBES_EXPLORATORY = (
    "EXPLORATORY: the behavioural-probe analysis is not confirmatory; p-values are two-sided "
    "t tests of the factorial contrast against 0 and are multiplicity-corrected by Bonferroni "
    "over the probes tested")
PROBE_COUNT_TOST_NOTE = (
    "the TOST margin is in success-probability units; it is not meaningful for a count probe")

_EST_KEYS = ("difference", "diff", "est", "estimate", "delta")
_N_KEYS = ("n", "n_tasks", "n_pairs", "n_rollouts")
_LIST_NAME_KEYS = ("document", "doc", "factor", "skill", "name", "condition", "block")
_CONTAINER_KEYS = ("contrasts", "per_document", "documents", "by_document", "results", "rows",
                   "table", "blocks")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, set):
        return [_jsonable(v) for v in sorted(x, key=str)]
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _jsonable(x.item())
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return str(x)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _fpp(x: Any, sign: bool = True) -> str:
    if x is None:
        return "n/a"
    return _pp(x) if sign else _pp(x, sign=False)


def _fci(ci: Any) -> str:
    if not ci:
        return "n/a"
    return _ci(ci)


def _fp(p: Any) -> str:
    return "n/a" if p is None else _p(p)


def _ff(x: Any, fmt: str = "{:.3f}") -> str:
    return "n/a" if x is None else fmt.format(x)


def single_block_condition_map(factors: Sequence[str]) -> dict[str, str]:
    """Factorial single-document cells -> ablation condition names."""
    k = len(factors)
    mp = {_cond_name(0, k): EMPTY_CONDITION}
    for j, f in enumerate(factors):
        mp[_cond_name(1 << j, k)] = f"c_{f}"
    return mp


def real_single_block_rows(rows: Sequence[dict], factors: Sequence[str]) -> list[dict]:
    """The main run's empty and single-document cells, renamed to the ablation names."""
    mp = single_block_condition_map(factors)
    out: list[dict] = []
    for r in rows:
        c = str(r.get("condition", ""))
        if c in mp:
            rr = dict(r)
            rr["condition"] = mp[c]
            out.append(rr)
    return out


def _rates(rows: Sequence[dict], cond: str, outcome: str = "success") -> dict:
    per_task: dict[str, list[float]] = defaultdict(list)
    for r in filter_rollouts(list(rows)):
        if str(r.get("condition", "")) != cond:
            continue
        y = _as_outcome(r.get(outcome))
        if y is None:
            continue
        per_task[str(r.get("task_id"))].append(float(y))
    vals = [v for t in sorted(per_task) for v in per_task[t]]
    task_means = [float(np.mean(per_task[t])) for t in sorted(per_task)]
    tm = tse = None
    if len(task_means) >= 2:
        s = _t_summary(task_means)
        tm, tse = s["est"], s["se"]
    return {"condition": cond, "pooled": float(np.mean(vals)) if vals else None,
            "n_rollouts": len(vals), "n_tasks": len(per_task), "task_mean": tm,
            "task_mean_se": tse}


def _flat_entry(d: Any) -> dict | None:
    if not isinstance(d, dict):
        return None
    est, key = None, None
    for k in _EST_KEYS:
        if _is_num(d.get(k)):
            est, key = float(d[k]), k
            break
    if est is None:
        return None
    se = float(d["se"]) if _is_num(d.get("se")) else None
    ci = d.get("ci90")
    ci90 = ([float(c) for c in ci] if isinstance(ci, (list, tuple)) and len(ci) == 2
            and all(_is_num(c) for c in ci) else None)
    n = None
    for k in _N_KEYS:
        if _is_num(d.get(k)):
            n = int(d[k])
            break
    return {"difference": est, "se": se, "ci90": ci90, "n": n, "source_key": key}


def _entry(d: Any, layer: str) -> dict | None:
    e = _flat_entry(d)
    if e is not None or not isinstance(d, dict):
        return e
    subs = {str(k): _flat_entry(v) for k, v in d.items() if isinstance(v, dict)}
    subs = {k: v for k, v in subs.items() if v is not None}
    if not subs:
        return None
    lay = layer.lower()

    def score(name: str) -> int:
        n = name.lower()
        s = 2 if "real" in n else 0
        if lay in n or "other" in n or "arm" in n or "layer" in n:
            s += 2
        if "empty" in n:
            s -= 3
        return s

    best = max(sorted(subs), key=score)
    e = dict(subs[best])
    e["source_key"] = f"{best}.{e['source_key']}"
    return e


def _normalise_contrasts(raw: Any, factors: Sequence[str], layer: str) -> dict[str, dict | None]:
    """Find the per-document difference/se/CI/n in what ``single_block_contrasts`` returned."""
    containers: list[Any] = [raw]
    if isinstance(raw, dict):
        containers.extend(raw[k] for k in _CONTAINER_KEYS if k in raw)
    out: dict[str, dict | None] = {f: None for f in factors}
    for c in containers:
        for f in factors:
            if out[f] is not None:
                continue
            names = (f, f"c_{f}")
            item = None
            if isinstance(c, dict):
                for nm in names:
                    if nm in c:
                        item = c[nm]
                        break
            elif isinstance(c, (list, tuple)):
                for it in c:
                    if isinstance(it, dict) and any(str(it.get(k)) in names
                                                    for k in _LIST_NAME_KEYS if k in it):
                        item = it
                        break
            if item is not None:
                out[f] = _entry(item, layer)
    return out


def _arm_block(main_rows: Sequence[dict], factors: list[str], layer: str,
               paths: Sequence[str]) -> dict:
    real = real_single_block_rows(main_rows, factors)
    arm = load_run(list(paths))
    raw = single_block_contrasts(real, arm, layer)
    contrasts = _normalise_contrasts(raw, factors, layer)
    notes: list[str] = [ARM_EXPLORATORY]
    rates: dict[str, dict] = {}
    single_task: list[str] = []
    for f in factors:
        cond = f"c_{f}"
        rates[f] = {"empty": _rates(real, EMPTY_CONDITION), "real": _rates(real, cond),
                    "layer": _rates(arm, cond), "layer_empty": _rates(arm, EMPTY_CONDITION)}
        e = contrasts.get(f)
        if e is None:
            notes.append(f"{f}: no per-document contrast found in single_block_contrasts output "
                         "(see 'single_block_contrasts_raw')")
            continue
        d, se = e["difference"], e["se"]
        e["single_task"] = bool(se is not None and se > 0
                                and abs(se - abs(d)) <= 1e-12 * max(1.0, abs(d)))
        if e["single_task"]:
            single_task.append(f)
    caveats: list[str] = []
    if single_task:
        caveats.append(SINGLE_TASK_CAVEAT + f" Applies to: {single_task}.")
    caveats.append(IDENTITY_CAVEAT)
    return {"layer": layer, "exploratory": True, "inputs": [str(p) for p in paths],
            "n_real_rows": len(real), "n_arm_rows": len(arm),
            "condition_map": single_block_condition_map(factors), "raw_rates": rates,
            "contrasts": contrasts, "single_task_documents": single_task, "caveats": caveats,
            "notes": notes, "single_block_contrasts_raw": raw}


def _probe_value(r: Mapping[str, Any], name: str) -> tuple[float | None, str]:
    """(value, kind) with kind in {'num', 'null', 'nonfinite', 'bad'}."""
    p = r.get("probes")
    if not isinstance(p, Mapping):
        return None, "null"
    v = p.get(name)
    if v is None:
        return None, "null"
    if isinstance(v, (bool, np.bool_)):
        return float(bool(v)), "num"
    if isinstance(v, numbers.Real):
        f = float(v)
        return (f, "num") if math.isfinite(f) else (None, "nonfinite")
    return None, "bad"


def _probe_names_present(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    names: set[str] = set()
    for r in rows:
        p = r.get("probes")
        if isinstance(p, Mapping):
            names.update(str(k) for k in p)
    return sorted(names)


def _refused_per_document(factors: Sequence[str], msg: str) -> dict:
    blank = {"est": None, "se": None, "ci90": None, "ci95": None, "n_tasks": 0, "per_task_D": {}}
    return {"exploratory": True, "factors": {f: dict(blank) for f in factors},
            "weight_sum_squares": None, "n_tasks": 0, "n_rollouts": 0, "notes": [msg]}


def _probe_entry(rows: Sequence[dict], kept: Sequence[dict], factors: list[str], name: str,
                 vals: Sequence[float], all_tasks: Sequence[str], n_nonfinite: int) -> dict:
    notes: list[str] = []
    if n_nonfinite:
        notes.append(f"{n_nonfinite} non-finite value(s) treated as null")
    flat: list[dict] = []
    for r in rows:
        v, kind = _probe_value(r, name)
        if kind != "num":
            continue
        rr = dict(r)
        rr[PROBE_KEY] = v
        flat.append(rr)
    tasks_with = {str(r.get("task_id")) for r in kept if _probe_value(r, name)[1] == "num"}
    lost = sorted(set(all_tasks) - tasks_with)
    if lost:
        notes.append(f"{len(lost)} task(s) have no non-null value for this probe: {lost}; "
                     "refusing rather than silently shrinking the task set")
        contrast = factorial_contrast(flat, factors, PROBE_KEY, task_subset=list(all_tasks))
        per_doc = _refused_per_document(
            factors, f"not computed: task(s) {lost} have no non-null value for this probe")
    else:
        contrast = factorial_contrast(flat, factors, PROBE_KEY)
        per_doc = per_skill_contrasts(flat, factors, PROBE_KEY)

    binary = all(v in (0.0, 1.0) for v in vals)
    mean = float(np.mean(vals))
    headroom = None
    if binary:
        headroom = ("ceiling" if mean >= PROBE_CEILING
                    else "floor" if mean <= PROBE_FLOOR else "responsive")

    est, se, df = contrast.get("est"), contrast.get("se"), contrast.get("df")
    p = None
    degenerate = False
    if est is None:
        notes.extend(contrast.get("notes") or ["factorial_contrast refused without a note"])
    elif (se is None or not math.isfinite(se)
          or se <= PROBE_DEGENERATE_TOL * max(1.0, abs(est))):
        degenerate = True
        notes.append("zero-variance contrast: every task gives the same D_t, the interval has "
                     "zero width and no test is defined (p reported as n/a)")
    else:
        p = float(2.0 * _sst.t.sf(abs(est) / se, df))
    if not binary:
        notes.append(PROBE_COUNT_TOST_NOTE)
    return {"n": len(vals), "n_rollouts": len(kept), "n_null": len(kept) - len(vals),
            "mean": mean, "binary": binary, "unit": "prob" if binary else "count",
            "headroom": headroom, "contrast": contrast, "p": p, "degenerate": degenerate,
            "flagged": False, "per_document": per_doc, "notes": notes}


def probes_block(rows: Sequence[dict], factors: Sequence[str],
                 probe_names: Sequence[str] | None = None, outcome: str = "success") -> dict:
    """EXPLORATORY factorial analysis of every behavioural probe in ``rows``.

    Each probe is copied to the top-level key ``PROBE_KEY`` on a flattened copy
    of the rows (rows with a null value are dropped), then the unchanged
    ``factorial_contrast`` and ``per_skill_contrasts`` are applied. Refusals
    (incomplete grid, duplicates, ...) are propagated as ``contrast['est'] is
    None`` plus notes. A task that loses every row is refused, never dropped.
    ``outcome`` is recorded only; the probe is the response variable here.
    """
    rows = list(rows)
    factors = [str(f) for f in factors]
    notes: list[str] = []
    kept = filter_rollouts(list(rows))
    n_err = len(rows) - len(kept)
    if n_err:
        notes.append(f"{n_err} errored rollout(s) excluded from probe means and contrasts")
    present = _probe_names_present(rows)
    if probe_names is None:
        names = present
    else:
        names = []
        for n in probe_names:
            n = str(n).strip()
            if n and n not in names:
                names.append(n)
        absent = [n for n in names if n not in present]
        if absent:
            notes.append(f"requested probe(s) not present on any rollout: {absent}")
        names = [n for n in names if n in present]
    if not present:
        notes.append("no rollout carries a 'probes' dict")
    all_tasks = sorted({str(r.get("task_id")) for r in kept})

    out: dict[str, dict] = {}
    for name in names:
        vals: list[float] = []
        bad = nonfinite = 0
        for r in kept:
            v, kind = _probe_value(r, name)
            if kind == "num":
                vals.append(float(v))
            elif kind == "bad":
                bad += 1
            elif kind == "nonfinite":
                nonfinite += 1
        if bad:
            notes.append(f"{name}: skipped, {bad} non-scalar value(s); only numeric or boolean "
                         "probes are analysed")
            continue
        if not vals:
            notes.append(f"{name}: skipped, null on every rollout")
            continue
        out[name] = _probe_entry(rows, kept, factors, name, vals, all_tasks, nonfinite)

    tested = [n for n, e in out.items() if e["p"] is not None]
    n_tested = len(tested)
    alpha = PROBE_FAMILY_ALPHA / n_tested if n_tested else None
    if alpha is not None:
        for n in tested:
            out[n]["flagged"] = bool(out[n]["p"] < alpha)
    else:
        notes.append("no probe produced a test; Bonferroni level undefined")
    smallest = min(tested, key=lambda n: (out[n]["p"], n)) if tested else None
    return {"probes": out, "n_probes_tested": n_tested, "bonferroni_alpha": alpha,
            "family_alpha": PROBE_FAMILY_ALPHA, "smallest_p_probe": smallest,
            "probe_key": PROBE_KEY, "outcome": outcome, "factors": factors,
            "exploratory": True, "notes": notes}


def _probe_val(x: Any, unit: str, sign: bool = True) -> str:
    if x is None:
        return "n/a"
    s = "+" if sign else ""
    if unit == "prob":
        return f"{float(x) * PP:{s}.2f}"
    return f"{float(x):{s}.3f}"


def _probe_ci(ci: Any, unit: str) -> str:
    if not ci:
        return "n/a"
    return f"[{_probe_val(ci[0], unit)}, {_probe_val(ci[1], unit)}]"


def format_probes_text(block: Mapping[str, Any]) -> str:
    c = PROBES_COLUMNS
    L: list[str] = [
        "BEHAVIOURAL PROBES (EXPLORATORY; full_report.probes_block -> factorial.factorial_contrast)",
        "  prob probes: mean and contrast in percentage points; count probes: raw units per rollout",
        f"  {c[0]:<26s} | {c[1]:<17s} | {c[2]:>9s} | {c[3]:>9s} | {c[4]:<22s} | {c[5]:>8s} | "
        f"{c[6]:<10s}"]
    probes = block.get("probes") or {}
    if not probes:
        L.append("  (no probe analysed)")
    for name, e in probes.items():
        unit = e.get("unit", "count")
        con = e.get("contrast") or {}
        p = e.get("p")
        ps = "degen" if e.get("degenerate") else _fp(p)
        flag = " *" if e.get("flagged") else ""
        L.append(f"  {name:<26s} | {unit:<17s} | {_probe_val(e.get('mean'), unit, False):>9s} | "
                 f"{_probe_val(con.get('est'), unit):>9s} | {_probe_ci(con.get('ci90'), unit):<22s} | "
                 f"{ps:>8s} | {str(e.get('headroom')):<10s}{flag}")
    best = block.get("smallest_p_probe")
    L.append("")
    if best and best in probes:
        e = probes[best]
        unit = e.get("unit", "count")
        L.append(f"  per-document contrasts for '{best}' (smallest p {_fp(e.get('p'))}; "
                 "factorial.per_skill_contrasts; each averaged over the other documents' "
                 "configurations):")
        L.append(f"  {'document':<14s} | {'est':>9s} | {'se':>8s} | {'90 % CI':<22s} | "
                 f"{'95 % CI':<22s}")
        for f, v in ((e.get("per_document") or {}).get("factors") or {}).items():
            L.append(f"  {f:<14s} | {_probe_val(v.get('est'), unit):>9s} | "
                     f"{_probe_val(v.get('se'), unit, False):>8s} | "
                     f"{_probe_ci(v.get('ci90'), unit):<22s} | {_probe_ci(v.get('ci95'), unit):<22s}")
    else:
        L.append("  no probe produced a test (all degenerate or refused); per-document table omitted")
    alpha = block.get("bonferroni_alpha")
    n = block.get("n_probes_tested")
    a_s = "undefined (no tests)" if alpha is None else f"{alpha:.4g} (= 0.05 / {n})"
    L.append(f"  {PROBES_EXPLORATORY}: {n} probe(s) tested, Bonferroni alpha {a_s}; "
             "* marks p below that level.")
    for name, e in probes.items():
        for nt in e.get("notes") or []:
            L.append(f"  - {name}: {nt}")
    L.extend(f"  - {nt}" for nt in block.get("notes") or [])
    return "\n".join(L)


def build_full_report(main_paths: Sequence[str], factors: Sequence[str],
                      expected_tasks: Sequence[str] | None = None,
                      expected_cells: int | None = None, expected_seeds: int = 3,
                      margin: float = TOST_MARGIN,
                      arms: Mapping[str, Sequence[str]] | None = None,
                      cuts: Mapping[str, int] | None = None,
                      tasks_path: str | None = None, n_boot: int = 500,
                      boot_seed: int = 0,
                      probe_names: Sequence[str] | None = None) -> dict:
    """Assemble every reported block. Raises RuntimeError if the primary grid is refused."""
    if isinstance(main_paths, (str, Path)):
        main_paths = [main_paths]
    main_paths = [str(p) for p in main_paths]
    factors = [str(f) for f in factors]
    if expected_cells is None:
        expected_cells = 2 ** len(factors)

    report = build_report(main_paths, factors, expected_tasks=expected_tasks,
                          expected_cells=expected_cells, expected_seeds=expected_seeds,
                          margin=margin)
    report_text = format_full_report(report)
    rows = load_run(list(main_paths))

    dose = dose_response(rows, factors)
    corr = contrast_correlations(rows, factors, n_boot=n_boot, seed=boot_seed)
    pairs: list[dict] = []
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            pairs.append(pair_interaction(rows, factors, factors[i], factors[j]))
    probes = probes_block(rows, factors, probe_names=probe_names)

    main_inputs = list(main_paths) + ([str(tasks_path)] if tasks_path else [])
    prov = [
        {"block": "grid / primary / D6 / responsiveness / per-skill / conclusion",
         "function": "skcompose.analysis.report.build_report + format_full_report",
         "inputs": main_inputs},
        {"block": "dose-response", "function": "skcompose.analysis.deep.dose_response",
         "inputs": list(main_paths)},
        {"block": "contrast correlations",
         "function": f"skcompose.analysis.deep.contrast_correlations (n_boot={n_boot}, "
                     f"seed={boot_seed})", "inputs": list(main_paths)},
        {"block": "pair interactions", "function": "skcompose.analysis.deep.pair_interaction",
         "inputs": list(main_paths)},
        {"block": "behavioural probes (exploratory)",
         "function": "skcompose.analysis.full_report.probes_block -> "
                     "factorial.factorial_contrast + factorial.per_skill_contrasts on rows "
                     f"flattened to '{PROBE_KEY}'"
                     + (f" (probes={list(probe_names)})" if probe_names else " (all probes)"),
         "inputs": list(main_paths)},
    ]
    full: dict[str, Any] = {
        "inputs": {"main": list(main_paths), "factors": factors, "tasks": tasks_path,
                   "cells": expected_cells, "seeds": expected_seeds, "margin": margin,
                   "probes": list(probe_names) if probe_names else None},
        "report": report, "report_text": report_text, "dose_response": dose,
        "departure_note": DEPARTURE_NOTE, "contrast_correlations": corr,
        "pair_interactions": pairs, "probes": probes,
    }
    if arms:
        full["arms"] = {}
        for layer, paths in arms.items():
            full["arms"][layer] = _arm_block(rows, factors, layer, paths)
            prov.append({"block": f"matched-control arm '{layer}' (exploratory)",
                         "function": "skcompose.analysis.factorial.single_block_contrasts "
                                     "(real rows = main run single-document cells renamed)",
                         "inputs": list(main_paths) + [str(p) for p in paths]})
    if cuts:
        full["regime"] = regime_sensitivity(main_paths, factors, dict(cuts))
        prov.append({"block": "regime sensitivity",
                     "function": "skcompose.analysis.robustness.regime_sensitivity",
                     "inputs": [f"{p}:{n}" for p, n in cuts.items()]})
    full["provenance"] = prov
    return _jsonable(full)


def _tline(label: str, s: Mapping[str, Any]) -> str:
    return (f"  {label:<26s} {_fpp(s.get('est')):>8s} pp (se {_fpp(s.get('se'), False)} pp); "
            f"95% CI {_fci(s.get('ci95'))} pp; p {_fp(s.get('p'))}; tasks {s.get('n_tasks')}")


def _dose_text(d: Mapping[str, Any], note: str) -> list[str]:
    L = ["DOSE-RESPONSE (EXPLORATORY; deep.dose_response)",
         f"  tasks {d.get('n_tasks')}; rollouts {d.get('n_rollouts')}",
         f"  {'k':>2s} {'mean pp':>9s}  {'Wilson 95% pp':<20s} {'rollouts':>8s}"]
    by_k = d.get("by_k") or {}
    for key in sorted(by_k, key=lambda x: int(x)):
        b = by_k[key]
        w = b.get("wilson95")
        ws = f"[{w[0] * PP:.2f}, {w[1] * PP:.2f}]" if w else "n/a"
        L.append(f"  {int(key):>2d} {b.get('mean', 0.0) * PP:>9.2f}  {ws:<20s} "
                 f"{b.get('n_rollouts'):>8}")
    L.append(_tline("quadratic contrast", d.get("quadratic") or {}))
    L.append(_tline("all-on minus none", d.get("all_on_minus_none") or {}))
    ap = d.get("additive_prediction") or {}
    L.append(f"  {'additive prediction':<26s} {_fpp(ap.get('est')):>8s} pp "
             f"(k={ap.get('k_max')} x Delta-bar {_fpp(ap.get('delta_bar'))} pp); "
             f"95% CI {_fci(ap.get('ci95'))} pp")
    L.append(_tline("departure from additivity", d.get("departure_from_additivity") or {}))
    L.append(f"  {note}")
    L.extend(f"  - {n}" for n in d.get("notes") or [])
    return L


def _corr_text(c: Mapping[str, Any], pairs: Sequence[Mapping[str, Any]]) -> list[str]:
    L = ["CONTRAST CORRELATIONS (EXPLORATORY; deep.contrast_correlations)",
         f"  tasks {c.get('n_tasks')}; n_boot {c.get('n_boot')}; seed {c.get('seed')}",
         f"  {'document':<14s} {'SD obs pp':>10s} {'SD binom pp':>12s} {'ratio':>7s}"]
    for f, v in (c.get("per_document") or {}).items():
        exp = v.get("expected_sd_binomial")
        L.append(f"  {f:<14s} {v.get('sd_across_tasks', 0.0) * PP:>10.2f} "
                 f"{(_ff(exp * PP, '{:.2f}') if exp is not None else 'n/a'):>12s} "
                 f"{_ff(v.get('ratio'), '{:.2f}'):>7s}")
    L.append(f"  {'pair':<26s} {'r':>7s}  {'null 95% range':<18s} {'p':>8s}")
    for p in c.get("pairs") or []:
        nq = p.get("null_q025_q975")
        ns = f"[{nq[0]:+.3f}, {nq[1]:+.3f}]" if nq else "n/a"
        L.append(f"  {str(p.get('a')) + ' x ' + str(p.get('b')):<26s} "
                 f"{_ff(p.get('r'), '{:+.3f}'):>7s}  {ns:<18s} {_fp(p.get('p_two_sided')):>8s}")
    dv = c.get("delta_bar_variance") or {}
    if dv:
        L.append(f"  Delta-bar SD observed {_ff((dv.get('sd_observed') or 0) * PP, '{:.2f}')} pp vs "
                 f"{_ff((dv.get('sd_if_contrasts_independent') or 0) * PP, '{:.2f}')} pp if "
                 f"independent; ratio {_ff(dv.get('ratio'), '{:.3f}')}")
        L.append(f"  interpretation: {dv.get('interpretation')}")
    L.extend(f"  - {n}" for n in c.get("notes") or [])
    L.append("  pair interactions (deep.pair_interaction; y11 - y10 - y01 + y00):")
    for pi in pairs:
        av, an = pi.get("averaged") or {}, pi.get("anchored") or {}
        L.append(f"    {pi.get('a')} x {pi.get('b')}: averaged {_fpp(av.get('est'))} pp "
                 f"(se {_fpp(av.get('se'), False)}, p {_fp(av.get('p'))}); anchored "
                 f"{_fpp(an.get('est'))} pp (se {_fpp(an.get('se'), False)}, p {_fp(an.get('p'))})")
    return L


def _rate_str(r: Mapping[str, Any]) -> str:
    p = r.get("pooled")
    return "n/a" if p is None else f"{p * PP:.2f} ({r.get('n_rollouts')})"


def _arm_text(arms: Mapping[str, Any]) -> list[str]:
    L = ["MATCHED-CONTROL ARMS (EXPLORATORY; factorial.single_block_contrasts)"]
    for layer, a in arms.items():
        L += ["", f"  layer '{layer}' -- {ARM_EXPLORATORY}",
              f"  inputs: {a.get('inputs')}; real rows {a.get('n_real_rows')}; "
              f"arm rows {a.get('n_arm_rows')}",
              "  raw success rates, pp (rollouts), pooled over tasks and seeds, same row sets:",
              f"  {'document':<14s} {'empty':>14s} {'real':>14s} {layer:>14s}"]
        for f, r in (a.get("raw_rates") or {}).items():
            L.append(f"  {f:<14s} {_rate_str(r['empty']):>14s} {_rate_str(r['real']):>14s} "
                     f"{_rate_str(r['layer']):>14s}")
        L.append("  contrasts:")
        L.append(f"  {'document':<14s} {'diff pp':>9s} {'se pp':>7s}  {'90% CI pp':<18s} {'n':>4s}")
        for f, e in (a.get("contrasts") or {}).items():
            if e is None:
                L.append(f"  {f:<14s} {'n/a':>9s}")
                continue
            flag = "  (single-task)" if e.get("single_task") else ""
            L.append(f"  {f:<14s} {_fpp(e.get('difference')):>9s} {_fpp(e.get('se'), False):>7s}  "
                     f"{_fci(e.get('ci90')):<18s} {str(e.get('n')):>4s}{flag}")
        L.extend(f"  {cv}" for cv in a.get("caveats") or [])
        L.extend(f"  - {n}" for n in (a.get("notes") or [])[1:])
    return L


def _regime_text(rg: Mapping[str, Any]) -> list[str]:
    L = ["REGIME SENSITIVITY (robustness.regime_sensitivity)",
         f"  {'regime':<6s} {'est pp':>8s} {'se pp':>7s}  {'90% CI pp':<18s} {'tasks':>5s}"]
    for g in ("pre", "post", "all"):
        r = rg.get(g) or {}
        L.append(f"  {g:<6s} {_fpp(r.get('est')):>8s} {_fpp(r.get('se'), False):>7s}  "
                 f"{_fci(r.get('ci90')):<18s} {str(r.get('n_tasks')):>5s}")
    L.append(f"  tasks straddling the change: {rg.get('n_split_tasks')}")
    for fl in rg.get("files") or []:
        L.append(f"  file {fl.get('path')}: {fl.get('n_records')} records, pre {fl.get('n_pre')}, "
                 f"post {fl.get('n_post')}")
    L.append(f"  note: {rg.get('note')}")
    return L


def format_full_text(full: Mapping[str, Any]) -> str:
    L: list[str] = [full["report_text"], SEP]
    L.extend(_dose_text(full.get("dose_response") or {}, full.get("departure_note", "")))
    L.append(SEP)
    L.extend(_corr_text(full.get("contrast_correlations") or {}, full.get("pair_interactions") or []))
    if full.get("probes") is not None:
        L.append(SEP)
        L.extend(format_probes_text(full["probes"]).split("\n"))
    if full.get("arms"):
        L.append(SEP)
        L.extend(_arm_text(full["arms"]))
    if full.get("regime"):
        L.append(SEP)
        L.extend(_regime_text(full["regime"]))
    L += [SEP, "PROVENANCE (every number above was produced by these calls; none typed by hand)"]
    for p in full.get("provenance") or []:
        L.append(f"  {p['block']}: {p['function']}")
        L.append(f"      inputs: {', '.join(p['inputs'])}")
    L.append(SEP)
    return "\n".join(L)


def _parse_arm(spec: str) -> tuple[str, list[str]]:
    if ":" not in spec:
        raise ValueError(f"--arm must be <layer>:<path>[,<path>...], got {spec!r}")
    layer, rest = spec.split(":", 1)
    layer = layer.strip()
    paths = [p.strip() for p in rest.split(",") if p.strip()]
    if not layer or not paths:
        raise ValueError(f"--arm must be <layer>:<path>[,<path>...], got {spec!r}")
    return layer, paths


def _parse_cut(spec: str) -> tuple[str, int]:
    if ":" not in spec:
        raise ValueError(f"--cut must be <path>:<n_records>, got {spec!r}")
    path, n = spec.rsplit(":", 1)
    try:
        return path, int(n)
    except ValueError:
        raise ValueError(f"--cut record count must be an int, got {n!r}") from None


def _parse_probes(spec: str | None) -> list[str] | None:
    if spec is None:
        return None
    names = [p.strip() for p in spec.split(",") if p.strip()]
    if not names:
        raise ValueError(f"--probes must be a comma-separated list of probe names, got {spec!r}")
    return names


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m skcompose.analysis.full_report",
                                 description="Regenerate every reported number.")
    ap.add_argument("--main", action="append", required=True, metavar="JSONL")
    ap.add_argument("--factors", required=True)
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--cells", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--margin", type=float, default=TOST_MARGIN)
    ap.add_argument("--probes", default=None, metavar="A,B,C",
                    help="restrict the behavioural-probe block to these probes (default: all present)")
    ap.add_argument("--arm", action="append", default=[], metavar="LAYER:PATHS")
    ap.add_argument("--cut", action="append", default=[], metavar="PATH:N")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    factors = [f.strip() for f in args.factors.split(",") if f.strip()]
    try:
        arms: dict[str, list[str]] = {}
        for spec in args.arm:
            layer, paths = _parse_arm(spec)
            if layer in arms:
                raise ValueError(f"layer {layer!r} given twice")
            arms[layer] = paths
        cuts: dict[str, int] = {}
        for spec in args.cut:
            p, n = _parse_cut(spec)
            cuts[p] = n
        probe_names = _parse_probes(args.probes)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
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
        full = build_full_report(args.main, factors, expected_tasks=expected_tasks,
                                 expected_cells=cells, expected_seeds=args.seeds,
                                 margin=args.margin, arms=arms or None, cuts=cuts or None,
                                 tasks_path=args.tasks, probe_names=probe_names)
    except RuntimeError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    _emit(format_full_text(full))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(full, fh, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
