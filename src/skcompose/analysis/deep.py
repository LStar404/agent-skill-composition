"""Deeper, EXPLORATORY analyses of the 2^k factorial (not confirmatory).

These functions sit beside ``factorial.py`` and use the same data path:
``_prepare_factorial`` builds the per-task cell means ``ybar[t][mask]`` (bit i
counted from the RIGHT = ``factors[i]``), and ``_t_summary`` gives the
task-level Student-t summary. Every inferential quantity is formed WITHIN TASK
and then averaged over tasks with a t(n-1) reference, so task difficulty and
shard offsets cancel exactly, as in the primary estimator. Seeds only reduce
noise inside a cell; they are never independent observations, with one
exception: the Wilson intervals in ``dose_response`` are descriptive only, and
the notes say so.

Every function returns a dict with a ``notes`` list. It REFUSES (``est=None``
plus notes) rather than guessing when the data cannot support a number: fewer
than 3 tasks, a missing cell, duplicate keys, unparseable rows, or bad factor
names. Nothing here should be reported as a confirmatory result. The single
confirmatory claim is ``factorial.factorial_contrast``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Sequence

import numpy as np
from scipy import stats

from .factorial import (
    MIN_TASKS,
    _cell_table,
    _cond_name,
    _factorial_parser,
    _popcount,
    _prepare_factorial,
    _t_summary,
    factorial_weights,
)

logger = logging.getLogger(__name__)

Z95 = float(stats.norm.ppf(0.975))
EXPLORATORY_NOTE = ("EXPLORATORY analysis (not pre-registered as confirmatory); intervals are not "
                    "corrected for multiplicity and must not be reported as confirmatory evidence")


def _blank_t() -> dict[str, Any]:
    return {"est": None, "se": None, "df": None, "ci90": None, "ci95": None,
            "t": None, "p": None, "n_tasks": 0, "per_task": {}}


def _t_test(values: Sequence[float], tasks: Sequence[str], notes: list[str], label: str) -> dict[str, Any]:
    """``_t_summary`` plus a two-sided t(n-1) test of zero and the per-task values."""
    vals = [float(v) for v in values]
    s = _t_summary(vals)
    if s["se"] > 0:
        t = s["est"] / s["se"]
        p: float | None = float(2.0 * stats.t.sf(abs(t), s["df"]))
        tval: float | None = float(t)
    else:
        tval, p = None, None
        notes.append(f"{label}: zero variance across tasks; t statistic and p are undefined")
    s.update(t=tval, p=p, n_tasks=len(vals), per_task=dict(zip(tasks, vals)))
    return s


def _factors_ok(factors: Sequence[str], notes: list[str]) -> bool:
    if len(factors) < 1:
        notes.append("no factors given; refusing")
        return False
    if len(set(factors)) != len(factors):
        notes.append(f"duplicate factor names {list(factors)}; refusing")
        return False
    return True


def _raw_cells(rows: Sequence[dict], factors: Sequence[str], outcome: str
               ) -> dict[str, dict[int, np.ndarray]]:
    """Raw per-cell outcomes, using the same filtering as ``_prepare_factorial``."""
    cells, _, _, _ = _cell_table(rows, _factorial_parser(len(factors)), outcome)
    return {t: {m: np.asarray(v, dtype=float) for m, v in d.items()} for t, d in cells.items()}


def _is_binary(raw: dict[str, dict[int, np.ndarray]]) -> bool:
    return all(np.all((a == 0.0) | (a == 1.0)) for d in raw.values() for a in d.values())


def _wilson(x: float, n: int, z: float = Z95) -> list[float] | None:
    if n <= 0:
        return None
    p = x / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z / den * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _matrix(ybar: dict[str, dict[int, float]], k: int) -> tuple[list[str], np.ndarray]:
    tasks = sorted(ybar)
    return tasks, np.array([[ybar[t][m] for m in range(2 ** k)] for t in tasks], dtype=float)


def _doc_weights(k: int) -> np.ndarray:
    """(2^k, k) matrix of per-document main-contrast weights ``+-1/2^(k-1)``."""
    half = 2 ** (k - 1)
    return np.array([[(1.0 if (m >> j) & 1 else -1.0) / half for j in range(k)]
                     for m in range(2 ** k)], dtype=float)


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    sx, sy = float(x.std()), float(y.std())
    if sx < 1e-12 or sy < 1e-12:
        return None
    r = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    return float(min(1.0, max(-1.0, r)))


def _batch_corr(db: np.ndarray) -> np.ndarray:
    """Correlation matrices for each bootstrap replicate; ``db`` has shape (B, n_tasks, k)."""
    dc = db - db.mean(axis=1, keepdims=True)
    cov = np.einsum("bti,btj->bij", dc, dc)
    sd = np.sqrt(np.einsum("bii->bi", cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov / (sd[:, :, None] * sd[:, None, :])
    small = sd < 1e-12
    r[small[:, :, None] | small[:, None, :]] = np.nan
    r[~np.isfinite(r)] = np.nan
    return np.clip(r, -1.0, 1.0)


def _boot_cell_means(raw: dict[str, dict[int, np.ndarray]], tasks: Sequence[str], k: int,
                     n_boot: int, rng: np.random.Generator, *, null: bool) -> np.ndarray:
    """Bootstrap cell means, shape (n_boot, n_tasks, 2^k). Each cell keeps its seed count."""
    nc = 2 ** k
    out = np.empty((n_boot, len(tasks), nc), dtype=float)
    for i, t in enumerate(tasks):
        pool = np.concatenate([raw[t][m] for m in range(nc)]) if null else None
        for m in range(nc):
            src = pool if null else raw[t][m]
            s = raw[t][m].size
            idx = rng.integers(0, src.size, size=(n_boot, s))
            out[:, i, m] = src[idx].mean(axis=1)
    return out


def dose_response(rows: Sequence[dict], factors: Sequence[str], outcome: str = "success") -> dict:
    """Success as a function of HOW MANY documents are on (k_c = popcount of the cell).

    Rationale: the pooled estimate Delta-bar is exactly the within-task OLS
    slope of cell mean on k_c, so whether the dose response is linear
    (additive in count) can be tested with the same data.
    """
    factors = list(factors)
    k = len(factors)
    res: dict[str, Any] = {
        "analysis": "dose_response", "exploratory": True, "factors": factors, "outcome": outcome,
        "est": None, "n_tasks": 0, "n_rollouts": 0, "by_k": {},
        "linear": _blank_t(), "quadratic": _blank_t(), "all_on_minus_none": _blank_t(),
        "additive_prediction": {"est": None, "ci90": None, "ci95": None, "k_max": k, "delta_bar": None},
        "departure_from_additivity": _blank_t(), "notes": [EXPLORATORY_NOTE],
    }
    notes: list[str] = res["notes"]
    if not _factors_ok(factors, notes):
        return res
    ybar, prep_notes, n_used = _prepare_factorial(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        logger.warning("dose_response refused: %s", "; ".join(notes))
        return res
    raw = _raw_cells(rows, factors, outcome)
    tasks, Y = _matrix(ybar, k)
    res["n_tasks"] = len(tasks)
    nc = 2 ** k
    kvec = np.array([_popcount(m) for m in range(nc)], dtype=float)
    binary = _is_binary(raw)
    if not binary:
        notes.append(f"{outcome!r} is not binary; Wilson intervals omitted")

    for j in range(k + 1):
        ms = [m for m in range(nc) if _popcount(m) == j]
        vals = np.concatenate([raw[t][m] for t in tasks for m in ms])
        res["by_k"][j] = {
            "mean": float(Y[:, ms].mean()), "n_cells": len(ms), "n_task_cells": len(ms) * len(tasks),
            "n_rollouts": int(vals.size), "n_successes": float(vals.sum()) if binary else None,
            "wilson95": _wilson(float(vals.sum()), int(vals.size)) if binary else None,
            "cells": [_cond_name(m, k) for m in ms],
        }
    notes.append("by_k Wilson intervals pool rollouts and ignore task clustering (descriptive only)")

    dev = kvec - k / 2.0
    slope = Y @ dev / float(dev @ dev)
    fw = factorial_weights(k)
    w = np.array([fw[m] for m in range(nc)], dtype=float)
    D = Y @ w
    if not np.allclose(slope, D, atol=1e-12):
        notes.append("internal check failed: OLS slope on k_c != factorial contrast; refusing")
        return res
    res["linear"] = _t_test(slope, tasks, notes, "linear")
    res["linear"]["sum_dev_squares"] = float(dev @ dev)

    if k >= 2:
        q = dev ** 2 - float(np.mean(dev ** 2))
        qq = float(q @ q)
        if qq <= 1e-15:
            notes.append("quadratic: sum q_c^2 = 0; curvature not identified")
        else:
            res["quadratic"] = _t_test(Y @ q / qq, tasks, notes, "quadratic")
            res["quadratic"]["sum_q_squares"] = qq
            res["est"] = res["quadratic"]["est"]
    else:
        notes.append("quadratic: k < 2, so k_c takes two values and curvature is not identified")

    full, empty = nc - 1, 0
    endpoint = Y[:, full] - Y[:, empty]
    res["all_on_minus_none"] = _t_test(endpoint, tasks, notes, "all_on_minus_none")
    res["all_on_minus_none"]["cells"] = [_cond_name(full, k), _cond_name(empty, k)]

    sd = _t_summary(D)
    res["additive_prediction"] = {
        "est": k * sd["est"], "ci90": [k * c for c in sd["ci90"]], "ci95": [k * c for c in sd["ci95"]],
        "k_max": k, "delta_bar": sd["est"], "delta_bar_se": sd["se"], "df": sd["df"],
    }
    res["departure_from_additivity"] = _t_test(endpoint - k * D, tasks, notes, "departure_from_additivity")
    if k == 1:
        notes.append("k = 1: the all-on/none difference IS the slope; departure is identically 0")
    return res


def contrast_correlations(rows: Sequence[dict], factors: Sequence[str], outcome: str = "success",
                          n_boot: int = 500, seed: int = 0) -> dict:
    """Across-task correlation of the per-document main contrasts.

    Rationale: the k main-effect contrasts are mutually orthogonal, and under
    the null of no effect each task's per-document contrasts come only from
    seed noise, so they are uncorrelated across tasks and a near-zero r is
    EXPECTED. A large |r| means either task-specific opposing effects or
    outcome variance concentrated in particular cells -- both interaction
    signals. Negatively correlated (cancelling) contrasts make Delta-bar MORE
    precise than independence predicts.
    """
    factors = list(factors)
    k = len(factors)
    res: dict[str, Any] = {
        "analysis": "contrast_correlations", "exploratory": True, "factors": factors, "outcome": outcome,
        "est": None, "n_tasks": 0, "n_rollouts": 0, "n_boot": n_boot, "seed": seed,
        "null_method": "within-task cell exchangeability: each cell redrawn (s draws, with replacement) "
                       "from the task's outcomes pooled over all cells",
        "per_document": {}, "correlation_matrix": None, "pairs": [], "delta_bar_variance": None,
        "notes": [EXPLORATORY_NOTE],
    }
    notes: list[str] = res["notes"]
    if not _factors_ok(factors, notes):
        return res
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        notes.append(f"n_boot must be a positive int (got {n_boot!r}); refusing")
        return res
    ybar, prep_notes, n_used = _prepare_factorial(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        logger.warning("contrast_correlations refused: %s", "; ".join(notes))
        return res
    raw = _raw_cells(rows, factors, outcome)
    tasks, Y = _matrix(ybar, k)
    n = len(tasks)
    res["n_tasks"] = n
    nc = 2 ** k
    W = _doc_weights(k)
    D = Y @ W
    binary = _is_binary(raw)
    if not binary:
        notes.append(f"{outcome!r} is not binary; binomial SD expectations are not meaningful")

    pbar_t = np.array([float(np.concatenate([raw[t][m] for m in range(nc)]).mean()) for t in tasks])
    s_tc = np.array([[raw[t][m].size for m in range(nc)] for t in tasks], dtype=float)
    p_glob = float(np.concatenate([raw[t][m] for t in tasks for m in range(nc)]).mean())
    for j, f in enumerate(factors):
        w2 = W[:, j] ** 2
        var_t = (pbar_t * (1 - pbar_t))[:, None] * w2[None, :] / s_tc
        exp_sd = float(math.sqrt(float(var_t.sum(axis=1).mean())))
        exp_sd_glob = float(math.sqrt(float((p_glob * (1 - p_glob) * w2[None, :] / s_tc).sum(axis=1).mean())))
        s = _t_summary(D[:, j])
        sd_obs = float(np.std(D[:, j], ddof=1))
        res["per_document"][f] = {
            "mean": s["est"], "se": s["se"], "df": s["df"], "ci90": s["ci90"], "ci95": s["ci95"],
            "sd_across_tasks": sd_obs,
            "expected_sd_binomial": exp_sd if binary else None,
            "expected_sd_binomial_pooled_p": exp_sd_glob if binary else None,
            "ratio": (sd_obs / exp_sd) if (binary and exp_sd > 0) else None,
            "per_task": dict(zip(tasks, D[:, j].tolist())),
        }
        if binary and exp_sd <= 0:
            notes.append(f"{f}: every task is at floor or ceiling; expected binomial SD is 0, ratio undefined")

    delta_t = D.mean(axis=1)
    sd_delta = float(np.std(delta_t, ddof=1))
    sd_indep = float(math.sqrt(float(np.var(D, axis=0, ddof=1).sum()))) / k
    res["delta_bar_variance"] = {
        "sd_observed": sd_delta, "sd_if_contrasts_independent": sd_indep,
        "ratio": (sd_delta / sd_indep) if sd_indep > 0 else None,
        "interpretation": "ratio < 1: contrasts cancel within task, so Delta-bar is more precise than "
                          "independence predicts; ratio > 1: contrasts co-move",
    }

    if k < 2:
        notes.append("k < 2: no document pairs; correlations not computed")
        return res

    mat: list[list[float | None]] = [[None] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            mat[i][j] = 1.0 if (i == j and float(D[:, i].std()) > 1e-12) else (
                None if i == j else _corr(D[:, i], D[:, j]))
    res["correlation_matrix"] = {"factors": factors, "r": mat}

    rng_null = np.random.default_rng(seed)
    rng_ci = np.random.default_rng([seed, 1])
    r_null = _batch_corr(_boot_cell_means(raw, tasks, k, n_boot, rng_null, null=True) @ W)
    r_ci = _batch_corr(_boot_cell_means(raw, tasks, k, n_boot, rng_ci, null=False) @ W)

    defined: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            r_obs = mat[i][j]
            nul = r_null[:, i, j]
            nul = nul[np.isfinite(nul)]
            cib = r_ci[:, i, j]
            cib = cib[np.isfinite(cib)]
            entry: dict[str, Any] = {
                "a": factors[i], "b": factors[j], "r": r_obs, "p_two_sided": None,
                "n_boot_valid": int(nul.size),
                "null_q025_q975": [float(np.quantile(nul, 0.025)), float(np.quantile(nul, 0.975))]
                if nul.size else None,
                "ci95_bootstrap": [float(np.quantile(cib, 0.025)), float(np.quantile(cib, 0.975))]
                if cib.size else None,
            }
            if r_obs is None:
                notes.append(f"{factors[i]} x {factors[j]}: a contrast has zero variance across tasks; r undefined")
            else:
                defined.append(r_obs)
                if nul.size:
                    exceed = int(np.sum(np.abs(nul) >= abs(r_obs) - 1e-12))
                    entry["p_two_sided"] = (1 + exceed) / (1 + int(nul.size))
                else:
                    notes.append(f"{factors[i]} x {factors[j]}: every null replicate undefined; p not computed")
                if nul.size < n_boot:
                    notes.append(f"{factors[i]} x {factors[j]}: {n_boot - nul.size} null replicate(s) "
                                 "had undefined r and were dropped")
            res["pairs"].append(entry)
    if defined:
        res["est"] = float(np.mean(defined))
    return res


def pair_interaction(rows: Sequence[dict], factors: Sequence[str], a: str, b: str,
                     outcome: str = "success") -> dict:
    """Two-way a x b interaction: (effect of a with b on) - (effect of a with b off).

    Convention: the full difference of differences ``y11 - y10 - y01 + y00``.
    ``anchored`` puts every other document OFF (4 cells, noisier); ``averaged``
    averages over all configurations of the other documents (all cells).
    """
    factors = list(factors)
    k = len(factors)
    res: dict[str, Any] = {
        "analysis": "pair_interaction", "exploratory": True, "factors": factors, "a": a, "b": b,
        "outcome": outcome, "est": None, "n_tasks": 0, "n_rollouts": 0,
        "anchored": _blank_t(), "averaged": _blank_t(),
        "notes": [EXPLORATORY_NOTE + f"; one of {k * (k - 1) // 2} possible pairs"],
    }
    notes: list[str] = res["notes"]
    if not _factors_ok(factors, notes):
        return res
    if k < 2:
        notes.append("k < 2: no pair to examine; refusing")
        return res
    if a not in factors or b not in factors:
        notes.append(f"factor(s) not in design: {[x for x in (a, b) if x not in factors]}; refusing")
        return res
    if a == b:
        notes.append("a and b are the same factor; refusing")
        return res
    ybar, prep_notes, n_used = _prepare_factorial(rows, factors, outcome)
    notes.extend(prep_notes)
    res["n_rollouts"] = n_used
    if ybar is None:
        logger.warning("pair_interaction refused: %s", "; ".join(notes))
        return res
    tasks, Y = _matrix(ybar, k)
    res["n_tasks"] = len(tasks)
    ia, ib = factors.index(a), factors.index(b)
    ba, bb = 1 << ia, 1 << ib

    m00, m10, m01, m11 = 0, ba, bb, ba | bb
    anch = Y[:, m11] - Y[:, m10] - Y[:, m01] + Y[:, m00]
    res["anchored"] = _t_test(anch, tasks, notes, "anchored")
    res["anchored"]["cells"] = {"11": _cond_name(m11, k), "10": _cond_name(m10, k),
                                "01": _cond_name(m01, k), "00": _cond_name(m00, k)}

    scale = 2 ** (k - 2)
    w = np.array([(1.0 if bool(m & ba) == bool(m & bb) else -1.0) / scale for m in range(2 ** k)])
    if abs(float(w.sum())) > 1e-12:
        notes.append("internal check failed: interaction weights do not sum to 0; refusing")
        return res
    avg = Y @ w
    res["averaged"] = _t_test(avg, tasks, notes, "averaged")
    res["averaged"]["n_configurations"] = scale
    res["averaged"]["weight_sum_squares"] = float(w @ w)
    res["est"] = res["averaged"]["est"]
    return res
