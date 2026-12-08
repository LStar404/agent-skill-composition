"""Corner-cell displacement study for 2^k factorial ablations with tasks as blocks.

PURPOSE: quantify how much one noisy all-off (corner) cell can produce a
coherent-looking but spurious pattern of main effects, interactions and
dose-curve curvature in a task-blocked 2^k factorial, and show that a
corner-free estimator avoids it.

WHERE THIS COMES FROM
---------------------
In this project the no-document (all-off) cell was measured five times
independently and came out at 4.05 %, 5.33 %, 6.67 %, 8.72 % and 13.33 %.
The low first value (3/74) alone produced a significant all-on-versus-none
contrast (+8.00 pp, p = 0.031), a saturating dose curve (negative quadratic
term) and a positive "departure from additivity". A pre-registered
replication with fresh seeds gave -5.33 pp. All of these patterns came from a
single displaced cell.

THE IDENTITY
------------
Code each factor as +/-1. The corner cell has sign (-1)^|S| in every effect
contrast S. So adding delta to the corner cell moves
  * every regression coefficient of order |S| by  delta (-1)^|S| / 2^k
    (1/16 at k = 4), and
  * every effect on the difference scale (mean(present) - mean(absent),
    difference of differences, ...) by  delta (-1)^|S| / 2^(k-1)
    (1/8 at k = 4; this is the scale of per-skill contrasts and of the
    Appendix B pooled contrast).
The all-on-minus-none contrast moves by -delta. The quadratic-in-dose
coefficient moves in the same direction as delta. The departure from
additivity moves by -delta (1 - k / 2^(k-1)), which is -delta/2 at k = 4.
So a corner that comes out too LOW (delta < 0) gives: main effects up,
two-way interactions down, three-way up, a negative quadratic (a saturating
curve) and a positive departure. That is the signature seen in the real data.

ESTIMATORS (the same as the real analysis)
------------------------------------------
Each statistic is a linear contrast of the per-task cell means. It is formed
inside each task, averaged over tasks, and given a Student t interval with
n_tasks - 1 degrees of freedom, as in ``factorial.py``. ``mean_main`` uses
``factorial.factorial_weights`` exactly. ``corner_free`` fits a linear
probability model with an intercept, all main effects and all two-way terms
on the 2^k - 1 non-corner cells. It returns the average marginal effect,
averaged over the other factors' configurations and over factors. Its weight
on the corner cell is exactly zero.

Pure numpy/scipy. Deterministic given ``seed``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from typing import Any, Sequence

import numpy as np
from scipy import stats

from .factorial import factorial_weights

PP = 100.0
CORNER_MEASUREMENTS_PCT = (4.05, 5.33, 6.67, 8.72, 13.33)
ORIGINAL_ALL_VS_NONE_PP = 8.00
ORIGINAL_P_VALUE = 0.031
REPLICATION_ALL_VS_NONE_PP = -5.33
OBSERVED_CORNER = (3, 74)
POOLED_CORNER = (13, 149)
DEFAULT_DELTAS = (-0.05, -0.03, -0.01, 0.0, 0.0126, 0.0467, 0.0928)
STAT_LABELS = {
    "mean_main": "mean main effect (Appendix B)",
    "mean_two_way": "mean two-way interaction",
    "mean_three_way": "mean three-way interaction",
    "all_vs_none": "all-on minus none",
    "quadratic": "quadratic-in-dose coefficient",
    "departure": "departure from additivity",
    "corner_free": "corner-free LPM (main + 2-way)",
}
_CHUNK = 4000
_TOL = 1e-12


def _check_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an int, got {k!r}")
    k = int(k)
    if k < 3 or k > 12:
        raise ValueError(f"k must be in [3, 12] (corner-free model needs k >= 3), got {k}")
    return k


def _check_pos_int(name: str, v: Any, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {v!r}")
    return int(v)


def _bits(k: int) -> np.ndarray:
    """(2^k, k) 0/1 matrix; bit j of cell mask m (counted from the right) = factor j."""
    m = np.arange(2 ** k)
    return ((m[:, None] >> np.arange(k)[None, :]) & 1).astype(float)


def _popcounts(k: int) -> np.ndarray:
    return _bits(k).sum(axis=1)


def _coef_weights(k: int, r: int) -> np.ndarray:
    """Rows: +/-1-coded regression-coefficient weights for every S with |S| = r (sum / 2^k)."""
    s = 2.0 * _bits(k) - 1.0
    rows = [np.prod(s[:, list(S)], axis=1) if S else np.ones(2 ** k)
            for S in combinations(range(k), r)]
    return np.array(rows) / 2 ** k


def _effect_weights(k: int, r: int) -> np.ndarray:
    """Difference-scale effect weights (2 x coefficient), e.g. mean(present) - mean(absent)."""
    if r < 1:
        raise ValueError("effects are defined for order >= 1")
    return 2.0 * _coef_weights(k, r)


def _corner_free_weights(k: int) -> np.ndarray:
    """Average marginal effect from a 0/1 LPM (intercept + mains + 2-way) fitted without the corner."""
    B = _bits(k)
    pairs = list(combinations(range(k), 2))
    X = np.column_stack([np.ones(2 ** k)] + [B[:, j] for j in range(k)]
                        + [B[:, j] * B[:, l] for j, l in pairs])
    g = np.concatenate([[0.0], np.full(k, 1.0 / k), np.full(len(pairs), 1.0 / k)])
    Xn = X[1:]
    if np.linalg.matrix_rank(Xn) < X.shape[1]:
        raise ValueError(f"corner-free model not identified at k={k}")
    w = np.zeros(2 ** k)
    w[1:] = g @ np.linalg.pinv(Xn)
    return w


def contrast_weights(k: int = 4) -> dict[str, np.ndarray]:
    """Cell weights (length 2^k, cell index = condition mask) for every statistic studied."""
    k = _check_k(k)
    n = 2 ** k
    fw = factorial_weights(k)
    mean_main = np.array([fw[m] for m in range(n)], dtype=float)
    mains = _effect_weights(k, 1)
    if not np.allclose(mean_main, mains.mean(axis=0), atol=1e-14):
        raise AssertionError("Appendix B weights differ from the mean of per-skill main contrasts")
    avn = np.zeros(n)
    avn[-1], avn[0] = 1.0, -1.0
    z = _popcounts(k) - k / 2.0
    q = z * z - k / 4.0
    quad = q / float(q @ q)
    return {
        "mean_main": mean_main,
        "mean_two_way": _effect_weights(k, 2).mean(axis=0),
        "mean_three_way": _effect_weights(k, 3).mean(axis=0),
        "all_vs_none": avn,
        "quadratic": quad,
        "departure": avn - mains.sum(axis=0),
        "corner_free": _corner_free_weights(k),
    }


def _theory_shift(k: int, delta: float, w: dict[str, np.ndarray]) -> dict[str, Any]:
    e = delta / 2 ** (k - 1)
    return {
        "main_effects": [-e] * k,
        "mean_main": -e,
        "mean_two_way": e,
        "mean_three_way": -e,
        "all_vs_none": -delta,
        "quadratic": delta * float(w["quadratic"][0]),
        "departure": -delta * (1.0 - k / 2 ** (k - 1)),
        "corner_free": 0.0,
        "coef_by_order": [delta * (-1) ** r / 2 ** k for r in range(k + 1)],
    }


def _excludes_zero(est: np.ndarray, se: np.ndarray, q: float) -> np.ndarray:
    return (np.abs(est) - q * se) > _TOL


def _summ(est: np.ndarray, se: np.ndarray, q90: float, q95: float) -> dict[str, float]:
    ex90 = _excludes_zero(est, se, q90)
    ex95 = _excludes_zero(est, se, q95)
    n = est.size
    f90 = float(ex90.mean())
    f95 = float(ex95.mean())
    return {
        "true": 0.0,
        "mean": float(est.mean()),
        "sd": float(est.std(ddof=1)),
        "coverage90": float(1.0 - f90),
        "coverage95": float(1.0 - f95),
        "fpr90": f90,
        "fpr95": f95,
        "mc_se_fpr90": float(math.sqrt(f90 * (1 - f90) / n)),
        "frac_negative": float((est < -_TOL).mean()),
        "frac_positive": float((est > _TOL).mean()),
    }


def _slope_corr(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    xc = x - x.mean()
    yc = y - y.mean()
    vx = float(xc @ xc)
    vy = float(yc @ yc)
    if vx <= 0.0:
        return None, None
    cov = float(xc @ yc)
    slope = cov / vx
    corr = cov / math.sqrt(vx * vy) if vy > 0.0 else None
    return float(slope), (None if corr is None else float(corr))


def simulate_corner(k: int = 4, p: float = 0.08, n_cells_seeds: int = 3, n_tasks: int = 25,
                    n_sims: int = 20000, seed: int = 0) -> dict:
    """True-null 2^k design: every (task, cell) ~ Binomial(n_cells_seeds, p)/n_cells_seeds.

    For each simulation every statistic is estimated as the mean over tasks of
    the per-task contrast, with a t(n_tasks - 1) interval. Returned per
    statistic: mean, SD, 90 %/95 % coverage and false-positive rate. The
    ``coupling`` block reports, across simulations, how the corner cell's
    error carries into each statistic's error. ``slope`` is cov/var, whose
    theory value is the statistic's corner weight (-1/8 for the mean main
    effect at k=4, -1 for all-on minus none); ``corr`` is Pearson, whose
    theory value is weight/||weights||.
    """
    k = _check_k(k)
    n_cells_seeds = _check_pos_int("n_cells_seeds", n_cells_seeds, 1)
    n_tasks = _check_pos_int("n_tasks", n_tasks, 3)
    n_sims = _check_pos_int("n_sims", n_sims, 2)
    if not (0.0 <= float(p) <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    p = float(p)
    cw = contrast_weights(k)
    names = list(cw)
    W = np.stack([cw[s] for s in names])
    df = n_tasks - 1
    q90 = float(stats.t.ppf(0.95, df))
    q95 = float(stats.t.ppf(0.975, df))
    rng = np.random.default_rng(seed)
    est = np.empty((n_sims, len(names)))
    se = np.empty((n_sims, len(names)))
    e0 = np.empty(n_sims)
    sq = math.sqrt(n_tasks)
    for start in range(0, n_sims, _CHUNK):
        m = min(_CHUNK, n_sims - start)
        y = rng.binomial(n_cells_seeds, p, size=(m, n_tasks, 2 ** k)).astype(float) / n_cells_seeds
        D = y @ W.T
        est[start:start + m] = D.mean(axis=1)
        se[start:start + m] = D.std(axis=1, ddof=1) / sq
        e0[start:start + m] = y[:, :, 0].mean(axis=1) - p
    statistics = {s: _summ(est[:, i], se[:, i], q90, q95) for i, s in enumerate(names)}
    coupling: dict[str, dict] = {}
    for i, s in enumerate(names):
        slope, corr = _slope_corr(e0, est[:, i])
        w0 = float(W[i, 0])
        nrm = float(np.linalg.norm(W[i]))
        coupling[s] = {"slope": slope, "slope_theory": w0, "corr": corr,
                       "corr_theory": (w0 / nrm) if nrm > 0 else 0.0}
    return {
        "config": {"k": k, "p": p, "n_cells_seeds": n_cells_seeds, "n_tasks": n_tasks,
                   "n_sims": n_sims, "seed": int(seed), "df": df, "t90": q90, "t95": q95},
        "statistics": statistics,
        "coupling": coupling,
        "corner_error_sd": float(e0.std(ddof=1)),
        "slope_corner_mean_main": coupling["mean_main"]["slope"],
        "slope_corner_all_vs_none": coupling["all_vs_none"]["slope"],
        "theory": {"slope_corner_mean_main": float(cw["mean_main"][0]),
                   "slope_corner_all_vs_none": float(cw["all_vs_none"][0])},
    }


def _estimates(Y: np.ndarray, k: int, cw: dict[str, np.ndarray]) -> dict[str, Any]:
    ybar = Y.mean(axis=0)
    out: dict[str, Any] = {"main_effects": [float(v) for v in _effect_weights(k, 1) @ ybar]}
    for s, w in cw.items():
        out[s] = float(np.mean(Y @ w))
    out["coef_by_order"] = [float((_coef_weights(k, r) @ ybar).mean()) for r in range(k + 1)]
    return out


def corner_shift_table(k: int = 4, deltas: Sequence[float] = DEFAULT_DELTAS, n_tasks: int = 25,
                       seeds: int = 3, seed: int = 0) -> list[dict]:
    """Add each delta to the corner of a fixed planted null matrix and re-estimate everything.

    The planted per-task cell means have task difficulty and every true effect
    is exactly zero. Each row gives the estimates, ``shift`` (estimate minus
    its delta = 0 value) and ``theory_shift`` (the closed form above).
    """
    k = _check_k(k)
    n_tasks = _check_pos_int("n_tasks", n_tasks, 1)
    seeds = _check_pos_int("seeds", seeds, 1)
    cw = contrast_weights(k)
    rng = np.random.default_rng(seed)
    base = rng.binomial(seeds, 0.25, size=n_tasks).astype(float) / seeds
    Y0 = np.repeat(base[:, None], 2 ** k, axis=1)
    ref = _estimates(Y0, k, cw)
    rows: list[dict] = []
    for d in deltas:
        d = float(d)
        Y = Y0.copy()
        Y[:, 0] += d
        e = _estimates(Y, k, cw)
        shift: dict[str, Any] = {}
        for key, v in e.items():
            if isinstance(v, list):
                shift[key] = [float(a - b) for a, b in zip(v, ref[key])]
            else:
                shift[key] = float(v - ref[key])
        row = {"delta": d, **e, "shift": shift, "theory_shift": _theory_shift(k, d, cw)}
        rows.append(row)
    return rows


def power_vs_corner(k: int = 4, p_rest: float = POOLED_CORNER[0] / POOLED_CORNER[1],
                    observed: tuple[int, int] = OBSERVED_CORNER,
                    pooled: tuple[int, int] = POOLED_CORNER,
                    prior: tuple[float, float] = (0.5, 0.5), n_tasks: int = 25, seeds: int = 3,
                    n_sims: int = 20000, seed: int = 0,
                    observed_contrast: float = 0.08) -> dict:
    """Rejection rate of the all-on-versus-none contrast when only the corner differs.

    The all-on cell's true rate is ``p_rest``, so the skills do nothing. In
    each simulation the corner's true rate is drawn from the Beta posterior
    of either the real first measurement (3/74) or the pooled data (13/149),
    so any rejection is inherited from the corner alone.
    """
    k = _check_k(k)
    n_tasks = _check_pos_int("n_tasks", n_tasks, 3)
    seeds = _check_pos_int("seeds", seeds, 1)
    n_sims = _check_pos_int("n_sims", n_sims, 2)
    if not (0.0 <= float(p_rest) <= 1.0):
        raise ValueError("p_rest must be in [0, 1]")
    df = n_tasks - 1
    q90 = float(stats.t.ppf(0.95, df))
    q95 = float(stats.t.ppf(0.975, df))
    sq = math.sqrt(n_tasks)

    def scenario(xn: tuple[int, int]) -> dict:
        x, n = int(xn[0]), int(xn[1])
        if not (0 <= x <= n and n > 0):
            raise ValueError(f"invalid corner counts {xn!r}")
        a = float(prior[0]) + x
        b = float(prior[1]) + n - x
        rng_all = np.random.default_rng([int(seed), 0])
        rng_c = np.random.default_rng([int(seed), 1])
        est = np.empty(n_sims)
        se = np.empty(n_sims)
        pc_all = np.empty(n_sims)
        for start in range(0, n_sims, _CHUNK):
            m = min(_CHUNK, n_sims - start)
            pc = rng_c.beta(a, b, size=m)
            c0 = rng_c.binomial(seeds, pc[:, None], size=(m, n_tasks))
            c1 = rng_all.binomial(seeds, float(p_rest), size=(m, n_tasks))
            D = (c1 - c0).astype(float) / seeds
            est[start:start + m] = D.mean(axis=1)
            se[start:start + m] = D.std(axis=1, ddof=1) / sq
            pc_all[start:start + m] = pc
        ex90 = _excludes_zero(est, se, q90)
        ex95 = _excludes_zero(est, se, q95)
        return {"successes": x, "trials": n, "posterior_mean": a / (a + b),
                "mean_corner_p": float(pc_all.mean()), "mean_contrast": float(est.mean()),
                "sd_contrast": float(est.std(ddof=1)), "fpr90": float(ex90.mean()),
                "fpr95": float(ex95.mean()),
                "frac_positive_sig95": float((ex95 & (est > 0)).mean()),
                "frac_ge_observed": float((est >= float(observed_contrast) - _TOL).mean())}

    obs = scenario(observed)
    poo = scenario(pooled)
    return {
        "config": {"k": k, "p_rest": float(p_rest), "prior": [float(prior[0]), float(prior[1])],
                   "n_tasks": n_tasks, "seeds": seeds, "n_sims": n_sims, "seed": int(seed),
                   "observed_contrast": float(observed_contrast),
                   "real_p_value": ORIGINAL_P_VALUE},
        "observed_corner": obs,
        "pooled_corner": poo,
        "fpr90_difference": obs["fpr90"] - poo["fpr90"],
        "fpr95_difference": obs["fpr95"] - poo["fpr95"],
        "fpr95_ratio": (obs["fpr95"] / poo["fpr95"]) if poo["fpr95"] > 0 else None,
    }


def _f(x: float | None, scale: float = PP, fmt: str = "+.3f") -> str:
    return "NA" if x is None else format(x * scale, fmt)


def format_simulation(res: dict) -> str:
    c = res["config"]
    L = [f"TRUE-NULL SIMULATION  k={c['k']} p={c['p']} seeds/cell={c['n_cells_seeds']} "
         f"tasks={c['n_tasks']} sims={c['n_sims']} (t_{c['df']})",
         f"  {'statistic':<34s} {'mean pp':>8s} {'sd pp':>7s} {'cov90':>6s} {'fpr90':>6s} {'fpr95':>6s}"]
    for s, v in res["statistics"].items():
        L.append(f"  {STAT_LABELS.get(s, s):<34s} {_f(v['mean']):>8s} {_f(v['sd'], fmt='.3f'):>7s} "
                 f"{v['coverage90']:6.3f} {v['fpr90']:6.3f} {v['fpr95']:6.3f}")
    q = res["statistics"]["quadratic"]
    L.append(f"  quadratic sign: {q['frac_negative']:.3f} negative / {q['frac_positive']:.3f} positive")
    L.append("  corner-error coupling (slope = cov/var; corr = Pearson):")
    for s in ("mean_main", "all_vs_none", "corner_free"):
        v = res["coupling"][s]
        L.append(f"    {s:<12s} slope {_f(v['slope'], 1, '+.4f')} (theory {v['slope_theory']:+.4f})  "
                 f"corr {_f(v['corr'], 1, '+.4f')} (theory {v['corr_theory']:+.4f})")
    return "\n".join(L)


def format_shift_table(rows: list[dict], k: int) -> str:
    L = [f"CORNER SHIFT TABLE (planted null, k={k}; values in pp; order-|S| effects move by "
         f"delta(-1)^|S|/{2 ** (k - 1)}, coefficients by /{2 ** k})",
         f"  {'delta':>7s} {'main':>7s} {'2-way':>7s} {'3-way':>7s} {'all-none':>8s} "
         f"{'quad':>7s} {'depart':>7s} {'c-free':>7s}"]
    for r in rows:
        s = r["shift"]
        L.append(f"  {_f(r['delta'], fmt='+.2f'):>7s} {_f(s['mean_main']):>7s} "
                 f"{_f(s['mean_two_way']):>7s} {_f(s['mean_three_way']):>7s} "
                 f"{_f(s['all_vs_none']):>8s} {_f(s['quadratic']):>7s} "
                 f"{_f(s['departure']):>7s} {_f(s['corner_free']):>7s}")
    return "\n".join(L)


def format_power(res: dict) -> str:
    c = res["config"]
    L = [f"INHERITED SIGNIFICANCE (all-on vs none; all-on true p={c['p_rest']:.4f}, "
         f"tasks={c['n_tasks']}, sims={c['n_sims']}; real p={c['real_p_value']})",
         f"  {'corner':<10s} {'post.mean':>9s} {'mean pp':>8s} {'fpr90':>6s} {'fpr95':>6s} "
         f"{'sig+95':>6s} {'>=+8pp':>6s}"]
    for name in ("observed_corner", "pooled_corner"):
        v = res[name]
        L.append(f"  {str(v['successes']) + '/' + str(v['trials']):<10s} {v['posterior_mean']:9.4f} "
                 f"{_f(v['mean_contrast']):>8s} {v['fpr90']:6.3f} {v['fpr95']:6.3f} "
                 f"{v['frac_positive_sig95']:6.3f} {v['frac_ge_observed']:6.3f}")
    L.append(f"  difference fpr95 = {res['fpr95_difference']:+.3f}")
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m skcompose.analysis.corner",
                                 description="Corner-cell displacement study for 2^k factorials.")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--p", type=float, default=0.08)
    ap.add_argument("--tasks", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    sim = simulate_corner(k=a.k, p=a.p, n_cells_seeds=a.seeds, n_tasks=a.tasks,
                          n_sims=a.sims, seed=a.seed)
    table = corner_shift_table(k=a.k, n_tasks=a.tasks, seeds=a.seeds, seed=a.seed)
    power = power_vs_corner(k=a.k, n_tasks=a.tasks, seeds=a.seeds, n_sims=a.sims, seed=a.seed)
    print(format_simulation(sim))
    print()
    print(format_shift_table(table, a.k))
    print()
    print(format_power(power))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"simulation": sim, "shift_table": table, "power": power}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
