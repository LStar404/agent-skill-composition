"""Statistical core (part 2): interaction summaries, submodularity, Pareto frontier, power.

Builds on ``stats.py``'s design-matrix and fitting primitives to answer the
three questions the skill-composition study cares about:

1. Do skills interact (synergy/interference), and is that a genuine
   second-order effect or an artifact of the linear-probability scale?
2. Is the *average* pairwise interaction submodular (negative), which is the
   condition under which a greedy skill-selection policy is near-optimal?
3. Given the success/token trade-off, which skill subsets are actually worth
   deploying (the Pareto frontier), and how much data would a follow-up need
   to detect a given interaction size (the power table)?

All reported coefficients are in probability points (pp = probability * 100)
unless stated otherwise (the logit terms stay on the log-odds scale, by
design, as a robustness check — see ``interaction_summary``).
"""

from __future__ import annotations

import logging
import re
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

from .stats import (
    DesignMatrix,
    build_columns,
    fit_logit_irls,
    fit_ols,
    filter_rollouts,
    mobius_coefficients,
    to_matrix,
)

logger = logging.getLogger(__name__)

PP = 100.0  # probability -> probability-points scale factor
_MIN_TASKS = 5


def _nf(x: Any) -> float | None:
    """Convert a value to a finite float, or None if it is NaN/inf/None."""
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return xf if np.isfinite(xf) else None


def _r2(y: np.ndarray, X: np.ndarray) -> float | None:
    """Plain-OLS R^2 (no clustering): used only to compare nested models' fit."""
    try:
        beta = np.linalg.pinv(X) @ y
    except np.linalg.LinAlgError:
        return None
    resid = y - X @ beta
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0:
        return None
    return 1.0 - float(np.sum(resid ** 2)) / ss_tot


def _cluster_bootstrap(dm: DesignMatrix, factors: list[str], pair_names: list[str],
                       n_boot: int, seed: int) -> tuple[list[float] | None, list[float] | None]:
    """Task-level cluster bootstrap for the mean pairwise interaction and tau.

    Resamples whole tasks with replacement (not rows), because rows within a
    task are not independent. Each replicate refits a plain pooled OLS
    (intercept + mains + pairs, no task dummies) on the resampled rows: the
    resampling itself is what injects task-level variability into the CI, so
    a fixed-effect term per replicate would be redundant and often
    rank-deficient under resampling. The point estimates used for
    ``mean_interaction``/``tau`` elsewhere come from the task-fixed-effects
    fit; this bootstrap estimates their sampling variability.
    """
    rng = np.random.default_rng(seed)
    n_tasks = len(dm.task_ids)
    task_rows = [np.where(dm.task_index == i)[0] for i in range(n_tasks)]
    means: list[float] = []
    taus: list[float] = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_tasks, size=n_tasks)
        idx = np.concatenate([task_rows[s] for s in sampled])
        yb = dm.y[idx]
        if np.ptp(yb) == 0:
            continue
        X2b, names_b = build_columns(dm.X[idx], factors, order=2)
        try:
            beta = np.linalg.pinv(X2b) @ yb
        except np.linalg.LinAlgError:
            continue
        pcoefs = np.array([beta[names_b.index(nm)] for nm in pair_names])
        means.append(float(np.mean(pcoefs)) * PP)
        if pcoefs.size > 1:
            taus.append(float(np.std(pcoefs, ddof=1)) * PP)
    if len(means) < 2:
        return None, None
    mean_ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    tau_ci = ([float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))]
              if len(taus) >= 2 else None)
    return mean_ci, tau_ci


def _permutation_test(dm: DesignMatrix, factors: list[str], gain_obs: float,
                      n_perm: int, seed: int) -> float | None:
    """Within-task permutation test for ``interaction_r2_gain``.

    Permutes which condition label (and hence which effects-coded row) each
    rollout within a task received, holding that task's outcome vector
    fixed. This is valid because conditions are randomised within a task, so
    under the null of no genuine pairwise structure the association between
    condition and outcome is exchangeable within each task's rollouts.
    """
    rng = np.random.default_rng(seed)
    n_tasks = len(dm.task_ids)
    task_rows = [np.where(dm.task_index == i)[0] for i in range(n_tasks)]
    count = 0
    for _ in range(n_perm):
        Xp = dm.X.copy()
        for rows_idx in task_rows:
            if len(rows_idx) > 1:
                Xp[rows_idx] = dm.X[rows_idx][rng.permutation(len(rows_idx))]
        X1p, _ = build_columns(Xp, factors, order=1)
        X2p, _ = build_columns(Xp, factors, order=2)
        r2_add = _r2(dm.y, X1p)
        r2_full = _r2(dm.y, X2p)
        if r2_add is None or r2_full is None:
            continue
        if (r2_full - r2_add) >= gain_obs:
            count += 1
    return (1 + count) / (1 + n_perm)


def interaction_summary(rows: list[dict], factors: list[str], n_boot: int = 2000,
                        n_perm: int = 500, seed: int = 0) -> dict:
    """Estimate main effects and pairwise skill interactions, with inference.

    Fits the effects-coded LPM (intercept + mains + pairs) with task-clustered
    SEs and task fixed effects. Each main-effect coefficient is HALF the
    present-vs-absent difference in success (pp), by the effects-coding
    convention in ``stats.py``. Each pairwise coefficient is the deviation
    from additivity; its Möbius transform (4x it, via ``mobius_coefficients``)
    is the raw 2x2 contrast and is reported alongside it. A negative pairwise
    term means interference/submodularity; positive means synergy.

    Never raises on a degenerate pilot: too few tasks (<5) or a constant
    outcome sets ``degenerate=True``, fills ``notes``, and leaves the
    bootstrap/permutation numbers as None rather than fabricating precision
    the data cannot support.
    """
    notes: list[str] = []
    degenerate = False
    try:
        rows = filter_rollouts(rows)
        dm = to_matrix(rows, factors)
    except Exception as exc:  # malformed input rows
        logger.warning("interaction_summary: failed to build design (%s)", exc)
        return {"n": 0, "n_tasks": 0, "n_conditions": 0, "main_effects": {}, "pair_interactions": {},
                "mean_interaction": None, "mean_interaction_ci": None, "tau": None, "tau_ci": None,
                "share_negative_pairs": None, "additivity_r2": None, "interaction_r2_gain": None,
                "permutation_p": None, "logit_pair_interactions": {}, "degenerate": True,
                "notes": [f"failed to build design: {exc}"]}

    n = int(dm.y.size)
    n_tasks = len(dm.task_ids)
    n_conditions = len(set(dm.conditions))

    if n_tasks < _MIN_TASKS:
        degenerate = True
        notes.append(f"only {n_tasks} task(s)/clusters (<{_MIN_TASKS}); "
                     "bootstrap/permutation CIs set to None")
    if n > 0 and np.ptp(dm.y) == 0:
        degenerate = True
        notes.append("outcome is constant across all rollouts; coefficients are undefined")

    X2, names = build_columns(dm.X, factors, order=2)
    X1, _ = build_columns(dm.X, factors, order=1)
    fit2 = fit_ols(dm.y, X2, groups=dm.task_index, task_effects=True, names=names)

    main_effects = {f: {"coef": _nf(fit2["coef"][names.index(f)] * PP),
                        "se": _nf(fit2["se"][names.index(f)] * PP),
                        "p": _nf(fit2["p"][names.index(f)])}
                    for f in factors}

    mobius_raw = mobius_coefficients(fit2["coef"], factors) if np.all(np.isfinite(fit2["coef"])) else {}
    pair_names = [f"{a}:{b}" for a, b in combinations(factors, 2)]
    pair_interactions: dict[str, dict] = {}
    pair_coefs = []
    for (a, b), nm in zip(combinations(factors, 2), pair_names):
        idx = names.index(nm)
        coef = fit2["coef"][idx]
        mob = mobius_raw.get(frozenset({a, b}))
        pair_interactions[nm] = {
            "coef": _nf(coef * PP), "se": _nf(fit2["se"][idx] * PP), "p": _nf(fit2["p"][idx]),
            "mobius": _nf(mob * PP) if mob is not None else None,
        }
        pair_coefs.append(coef)
    pair_coefs = np.asarray(pair_coefs, dtype=float)
    finite = np.isfinite(pair_coefs)

    mean_interaction = float(np.mean(pair_coefs[finite]) * PP) if finite.any() else None
    share_negative_pairs = float(np.mean(pair_coefs[finite] < 0)) if finite.any() else None
    tau = float(np.std(pair_coefs[finite], ddof=1) * PP) if finite.sum() > 1 else None
    if not finite.any():
        notes.append("no finite pairwise coefficients; check design rank/collinearity")

    additivity_r2 = _r2(dm.y, X1)
    full_r2 = _r2(dm.y, X2)
    interaction_r2_gain = (full_r2 - additivity_r2) if (additivity_r2 is not None and full_r2 is not None) else None

    mean_interaction_ci: list[float] | None = None
    tau_ci: list[float] | None = None
    if not degenerate and n_boot > 0:
        mean_interaction_ci, tau_ci = _cluster_bootstrap(dm, factors, pair_names, n_boot, seed)

    permutation_p: float | None = None
    if not degenerate and interaction_r2_gain is not None and n_perm > 0:
        permutation_p = _permutation_test(dm, factors, interaction_r2_gain, n_perm, seed)

    logit_fit = fit_logit_irls(dm.y, X2, names=names)
    logit_pair_interactions = {
        nm: {"coef": _nf(logit_fit["coef"][names.index(nm)]), "se": _nf(logit_fit["se"][names.index(nm)]),
             "p": _nf(logit_fit["p"][names.index(nm)])}
        for nm in pair_names
    }

    return {
        "n": n, "n_tasks": n_tasks, "n_conditions": n_conditions,
        "main_effects": main_effects, "pair_interactions": pair_interactions,
        "mean_interaction": mean_interaction, "mean_interaction_ci": mean_interaction_ci,
        "tau": tau, "tau_ci": tau_ci, "share_negative_pairs": share_negative_pairs,
        "additivity_r2": additivity_r2, "interaction_r2_gain": interaction_r2_gain,
        "permutation_p": permutation_p, "logit_pair_interactions": logit_pair_interactions,
        "degenerate": degenerate, "notes": notes,
    }


def submodularity_test(pair_interactions: dict, mean_ci: list[float] | None = None) -> dict:
    """Test whether the AVERAGE pairwise interaction is submodular (negative).

    Submodularity-in-expectation is the condition under which a greedy
    skill-selection policy (add whichever skill helps most, one at a time) is
    provably close to the optimal subset; this test only speaks to the sign
    of the mean pairwise term, not to whether every individual pair is
    submodular — some pairs can still show synergy even when greedy selection
    is justified on average.

    ``verdict`` is 'submodular' only when the mean Möbius term is negative
    AND a supplied ``mean_ci`` excludes zero; 'supermodular' is the mirror
    case; otherwise 'inconclusive' — including when no CI is supplied, since
    a point estimate alone cannot support a significance claim.
    """
    vals = [v.get("mobius") for v in pair_interactions.values()
            if v.get("mobius") is not None and np.isfinite(v.get("mobius"))]
    n_pairs = len(vals)
    if n_pairs == 0:
        return {"n_pairs": 0, "mean_mobius": None, "frac_negative": None, "verdict": "inconclusive"}
    mean_mobius = float(np.mean(vals))
    frac_negative = float(np.mean([v < 0 for v in vals]))
    ci_excludes_zero = (mean_ci is not None and len(mean_ci) == 2
                        and not (mean_ci[0] <= 0 <= mean_ci[1]))
    if ci_excludes_zero and abs(mean_mobius) > 0:
        verdict = "submodular" if mean_mobius < 0 else "supermodular"
    else:
        verdict = "inconclusive"
    return {"n_pairs": n_pairs, "mean_mobius": mean_mobius, "frac_negative": frac_negative,
            "verdict": verdict}


def _condition_skills(cond: str, factors: list[str]) -> list[str]:
    m = re.match(r"^c([01]+)$", cond)
    if not m:
        return []
    bits = m.group(1)
    return [factors[i] for i, ch in enumerate(reversed(bits)) if i < len(factors) and ch == "1"]


def _wilson(successes: int, n: int, z: float) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    phat = successes / n
    denom = 1.0 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return float(max(0.0, (center - margin) / denom)), float(min(1.0, (center + margin) / denom))


def pareto_frontier(rows: list[dict], factors: list[str]) -> list[dict]:
    """Per-condition success/token trade-off, with the efficient frontier flagged.

    This is the practical output of the study: the answer to "given a token
    budget, which skill subsets are worth deploying?" rather than just "which
    coefficients are statistically significant?". ``on_frontier`` is True iff
    no other condition has success_rate >= this one's AND mean_total_tokens
    <= this one's, with at least one strict inequality (Pareto dominance).
    """
    rows = filter_rollouts(rows)
    z = float(stats.norm.ppf(0.975))
    by_cond: dict[str, list[dict]] = {}
    for r in rows:
        by_cond.setdefault(str(r.get("condition", "")), []).append(r)

    entries: list[dict] = []
    for cond, rs in by_cond.items():
        n = len(rs)
        successes = sum(1 for r in rs if r.get("success"))
        lo, hi = _wilson(successes, n, z)
        tokens = [float(r.get("prompt_tokens") or 0) + float(r.get("completion_tokens") or 0) for r in rs]
        injected = [float(r.get("injected_tokens") or 0) for r in rs]
        entries.append({
            "condition": cond, "skills": _condition_skills(cond, factors), "n": n,
            "injected_tokens": float(np.mean(injected)) if injected else None,
            "success_rate": successes / n if n else None,
            "wilson_lo": lo, "wilson_hi": hi,
            "mean_total_tokens": float(np.mean(tokens)) if tokens else None,
            "on_frontier": False,
        })

    for e in entries:
        if e["success_rate"] is None or e["mean_total_tokens"] is None:
            continue
        dominated = False
        for o in entries:
            if o is e or o["success_rate"] is None or o["mean_total_tokens"] is None:
                continue
            not_worse = (o["success_rate"] >= e["success_rate"]
                         and o["mean_total_tokens"] <= e["mean_total_tokens"])
            strictly_better = (o["success_rate"] > e["success_rate"]
                               or o["mean_total_tokens"] < e["mean_total_tokens"])
            if not_worse and strictly_better:
                dominated = True
                break
        e["on_frontier"] = not dominated

    entries.sort(key=lambda e: (e["injected_tokens"] if e["injected_tokens"] is not None else float("inf"),
                                e["condition"]))
    return entries


def power_table(sigma: float = 0.5) -> list[dict]:
    """Minimum detectable effect (MDE) for the pairwise term at several sample sizes.

    Assumes success is ~Bernoulli with sigma^2 = p(1-p) at its maximum
    (p=0.5, sigma=0.5), the conservative case. ``se_main``/``se_interaction``
    scale as in the effects-coded LPM: a main effect is an average over
    N/2 present and N/2 absent rows (SE ~ 2*sigma/sqrt(N)); a pairwise term
    is a second difference, roughly twice as noisy (~4*sigma/sqrt(N)).
    ``mde_pair_80pct`` uses the usual z_(0.025)+z_(0.20) ~= 2.8 multiplier for
    one comparison; the Bonferroni column corrects for testing all 28 pairs
    of an 8-skill design (alpha/56 two-sided). Blocking rollouts by task (as
    the actual fits do, via task fixed effects/clustering) shrinks every SE
    further, roughly by sqrt(1 - ICC) where ICC is the task intraclass
    correlation of success; that shrinkage is NOT included below.
    """
    z80 = float(stats.norm.ppf(0.80))
    z_bonf = float(stats.norm.ppf(1 - 0.05 / (2 * 28)))
    z_single = float(stats.norm.ppf(1 - 0.05 / 2))
    rows = []
    for n_val in (3200, 6400, 12800, 25600):
        se_main = 2 * sigma / np.sqrt(n_val)
        se_interaction = 4 * sigma / np.sqrt(n_val)
        rows.append({
            "n": n_val, "se_main": float(se_main), "se_interaction": float(se_interaction),
            "mde_pair_80pct": float(se_interaction * (z_single + z80)),
            "mde_pair_80pct_bonferroni_28": float(se_interaction * (z_bonf + z80)),
        })
    return rows


def _stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _fmt(x: float | None, spec: str = ".2f", sign: bool = False) -> str:
    if x is None:
        return "NA"
    return f"{x:{'+' if sign else ''}{spec}}"


def format_summary(summary: dict) -> str:
    """Render a copy-paste-clean text report (pp units) for RESULTS.md."""
    L: list[str] = []
    L.append(f"Interaction summary (n={summary.get('n')} rollouts, "
             f"{summary.get('n_tasks')} tasks, {summary.get('n_conditions')} conditions)")
    if summary.get("degenerate"):
        L.append("DEGENERATE FIT:")
        L.extend(f"  - {note}" for note in summary.get("notes", []))

    L.append("")
    L.append("Main effects (pp = (present-absent)/2, task-clustered SE):")
    for factor, me in (summary.get("main_effects") or {}).items():
        L.append(f"  {factor:<16s} {_fmt(me.get('coef'), sign=True)} pp "
                 f"(se {_fmt(me.get('se'))}, p={_fmt(me.get('p'), '.3f')}) {_stars(me.get('p'))}")

    L.append("")
    L.append("Pairwise interactions (pp; sorted by |mobius|; negative = interference):")
    pairs = summary.get("pair_interactions") or {}
    for name, pv in sorted(pairs.items(), key=lambda kv: -abs(kv[1].get("mobius") or 0.0)):
        L.append(f"  {name:<16s} b={_fmt(pv.get('coef'), sign=True)} pp "
                 f"(se {_fmt(pv.get('se'))}, p={_fmt(pv.get('p'), '.3f')}) {_stars(pv.get('p'))}  "
                 f"mobius={_fmt(pv.get('mobius'), sign=True)} pp")

    L.append("")
    mi_ci = summary.get("mean_interaction_ci")
    mi_ci_s = f"[{_fmt(mi_ci[0], sign=True)}, {_fmt(mi_ci[1], sign=True)}]" if mi_ci else "[NA]"
    tau_ci = summary.get("tau_ci")
    tau_ci_s = f"[{_fmt(tau_ci[0])}, {_fmt(tau_ci[1])}]" if tau_ci else "[NA]"
    sn = summary.get("share_negative_pairs")
    L.append(f"Mean pairwise interaction: {_fmt(summary.get('mean_interaction'), sign=True)} pp, "
             f"95% CI {mi_ci_s} (task-cluster bootstrap)")
    L.append(f"Tau (SD of pairwise interactions): {_fmt(summary.get('tau'))} pp, 95% CI {tau_ci_s}")
    L.append(f"Share of negative (interfering) pairs: {_fmt(sn * 100, '.1f') if sn is not None else 'NA'}%")
    L.append(f"Additivity R^2: {_fmt(summary.get('additivity_r2'), '.3f')}; "
             f"pairwise R^2 gain: {_fmt(summary.get('interaction_r2_gain'), '.3f', sign=True)} "
             f"(permutation p={_fmt(summary.get('permutation_p'), '.3f')})")

    L.append("")
    verdict = submodularity_test(pairs, mean_ci=mi_ci)
    if verdict["mean_mobius"] is None:
        L.append("Submodularity verdict: inconclusive (no pairwise data)")
    else:
        L.append(f"Submodularity verdict: {verdict['verdict']} "
                 f"(mean mobius={_fmt(verdict['mean_mobius'], sign=True)} pp over {verdict['n_pairs']} pairs, "
                 f"{verdict['frac_negative'] * 100:.0f}% negative)")

    logit_pairs = summary.get("logit_pair_interactions") or {}
    if logit_pairs:
        L.append("")
        L.append("Logit robustness check (log-odds scale, pairs):")
        for name, lv in logit_pairs.items():
            L.append(f"  {name:<16s} {_fmt(lv.get('coef'), '.3f', sign=True)} log-odds "
                     f"(p={_fmt(lv.get('p'), '.3f')}) {_stars(lv.get('p'))}")

    return "\n".join(L)
