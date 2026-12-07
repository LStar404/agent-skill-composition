"""Statistical core (part 1): loading rollouts, design matrices, OLS/logit fits.

CONVENTIONS (every later analysis relies on these):

* Rollouts are logged per (task, condition, seed). A condition is a skill
  subset whose name is a zero-padded bitmask, ``c<bits>``, produced by
  ``design.full_factorial`` as ``f"c{mask:0{n}b}"``. Bit i (value 2**i) is
  ``factors[i]``. In the string that bit is the i-th character counted from the
  RIGHT, so the least significant bit comes last: ``c011`` means factors 0 and
  1 are present and factor 2 is absent.
* Success is modelled as a linear probability model (LPM) on effects-coded
  factor columns: x_i = +1 if the skill is present, -1 if it is absent. Effects
  coding is used so that a main-effect coefficient answers "what does this
  skill add on average?", averaged evenly over the presence and absence of
  every other skill, rather than "what does it add when everything else is
  off" (which is what 0/1 dummy coding would give).
* Main effect: b_i = (mean success when present - mean when absent) / 2, in
  probability points.
* Pairwise effect: b_ij is the deviation from additivity. It is half the
  difference between i's conditional main effect with j present and with j
  absent. The raw 2x2 interaction contrast
  (p11 - p10) - (p01 - p00) equals 4 * b_ij, which is the Möbius term m_ij
  (see ``mobius_coefficients``).
* SIGN: a NEGATIVE pairwise coefficient means interference or submodularity
  (adding the second skill helps less than adding the first). A POSITIVE one
  means synergy.

Inference clusters by task, because rollouts of the same task share its
difficulty and are not independent draws. Treating them as independent would
overstate precision.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

_COND_RE = re.compile(r"^c([01]+)$")
_RIDGE = 1e-8
_PCLIP = 1e-6


def load_rollouts(results_path: str | Path) -> list[dict]:
    """Read a JSONL results file and return every well-formed record, unfiltered.

    Malformed lines are skipped with a warning instead of aborting the run.
    A crashed writer can leave a truncated last line, and that should not
    hide all the completed rollouts before it.
    """
    path = Path(results_path)
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                logger.warning("%s:%d: skipping malformed line (%s)", path, lineno, exc)
                continue
            if not isinstance(rec, dict):
                logger.warning("%s:%d: skipping non-object record", path, lineno)
                continue
            records.append(rec)
    logger.info("loaded %d rollouts from %s", len(records), path)
    return records


def filter_rollouts(rows: list[dict], exclude_errors: bool = True) -> list[dict]:
    """Drop infrastructure failures (``error`` set or ``stopped_reason == "error"``).

    An errored rollout tells us nothing about whether the skills helped the
    agent. Counting it as a failure would bias every condition toward zero by
    an amount that depends on infrastructure flakiness.
    """
    if not exclude_errors:
        return list(rows)
    kept = [r for r in rows if not r.get("error") and r.get("stopped_reason") != "error"]
    dropped = len(rows) - len(kept)
    if dropped:
        logger.info("dropped %d of %d rollouts flagged as errors", dropped, len(rows))
    return kept


@dataclass
class DesignMatrix:
    """Outcome, effects-coded factor columns, and per-row bookkeeping."""

    y: np.ndarray
    X: np.ndarray
    task_index: np.ndarray
    task_ids: list[str]
    factor_names: list[str]
    tokens: np.ndarray
    injected: np.ndarray
    conditions: list[str]


def _parse_condition(name: str, k: int) -> np.ndarray:
    m = _COND_RE.match(name)
    if m is None:
        raise ValueError(f"condition {name!r} does not parse as c[01]+")
    present = np.zeros(k, dtype=bool)
    for i, ch in enumerate(reversed(m.group(1))):
        if ch == "1":
            if i >= k:
                raise ValueError(f"condition {name!r} sets bit {i} but only {k} factors given")
            present[i] = True
    return present


def to_matrix(rows: list[dict], factors: list[str] | None = None) -> DesignMatrix:
    """Build the effects-coded (+1 present / -1 absent) design from rollout rows.

    Bit i of the condition name (counted from the right, as written by
    ``full_factorial``) maps to ``factors[i]``. Duplicate (task_id, condition,
    seed) triples are rejected. A duplicate means a resume re-ran work, and
    the duplicated cells would get extra weight in the fit.
    """
    rows = list(rows)
    if factors is None:
        width = 0
        for r in rows:
            cond = str(r.get("condition", ""))
            m = _COND_RE.match(cond)
            if m is None:
                raise ValueError(f"condition {cond!r} does not parse as c[01]+")
            width = max(width, len(m.group(1)))
        factors = [f"f{i}" for i in range(width)]
    k = len(factors)
    if not rows:
        logger.warning("to_matrix: no rows; returning an empty design")
    seen: set[tuple[str, str, Any]] = set()
    xs: list[np.ndarray] = []
    y: list[float] = []
    tasks: list[str] = []
    tokens: list[int] = []
    injected: list[float] = []
    conds: list[str] = []
    for r in rows:
        cond = str(r.get("condition", ""))
        key = (str(r.get("task_id")), cond, r.get("seed"))
        if key in seen:
            raise ValueError(f"duplicate rollout for (task_id, condition, seed) = {key}")
        seen.add(key)
        xs.append(np.where(_parse_condition(cond, k), 1.0, -1.0))
        y.append(float(r.get("success") or 0.0))
        tasks.append(key[0])
        tokens.append(int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0))
        injected.append(float(r.get("injected_tokens") or 0))
        conds.append(cond)
    task_ids = sorted(set(tasks))
    lookup = {t: i for i, t in enumerate(task_ids)}
    return DesignMatrix(
        y=np.asarray(y, dtype=float),
        X=np.asarray(xs, dtype=float).reshape(len(rows), k),
        task_index=np.asarray([lookup[t] for t in tasks], dtype=int),
        task_ids=task_ids,
        factor_names=list(factors),
        tokens=np.asarray(tokens, dtype=float),
        injected=np.asarray(injected, dtype=float),
        conditions=conds,
    )


def _nan_result(coef: np.ndarray | None, k: int, n: int, names: list[str] | None) -> dict:
    nan = np.full(k, np.nan)
    return {"coef": nan.copy() if coef is None else coef, "se": nan.copy(), "t": nan.copy(),
            "p": nan.copy(), "n": n, "k": k, "names": names}


def fit_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray | None = None,
            task_effects: bool = False, *, names: list[str] | None = None) -> dict:
    """Fit an LPM by least squares, optionally with task fixed effects and task-clustered SEs.

    ``groups`` gives each row's task. When it is supplied, the covariance is a
    CR0 sandwich scaled by G/(G-1)*(n-1)/(n-k), with t(G-1) p-values. Rollouts
    of one task share its difficulty, so the number of tasks, not the number
    of rollouts, is the effective sample size. With ``task_effects`` set, the
    fit adds one dummy per task (dropping the first). That absorbs
    task-difficulty variance, and only the original k coefficients are
    reported.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n}")
    if n < 2:
        logger.warning("fit_ols: n=%d < 2; returning NaN results", n)
        return _nan_result(None, k, n, names)
    g = None if groups is None else np.asarray(groups)
    Xf = X
    if task_effects:
        if g is None:
            logger.warning("fit_ols: task_effects requested without groups; ignoring")
        else:
            levels = np.unique(g)
            if levels.size > 1:
                Xf = np.hstack([X, (g[:, None] == levels[None, 1:]).astype(float)])
    p_full = Xf.shape[1]
    if np.linalg.matrix_rank(Xf) < p_full:
        logger.warning("fit_ols: design is rank-deficient; using pseudo-inverse")
    beta = np.linalg.pinv(Xf) @ y
    coef = beta[:k]
    if np.ptp(y) == 0:
        logger.warning("fit_ols: outcome is constant (all %g); SEs undefined", y[0])
        return _nan_result(coef, k, n, names)
    resid = y - Xf @ beta
    bread = np.linalg.pinv(Xf.T @ Xf)
    dof_resid = n - p_full
    if dof_resid <= 0:
        logger.warning("fit_ols: n=%d <= p=%d; SEs undefined", n, p_full)
        return _nan_result(coef, k, n, names)
    if g is None:
        cov = bread * float(resid @ resid) / dof_resid
        df = dof_resid
    else:
        levels, inv = np.unique(g, return_inverse=True)
        G = levels.size
        if G < 2:
            logger.warning("fit_ols: only %d cluster; clustered SEs undefined", G)
            return _nan_result(coef, k, n, names)
        scores = np.zeros((G, p_full))
        np.add.at(scores, inv, Xf * resid[:, None])
        scale = G / (G - 1) * (n - 1) / dof_resid
        cov = scale * bread @ (scores.T @ scores) @ bread
        df = max(1, G - 1)
    se = np.sqrt(np.clip(np.diag(cov)[:k], 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, coef / se, np.nan)
    p = 2.0 * stats.t.sf(np.abs(t), df)
    return {"coef": coef, "se": se, "t": t, "p": p, "n": n, "k": k, "names": names}


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))


def fit_logit_irls(y: np.ndarray, X: np.ndarray, max_iter: int = 100, tol: float = 1e-8,
                   *, names: list[str] | None = None) -> dict:
    """Logistic regression by IRLS with a 1e-8 ridge, as a robustness check on the LPM.

    LPM coefficients are directly interpretable in probability points, but
    near 0 or 1 an additive model can be misspecified. The logit fit checks
    whether interaction signs survive a model with a bounded link.
    Probabilities are capped at [1e-6, 1-1e-6] so that perfect separation
    yields large but finite coefficients instead of overflow. P-values are
    Wald z-tests and are not clustered.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n}")
    if n < 2 or np.ptp(y) == 0:
        logger.warning("fit_logit_irls: n=%d or constant outcome; returning NaN results", n)
        return {**_nan_result(None, k, n, names), "converged": False}
    beta = np.zeros(k)
    ridge = _RIDGE * np.eye(k)
    converged = False
    for _ in range(max_iter):
        mu = np.clip(_sigmoid(X @ beta), _PCLIP, 1.0 - _PCLIP)
        H = X.T @ (X * (mu * (1.0 - mu))[:, None]) + ridge
        step = np.linalg.pinv(H) @ (X.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    if not converged:
        logger.warning("fit_logit_irls: did not converge in %d iterations", max_iter)
    mu = np.clip(_sigmoid(X @ beta), _PCLIP, 1.0 - _PCLIP)
    H = X.T @ (X * (mu * (1.0 - mu))[:, None]) + ridge
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, beta / se, np.nan)
    p = 2.0 * stats.norm.sf(np.abs(z))
    return {"coef": beta, "se": se, "t": z, "p": p, "n": n, "k": k, "names": names,
            "converged": converged}


def interaction_names(factors: list[str], order: int | None = None) -> list[str]:
    """Column names: intercept, mains in factor order, then 2-way, 3-way, ... products.

    Within each order, terms follow ``itertools.combinations`` over factor
    order and are joined with ':' (e.g. ``"a:b"``). ``order`` defaults to the
    saturated model.
    """
    order = len(factors) if order is None else min(order, len(factors))
    names = ["intercept"]
    for r in range(1, order + 1):
        names.extend(":".join(c) for c in combinations(factors, r))
    return names


def build_columns(X: np.ndarray, factors: list[str], order: int = 2) -> tuple[np.ndarray, list[str]]:
    """Prepend an intercept and append all products of up to ``order`` distinct factors.

    The experiments use order=2 (all pairs), which estimates every pairwise
    synergy or interference while higher-order terms stay pooled into the
    residual.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[1] != len(factors):
        raise ValueError(f"X has {X.shape[1]} columns but {len(factors)} factors given")
    cols = [np.ones(X.shape[0])]
    for r in range(1, min(order, len(factors)) + 1):
        for idx in combinations(range(len(factors)), r):
            cols.append(np.prod(X[:, list(idx)], axis=1))
    return np.column_stack(cols), interaction_names(factors, order)


def mobius_coefficients(coef: np.ndarray, factor_names: list[str]) -> dict[frozenset[str], float]:
    """Convert effects-coded coefficients to Möbius (0/1-coded) set-function terms.

    Substituting x_i = 2 z_i - 1 (z_i in {0,1}) into sum_S b_S prod_{i in S} x_i
    gives
        m_T = 2^{|T|} * sum_{S ⊇ T, S in model} (-1)^{|S|-|T|} b_S.
    So the top-order terms scale by 2^{|T|}. For order=2, m_ij = 4 b_ij (the
    raw 2x2 interaction contrast) and m_i = 2 (b_i - sum_j b_ij), which is
    the gain from adding i alone to the empty set. m_∅ (key ``frozenset()``)
    is the predicted baseline success with no skills. Signs carry over, so
    m_ij < 0 still means interference. ``coef`` must follow
    ``interaction_names`` order, and the model order is inferred from its
    length.
    """
    coef = np.asarray(coef, dtype=float).ravel()
    order = next((r for r in range(len(factor_names) + 1)
                  if len(interaction_names(factor_names, r)) == coef.size), None)
    if order is None:
        raise ValueError(f"{coef.size} coefficients do not match any interaction order "
                         f"for {len(factor_names)} factors")
    terms = [frozenset()] + [frozenset(c) for r in range(1, order + 1)
                             for c in combinations(factor_names, r)]
    b = dict(zip(terms, coef))
    return {T: float(2 ** len(T) * sum((-1) ** (len(S) - len(T)) * bs
                                       for S, bs in b.items() if T <= S))
            for T in terms}
