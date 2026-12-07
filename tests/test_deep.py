"""Tests for the exploratory analyses in ``skcompose.analysis.deep``.

Synthetic complete 2^k grids, 3 seeds per cell, with antithetic seed noise so
every cell mean is exact; the binary null grid is the exception (the
per-document binomial ratio is only defined for 0/1 outcomes).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from skcompose.analysis import factorial
from skcompose.analysis.deep import contrast_correlations, dose_response, pair_interaction
from skcompose.analysis.factorial import _cond_name

F3 = ["doc_a", "doc_b", "doc_c"]
TOL = 1e-9


def _beta_for(beta, t: int) -> float:
    """A beta is either a constant or a per-task sequence."""
    if isinstance(beta, (int, float)):
        return float(beta)
    return float(beta[t])


def _grid(betas, n_tasks, *, k=None, noise=0.01, rng_seed=0, interaction=None):
    """Complete 2^k grid whose cell means are exact.

    cell mean = base_t + sum_j betas[j] * (bit_j ? +1 : -1) / 2
                + sum_{S in interaction} coef_S * prod_{j in S} bit_j

    ``betas[j]`` may be a float or a length-``n_tasks`` sequence. The three
    seeds carry offsets (e1, e2, -(e1 + e2)) * noise, which sum to zero, so the
    seed mean of every cell is the cell mean exactly.
    """
    k = len(betas) if k is None else k
    assert len(betas) == k
    interaction = interaction or {}
    rng = np.random.default_rng(rng_seed)
    rows = []
    for t in range(n_tasks):
        base = 0.3 + 0.4 * t / max(1, n_tasks - 1)
        for mask in range(2 ** k):
            bits = [(mask >> j) & 1 for j in range(k)]
            mean = base + sum(_beta_for(betas[j], t) * (1.0 if bits[j] else -1.0) / 2.0
                              for j in range(k))
            for idx, coef in interaction.items():
                if all(bits[j] for j in idx):
                    mean += coef
            e1, e2 = rng.normal(size=2)
            offsets = (e1 * noise, e2 * noise, -(e1 + e2) * noise)
            for s, off in enumerate(offsets):
                rows.append({"task_id": f"t{t:02d}", "condition": _cond_name(mask, k),
                             "seed": s, "success": mean + off})
    return rows


def _binary_null(n_tasks, k=3, n_seeds=3, rng_seed=0):
    """Binary outcomes with a task-specific success rate and NO document effect."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for t in range(n_tasks):
        p = rng.uniform(0.3, 0.7)
        for mask in range(2 ** k):
            for s in range(n_seeds):
                rows.append({"task_id": f"t{t:02d}", "condition": _cond_name(mask, k),
                             "seed": s, "success": float(rng.random() < p)})
    return rows


def _pair(res, a, b):
    for e in res["pairs"]:
        if {e["a"], e["b"]} == {a, b}:
            return e
    raise AssertionError(f"pair {a} x {b} not found")


def test_dose_response_additive_grid_is_linear():
    rows = _grid([0.06, 0.06, 0.06], 6)
    res = dose_response(rows, F3)
    assert res["n_tasks"] == 6
    assert res["quadratic"]["est"] == pytest.approx(0.0, abs=TOL)
    assert res["all_on_minus_none"]["est"] == pytest.approx(res["additive_prediction"]["est"], abs=TOL)
    assert res["all_on_minus_none"]["est"] == pytest.approx(0.18, abs=TOL)
    means = [res["by_k"][j]["mean"] for j in range(len(F3) + 1)]
    assert all(b > a for a, b in zip(means, means[1:]))
    pooled = factorial.factorial_contrast(rows, F3)["est"]
    assert res["linear"]["est"] == pytest.approx(pooled, abs=TOL)
    assert res["linear"]["est"] == pytest.approx(0.06, abs=TOL)
    assert res["departure_from_additivity"]["est"] == pytest.approx(0.0, abs=TOL)


def test_dose_response_pair_interaction_is_convex():
    # A planted 0/1 pair synergy bends the dose curve upward. Note the algebraic
    # identity: for ANY two-way term, all-on minus none equals k * Delta-bar.
    gamma = 0.12
    rows = _grid([0.03, 0.03, 0.03], 6, interaction={(0, 1): gamma})
    res = dose_response(rows, F3)
    assert res["quadratic"]["est"] > 0
    assert res["all_on_minus_none"]["est"] == pytest.approx(res["additive_prediction"]["est"], abs=TOL)


def test_dose_response_three_way_synergy_exceeds_additive_prediction():
    gamma = 0.12
    rows = _grid([0.03, 0.03, 0.03], 6, interaction={(0, 1): 0.05, (0, 1, 2): gamma})
    res = dose_response(rows, F3)
    assert res["quadratic"]["est"] > 0
    assert res["all_on_minus_none"]["est"] > res["additive_prediction"]["est"]
    # endpoint = 3*0.03 + 0.05 + gamma; prediction = 3*0.03 + 0.05 + 0.75*gamma
    assert res["departure_from_additivity"]["est"] == pytest.approx(0.25 * gamma, abs=TOL)


def test_contrast_correlations_opposing_effects():
    n = 8
    half = n // 2
    a_eff = [0.10] * half + [-0.10] * half
    b_eff = [-x for x in a_eff]
    c_eff = [0.05 if t % 2 == 0 else -0.05 for t in range(n)]
    rows = _grid([a_eff, b_eff, c_eff], n)
    res = contrast_correlations(rows, F3, n_boot=100, seed=0)
    assert res["n_tasks"] == n
    ab = _pair(res, "doc_a", "doc_b")
    assert ab["r"] < -0.9
    assert ab["p_two_sided"] < 0.05
    for other in (_pair(res, "doc_a", "doc_c"), _pair(res, "doc_b", "doc_c")):
        assert other["p_two_sided"] is None or other["p_two_sided"] >= 0.05
    for f, eff in zip(F3, (a_eff, b_eff, c_eff)):
        assert res["per_document"][f]["mean"] == pytest.approx(float(np.mean(eff)), abs=TOL)
    assert res["delta_bar_variance"]["ratio"] < 1


def test_contrast_correlations_pure_null():
    # rng_seed=1: every observed |r| is far from the null tails (smallest p ~ 0.6),
    # so the check does not hinge on bootstrap draw order.
    rows = _binary_null(40, rng_seed=1)
    res = contrast_correlations(rows, F3, n_boot=100, seed=0)
    for f in F3:
        ratio = res["per_document"][f]["ratio"]
        assert ratio is not None
        assert 0.5 <= ratio <= 2.0
    for e in res["pairs"]:
        assert e["p_two_sided"] is not None
        assert e["p_two_sided"] >= 0.05


def test_contrast_correlations_zero_effect_continuous_grid_has_zero_means():
    rows = _grid([0.0, 0.0, 0.0], 6)
    res = contrast_correlations(rows, F3, n_boot=100)
    for f in F3:
        assert res["per_document"][f]["mean"] == pytest.approx(0.0, abs=TOL)
        assert res["per_document"][f]["ratio"] is None  # not binary


@pytest.mark.parametrize("k", [3, 4])
def test_pair_interaction_recovers_planted_value(k):
    gamma = 0.08
    factors = [f"doc_{i}" for i in range(k)]
    rows = _grid([0.0] * k, 5, interaction={(0, 1): gamma})
    res = pair_interaction(rows, factors, factors[0], factors[1])
    assert res["anchored"]["est"] == pytest.approx(gamma, abs=TOL)
    assert res["averaged"]["est"] == pytest.approx(gamma, abs=TOL)
    assert res["est"] == pytest.approx(gamma, abs=TOL)
    assert res["averaged"]["n_configurations"] == 2 ** (k - 2)
    other = pair_interaction(rows, factors, factors[0], factors[2])
    assert other["averaged"]["est"] == pytest.approx(0.0, abs=TOL)


def _drop_one_cell(rows):
    target = (rows[0]["task_id"], _cond_name(5, 3))
    out = [r for r in rows if (r["task_id"], r["condition"]) != target]
    assert len(out) == len(rows) - 3
    return out


def test_missing_cell_refuses_everywhere():
    rows = _drop_one_cell(_grid([0.06, 0.06, 0.06], 6))
    results = [
        dose_response(rows, F3),
        contrast_correlations(rows, F3, n_boot=100),
        pair_interaction(rows, F3, "doc_a", "doc_b"),
    ]
    for res in results:
        assert res["est"] is None
        assert res["notes"]
        assert len(res["notes"]) >= 2  # exploratory banner + the refusal reason


def test_pair_interaction_unknown_factor_refuses():
    rows = _grid([0.06, 0.06, 0.06], 6)
    res = pair_interaction(rows, F3, "doc_a", "doc_zzz")
    assert res["est"] is None
    assert res["anchored"]["est"] is None and res["averaged"]["est"] is None
    assert any("doc_zzz" in n for n in res["notes"])


def test_contrast_correlations_zero_boot_refuses():
    rows = _grid([0.06, 0.06, 0.06], 6)
    res = contrast_correlations(rows, F3, n_boot=0)
    assert res["est"] is None
    assert res["pairs"] == []
    assert any("n_boot" in n for n in res["notes"])


def test_contrast_correlations_deterministic_in_seed():
    rows = _binary_null(12, rng_seed=1)
    r1 = contrast_correlations(rows, F3, n_boot=100, seed=7)
    r2 = contrast_correlations(rows, F3, n_boot=100, seed=7)
    r3 = contrast_correlations(rows, F3, n_boot=100, seed=8)
    p1 = [e["p_two_sided"] for e in r1["pairs"]]
    p2 = [e["p_two_sided"] for e in r2["pairs"]]
    p3 = [e["p_two_sided"] for e in r3["pairs"]]
    assert all(p is not None for p in p1)
    assert p1 == p2
    assert p1 != p3
    assert [e["r"] for e in r1["pairs"]] == [e["r"] for e in r3["pairs"]]
    assert r1["est"] == r3["est"]
    assert not any(math.isnan(p) for p in p1)
