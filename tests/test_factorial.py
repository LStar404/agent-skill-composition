"""Tests for the pre-registered Appendix B factorial estimator.

The planted-effect tests use fractional ``success`` values equal to the cell
probability on every seed, so cell means are exact and the estimator must
recover the planted effect to floating-point precision.
"""

from __future__ import annotations

import json
import math

import numpy as np

from skcompose.analysis.factorial import (
    factorial_contrast,
    format_report,
    load_run,
    per_skill_contrasts,
    primary_analysis,
    single_block_contrasts,
    validate_grid,
)

FACTORS3 = ["alpha", "beta", "gamma"]


def _cond(mask: int, k: int) -> str:
    return f"c{mask:0{k}b}"


def _pop(m: int) -> int:
    return bin(m).count("1")


def _grid(prob, n_tasks: int = 6, seeds: int = 3, k: int = 3) -> list[dict]:
    rows = []
    for ti in range(n_tasks):
        for m in range(2 ** k):
            p = prob(ti, m)
            for s in range(seeds):
                rows.append({"task_id": f"task{ti}", "condition": _cond(m, k), "seed": s, "success": p})
    return rows


def _planted(delta: float, k: int = 3):
    def prob(ti: int, m: int) -> float:
        return 0.40 + 0.03 * ti + delta * (_pop(m) - k / 2)
    return prob


def _noisy(delta: float, sd: float = 0.01, seed: int = 0, k: int = 3, n_tasks: int = 6):
    noise = np.random.default_rng(seed).normal(0.0, sd, size=(n_tasks, 2 ** k))

    def prob(ti: int, m: int) -> float:
        return 0.5 + delta * (_pop(m) - k / 2) + float(noise[ti, m])
    return prob


def test_planted_effect_recovered_exactly():
    res = factorial_contrast(_grid(_planted(0.10)), FACTORS3)
    assert res["est"] is not None
    assert abs(res["est"] - 0.10) < 1e-9
    assert res["n_tasks"] == 6
    assert res["n_rollouts"] == 6 * 8 * 3
    assert all(abs(d - 0.10) < 1e-9 for d in res["per_task_D"].values())
    assert abs(res["weight_sum"]) < 1e-12


def test_weight_sum_squares_recorded():
    res = factorial_contrast(_grid(_planted(0.10)), FACTORS3)
    # applied weights 4(k_c - k/2)/(k 2^k): sum of squares 4/(k 2^k) = 1/6 at k=3
    assert math.isclose(res["weight_sum_squares"], 4.0 / (3 * 2 ** 3), rel_tol=1e-12)
    assert any("DEVIATION" in n for n in res["notes"])


def test_four_factors_match_literal_appendix_b():
    k = 4
    factors = ["a", "b", "c", "d"]
    res = factorial_contrast(_grid(_planted(0.10, k=k), k=k), factors)
    assert math.isclose(res["weight_sum_squares"], 1.0 / 2 ** k, rel_tol=1e-12)
    for m in range(2 ** k):
        assert math.isclose(res["weights"][_cond(m, k)], (_pop(m) - 2) / 2 ** k, abs_tol=1e-15)
    assert abs(res["est"] - 0.10) < 1e-9
    assert not any("DEVIATION" in n for n in res["notes"])


def test_missing_cell_refuses():
    rows = [r for r in _grid(_planted(0.10))
            if not (r["task_id"] == "task0" and r["condition"] == "c101")]
    res = factorial_contrast(rows, FACTORS3)
    assert res["est"] is None
    assert res["notes"]
    assert any("task0" in n and "c101" in n for n in res["notes"])


def test_too_few_tasks_refuses():
    res = factorial_contrast(_grid(_planted(0.10), n_tasks=2), FACTORS3)
    assert res["est"] is None
    assert res["notes"]


def test_validate_grid_complete_and_missing():
    rows = _grid(_planted(0.10))
    v = validate_grid(rows, expected_cells=8, expected_seeds=3)
    assert v["complete"] is True
    assert (v["n_rows"], v["n_tasks"], v["n_cells"], v["n_seeds"]) == (144, 6, 8, 3)
    assert v["missing"] == [] and v["duplicates"] == []
    v2 = validate_grid(rows[1:], expected_cells=8, expected_seeds=3)
    assert v2["complete"] is False
    assert v2["missing"] == [{"task_id": "task0", "condition": "c000", "seed": 0}]
    v3 = validate_grid(rows, 8, 3, expected_tasks=[f"task{i}" for i in range(7)])
    assert v3["complete"] is False
    assert any(m["task_id"] == "task6" for m in v3["missing"])


def test_duplicates_reported_not_deduped():
    rows = _grid(_planted(0.10))
    rows.append(dict(rows[0]))
    v = validate_grid(rows, expected_cells=8, expected_seeds=3)
    assert v["complete"] is False
    assert len(v["duplicates"]) == 1
    d = v["duplicates"][0]
    assert (d["task_id"], d["condition"], d["seed"], d["count"]) == ("task0", "c000", 0, 2)
    assert v["n_rows"] == 145
    res = factorial_contrast(rows, FACTORS3)
    assert res["est"] is None
    assert any("duplicate" in n for n in res["notes"])


def test_tost_equivalence_null_effect():
    res = factorial_contrast(_grid(_noisy(0.0)), FACTORS3)
    assert res["est"] is not None
    assert res["se"] > 0
    t = res["tost"]
    assert t["margin"] == 0.05
    assert t["equivalent"] is True
    assert t["p_lower"] < 0.05 and t["p_upper"] < 0.05
    assert -0.05 < res["ci90"][0] and res["ci90"][1] < 0.05


def test_tost_not_equivalent_with_10pp_effect():
    res = factorial_contrast(_grid(_noisy(0.10)), FACTORS3)
    assert abs(res["est"] - 0.10) < 0.02
    assert res["tost"]["equivalent"] is False
    assert res["ci95"][0] < res["ci90"][0] <= res["est"] <= res["ci90"][1] < res["ci95"][1]


def test_per_skill_contrasts_and_pooled_mean():
    deltas = [0.10, 0.0, -0.04]

    def prob(ti: int, m: int) -> float:
        return 0.45 + 0.02 * ti + sum(d for j, d in enumerate(deltas) if (m >> j) & 1)

    rows = _grid(prob)
    ps = per_skill_contrasts(rows, FACTORS3)
    assert ps["exploratory"] is True
    assert math.isclose(ps["weight_sum_squares"], 0.5, rel_tol=1e-12)
    for f, d in zip(FACTORS3, deltas):
        assert abs(ps["factors"][f]["est"] - d) < 1e-9
    pooled = factorial_contrast(rows, FACTORS3)
    assert abs(pooled["est"] - float(np.mean(deltas))) < 1e-9


def _ablation_rows(offsets: dict[str, float], n_tasks: int = 4, seeds: int = 3) -> list[dict]:
    rows = []
    for ti in range(n_tasks):
        base = 0.30 + 0.05 * ti
        for cond, lift in (("c_empty", 0.0), ("c_alpha", 0.10), ("c_beta", 0.20)):
            p = base + lift - offsets.get(cond, 0.0)
            for s in range(seeds):
                rows.append({"task_id": f"task{ti}", "condition": cond, "seed": s, "success": p})
    return rows


def test_single_block_within_task_difference():
    real = _ablation_rows({})
    control = _ablation_rows({"c_alpha": 0.07, "c_beta": 0.03})
    out = single_block_contrasts(real, control, "placebo")
    assert set(out) == {"alpha", "beta"}
    assert abs(out["alpha"]["diff"] - 0.07) < 1e-9
    assert abs(out["beta"]["diff"] - 0.03) < 1e-9
    assert out["alpha"]["n_tasks"] == 4
    assert all(abs(v - 0.07) < 1e-9 for v in out["alpha"]["per_task_diff"].values())


def test_single_block_refuses_on_task_mismatch():
    real = _ablation_rows({})
    control = [r for r in _ablation_rows({"c_alpha": 0.07}) if r["task_id"] != "task3"]
    out = single_block_contrasts(real, control, "inverted")
    assert out["alpha"]["diff"] is None
    assert out["alpha"]["notes"]


def test_load_run_two_shards_and_duplicate_sources(tmp_path):
    rows = _grid(_planted(0.10), n_tasks=3)
    a = [r for r in rows if r["task_id"] != "task2"]
    b = [r for r in rows if r["task_id"] == "task2"] + [a[0]]
    pa, pb = tmp_path / "s0.jsonl", tmp_path / "s1.jsonl"
    pa.write_text("\n".join(json.dumps(r) for r in a) + "\n{truncated", encoding="utf-8")
    pb.write_text("\n".join(json.dumps(r) for r in b) + "\n", encoding="utf-8")
    loaded = load_run([pa, pb])
    assert len(loaded) == len(a) + len(b)
    v = validate_grid(loaded, 8, 3)
    assert len(v["duplicates"]) == 1
    assert v["duplicates"][0]["sources"] == sorted([str(pa), str(pb)])


def test_format_report_names_estimator():
    rep = format_report(primary_analysis(_grid(_noisy(0.10)), FACTORS3))
    assert "Appendix B factorial contrast, weights (k_c-2)/2^k, task-level t interval" in rep
    assert "NOT a per-rollout regression" in rep
    assert "pp" in rep and "NOT EQUIVALENT" in rep
    assert "EXPLORATORY" in rep
    bad = [r for r in _grid(_planted(0.10)) if r["condition"] != "c000"]
    assert "NOT ESTIMATED" in format_report(factorial_contrast(bad, FACTORS3))
