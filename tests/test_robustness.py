import json

import numpy as np
import pytest

from skcompose.analysis.factorial import _cond_name, factorial_contrast
from skcompose.analysis.robustness import (
    heterogeneity_test,
    pairwise_contrast,
    regime_sensitivity,
)

F3 = ["a", "b", "c"]
F4 = ["a", "b", "c", "d"]


def _grid_rows(betas, n_tasks, *, noise=0.01, rng_seed=0, antithetic=True):
    """Complete 2^k grid, 3 seeds/cell, cell mean = base_t + sum_j beta_j s_jc / 2 + noise_tc."""
    k = len(betas)
    rng = np.random.default_rng(rng_seed)
    if antithetic:
        assert n_tasks % 2 == 0
        base = rng.normal(0.0, noise, size=(n_tasks // 2, 2 ** k)) if noise else \
            np.zeros((n_tasks // 2, 2 ** k))
        nz = np.vstack([base, -base])
    else:
        nz = rng.normal(0.0, noise, size=(n_tasks, 2 ** k)) if noise else np.zeros((n_tasks, 2 ** k))
    rows = []
    for t in range(n_tasks):
        b0 = 0.4 + 0.02 * t
        for m in range(2 ** k):
            mu = b0 + sum(bj * (1.0 if (m >> j) & 1 else -1.0) / 2.0 for j, bj in enumerate(betas))
            mu += float(nz[t, m])
            for s, off in enumerate((-0.01, 0.0, 0.01)):
                rows.append({"task_id": f"t{t}", "condition": _cond_name(m, k), "seed": s,
                             "success": mu + off})
    return rows


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_identical_effects_large_p():
    rows = _grid_rows([0.05, 0.05, 0.05], 6)
    h = heterogeneity_test(rows, F3)
    assert h["p"] is not None
    assert h["p"] > 0.5
    assert h["df1"] == 2 and h["df2"] == 4 and h["n_tasks"] == 6
    for f in F3:
        assert abs(h["per_skill_mean"][f] - 0.05) < 1e-9
        assert h["per_skill_se"][f] > 0
    assert len(h["corr"]) == 3 and len(h["corr"][0]) == 3


def test_heterogeneous_effects_significant():
    betas = [0.10, 0.0, -0.04]
    rows = _grid_rows(betas, 6)
    h = heterogeneity_test(rows, F3)
    assert h["p"] is not None and h["p"] < 0.05
    for f, b in zip(F3, betas):
        assert abs(h["per_skill_mean"][f] - b) < 1e-9
    pc = pairwise_contrast(rows, F3, "a", "c")
    assert abs(pc["est"] - 0.14) < 1e-9
    assert pc["selected_post_hoc"] is True
    assert pc["p"] is not None and pc["p"] < 0.05
    assert pc["ci95"][0] < 0.14 < pc["ci95"][1]
    assert pc["n_tasks"] == 6 and pc["df"] == 5


def test_pairwise_rejects_bad_factors():
    rows = _grid_rows([0.1, 0.0, 0.0], 6)
    with pytest.raises(ValueError):
        pairwise_contrast(rows, F3, "a", "a")
    with pytest.raises(ValueError):
        pairwise_contrast(rows, F3, "a", "zz")


def test_cancelling_effects_null_pool_but_heterogeneous():
    betas = [0.08, 0.04, -0.04, -0.08]
    rows = _grid_rows(betas, 8)
    pooled = factorial_contrast(rows, F4)
    assert pooled["est"] is not None
    assert abs(pooled["est"]) < 1e-9
    h = heterogeneity_test(rows, F4)
    assert h["p"] is not None and h["p"] < 0.05
    assert h["df1"] == 3 and h["df2"] == 5
    for f, b in zip(F4, betas):
        assert abs(h["per_skill_mean"][f] - b) < 1e-9


def test_regime_whole_tasks_disjoint(tmp_path):
    rows = _grid_rows([0.05, 0.0, -0.02], 6, antithetic=False, rng_seed=1)
    path = _write(tmp_path / "results.jsonl", rows)
    per_task = 8 * 3
    out = regime_sensitivity([path], F3, {path: 3 * per_task})
    assert out["n_split_tasks"] == 0 and out["split_tasks"] == []
    pre, post, allr = out["pre"], out["post"], out["all"]
    assert set(pre["tasks"]) == {"t0", "t1", "t2"}
    assert set(post["tasks"]) == {"t3", "t4", "t5"}
    assert set(pre["tasks"]).isdisjoint(post["tasks"])
    for g in (pre, post, allr):
        assert g["est"] is not None
        assert g["df"] == g["n_tasks"] - 1
        assert set(g) >= {"n_tasks", "est", "se", "ci90", "ci95", "df"}
    assert allr["n_tasks"] == 6
    ref = factorial_contrast(rows, F3)
    assert abs(allr["est"] - ref["est"]) < 1e-12
    pre_ref = factorial_contrast([r for r in rows if r["task_id"] in {"t0", "t1", "t2"}], F3)
    assert abs(pre["est"] - pre_ref["est"]) < 1e-12
    assert "append order" in out["note"]


def test_regime_split_task_excluded(tmp_path):
    rows = _grid_rows([0.05, 0.0, -0.02], 7, antithetic=False, rng_seed=2)
    path = _write(tmp_path / "results.jsonl", rows)
    per_task = 8 * 3
    cut = 3 * per_task + per_task // 2
    out = regime_sensitivity([path], F3, {path: cut})
    assert out["n_split_tasks"] == 1 and out["split_tasks"] == ["t3"]
    assert "t3" not in out["pre"]["tasks"] and "t3" not in out["post"]["tasks"]
    assert "t3" in out["pre"]["excluded_incomplete_tasks"]
    assert "t3" in out["post"]["excluded_incomplete_tasks"]
    assert set(out["pre"]["tasks"]) == {"t0", "t1", "t2"}
    assert set(out["post"]["tasks"]) == {"t4", "t5", "t6"}
    assert out["pre"]["est"] is not None and out["post"]["est"] is not None
    assert "t3" in out["all"]["tasks"] and out["all"]["n_tasks"] == 7


def test_regime_missing_cut_raises(tmp_path):
    rows = _grid_rows([0.0, 0.0, 0.0], 6)
    path = _write(tmp_path / "results.jsonl", rows)
    with pytest.raises(ValueError):
        regime_sensitivity([path], F3, {})
    with pytest.raises(ValueError):
        regime_sensitivity([path], F3, {path: len(rows) + 1})


def test_regime_too_few_tasks_refused(tmp_path):
    rows = _grid_rows([0.05, 0.0, -0.02], 6, antithetic=False, rng_seed=3)
    path = _write(tmp_path / "results.jsonl", rows)
    out = regime_sensitivity([path], F3, {path: 2 * 8 * 3})
    assert out["pre"]["est"] is None
    assert out["pre"]["n_tasks"] == 2
    assert out["pre"]["note"]
    assert out["post"]["est"] is not None and out["post"]["n_tasks"] == 4


def test_heterogeneity_two_tasks_refused():
    rows = _grid_rows([0.1, 0.0, -0.04], 2)
    h = heterogeneity_test(rows, F3)
    assert h["p"] is None and h["notes"]


def test_heterogeneity_too_few_tasks_for_hotelling():
    rows = _grid_rows([0.1, 0.0, -0.04], 4)
    h = heterogeneity_test(rows, F3)
    assert h["p"] is None
    assert any("k+2" in n for n in h["notes"])
    assert abs(h["per_skill_mean"]["a"] - 0.1) < 1e-9


def test_heterogeneity_singular_covariance_refused():
    rows = _grid_rows([0.1, 0.0, -0.04], 6, noise=0.0)
    h = heterogeneity_test(rows, F3)
    assert h["p"] is None and h["T2"] is None
    assert any("refusing" in n for n in h["notes"])
