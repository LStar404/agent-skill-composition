"""Tests for the corner-cell displacement study."""

import json
import time

import numpy as np
import pytest

from skcompose.analysis import corner as C
from skcompose.analysis.factorial import factorial_weights


def test_null_calibration_p_half():
    res = C.simulate_corner(k=4, p=0.5, n_cells_seeds=3, n_tasks=25, n_sims=6000, seed=1)
    f90 = res["statistics"]["mean_main"]["fpr90"]
    assert 0.07 <= f90 <= 0.13
    for s in ("all_vs_none", "corner_free", "quadratic", "departure"):
        assert 0.06 <= res["statistics"][s]["fpr90"] <= 0.14


def test_weights_match_real_estimator_and_corner_free_is_corner_blind():
    w = C.contrast_weights(4)
    fw = factorial_weights(4)
    assert np.allclose(w["mean_main"], [fw[m] for m in range(16)], atol=1e-15)
    assert w["corner_free"][0] == 0.0
    assert abs(w["corner_free"].sum()) < 1e-12
    B = C._bits(4)
    y = 0.1 + B @ np.array([0.02, 0.04, -0.01, 0.03]) + 0.01 * B[:, 0] * B[:, 1]
    assert abs(w["corner_free"] @ y - w["mean_main"] @ y) < 1e-12


def test_identity():
    k = 4
    rows = {r["delta"]: r for r in C.corner_shift_table(k=k, deltas=(-0.05, 0.0, 0.08))}
    d = 0.08
    s = rows[d]["shift"]
    assert abs(s["coef_by_order"][1] - d * (-1) ** 1 / 2 ** k) < 1e-12
    for r in range(k + 1):
        assert abs(s["coef_by_order"][r] - d * (-1) ** r / 2 ** k) < 1e-12
    assert abs(s["mean_main"] - 2 * s["coef_by_order"][1]) < 1e-12
    assert abs(s["mean_main"] - (-d / 2 ** (k - 1))) < 1e-12
    for me in s["main_effects"]:
        assert abs(me - (-d / 2 ** (k - 1))) < 1e-12
    assert abs(s["all_vs_none"] - (-d)) < 1e-12
    assert abs(s["departure"] - (-d / 2)) < 1e-12
    assert np.sign(s["quadratic"]) == np.sign(d) == -np.sign(s["mean_main"])
    for key, th in rows[d]["theory_shift"].items():
        got = s[key]
        if isinstance(th, list):
            assert np.allclose(got, th, atol=1e-12, rtol=0)
        else:
            assert abs(got - th) < 1e-12
    lo = rows[-0.05]["shift"]
    assert lo["mean_main"] > 0 and lo["mean_two_way"] < 0 and lo["mean_three_way"] > 0
    assert lo["quadratic"] < 0 and lo["departure"] > 0 and lo["all_vs_none"] > 0
    assert all(abs(v) < 1e-12 for v in rows[0.0]["shift"]["main_effects"])


def test_corner_free_robust_to_displaced_corner():
    for r in C.corner_shift_table(k=4):
        if r["delta"] == 0.0:
            continue
        s = r["shift"]
        assert abs(s["corner_free"]) <= 0.1 * abs(s["mean_main"])


def test_corner_coupling_signs():
    res = C.simulate_corner(k=4, p=0.08, n_sims=6000, seed=2)
    assert abs(res["slope_corner_mean_main"] - (-0.125)) <= 0.15
    assert abs(res["slope_corner_all_vs_none"] - (-1.0)) <= 0.15
    assert res["coupling"]["mean_main"]["corr"] < 0
    assert res["coupling"]["all_vs_none"]["corr"] < 0
    assert abs(res["coupling"]["corner_free"]["slope"]) < 0.05


def test_determinism():
    a = C.simulate_corner(n_sims=1500, seed=7)
    b = C.simulate_corner(n_sims=1500, seed=7)
    assert a == b
    assert a != C.simulate_corner(n_sims=1500, seed=8)
    assert C.corner_shift_table(seed=3) == C.corner_shift_table(seed=3)
    assert C.power_vs_corner(n_sims=1500, seed=4) == C.power_vs_corner(n_sims=1500, seed=4)


def test_power_inherited_from_corner():
    res = C.power_vs_corner(n_sims=4000, seed=5)
    assert res["observed_corner"]["fpr90"] > res["pooled_corner"]["fpr90"]
    assert res["observed_corner"]["fpr95"] > res["pooled_corner"]["fpr95"]
    assert res["observed_corner"]["mean_contrast"] > res["pooled_corner"]["mean_contrast"]


def test_speed_full_size():
    t0 = time.perf_counter()
    C.simulate_corner(k=4, n_tasks=25, n_sims=20000, seed=0)
    assert time.perf_counter() - t0 < 60.0


def test_main_cli(tmp_path, capsys):
    out = tmp_path / "corner.json"
    assert C.main(["--sims", "400", "--json-out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {"simulation", "shift_table", "power"} <= set(data)
    assert "CORNER SHIFT TABLE" in capsys.readouterr().out
