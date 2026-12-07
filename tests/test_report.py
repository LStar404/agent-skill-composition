import json

import pytest

from skcompose.analysis.factorial import (
    degenerate_counts,
    factorial_contrast,
    factorial_contrast_subset,
    non_degenerate_tasks,
)
from skcompose.analysis.report import (
    TEXT_EQUIVALENT,
    TEXT_SIGNIFICANT,
    build_report,
    format_full_report,
    main,
)

FACTORS = ["alpha", "beta", "gamma"]
K = 3
N_CELLS = 8
N_SEEDS = 3
TASKS = [f"t{i}" for i in range(6)]
BASES = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
EPS6 = [-0.01, 0.01, -0.005, 0.005, -0.002, 0.002]  # mean exactly zero


def make_grid(effects, floor=(), ceiling=(), drop_condition=None, seed_jitter=0.0):
    """Outcome = base_t + delta_t * (k_c - k/2) (+ seed jitter that averages to 0 in a cell)."""
    rows = []
    for i, t in enumerate(TASKS):
        for m in range(N_CELLS):
            cond = f"c{m:03b}"
            if cond == drop_condition:
                continue
            kc = bin(m).count("1")
            for s in range(N_SEEDS):
                if t in floor:
                    y = 0.0
                elif t in ceiling:
                    y = 1.0
                else:
                    y = BASES[i] + effects[i] * (kc - K / 2) + seed_jitter * (s - 1)
                rows.append({"task_id": t, "condition": cond, "seed": s, "success": y})
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return str(path)


def cli_args(path, extra=()):
    return ["--results", path, "--factors", ",".join(FACTORS), "--cells", str(N_CELLS),
            "--seeds", str(N_SEEDS), *extra]


def test_positive_effect_verdict(tmp_path):
    rows = make_grid([0.10 + e for e in EPS6])
    path = write_jsonl(tmp_path / "pos.jsonl", rows)
    rep = build_report([path], FACTORS, expected_tasks=TASKS, expected_cells=N_CELLS,
                       expected_seeds=N_SEEDS)
    assert rep["grid"]["complete"] is True
    assert rep["primary"]["est"] == pytest.approx(0.10, abs=1e-9)
    v = rep["verdict"]
    assert v["significant"] is True
    assert v["direction"] == "positive"
    assert v["equivalent_5pp"] is False
    text = format_full_report(rep)
    assert "supports:" in text
    assert "does NOT support:" in text
    assert "SECONDARY" in text
    assert TEXT_SIGNIFICANT in text


def test_null_grid_equivalence(tmp_path):
    rows = make_grid(list(EPS6), seed_jitter=0.002)
    path = write_jsonl(tmp_path / "null.jsonl", rows)
    rep = build_report([path], FACTORS, expected_cells=N_CELLS, expected_seeds=N_SEEDS)
    v = rep["verdict"]
    assert v["significant"] is False
    assert v["direction"] == "null"
    assert v["equivalent_5pp"] is True
    text = format_full_report(rep)
    assert TEXT_EQUIVALENT in text
    assert "smaller than the 5 pp pre-registered margin (equivalence)" in text


def test_incomplete_grid_refuses(tmp_path):
    rows = make_grid([0.10 + e for e in EPS6], drop_condition="c101")
    path = write_jsonl(tmp_path / "inc.jsonl", rows)
    with pytest.raises(RuntimeError) as ei:
        build_report([path], FACTORS, expected_cells=N_CELLS, expected_seeds=N_SEEDS)
    msg = str(ei.value)
    assert "missing" in msg
    assert "c101" in msg
    assert main(cli_args(path)) == 2


def test_d6_floor_tasks_restore_planted_effect(tmp_path):
    effects = [0.0, 0.0, 0.09, 0.11, 0.095, 0.105]  # non-floor mean = 0.10
    rows = make_grid(effects, floor={"t0", "t1"})
    counts = degenerate_counts(rows, N_CELLS)
    assert counts["n_tasks"] == 6
    assert counts["n_floor"] == 2
    assert counts["n_ceiling"] == 0
    assert counts["n_non_degenerate"] == 4
    assert counts["floor_tasks"] == ["t0", "t1"]
    nondeg, deg = non_degenerate_tasks(rows, N_CELLS)
    assert nondeg == ["t2", "t3", "t4", "t5"]
    assert deg == ["t0", "t1"]
    pooled = factorial_contrast(rows, FACTORS)
    d6 = factorial_contrast_subset(rows, FACTORS, nondeg)
    assert d6["n_tasks"] == 4
    assert "subset_label" in d6
    assert d6["est"] == pytest.approx(0.10, abs=1e-9)
    assert pooled["est"] == pytest.approx(0.10 * 4 / 6, abs=1e-9)
    assert abs(pooled["est"]) < abs(d6["est"])

    path = write_jsonl(tmp_path / "floor.jsonl", rows)
    rep = build_report([path], FACTORS, expected_cells=N_CELLS, expected_seeds=N_SEEDS)
    assert rep["degenerate"]["n_floor"] == 2
    assert rep["d6"]["n_tasks"] == 4
    assert rep["d6"]["est"] == pytest.approx(0.10, abs=1e-9)


def test_ceiling_task_counted():
    rows = make_grid([0.10 + e for e in EPS6], ceiling={"t5"})
    counts = degenerate_counts(rows, N_CELLS)
    assert counts["n_ceiling"] == 1
    assert counts["ceiling_tasks"] == ["t5"]
    nondeg, deg = non_degenerate_tasks(rows, N_CELLS)
    assert "t5" not in nondeg and "t5" in deg


def test_task_subset_n_tasks():
    rows = make_grid([0.10 + e for e in EPS6])
    subset = ["t0", "t2", "t4"]
    res = factorial_contrast(rows, FACTORS, task_subset=subset)
    assert res["n_tasks"] == len(subset)
    assert res["est"] is not None
    assert sorted(res["per_task_D"]) == subset
    full = factorial_contrast(rows, FACTORS)
    assert full["n_tasks"] == 6
    bad = factorial_contrast(rows, FACTORS, task_subset=["t0", "t1", "nope"])
    assert bad["est"] is None


def test_main_complete_grid(tmp_path, capsys):
    rows = make_grid([0.10 + e for e in EPS6])
    path = write_jsonl(tmp_path / "ok.jsonl", rows)
    tasks_file = tmp_path / "tasks.txt"
    tasks_file.write_text("\n".join(TASKS) + "\n", encoding="utf-8")
    json_out = tmp_path / "out" / "report.json"
    rc = main(cli_args(path, ["--tasks", str(tasks_file), "--json-out", str(json_out)]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "PRIMARY CONFIRMATORY ESTIMATE" in out
    assert "SECONDARY" in out
    assert "WHAT THIS SUPPORTS / WHAT IT DOES NOT" in out
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["verdict"]["significant"] is True
