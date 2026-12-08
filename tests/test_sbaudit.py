"""Tests for the SkillsBench submission-gate audit (offline; synthetic CSVs)."""

from __future__ import annotations

import csv
import json
import math

import pytest

from skcompose.analysis import sbaudit

COLS = ["raw_row_id", "source_file", "source_row_number", "version", "harness", "model",
        "config_id", "task", "cell_id", "raw_mode", "normalized_mode", "raw_reward",
        "reward_float", "flag_task_in_repo", "flag_reward_valid", "raw_status", "is_timeout",
        "flag_mode_paired_in_standard", "flag_mode_paired_in_v11_unfiltered",
        "included_in_standard", "exclusion_reason"]


def _row(task, mode, timeout, reward, harness="h1", model="m1", config="cfg", included=True):
    to = timeout if isinstance(timeout, str) else ("True" if timeout else "False")
    inc = included if isinstance(included, str) else ("True" if included else "False")
    rew = reward if isinstance(reward, str) else repr(float(reward))
    return {"source_file": "synthetic", "version": "v", "harness": harness, "model": model,
            "config_id": config, "task": task, "raw_mode": mode, "normalized_mode": mode,
            "raw_reward": rew, "reward_float": rew, "is_timeout": to,
            "included_in_standard": inc}


def _mode_rows(task, mode, timeout_values, completed, **kw):
    """timeout_values: list of timeout rewards (one row each); completed: list of rewards."""
    rows = [_row(task, mode, True, r, **kw) for r in timeout_values]
    rows += [_row(task, mode, False, r, **kw) for r in completed]
    return rows


def _write(tmp_path, rows, name="trials.csv", extra_lines=()):
    p = tmp_path / name
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for i, r in enumerate(rows):
            d = {c: r.get(c, "") for c in COLS}
            d["raw_row_id"] = str(i)
            d["source_row_number"] = str(i)
            w.writerow(d)
        for line in extra_lines:
            fh.write(line + "\n")
    return p


def _load(tmp_path, rows, **kw):
    return sbaudit.load_trials(str(_write(tmp_path, rows, **kw)))


# --- gate ------------------------------------------------------------------
def test_gate_table_hand_computed(tmp_path):
    rows = (_mode_rows("t1", "with", [0.0, 0.0], [1.0] * 8)
            + _mode_rows("t1", "without", [0.0] * 5, [1.0] * 5)
            + [_row("t1", "with", True, 0.0, included=False) for _ in range(3)])
    g = sbaudit.gate_table(_load(tmp_path, rows))
    std, allr = g["standard"], g["all"]
    assert std["with"]["n"] == 10 and std["with"]["timeouts"] == 2
    assert std["with"]["p_timeout"] == pytest.approx(0.2)
    assert std["without"]["timeouts"] == 5 and std["without"]["p_timeout"] == pytest.approx(0.5)
    lo, hi = std["with"]["wilson95"]
    assert lo < 0.2 < hi and hi - lo < 0.6
    assert std["diff"]["est"] == pytest.approx(-0.3)
    assert std["diff"]["z"] < 0 and 0 < std["diff"]["p"] < 1
    assert std["n_outside_standard"] == 3
    assert allr["with"]["n"] == 13 and allr["with"]["timeouts"] == 5


def test_gate_refuses_when_a_mode_absent(tmp_path):
    g = sbaudit.gate_table(_load(tmp_path, _mode_rows("t1", "with", [], [1.0])))
    assert g["all"]["diff"]["est"] is None
    assert any("refusing" in n for n in g["all"]["notes"])


# --- decomposition ---------------------------------------------------------
def _decomp(tmp_path, with_rows, without_rows):
    return sbaudit.decompose(_load(tmp_path, with_rows + without_rows))


def _closes(d):
    assert abs(d["residual"]) < 1e-12
    t = d["terms"]
    assert abs(d["total"] - (t["gate"] + t["answering"] + t["interaction"]
                             + t["timeout_reward"])) < 1e-12


def test_decompose_gate_only(tmp_path):
    d = _decomp(tmp_path, _mode_rows("t0", "with", [0.0, 0.0], [0.5] * 8),
                _mode_rows("t0", "without", [0.0] * 6, [0.5] * 4))
    _closes(d)
    assert d["terms"]["answering"] == pytest.approx(0.0, abs=1e-12)
    assert d["gate_share"] == pytest.approx(1.0, abs=1e-9)
    assert d["terms"]["gate"] == pytest.approx(0.2, abs=1e-12)


def test_decompose_answering_only(tmp_path):
    d = _decomp(tmp_path, _mode_rows("t0", "with", [0.0] * 5, [1.0] * 5),
                _mode_rows("t0", "without", [0.0] * 5, [0.4] * 5))
    _closes(d)
    assert d["terms"]["gate"] == pytest.approx(0.0, abs=1e-12)
    assert d["total"] == pytest.approx(0.3, abs=1e-12)
    assert d["gate_share"] == pytest.approx(0.0, abs=1e-9)


def test_decompose_both_and_shares_sum_to_one(tmp_path):
    d = _decomp(tmp_path, _mode_rows("t0", "with", [0.0] * 2, [0.75] * 8),
                _mode_rows("t0", "without", [0.0] * 6, [0.5] * 4))
    _closes(d)
    assert d["total"] == pytest.approx(0.4, abs=1e-12)
    assert sum(d["share"].values()) == pytest.approx(1.0, abs=1e-9)
    assert d["share"]["gate"] == pytest.approx(0.5, abs=1e-9)


# --- answering lift --------------------------------------------------------
def _answer_rows(n_tasks):
    rows = []
    for i in range(n_tasks):
        t = f"t{i}"
        rows += _mode_rows(t, "with", [0.0], [0.6 + 0.05 * i, 0.8 + 0.05 * i])
        rows += _mode_rows(t, "without", [0.0, 0.0], [0.2, 0.3 + 0.02 * i])
    return rows


def test_answering_lift_positive_and_ignores_timeouts(tmp_path):
    a = sbaudit.answering_lift(_load(tmp_path, _answer_rows(5)), n_boot=400, seed=1)
    assert a["n_tasks"] == 5 and a["df"] == 4
    assert a["est"] > 0 and a["ci95_t"][0] > 0 and a["ci95_boot"][0] > 0
    assert a["n_trials_timeout_ignored"] == 15


def test_answering_lift_refuses_two_tasks(tmp_path):
    a = sbaudit.answering_lift(_load(tmp_path, _answer_rows(2)))
    assert a["est"] is None and a["ci95_boot"] is None
    assert any("refusing" in n for n in a["notes"])


# --- paired cells ----------------------------------------------------------
def test_paired_cell_lift_only_complete_cells(tmp_path):
    rows = (_mode_rows("t1", "with", [], [1.0, 1.0])
            + _mode_rows("t1", "without", [], [0.0, 1.0])
            + _mode_rows("t2", "with", [], [1.0])
            + _mode_rows("t2", "without", [], [0.0])
            + _mode_rows("t3", "with", [], [0.5])
            + _mode_rows("t3", "without", [], [0.5])
            + _mode_rows("t4", "with", [], [1.0])
            + _mode_rows("t1", "without", [], [0.0], model="m2"))
    c = sbaudit.paired_cell_lift(_load(tmp_path, rows))
    assert c["n_cells"] == 3
    assert c["n_cells_excluded"] == 2
    assert any("excluded" in n for n in c["notes"])
    assert c["est"] == pytest.approx(0.5)
    assert c["ci95_t"][0] < c["est"] < c["ci95_t"][1]


# --- malformed rows --------------------------------------------------------
def test_malformed_rows_are_counted_not_dropped_silently(tmp_path):
    rows = (_mode_rows("t1", "with", [0.0], [1.0]) + _mode_rows("t1", "without", [0.0], [0.0])
            + [_row("t1", "with", False, "abc"), _row("t1", "with", False, ""),
               _row("t1", "without", False, "nan"), _row("t1", "", False, 1.0),
               _row("t1", "with", "perhaps", 1.0)])
    trials = _load(tmp_path, rows, extra_lines=["999,short"])
    s = sbaudit.malformed_summary(trials)
    assert s["n_rows"] == 10
    assert s["n_with_problems"] == 6
    assert s["reasons"]["bad_reward"] >= 3
    assert s["reasons"]["bad_mode"] == 2  # the short extra line has no mode either
    assert s["reasons"]["bad_is_timeout"] == 2
    d = sbaudit.decompose(trials)
    assert d["n_excluded"] >= 3
    assert abs(d["residual"]) < 1e-12


def test_missing_required_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("task,normalized_mode\nt1,with\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sbaudit.load_trials(str(p))


# --- determinism and CLI ---------------------------------------------------
def test_determinism_fixed_seed(tmp_path):
    trials = _load(tmp_path, _answer_rows(6))
    assert (sbaudit.answering_lift(trials, n_boot=300, seed=7)
            == sbaudit.answering_lift(trials, n_boot=300, seed=7))
    a = json.dumps(sbaudit.run_audit(trials, 300, 7), sort_keys=True)
    b = json.dumps(sbaudit.run_audit(trials, 300, 7), sort_keys=True)
    assert a == b


def test_main_exit_codes(tmp_path, capsys):
    ok = _write(tmp_path, _answer_rows(4), name="ok.csv")
    out = tmp_path / "out.json"
    assert sbaudit.main(["--trials", str(ok), "--json-out", str(out), "--n-boot", "200"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["refused"] == []
    small = _write(tmp_path, _answer_rows(2), name="small.csv")
    assert sbaudit.main(["--trials", str(small)]) == 2
    assert sbaudit.main(["--trials", str(tmp_path / "missing.csv")]) == 2
    assert "TABLE 1" in capsys.readouterr().out
