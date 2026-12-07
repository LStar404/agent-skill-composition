"""Tests for src/skcompose/analysis/screen.py.

Covers: the selection band logic on synthetic floor/mid/clean/ceiling tasks,
error skipping/counting in load_screen, the band validator's edge cases, the
anti-content-contrast guard (on serialized output and on screen_table's
signature), write_selected's header/content, and selection_summary's
simulate=True/False behaviour.
"""

from __future__ import annotations

import inspect
import json

import pytest

from skcompose.analysis import screen


def _synthetic_rows() -> dict:
    """Task A floor both arms, B mid, C clean, D ceiling (2 rollouts/arm)."""
    return {
        "A": {"c_empty": [0, 0], "c_allreal": [0, 0], "c_allctrl": [0, 0]},  # s=0
        "B": {"c_empty": [0, 0], "c_allreal": [1, 0], "c_allctrl": [1, 0]},  # R=1,C=1 s=2
        "C": {"c_empty": [0, 0], "c_allreal": [1, 1], "c_allctrl": [0, 0]},  # R=2,C=0 s=2
        "D": {"c_empty": [0, 0], "c_allreal": [1, 1], "c_allctrl": [1, 1]},  # R=2,C=2 s=4
    }


def test_screen_table_selection_and_rc_distinctness():
    rows = _synthetic_rows()
    table = screen.screen_table(rows)  # default arms/ref/band=(1,3)

    by_id = {r["task_id"]: r for r in table}
    assert [by_id[t]["s"] for t in ("A", "B", "C", "D")] == [0, 2, 2, 4]
    assert [by_id[t]["selected"] for t in ("A", "B", "C", "D")] == [False, True, True, False]

    # B and C share s=2 but are distinguishable via (R, C).
    assert by_id["B"]["RC"] == (1, 1)
    assert by_id["C"]["RC"] == (2, 0)
    assert by_id["B"]["RC"] != by_id["C"]["RC"]

    assert all(by_id[t]["k"] == 4 for t in ("A", "B", "C", "D"))


def test_load_screen_skips_and_counts_errors(tmp_path):
    path = tmp_path / "results.jsonl"
    lines = [
        json.dumps({"task_id": "A", "condition": "c_empty", "success": 0}),
        json.dumps({"task_id": "A", "condition": "c_empty", "success": 1}),
        json.dumps({"task_id": "A", "condition": "c_allreal", "error": "timeout"}),
        json.dumps({"task_id": "A", "condition": "c_allctrl", "status": "error"}),
        json.dumps({"task_id": "B", "condition": "c_allreal", "success": 1}),
        "not json at all",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = screen.load_screen(str(path))
    assert loaded["n_errors"] == 3  # 1 error-flagged, 1 status=error, 1 bad JSON line

    tasks = loaded["tasks"]
    assert tasks["A"]["c_empty"] == [0, 1]
    assert "c_allreal" not in tasks["A"]
    assert "c_allctrl" not in tasks["A"]
    assert tasks["B"]["c_allreal"] == [1]


def test_validate_band_rejects_unreachable_and_out_of_range():
    with pytest.raises(ValueError):
        screen.validate_band((0, 4), 4)
    assert screen.validate_band((1, 3), 4) == (1, 3)
    with pytest.raises(ValueError):
        screen.validate_band((1, 5), 4)


def test_anti_content_contrast_guard():
    rows = _synthetic_rows()
    table = screen.screen_table(rows)

    serialized = json.dumps(table, default=str)
    for bad in ("allreal-allctrl", "allreal_minus_allctrl", "content_effect", "content-diff"):
        assert bad not in serialized

    sig = inspect.signature(screen.screen_table)
    forbidden_markers = ("delta", "content", "allreal", "allctrl_minus", "diff")
    for name in sig.parameters:
        for marker in forbidden_markers:
            assert marker not in name.lower(), f"parameter {name!r} looks like a content contrast"

    with pytest.raises(ValueError):
        screen._assert_no_content_effect({"content_effect": 0.05})
    with pytest.raises(ValueError):
        screen._assert_no_content_effect({"delta": 0.01})
    with pytest.raises(ValueError):
        screen._assert_no_content_effect({"note": "the allreal_minus_allctrl split was..."})


def test_write_selected_header_and_sorted_ids(tmp_path):
    rows = _synthetic_rows()
    table = screen.screen_table(rows, band=(1, 3))
    out_path = tmp_path / "selected.txt"

    screen.write_selected(table, out_path)
    content = out_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    header = lines[0]
    assert header.startswith("#")
    assert "(1, 3)" in header

    ids = [ln for ln in lines if not ln.startswith("#")]
    assert ids == sorted(ids)
    assert ids == ["B", "C"]


def test_selection_summary_simulated_se_only_with_simulate_flag():
    rows = _synthetic_rows()
    table = screen.screen_table(rows, band=(1, 3))

    summary_off = screen.selection_summary(table, (1, 3), simulate=False)
    assert "simulated_se" not in summary_off
    assert "expected_mde" not in summary_off
    assert "simulation_note" not in summary_off

    summary_on = screen.selection_summary(table, (1, 3), simulate=True, confirm_seeds=3)
    assert "simulated_se" in summary_on
    assert "simulation_note" in summary_on
    assert "simulation" in summary_on["simulation_note"].lower()
    assert "not an estimate" in summary_on["simulation_note"].lower()
