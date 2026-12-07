"""Tests for the behavioural-probe block of skcompose.analysis.full_report."""

from __future__ import annotations

import json

import pytest

from skcompose.analysis import full_report as fr

FACTORS = ["prove", "root", "tester"]
K = len(FACTORS)
N_TASKS = 6
N_SEEDS = 3
SLOPES = [1, 2, 3, 1, 2, 3]  # per-task slope; the planted average slope is 2
PLANTED_SLOPE = 2.0
N_ROWS = N_TASKS * (2 ** K) * N_SEEDS


def _popcount(m: int) -> int:
    return bin(m).count("1")


def make_rows(extra=None) -> list[dict]:
    rows = []
    for ti in range(N_TASKS):
        for m in range(2 ** K):
            for s in range(N_SEEDS):
                nd = _popcount(m)
                probes = {
                    "ran_tests_before_submit": True,
                    "read_files_before_edit": SLOPES[ti] * nd,
                    "n_actions": 10 + ti + s,
                    "made_plan": None,
                    "diff_stats": {"added": 3, "removed": 1},
                }
                if extra is not None:
                    extra(probes, ti, m, s)
                rows.append({"task_id": f"t{ti}", "condition": f"c{m:0{K}b}", "seed": s,
                             "success": bool((ti + m + s) % 2), "probes": probes})
    return rows


@pytest.fixture
def block():
    return fr.probes_block(make_rows(), FACTORS)


def test_ceiling_binary_probe_reported_not_crashing(block):
    e = block["probes"]["ran_tests_before_submit"]
    assert e["binary"] is True
    assert e["unit"] == "prob"
    assert e["n"] == N_ROWS
    assert e["mean"] == pytest.approx(1.0)
    assert e["headroom"] == "ceiling"
    c = e["contrast"]
    assert c["est"] is not None
    assert abs(c["est"]) < 1e-12
    lo, hi = c["ci90"]
    assert hi - lo < 1e-9
    assert e["degenerate"] is True
    assert e["p"] is None
    assert e["notes"]


def test_count_probe_rising_with_documents(block):
    e = block["probes"]["read_files_before_edit"]
    assert e["binary"] is False
    assert e["unit"] == "count"
    assert e["headroom"] is None
    c = e["contrast"]
    assert c["est"] > 0
    assert c["est"] == pytest.approx(PLANTED_SLOPE, abs=1e-9)
    assert c["se"] > 0
    assert c["df"] == N_TASKS - 1
    assert c["ci95"][0] <= c["ci90"][0] <= c["est"] <= c["ci90"][1] <= c["ci95"][1]
    assert "equivalent" in c["tost"]
    assert e["p"] is not None and 0.0 <= e["p"] <= 1.0
    for f in FACTORS:
        assert e["per_document"]["factors"][f]["est"] == pytest.approx(PLANTED_SLOPE, abs=1e-9)


def test_independent_count_probe_has_zero_contrast(block):
    e = block["probes"]["n_actions"]
    assert e["headroom"] is None
    c = e["contrast"]
    assert c["est"] is not None
    assert abs(c["est"]) < 1e-9
    lo, hi = c["ci90"]
    assert lo <= 1e-9 and hi >= -1e-9


def test_all_null_and_non_scalar_probes_skipped_with_notes(block):
    assert "made_plan" not in block["probes"]
    assert "diff_stats" not in block["probes"]
    assert any("made_plan" in n for n in block["notes"])
    assert any("diff_stats" in n for n in block["notes"])


def test_partial_probe_complete_grid_uses_fewer_rollouts():
    def extra(p, ti, m, s):
        if s < 2:
            p["n_bash_errors"] = ti
    b = fr.probes_block(make_rows(extra), FACTORS)
    e = b["probes"]["n_bash_errors"]
    assert e["n"] == N_TASKS * (2 ** K) * 2
    assert e["contrast"]["est"] is not None


def test_partial_probe_incomplete_grid_refused_with_notes():
    def extra(p, ti, m, s):
        if not (ti == 0 and m == 0):
            p["edited_test_file"] = (s == 0)
    b = fr.probes_block(make_rows(extra), FACTORS)
    e = b["probes"]["edited_test_file"]
    assert e["n"] == N_ROWS - N_SEEDS
    assert e["contrast"]["est"] is None
    assert e["contrast"]["notes"]
    assert e["notes"]
    assert e["p"] is None
    assert all(v["est"] is None for v in e["per_document"]["factors"].values())


def test_probe_on_single_task_refused_not_shrunk():
    def extra(p, ti, m, s):
        if ti == 1:
            p["submit_rejected"] = bool(m % 2)
    b = fr.probes_block(make_rows(extra), FACTORS)
    e = b["probes"]["submit_rejected"]
    assert e["n"] == (2 ** K) * N_SEEDS
    assert e["contrast"]["est"] is None
    assert any("t0" in n for n in e["notes"])


def test_bonferroni_and_text(block):
    n = block["n_probes_tested"]
    assert n >= 1
    assert block["bonferroni_alpha"] == pytest.approx(0.05 / n)
    assert block["smallest_p_probe"] == "read_files_before_edit"
    text = fr.format_probes_text(block)
    for col in fr.PROBES_COLUMNS:
        assert col in text
    assert "per-document contrasts for 'read_files_before_edit'" in text
    assert "EXPLORATORY" in text
    for f in FACTORS:
        assert f in text
    json.dumps(fr._jsonable(block))


def test_probe_names_restricts_set():
    b = fr.probes_block(make_rows(), FACTORS, probe_names=["read_files_before_edit", "nope"])
    assert list(b["probes"]) == ["read_files_before_edit"]
    assert any("nope" in n for n in b["notes"])
    assert b["n_probes_tested"] == 1


def _stub_pipeline(monkeypatch, rows):
    monkeypatch.setattr(fr, "build_report", lambda *a, **k: {"stub": True})
    monkeypatch.setattr(fr, "format_full_report", lambda r: "STUB REPORT")
    monkeypatch.setattr(fr, "load_run", lambda paths: rows)
    monkeypatch.setattr(fr, "dose_response", lambda *a, **k: {})
    monkeypatch.setattr(fr, "contrast_correlations", lambda *a, **k: {})
    monkeypatch.setattr(fr, "pair_interaction", lambda *a, **k: {})


def test_build_full_report_includes_probes(monkeypatch):
    _stub_pipeline(monkeypatch, make_rows())
    full = fr.build_full_report(["fake.jsonl"], FACTORS)
    assert "probes" in full
    assert "read_files_before_edit" in full["probes"]["probes"]
    assert any("probes" in p["block"] for p in full["provenance"])
    text = fr.format_full_text(full)
    assert "BEHAVIOURAL PROBES" in text
    assert text.index("CONTRAST CORRELATIONS") < text.index("BEHAVIOURAL PROBES") \
        < text.index("PROVENANCE")
    json.dumps(full)


def test_build_full_report_probe_restriction(monkeypatch):
    _stub_pipeline(monkeypatch, make_rows())
    full = fr.build_full_report(["fake.jsonl"], FACTORS, probe_names=["n_actions"])
    assert list(full["probes"]["probes"]) == ["n_actions"]


def test_cli_probes_flag(monkeypatch):
    captured = {}

    def fake_build(*a, **k):
        captured.update(k)
        return {}

    monkeypatch.setattr(fr, "build_full_report", fake_build)
    monkeypatch.setattr(fr, "format_full_text", lambda full: "x")
    monkeypatch.setattr(fr, "_emit", lambda text: None)
    rc = fr.main(["--main", "a.jsonl", "--factors", "prove,root,tester",
                  "--probes", "a, b,,c"])
    assert rc == 0
    assert captured["probe_names"] == ["a", "b", "c"]
    captured.clear()
    assert fr.main(["--main", "a.jsonl", "--factors", "prove,root,tester"]) == 0
    assert captured["probe_names"] is None
    assert fr.main(["--main", "a.jsonl", "--factors", "prove,root", "--probes", ","]) == 2
