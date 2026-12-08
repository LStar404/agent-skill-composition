"""Tests for the turn-budget quasi-experiment analysis."""

import json

import pytest

from skcompose.analysis.turncap import (
    _t_quantile,
    cap_table,
    load_runs,
    main,
    paired_cells,
)


def _rec(success, submitted, turns, task="t1", cond="c0000"):
    return {
        "task_id": task,
        "condition": cond,
        "success": success,
        "submitted": submitted,
        "stopped_reason": "submit" if submitted else "turn_cap",
        "turns": turns,
    }


def _ten_rows():
    rows = [_rec(1, True, 5) for _ in range(3)]
    rows.append(_rec(0, True, 5))
    rows.extend(_rec(0, False, 16) for _ in range(6))
    return rows


def _tasks(spec):
    """spec: {task: {cond: [0/1,...]}} -> load_screen-style dict."""
    return {"tasks": {t: {c: list(v) for c, v in cs.items()} for t, cs in spec.items()},
            "n_errors": 0}


def _both(a, b):
    return {"c0000": a, "c1111": b}


def test_cap_table_hand_computed():
    out = cap_table({"16": _ten_rows()})["16"]
    assert out["n"] == 10
    assert out["submits"] == 4
    assert out["successes"] == 3
    assert out["p_submit"] == 0.4
    assert out["p_success"] == 0.3
    assert out["p_success_given_submit"] == 0.75
    assert out["p_success_given_no_submit"] == 0.0
    assert out["mean_turns"] == pytest.approx(11.6)
    assert out["stopped_reason"] == {"submit": 4, "turn_cap": 6}
    flat = cap_table(_ten_rows())
    assert flat["p_success_given_submit"] == 0.75


def test_paired_cells_pairs_only_common_cells():
    base = _tasks({t: _both([0, 1], [1, 1]) for t in ("t1", "t2", "t3", "t4")})
    raised_spec = {t: _both([1, 1], [1, 1]) for t in ("t1", "t2", "t3")}
    raised_spec["t5"] = {"c0000": [1, 0]}
    raised = _tasks(raised_spec)
    out = paired_cells(base, raised)
    keys = {(c["task_id"], c["condition"]) for c in out["cells"]}
    assert keys == {(t, c) for t in ("t1", "t2", "t3") for c in ("c0000", "c1111")}
    joined = " ".join(out["notes"])
    assert "t4" in joined and "t5" in joined
    assert out["n_tasks_paired"] == 3
    assert out["est"] is not None
    for c in out["cells"]:
        assert c["n_base"] == 2 and c["n_raised"] == 2


def test_condition_missing_from_raised_refuses():
    base = _tasks({t: _both([0, 1], [1, 1]) for t in ("t1", "t2", "t3")})
    raised = _tasks({t: {"c0000": [1, 1]} for t in ("t1", "t2", "t3")})
    out = paired_cells(base, raised)
    assert out["est"] is None
    assert out["did"] is None
    assert out["note"]
    assert "c1111" in out["note"]


def test_fewer_than_three_tasks_refuses():
    base = _tasks({t: _both([0, 1], [1, 1]) for t in ("t1", "t2")})
    raised = _tasks({t: _both([1, 1], [1, 1]) for t in ("t1", "t2")})
    out = paired_cells(base, raised)
    assert out["est"] is None
    assert out["did"] is None
    assert "fewer than 3" in out["note"]


def _did_case():
    base = _tasks({
        "t1": _both([0, 0, 0, 0], [1, 0, 0, 0]),
        "t2": _both([1, 0, 0, 0], [1, 1, 0, 0]),
        "t3": _both([0, 0, 0, 0], [0, 0, 0, 0]),
    })
    raised = _tasks({
        "t1": _both([1, 0, 0, 0], [1, 1, 1, 0]),
        "t2": _both([1, 1, 0, 0], [1, 1, 1, 1]),
        "t3": _both([1, 0, 0, 0], [1, 1, 0, 0]),
    })
    return base, raised


def test_did_exact():
    base, raised = _did_case()
    out = paired_cells(base, raised)

    def mean_rate(run, cond):
        vals = [sum(v[cond]) / len(v[cond]) for v in run["tasks"].values()]
        return sum(vals) / len(vals)

    expected = (mean_rate(raised, "c1111") - mean_rate(raised, "c0000")) - (
        mean_rate(base, "c1111") - mean_rate(base, "c0000")
    )
    assert expected == pytest.approx(0.25)
    assert out["est"] == pytest.approx(expected, abs=1e-12)
    assert out["did"]["base"]["mean"] == pytest.approx(1 / 6, abs=1e-12)
    assert out["did"]["raised"]["mean"] == pytest.approx(5 / 12, abs=1e-12)
    assert out["did"]["contrast"]["se"] == pytest.approx(0.0, abs=1e-12)
    assert out["did"]["contrast"]["df"] == 2
    assert out["per_condition"]["c0000"]["mean"] == pytest.approx(0.25, abs=1e-12)
    assert out["per_condition"]["c1111"]["mean"] == pytest.approx(0.5, abs=1e-12)


def test_determinism():
    base, raised = _did_case()
    a = paired_cells(base, raised)
    b = paired_cells(base, raised)
    assert a == b
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert cap_table({"16": _ten_rows()}) == cap_table({"16": _ten_rows()})


def test_t_quantile_known_values():
    assert _t_quantile(0.95, 2) == pytest.approx(2.919986, abs=1e-5)
    assert _t_quantile(0.95, 24) == pytest.approx(1.710882, abs=1e-5)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _jsonl_rows(n_tasks, conds, success_fn):
    rows = []
    for i in range(n_tasks):
        for c in conds:
            for s in range(2):
                y = success_fn(i, c, s)
                rows.append({"task_id": f"t{i}", "condition": c, "seed": s, "success": y,
                             "stopped_reason": "submit" if y else "turn_cap",
                             "turns": 5 if y else 16})
    return rows


def test_load_runs_and_main(tmp_path):
    base_rows = _jsonl_rows(3, ("c0000", "c1111"), lambda i, c, s: int(c == "c1111" and s == 0))
    base_rows.append({"task_id": "t0", "condition": "c0000", "error": "boom"})
    raised_rows = _jsonl_rows(3, ("c0000", "c1111"), lambda i, c, s: 1)
    bp, rp = tmp_path / "base.jsonl", tmp_path / "raised.jsonl"
    _write_jsonl(bp, base_rows)
    _write_jsonl(rp, raised_rows)

    runs = load_runs([bp], [rp])
    assert runs["base"]["n_errors"] == 1
    assert runs["base"]["stopped_reason"] == {"submit": 3, "turn_cap": 9}
    assert runs["raised"]["stopped_reason"] == {"submit": 12}
    tab = cap_table(runs)
    assert tab["base"]["n"] == 12 and tab["raised"]["p_submit"] == 1.0

    out = tmp_path / "out.json"
    assert main(["--base", str(bp), "--raised", str(rp), "--json-out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["paired"]["est"] == pytest.approx(-0.5)

    only0 = _jsonl_rows(3, ("c0000",), lambda i, c, s: 1)
    rp2 = tmp_path / "raised2.jsonl"
    _write_jsonl(rp2, only0)
    assert main(["--base", str(bp), "--raised", str(rp2), "--json-out", str(out)]) == 2
