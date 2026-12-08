"""Tests for the publication figures (Agg backend, tmp output, no display)."""

import copy

import matplotlib

matplotlib.use("Agg", force=True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from skcompose.analysis import figures as F  # noqa: E402
from skcompose.analysis.corner import corner_shift_table  # noqa: E402

DELTAS = tuple(float(d) for d in np.linspace(-0.10, 0.10, 9))

GATE = {"with skills": {"completed": 61, "timed_out": 39},
        "without skills": {"completed": 80, "timed_out": 20}}
DECOMP = {"gate": -0.06, "answering": 0.10, "interaction": 0.01, "total": 0.05}
HEADROOM = {"local 14B": {"counts": [0, 0, 1, 3, 3, 2, 0, 0], "n": 3},
            "hosted": {"counts": [3, 3, 3, 0, 1, 2, 3, 3], "n": 3}}
EST = [("original run", 8.00, 0.80, 15.20, 25),
       ("same-index replication", 7.90, 0.70, 15.10, 25),
       ("fresh-seed replication", -5.33, -12.00, 1.30, 25)]


def _fpr():
    return [{"delta": d, "fpr95": min(1.0, 0.05 + 3.0 * abs(d)), "n_sims": 2000} for d in DELTAS]


@pytest.fixture(scope="module")
def shift_table():
    return corner_shift_table(k=4, deltas=DELTAS, n_tasks=25, seeds=3, seed=0)


def _draw(name, path, shift_table):
    if name == "gate":
        return F.fig_gate(GATE, DECOMP, path)
    if name == "corner":
        return F.fig_corner(shift_table, path, _fpr(), n_tasks=25)
    if name == "headroom":
        return F.fig_headroom(HEADROOM, path)
    return F.fig_replication(EST, path)


NAMES = ("gate", "corner", "headroom", "replication")


@pytest.mark.parametrize("name", NAMES)
def test_writes_nonempty_file_and_returns_path(name, tmp_path, shift_table):
    path = tmp_path / f"{name}.png"
    out = _draw(name, path, shift_table)
    assert out == path
    assert path.is_file() and path.stat().st_size > 0


def test_degenerate_inputs_raise(tmp_path, shift_table):
    with pytest.raises(ValueError):
        F.fig_gate({"with skills": {"completed": 0, "timed_out": 0},
                    "without skills": {"completed": 0, "timed_out": 0}},
                   DECOMP, tmp_path / "a.png")
    with pytest.raises(ValueError):
        F.fig_gate(GATE, {"gate": 0.0, "answering": 0.0, "interaction": 0.0},
                   tmp_path / "a.png")
    with pytest.raises(ValueError):
        F.fig_gate({}, DECOMP, tmp_path / "a.png")
    with pytest.raises(ValueError):
        F.fig_corner([], tmp_path / "b.png", _fpr())
    with pytest.raises(ValueError):
        F.fig_corner(shift_table, tmp_path / "b.png", [])
    with pytest.raises(ValueError):
        F.fig_corner(shift_table, tmp_path / "b.png")
    with pytest.raises(ValueError):
        F.fig_headroom({}, tmp_path / "c.png")
    with pytest.raises(ValueError):
        F.fig_headroom({"local 14B": {"counts": [], "n": 3}}, tmp_path / "c.png")
    with pytest.raises(ValueError):
        F.fig_headroom({"local 14B": {"counts": [1, 2], "n": 0}}, tmp_path / "c.png")
    with pytest.raises(ValueError):
        F.fig_replication([], tmp_path / "d.png")
    with pytest.raises(ValueError):
        F.fig_replication([("bad", 5.0, 6.0, 7.0)], tmp_path / "d.png")
    assert not any(tmp_path.iterdir())


def test_make_all_writes_exactly_four(tmp_path, shift_table):
    out_dir = tmp_path / "figs"
    paths = F.make_all(out_dir, gate=GATE, decomp=DECOMP, shift_table=shift_table, fpr=_fpr(),
                       n_tasks=25, per_instrument_counts=HEADROOM, estimates=EST)
    assert len(paths) == 4
    written = sorted(p for p in out_dir.iterdir() if p.is_file())
    assert written == sorted(paths)
    assert all(p.stat().st_size > 0 for p in paths)


def test_make_all_missing_input_raises(tmp_path):
    with pytest.raises(ValueError):
        F.make_all(tmp_path, gate=GATE, decomp=DECOMP)


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_size(name, tmp_path, shift_table):
    a = _draw(name, tmp_path / f"{name}_a.png", shift_table)
    b = _draw(name, tmp_path / f"{name}_b.png", shift_table)
    assert a.stat().st_size == b.stat().st_size


def test_global_rcparams_unchanged(tmp_path, shift_table):
    before = {k: copy.deepcopy(v) for k, v in matplotlib.rcParams.items()}
    for name in NAMES:
        _draw(name, tmp_path / f"{name}.png", shift_table)
    F.make_all(tmp_path / "all", gate=GATE, decomp=DECOMP, shift_table=shift_table,
               fpr=_fpr(), per_instrument_counts=HEADROOM, estimates=EST)
    after = {k: copy.deepcopy(v) for k, v in matplotlib.rcParams.items()}
    assert before.keys() == after.keys()
    assert [k for k in before if before[k] != after[k]] == []
