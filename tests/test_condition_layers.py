"""Per-condition control layers: precedence, conflicts, injection and design loading."""

from __future__ import annotations

import textwrap
from types import SimpleNamespace

import pytest

from skcompose import skills
from skcompose.design import (
    FactorSpec,
    full_factorial,
    load_design,
    single_skill_conditions,
)
from skcompose.injection import build_injection_for_condition
from skcompose.runner import resolve_condition_layer, resolve_effective_layers
from skcompose.types import Condition


def _cond(name: str, skill_ids: tuple[str, ...], layer: str = "real") -> Condition:
    c = Condition(name=name, skill_ids=skill_ids, factors={}, injected_tokens=0)
    setattr(c, "layer", layer)
    return c


# --- precedence and conflicts -------------------------------------------------


def test_cli_non_real_layer_beats_per_condition():
    assert resolve_condition_layer("generic", "real") == "generic"
    assert resolve_condition_layer("generic", "generic") == "generic"


def test_cli_real_lets_per_condition_win():
    assert resolve_condition_layer("real", "real") == "real"
    assert resolve_condition_layer("real", "generic") == "generic"


def test_effective_layers_mapping():
    conds = [_cond("c_real", ("alpha",)), _cond("c_gen", ("alpha",), "generic")]
    assert resolve_effective_layers(conds, "real") == {"c_real": "real", "c_gen": "generic"}
    assert resolve_effective_layers(conds, "generic") == {"c_real": "generic", "c_gen": "generic"}


def test_conflicting_layers_refuse_with_both_named():
    with pytest.raises(ValueError) as exc:
        resolve_condition_layer("inverted", "generic", "c_gen")
    msg = str(exc.value)
    assert "inverted" in msg
    assert "generic" in msg
    assert "c_gen" in msg


def test_conflict_in_effective_layers_raises():
    conds = [_cond("c_gen", ("alpha",), "generic")]
    with pytest.raises(ValueError, match="inverted"):
        resolve_effective_layers(conds, "inverted")


# --- injection actually differs ----------------------------------------------


def test_resolved_layers_inject_different_text(tmp_path):
    corpus = tmp_path / "corpus"
    skill_dir = corpus / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: real alpha skill\n---\n"
        "REAL alpha guidance: always write the failing test first.\n",
        encoding="utf-8",
    )
    (skill_dir / "SKILL.l2.md").write_text(
        "---\nname: alpha\ndescription: control alpha skill\n---\n"
        "CONTROL alpha text: generic advice of matched length goes here.\n",
        encoding="utf-8",
    )

    registry = skills.load_skills(str(corpus))
    controls = skills.load_controls(str(corpus))
    assert "alpha" in registry, f"corpus layout not recognised by load_skills: {registry!r}"
    control_kinds = sorted(controls.get("alpha", {}))
    assert control_kinds, f"SKILL.l2.md not recognised as a control: {controls!r}"
    control_kind = control_kinds[0]
    assert control_kind != "real"

    specs = [FactorSpec(name="a", skill_id="alpha")]
    real_cell = _cond("c_a_real", ("alpha",))
    ctrl_cell = _cond("c_a_ctrl", ("alpha",), control_kind)

    real_layer = resolve_condition_layer("real", real_cell.layer)
    ctrl_layer = resolve_condition_layer("real", ctrl_cell.layer)
    assert real_layer == "real"
    assert ctrl_layer == control_kind

    real_text, real_tokens = build_injection_for_condition(
        real_cell, specs, registry, controls, layer=real_layer
    )
    ctrl_text, ctrl_tokens = build_injection_for_condition(
        ctrl_cell, specs, registry, controls, layer=ctrl_layer
    )
    assert real_text.strip()
    assert ctrl_text.strip()
    assert real_text != ctrl_text
    assert "REAL alpha" in real_text
    assert "CONTROL alpha" in ctrl_text
    assert real_tokens > 0 and ctrl_tokens > 0


# --- design loading ----------------------------------------------------------


_CL_BASE = textwrap.dedent(
    """\
    factors:
      - {name: a, skill_id: alpha}
      - {name: b, skill_id: beta}
    conditions:
      - {name: c_empty, skill_ids: []}
      - {name: c_a_real, skill_ids: [alpha]}
      - {name: c_a_generic, skill_ids: [alpha]}
      - {name: c_b_inverted, skill_ids: [beta]}
    """
)


def _write_design(tmp_path, extra: str = "") -> str:
    p = tmp_path / "design_cl.yaml"
    p.write_text(_CL_BASE + extra, encoding="utf-8")
    return str(p)


def test_condition_layers_assigned(tmp_path):
    path = _write_design(
        tmp_path,
        "condition_layers:\n  c_a_generic: generic\n  c_b_inverted: inverted\n",
    )
    _, conditions = load_design(path)
    layers = {c.name: c.layer for c in conditions}
    assert layers == {
        "c_empty": "real",
        "c_a_real": "real",
        "c_a_generic": "generic",
        "c_b_inverted": "inverted",
    }


def test_condition_layers_default_real_without_mapping(tmp_path):
    _, conditions = load_design(_write_design(tmp_path))
    assert all(c.layer == "real" for c in conditions)


def test_condition_layers_unknown_condition_raises(tmp_path):
    path = _write_design(tmp_path, "condition_layers:\n  c_a_genric: generic\n")
    with pytest.raises(ValueError, match="c_a_genric"):
        load_design(path)


def test_condition_layers_unknown_layer_raises(tmp_path):
    path = _write_design(tmp_path, "condition_layers:\n  c_a_generic: generik\n")
    with pytest.raises(ValueError) as exc:
        load_design(path)
    msg = str(exc.value)
    assert "generik" in msg
    for layer in ("real", "generic", "inverted", "filler", "shuffled"):
        assert layer in msg


def test_condition_layers_requires_explicit_conditions(tmp_path):
    p = tmp_path / "gen.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            factors:
              - {name: a, skill_id: alpha}
            condition_layers:
              c000: generic
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conditions"):
        load_design(str(p))


def test_condition_layers_generated_grids_are_real(tmp_path):
    p = tmp_path / "gen_only.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            factors:
              - {name: a, skill_id: alpha}
              - {name: b, skill_id: beta}
            """
        ),
        encoding="utf-8",
    )
    factors, custom = load_design(str(p))
    assert custom is None
    registry = {"alpha": SimpleNamespace(tokens=3), "beta": SimpleNamespace(tokens=5)}
    grid = full_factorial(factors, registry)
    assert len(grid) == 4
    assert all(c.layer == "real" for c in grid)
    assert all(c.layer == "real" for c in single_skill_conditions(factors, registry))
