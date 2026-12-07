"""Tests for the control-ladder injection logic."""

from __future__ import annotations

import logging

from skcompose.design import FactorSpec
from skcompose.injection import (
    available_layers,
    build_injection_for_condition,
    resolve_kind,
)
from skcompose.skills import build_injection, count_tokens
from skcompose.types import Condition, Skill


def _make_skill(skill_id: str, kind: str, body: str) -> Skill:
    name = f"{skill_id}-{kind}"
    description = f"{kind} description for {skill_id}"
    text = f"## Skill: {name}\n\n{description}\n\n{body}"
    return Skill(
        id=skill_id,
        name=name,
        description=description,
        body=body,
        text=text,
        tokens=count_tokens(text),
        structure={"headers": 1, "bullets": 0, "codeblocks": 0, "chars": len(text),
                   "tokens": count_tokens(text)},
        kind=kind,
    )


def _fixtures():
    registry = {
        "skill_a": _make_skill("skill_a", "real", "Do the real skill_a thing."),
        "skill_b": _make_skill("skill_b", "real", "Do the real skill_b thing."),
    }
    controls = {
        # skill_a has a generic control; skill_b has none.
        "skill_a": {"generic": _make_skill("skill_a", "generic", "Be generally careful.")},
    }
    specs = [
        FactorSpec(name="A", skill_id="skill_a", kind="real"),
        FactorSpec(name="B", skill_id="skill_b", kind="real"),
    ]
    return registry, controls, specs


def test_resolve_kind_layer_wins_when_not_real():
    assert resolve_kind("real", "generic") == "generic"
    assert resolve_kind("inverted", "generic") == "generic"
    assert resolve_kind("filler", "shuffled") == "shuffled"


def test_resolve_kind_falls_back_to_spec_kind_at_real_layer():
    assert resolve_kind("real", "real") == "real"
    assert resolve_kind("inverted", "real") == "inverted"
    assert resolve_kind("generic", "real") == "generic"


def test_build_injection_for_condition_real_layer_matches_build_injection():
    registry, controls, specs = _fixtures()
    condition = Condition(
        name="c11",
        skill_ids=("skill_a", "skill_b"),
        factors={"A": True, "B": True},
        injected_tokens=0,
    )

    text, tokens = build_injection_for_condition(condition, specs, registry, controls, layer="real")

    expected = build_injection(condition.skill_ids, registry)
    assert text == expected
    assert tokens == count_tokens(expected)


def test_build_injection_for_condition_generic_layer_uses_control_and_falls_back(caplog):
    registry, controls, specs = _fixtures()
    condition = Condition(
        name="c11",
        skill_ids=("skill_a", "skill_b"),
        factors={"A": True, "B": True},
        injected_tokens=0,
    )

    with caplog.at_level(logging.WARNING):
        text, tokens = build_injection_for_condition(
            condition, specs, registry, controls, layer="generic"
        )

    # skill_a has a generic control: it must be used instead of the real text.
    assert controls["skill_a"]["generic"].text in text
    assert registry["skill_a"].text not in text

    # skill_b has no generic control: it must fall back to the real text,
    # with a warning logged (never silently inject nothing).
    assert registry["skill_b"].text in text
    assert any("skill_b" in rec.message and "falling back" in rec.message
               for rec in caplog.records)

    expected = "\n\n".join([controls["skill_a"]["generic"].text, registry["skill_b"].text])
    assert text == expected
    assert tokens == count_tokens(expected)


def test_build_injection_for_condition_empty_condition_returns_empty():
    registry, controls, specs = _fixtures()
    condition = Condition(name="c00", skill_ids=(), factors={"A": False, "B": False},
                          injected_tokens=0)

    text, tokens = build_injection_for_condition(condition, specs, registry, controls,
                                                 layer="generic")

    assert text == ""
    assert tokens == 0


def test_available_layers_includes_real_and_present_kinds():
    _, controls, _ = _fixtures()
    layers = available_layers(controls)
    assert "real" in layers
    assert "generic" in layers
    assert layers == sorted(set(layers))
