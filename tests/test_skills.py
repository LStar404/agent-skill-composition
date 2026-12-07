"""Tests for skcompose.skills.

Builds a tiny synthetic corpus under tmp_path:

    pstack/alpha/SKILL.md       -- real skill "alpha"
    pstack/alpha/SKILL.l2.md    -- generic control for "alpha"
    pstack/beta/SKILL.md        -- real skill "beta" (no controls)
"""

from __future__ import annotations

import logging

import pytest

from skcompose.skills import (
    assert_matched,
    build_injection,
    count_tokens,
    load_controls,
    load_skills,
    match_length,
    structure_signature,
)
from skcompose.types import Skill

ALPHA_SKILL_MD = """---
name: Alpha Skill
description: Handles alpha-shaped problems carefully.
---
## Alpha Header

- bullet one
- bullet two
- bullet three
"""

ALPHA_CONTROL_L2_MD = """---
name: Alpha Skill Control
description: Generic non-actionable advice for alpha.
---
## Generic Advice

- think carefully
- be thorough
- communicate clearly
"""

BETA_SKILL_MD = """---
name: Beta Skill
description: Handles beta-shaped problems.
---
## Beta Header

- beta bullet one
- beta bullet two
"""


@pytest.fixture
def corpus_root(tmp_path):
    root = tmp_path / "pstack"
    alpha_dir = root / "alpha"
    beta_dir = root / "beta"
    alpha_dir.mkdir(parents=True)
    beta_dir.mkdir(parents=True)

    (alpha_dir / "SKILL.md").write_text(ALPHA_SKILL_MD, encoding="utf-8")
    (alpha_dir / "SKILL.l2.md").write_text(ALPHA_CONTROL_L2_MD, encoding="utf-8")
    (beta_dir / "SKILL.md").write_text(BETA_SKILL_MD, encoding="utf-8")
    return root


@pytest.fixture
def registry(corpus_root):
    return load_skills(str(corpus_root))


def test_skill_text_format(registry):
    alpha = registry["alpha"]
    assert alpha.name == "Alpha Skill"
    assert alpha.description == "Handles alpha-shaped problems carefully."
    expected = f"## Skill: {alpha.name}\n\n{alpha.description}\n\n{alpha.body}"
    assert alpha.text == expected

    beta = registry["beta"]
    assert beta.name == "Beta Skill"
    assert beta.description == "Handles beta-shaped problems."
    expected_beta = f"## Skill: {beta.name}\n\n{beta.description}\n\n{beta.body}"
    assert beta.text == expected_beta


def test_build_injection_empty_list_is_empty_string(registry):
    assert build_injection([], registry) == ""


def test_build_injection_defaults_to_sorted_order(registry):
    result = build_injection(["beta", "alpha"], registry)
    expected = "\n\n".join([registry["alpha"].text, registry["beta"].text])
    assert result == expected


def test_build_injection_honours_explicit_order(registry):
    result = build_injection(["beta", "alpha"], registry, order=["beta", "alpha"])
    expected = "\n\n".join([registry["beta"].text, registry["alpha"].text])
    assert result == expected


def test_build_injection_missing_skill_raises_keyerror(registry):
    with pytest.raises(KeyError):
        build_injection(["nope"], registry)


def test_count_tokens_basic_cases():
    assert count_tokens("") == 0
    assert count_tokens(None) == 0
    assert count_tokens("hello world") > 0


def test_structure_signature_known_string():
    text = (
        "# Title\n"
        "\n"
        "Some intro text.\n"
        "\n"
        "- bullet one\n"
        "- bullet two\n"
        "* bullet three\n"
        "\n"
        "More text."
    )
    sig = structure_signature(text)
    assert sig["headers"] == 1
    assert sig["bullets"] == 3
    assert sig["chars"] == len(text)
    assert sig["tokens"] == count_tokens(text)


def test_match_length_returns_closest_candidate():
    candidates = ["a" * 10, "a" * 50, "a" * 100]
    best_text, best_count = match_length(55, candidates, count_fn=len)
    assert best_text == candidates[1]
    assert best_count == 50


def test_match_length_empty_candidates_raises():
    with pytest.raises(ValueError):
        match_length(10, [], count_fn=len)


def test_assert_matched_passes_for_near_identical_control(registry):
    real = registry["alpha"]
    near_control = Skill(
        id=real.id,
        name=real.name,
        description=real.description,
        body=real.body,
        text=real.text,
        tokens=real.tokens,
        structure=dict(real.structure),
        kind="generic",
    )
    assert assert_matched(real, near_control) is True


def test_assert_matched_raises_for_bloated_control(registry):
    real = registry["alpha"]
    bloated_control = Skill(
        id=real.id,
        name=real.name,
        description=real.description,
        body=real.body,
        text=real.text,
        tokens=round(real.tokens * 1.5) + 1,
        structure=dict(real.structure),
        kind="generic",
    )
    with pytest.raises(ValueError):
        assert_matched(real, bloated_control)


def test_malformed_frontmatter_still_loads_and_warns(tmp_path, caplog):
    root = tmp_path / "pstack"
    gamma_dir = root / "gamma"
    gamma_dir.mkdir(parents=True)
    (gamma_dir / "SKILL.md").write_text(
        "---\n"
        "name: [this is not closed\n"
        "This file never closes its frontmatter delimiter.\n"
        "Body-ish text follows.\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        skills = load_skills(str(root))

    assert "gamma" in skills
    assert skills["gamma"].name == "gamma"
    assert any(record.levelname == "WARNING" for record in caplog.records)


def test_load_controls_has_generic_for_alpha_and_none_for_beta(corpus_root):
    controls = load_controls(str(corpus_root))
    assert "generic" in controls.get("alpha", {})
    assert controls.get("beta", {}) == {}
