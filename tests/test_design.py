"""Tests for skcompose.design: condition generation, seed assignment, loading.

These are pure-logic tests. Where a real skill registry is needed (to
provide token counts for `injected_tokens`), the tests use the real
corpus at data/corpus/pstack and skip gracefully if it is absent, so this
file never fails on a machine without the research data checked out.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from skcompose import skills
from skcompose.design import (
    FactorSpec,
    assign_seeds,
    full_factorial,
    load_design,
    single_skill_conditions,
)
from skcompose.types import Condition, Task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_ROOT = PROJECT_ROOT / "data" / "corpus" / "pstack"

FACTOR_NAMES = ["prove", "root", "subtract"]
SKILL_IDS = [
    "principle-prove-it-works",
    "principle-fix-root-causes",
    "principle-subtract-before-you-add",
]


def _make_factors() -> list[FactorSpec]:
    return [
        FactorSpec(name=name, skill_id=sid, kind="real")
        for name, sid in zip(FACTOR_NAMES, SKILL_IDS)
    ]


def _load_real_registry():
    if not CORPUS_ROOT.is_dir():
        pytest.skip(f"real corpus not found at {CORPUS_ROOT}")
    return skills.load_skills(str(CORPUS_ROOT))


def test_full_factorial_eight_conditions():
    registry = _load_real_registry()
    factors = _make_factors()
    conditions = full_factorial(factors, registry)

    assert len(conditions) == 8

    names = [c.name for c in conditions]
    assert len(set(names)) == 8, "condition names must be unique"
    # Names are zero-padded bitmasks in ascending order -> already sorted
    # by bitmask value as generated.
    assert names == [f"c{mask:03b}" for mask in range(8)]
    assert names == sorted(names)

    first = conditions[0]
    assert first.skill_ids == ()
    assert first.injected_tokens == 0

    last = conditions[-1]
    assert set(last.skill_ids) == set(SKILL_IDS)
    assert last.injected_tokens > 0


def test_single_skill_conditions():
    registry = _load_real_registry()
    factors = _make_factors()
    conditions = single_skill_conditions(factors, registry)

    assert len(conditions) == 4

    names = {c.name for c in conditions}
    assert names == {"c_empty", "c_prove", "c_root", "c_subtract"}

    by_name = {c.name: c for c in conditions}
    assert by_name["c_empty"].skill_ids == ()
    for factor_name in FACTOR_NAMES:
        cond = by_name[f"c_{factor_name}"]
        assert len(cond.skill_ids) == 1


def _dummy_task(idx: int) -> Task:
    return Task(
        id=f"task{idx}",
        source="unit-test",
        statement="stmt",
        files={},
        test_path="t.py",
        solution_path="s.py",
        gold_files={},
        tokens_estimate=0,
    )


def _dummy_condition(name: str) -> Condition:
    return Condition(name=name, skill_ids=(), factors={}, injected_tokens=0)


def test_assign_seeds():
    tasks = [_dummy_task(i) for i in range(3)]
    conditions = [_dummy_condition(n) for n in ["c0", "c1"]]

    grid1 = assign_seeds(tasks, conditions, seeds=2)
    grid2 = assign_seeds(tasks, conditions, seeds=2)

    expected_len = len(tasks) * len(conditions) * 2
    assert len(grid1) == expected_len
    assert grid1 == grid2  # deterministic across calls

    by_pair: dict[tuple[str, str], list[int]] = {}
    for task, condition, seed in grid1:
        by_pair.setdefault((task.id, condition.name), []).append(seed)

    assert len(by_pair) == len(tasks) * len(conditions)
    for seeds_seen in by_pair.values():
        assert seeds_seen == [0, 1]


def test_load_design_without_conditions(tmp_path):
    design_path = tmp_path / "design.yaml"
    design_path.write_text(
        yaml.safe_dump(
            {
                "factors": [
                    {"name": "a", "skill_id": "skill-a", "kind": "real"},
                    {"name": "b", "skill_id": "skill-b", "kind": "real"},
                ]
            }
        ),
        encoding="utf-8",
    )

    factors, conditions = load_design(str(design_path))

    assert conditions is None
    assert [f.name for f in factors] == ["a", "b"]
    assert [f.skill_id for f in factors] == ["skill-a", "skill-b"]
    assert all(f.kind == "real" for f in factors)


def test_load_design_with_conditions(tmp_path):
    design_path = tmp_path / "design.yaml"
    design_path.write_text(
        yaml.safe_dump(
            {
                "factors": [{"name": "a", "skill_id": "skill-a", "kind": "real"}],
                "conditions": [
                    {"name": "c_empty", "skill_ids": []},
                    {"name": "c_a", "skill_ids": ["skill-a"]},
                ],
            }
        ),
        encoding="utf-8",
    )

    factors, conditions = load_design(str(design_path))

    assert len(factors) == 1
    assert conditions is not None
    assert [c.name for c in conditions] == ["c_empty", "c_a"]
    assert conditions[0].skill_ids == ()
    assert conditions[1].skill_ids == ("skill-a",)


def test_load_design_missing_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ValueError):
        load_design(str(missing))
