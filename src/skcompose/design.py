"""Experimental design: factorial and ablation condition grids.

Research rationale for factorial designs:
- Every pairwise interaction between skills can be estimated when every
  combination of skills is tested. A 2^k full factorial ensures that the
  effect of skill A when skill B is present can be measured separately from
  the effect of A when B is absent, which is what reveals synergies and
  interferences.
- The deterministic ordering of conditions (by bitmask value, then by name)
  is what allows a crashed run to resume without duplicating work. If the
  grid order varied between loads, a resume would not know which triples had
  already been attempted.
- Seeds are paired across conditions so task difficulty cancels out. The
  same seed number is used for the same task under different conditions,
  which means that any task-level variance (a hard instance, an unlucky
  initial state) affects all conditions equally and does not bias the
  comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .skills import count_tokens
from .types import Condition, Skill, Task

logger = logging.getLogger(__name__)


@dataclass
class FactorSpec:
    """One factor in the experimental design: a skill that can be present or absent.

    `name` is the human-readable label used in the design matrix. `skill_id`
    is the key in the skill registry. `kind` selects which variant to inject
    when this factor is active: 'real' (the actual skill), or one of the
    length-matched controls ('filler', 'generic', 'inverted', 'shuffled').
    """

    name: str
    skill_id: str
    kind: str = "real"


def full_factorial(
    factors: list[FactorSpec], registry: dict[str, Skill]
) -> list[Condition]:
    """Generate all 2^k combinations of `factors`, ordered by bitmask value.

    The returned list includes the empty condition (all factors off) as the
    baseline, plus one condition for every other bitmask from 1 to 2^k - 1.
    Condition names are zero-padded bitmasks (e.g., 'c00000', 'c00001', ...).
    The skill_ids tuple holds the ids whose bit is 1, sorted alphabetically
    for determinism. The `factors` dict maps factor names to boolean values.
    The `injected_tokens` field sums the token counts of the included skills.

    Why deterministic order matters: a dropped run resumes by skipping
    already-completed triples. If the condition order varied between loads,
    the skip logic would not know which triples correspond to which
    conditions, and work would be duplicated or omitted.
    """
    n = len(factors)
    conditions: list[Condition] = []
    for mask in range(1 << n):
        active = [factors[i] for i in range(n) if mask & (1 << i)]
        skill_ids = tuple(sorted(f.skill_id for f in active))
        factor_dict = {f.name: (mask & (1 << i)) != 0 for i, f in enumerate(factors)}
        tokens_sum = sum(registry[f.skill_id].tokens for f in active)
        name = f"c{mask:0{n}b}"
        conditions.append(
            Condition(
                name=name,
                skill_ids=skill_ids,
                factors=factor_dict,
                injected_tokens=tokens_sum,
            )
        )
    logger.info("generated %d full-factorial conditions for %d factors", len(conditions), n)
    return conditions


def single_skill_conditions(
    factors: list[FactorSpec], registry: dict[str, Skill]
) -> list[Condition]:
    """Generate the empty condition plus one condition per factor.

    This is the ablation design: each skill is tested alone, with no other
    skills present, so its standalone effect can be measured without
    confounding from interactions. The empty condition (name 'c_empty') is
    the shared baseline for all single-skill conditions.
    """
    n = len(factors)
    conditions: list[Condition] = []
    # Empty condition (baseline)
    empty_factors = {f.name: False for f in factors}
    conditions.append(
        Condition(
            name="c_empty", skill_ids=(), factors=empty_factors, injected_tokens=0
        )
    )
    # One condition per factor
    for factor in factors:
        skill_ids = (factor.skill_id,)
        factor_dict = {f.name: (f.name == factor.name) for f in factors}
        tokens = registry[factor.skill_id].tokens
        name = f"c_{factor.name}"
        conditions.append(
            Condition(
                name=name,
                skill_ids=skill_ids,
                factors=factor_dict,
                injected_tokens=tokens,
            )
        )
    logger.info("generated %d single-skill ablation conditions for %d factors", len(conditions), n)
    return conditions


def load_design(path: str) -> tuple[list[FactorSpec], list[Condition] | None]:
    """Load a design YAML file with `factors` and optional `conditions`.

    The file must contain a `factors` key with a list of {name, skill_id,
    kind} mappings. If a `conditions` key is present, it must be a list of
    {name, skill_ids} mappings, and those conditions are returned verbatim
    (factors dict and injected_tokens are left empty for custom designs).
    If `conditions` is absent, return None so the caller can generate the
    factorial or ablation grid.

    Why custom conditions are supported: some experiments test specific
    hypotheses that do not require the full factorial. A custom design can
    specify exactly which combinations to test, reducing cost while still
    answering the research question.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"design file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"design file {p} must contain a mapping")
    if "factors" not in data:
        raise ValueError(f"design file {p} must contain 'factors' key")

    factor_list = data["factors"]
    if not isinstance(factor_list, list):
        raise ValueError(f"'factors' in {p} must be a list")
    factors = [
        FactorSpec(
            name=str(f["name"]),
            skill_id=str(f["skill_id"]),
            kind=str(f.get("kind", "real")),
        )
        for f in factor_list
    ]

    custom = data.get("conditions")
    if custom is None:
        logger.info("loaded %d factors from %s, no custom conditions", len(factors), p)
        return factors, None

    if not isinstance(custom, list):
        raise ValueError(f"'conditions' in {p} must be a list")
    conditions = [
        Condition(
            name=str(c["name"]),
            skill_ids=tuple(str(sid) for sid in c["skill_ids"]),
            factors={},
            injected_tokens=0,
        )
        for c in custom
    ]
    logger.info("loaded %d factors and %d custom conditions from %s", len(factors), len(conditions), p)
    return factors, conditions


def assign_seeds(
    tasks: list[Task], conditions: list[Condition], seeds: int
) -> list[tuple[Task, Condition, int]]:
    """Generate the full experimental grid: task × condition × seed.

    The grid is returned in deterministic order: for each task (sorted by
    id), for each condition (sorted by name), for seed in range(seeds). This
    ordering is what makes resume-by-skipping sound: a crashed run can skip
    all triples up to the last completed one and pick up exactly where it
    left off, without duplicating work or missing triples.

    Why seeds are paired across conditions: the same seed number is used for
    the same task under different conditions. Any task-level variance (a hard
    instance, an unlucky initial state) then affects all conditions equally,
    so comparisons are not confounded by task difficulty.
    """
    sorted_tasks = sorted(tasks, key=lambda t: t.id)
    sorted_conditions = sorted(conditions, key=lambda c: c.name)
    grid: list[tuple[Task, Condition, int]] = []
    for task in sorted_tasks:
        for condition in sorted_conditions:
            for seed in range(seeds):
                grid.append((task, condition, seed))
    logger.info(
        "assigned grid: %d tasks × %d conditions × %d seeds = %d triples",
        len(sorted_tasks),
        len(sorted_conditions),
        seeds,
        len(grid),
    )
    return grid
