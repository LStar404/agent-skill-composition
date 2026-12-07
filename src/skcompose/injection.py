"""Resolving and building the text injected for one condition at one layer.

The control ladder (real / filler / generic / inverted / shuffled) exists
to tell apart what a skill's *content* contributes from what merely
occupying the same slot in the prompt, in the same shape, contributes.

What must share a layer is the *contrast*, not the run. Within one
condition every active factor sits on the same row of the ladder (the
condition's layer wins over each factor's own ``FactorSpec.kind``, except
at "real", where each factor's own kind decides), so a cell never mixes
rows. A run, however, may hold conditions at *different* layers -- and
should, when the goal is a content-vs-control contrast: placing a
real-document cell and its length-matched-control cell in the same run
measures the contrast against one shared baseline. Computing that contrast
across separate runs confounds document content with run-to-run drift
(Study 1: the no-document baseline differed by 5-8 pp between the
``--layer real`` and ``--layer generic`` runs).

A requested control document that is missing from the corpus must never
silently turn into *no* injection -- that would collapse a control
condition into the no-skill baseline and corrupt the design. Missing
controls are logged and fall back to the real skill text instead.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .skills import count_tokens
from .types import Condition, Skill

if TYPE_CHECKING:  # pragma: no cover - import only used for type hints
    from .design import FactorSpec

logger = logging.getLogger(__name__)


def resolve_kind(spec_kind: str, layer: str) -> str:
    """Resolve which document variant to inject for one factor.

    The layer wins whenever it is not "real": a condition executed at e.g.
    layer="generic" must inject the generic control for *every* active
    factor, regardless of what each factor's own ``kind`` says, so that
    every active factor in that condition sits on the same row of the
    control ladder. Only at layer="real" -- where there is no override in
    play -- does the factor's own kind decide (this lets a design still
    mark one factor as e.g. "inverted" by default while everything else is
    real).
    """
    if layer != "real":
        return layer
    return spec_kind


def build_injection_for_condition(
    condition: Condition,
    specs: list["FactorSpec"],
    registry: dict[str, Skill],
    controls: dict[str, dict[str, Skill]],
    layer: str = "real",
) -> tuple[str, int]:
    """Build the injected text for `condition` at the given `layer`.

    For each factor whose skill is active in this condition, the kind to
    inject is picked via `resolve_kind`. When that kind is not "real", the
    corresponding control document is looked up in
    `controls[skill_id][kind]`; if it is missing, a warning is logged and
    the real document is used instead -- a control condition must never
    silently inject nothing. Texts are joined in the same canonical order
    as `skills.build_injection` (sorted by skill id) with "\\n\\n".

    An empty condition (no active skills) returns `("", 0)`.
    """
    if not condition.skill_ids:
        return "", 0

    specs_by_skill = {spec.skill_id: spec for spec in specs if spec.skill_id in condition.skill_ids}

    texts: list[str] = []
    for skill_id in sorted(condition.skill_ids):
        spec = specs_by_skill.get(skill_id)
        kind = resolve_kind(spec.kind, layer) if spec is not None else "real"

        if kind != "real":
            skill_controls = controls.get(skill_id, {})
            control = skill_controls.get(kind)
            if control is not None:
                texts.append(control.text)
                continue
            logger.warning(
                "condition %s: no '%s' control for skill '%s'; falling back to the real "
                "document (missing control, never injecting nothing)",
                condition.name, kind, skill_id,
            )
            # fall through to the real-document lookup below

        if skill_id not in registry:
            raise KeyError(skill_id)
        texts.append(registry[skill_id].text)

    text = "\n\n".join(texts)
    return text, count_tokens(text)


def available_layers(controls: dict[str, dict[str, Skill]]) -> list[str]:
    """Return the sorted set of control kinds present in `controls`, plus "real"."""
    kinds: set[str] = {"real"}
    for by_kind in controls.values():
        kinds.update(by_kind.keys())
    return sorted(kinds)
