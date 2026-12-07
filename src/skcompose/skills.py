"""The skill corpus and its length-matched placebo controls.

Each real skill document lives at `data/corpus/pstack/<skill-id>/SKILL.md`.
Injecting it into a prompt is the experimental treatment, so the bytes of
`Skill.text` must be fully deterministic: the same frontmatter and body
always produce the exact same string, with no incidental whitespace or
ordering differences that could confound a treatment effect with a
formatting accident.

Alongside each real skill, a sibling file may hold a control variant with
the same base name and a different suffix:

    SKILL.l1.md  -> "filler"   off-topic text in skill-like formatting
    SKILL.l2.md  -> "generic"  bland, non-actionable advice
    SKILL.l4.md  -> "inverted" the same directives, flipped
    SKILL.l5.md  -> "shuffled" the same words, scrambled order

These controls isolate what the skill's *content* contributes versus what
merely adding tokens, structure, or skill-shaped formatting contributes.
Any control file may be absent for any skill -- that is normal corpus
authoring, not a bug -- so missing controls are skipped silently and must
never prevent the real skill from loading.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .types import Skill

logger = logging.getLogger(__name__)

_BULLET_RE = re.compile(r"^\s*[-*]\s")
_CONTROL_SUFFIXES = {
    "l1": "filler",
    "l2": "generic",
    "l4": "inverted",
    "l5": "shuffled",
}

# Cached tiktoken encoder. `None` means "not yet tried", `False` means
# "tried and unavailable" -- both distinct from a real encoder object, so
# we only attempt the import once per process.
_encoder: Any = None


def _parse_frontmatter(content: str, label: str) -> tuple[str, str, str]:
    """Split `content` into (name, description, body).

    The body is everything after the closing `---`, with leading blank
    lines stripped. Any failure to find or parse the frontmatter is
    non-fatal: it is logged and the directory label is used as the name
    with an empty description, so one bad file never breaks a corpus load.
    """
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        logger.warning("%s: no frontmatter delimiter found; using id as name", label)
        return label, "", content.lstrip("\n")
    close_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            close_idx = i
            break
    if close_idx is None:
        logger.warning("%s: unterminated frontmatter; using id as name", label)
        return label, "", content.lstrip("\n")
    fm_text = "".join(lines[1:close_idx])
    body = "".join(lines[close_idx + 1 :]).lstrip("\n")
    try:
        meta = yaml.safe_load(fm_text) or {}
        if not isinstance(meta, dict):
            raise ValueError("frontmatter did not parse to a mapping")
    except Exception as exc:  # malformed YAML must never raise out of the loader
        logger.warning("%s: malformed frontmatter (%s); using id as name", label, exc)
        return label, "", body
    name = str(meta.get("name", label))
    description = str(meta.get("description", ""))
    return name, description, body


def _build_skill(skill_id: str, name: str, description: str, body: str, kind: str) -> Skill:
    # Byte-exact format -- this is the prompt text actually injected, so it
    # must not vary between loads of the same inputs.
    text = f"## Skill: {name}\n\n{description}\n\n{body}"
    return Skill(
        id=skill_id,
        name=name,
        description=description,
        body=body,
        text=text,
        tokens=count_tokens(text),
        structure=structure_signature(text),
        kind=kind,
    )


def load_skills(corpus_root: str | os.PathLike[str]) -> dict[str, Skill]:
    """Load every real skill under `corpus_root/<skill-id>/SKILL.md`.

    Skills are returned keyed by directory name (the skill id). A missing
    or malformed file for one skill is logged and skipped; it never stops
    the rest of the corpus from loading.
    """
    root = Path(corpus_root)
    skills: dict[str, Skill] = {}
    if not root.is_dir():
        logger.warning("corpus root not found: %s", root)
        return skills
    for skill_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        skill_id = skill_dir.name
        skill_path = skill_dir / "SKILL.md"
        if not skill_path.is_file():
            logger.warning("%s: no SKILL.md; skipping", skill_id)
            continue
        content = skill_path.read_text(encoding="utf-8")
        name, description, body = _parse_frontmatter(content, skill_id)
        skills[skill_id] = _build_skill(skill_id, name, description, body, kind="real")
    logger.info("loaded %d skills from %s", len(skills), root)
    return skills


def load_controls(corpus_root: str | os.PathLike[str]) -> dict[str, dict[str, Skill]]:
    """Load control variants, kept separate so a missing control is harmless.

    Returns skill_id -> kind -> Skill. A skill with no control files at all
    is simply absent from the outer dict (callers should use `.get(id, {})`).
    """
    root = Path(corpus_root)
    controls: dict[str, dict[str, Skill]] = {}
    if not root.is_dir():
        logger.warning("corpus root not found: %s", root)
        return controls
    for skill_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        skill_id = skill_dir.name
        by_kind: dict[str, Skill] = {}
        for suffix, kind in _CONTROL_SUFFIXES.items():
            control_path = skill_dir / f"SKILL.{suffix}.md"
            if not control_path.is_file():
                continue  # missing control variants are normal; skip silently
            content = control_path.read_text(encoding="utf-8")
            name, description, body = _parse_frontmatter(content, f"{skill_id}/{suffix}")
            by_kind[kind] = _build_skill(skill_id, name, description, body, kind=kind)
        if by_kind:
            controls[skill_id] = by_kind
    return controls


def count_tokens(text: str | None, tokenizer: Any | None = None) -> int:
    """Estimate a token count for `text`. Never raises.

    If `tokenizer` (anything with `.encode`) is given, it is used directly.
    Otherwise we lazily import tiktoken and cache a cl100k_base encoder at
    module level. This is only a *relative* proxy for length-matching --
    the model actually served in these experiments is Qwen, whose real
    tokenizer is not available here, so absolute counts should not be
    treated as exact prompt-token accounting. If tiktoken is unavailable,
    we fall back to a crude chars/3.5 heuristic.
    """
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text))
        except Exception as exc:
            logger.warning("supplied tokenizer failed (%s); falling back", exc)

    global _encoder
    if _encoder is None:
        try:
            import tiktoken

            _encoder = tiktoken.get_encoding("cl100k_base")
        except Exception as exc:
            logger.warning("tiktoken unavailable (%s); using char-based estimate", exc)
            _encoder = False

    if _encoder:
        try:
            return len(_encoder.encode(text))
        except Exception as exc:
            logger.warning("tiktoken encode failed (%s); using char-based estimate", exc)

    return max(1, round(len(text) / 3.5))


def structure_signature(text: str | None) -> dict[str, int]:
    """Count countable structural features of `text`. Pure, no I/O."""
    text = text or ""
    lines = text.splitlines()
    headers = sum(1 for line in lines if line.lstrip().startswith("#"))
    bullets = sum(1 for line in lines if _BULLET_RE.match(line))
    codeblocks = text.count("```") // 2
    return {
        "headers": headers,
        "bullets": bullets,
        "codeblocks": codeblocks,
        "chars": len(text),
        "tokens": count_tokens(text),
    }


def match_length(
    target_tokens: int, candidates: list[str], count_fn: Any = count_tokens
) -> tuple[str, int]:
    """Return the candidate text whose token count is closest to `target_tokens`."""
    if not candidates:
        raise ValueError("match_length: candidates list is empty; nothing to match against")
    best_text, best_count, best_diff = candidates[0], count_fn(candidates[0]), None
    for candidate in candidates:
        count = count_fn(candidate)
        diff = abs(count - target_tokens)
        if best_diff is None or diff < best_diff:
            best_text, best_count, best_diff = candidate, count, diff
    return best_text, best_count


def assert_matched(
    real: Skill, control: Skill, tok_tol: float = 0.02, struct_tol: float = 0.25
) -> bool:
    """Verify `control` is a valid length/structure-matched placebo for `real`.

    This is the integrity check that makes a length-matched control
    meaningful: if a "control" quietly differs from the real skill in token
    count or in gross structure (headers, bullets, code blocks), any effect
    attributed to the real skill's *content* could really just be an effect
    of its length or shape. Raises ValueError naming the skill and the
    offending field on the first violation found; returns True otherwise.
    """
    denom = max(real.tokens, 1)
    tok_rel = abs(control.tokens - real.tokens) / denom
    if tok_rel > tok_tol:
        raise ValueError(
            f"{real.id}: control '{control.kind}' tokens={control.tokens} deviates "
            f"{tok_rel:.1%} from real tokens={real.tokens} (tolerance {tok_tol:.1%})"
        )
    for field_name, real_val in real.structure.items():
        control_val = control.structure.get(field_name, 0)
        if real_val == 0:
            if control_val != 0:
                raise ValueError(
                    f"{real.id}: control '{control.kind}' field '{field_name}'={control_val} "
                    f"but real value is 0 (must be exactly 0)"
                )
            continue
        rel = abs(control_val - real_val) / real_val
        if rel > struct_tol:
            raise ValueError(
                f"{real.id}: control '{control.kind}' field '{field_name}'={control_val} "
                f"deviates {rel:.1%} from real value={real_val} (tolerance {struct_tol:.1%})"
            )
    return True


def build_injection(
    skill_ids: Sequence[str],
    registry: Mapping[str, Skill],
    order: Sequence[str] | None = None,
) -> str:
    """Build the injected prompt block for a set of skill ids.

    An empty sequence returns `""` -- this is the no-skill control condition
    and must be byte-identical across every run, which it is since no
    lookup or formatting happens. Otherwise, skill texts are joined with a
    blank line, in `order` if supplied, else sorted by id for determinism.
    Raises KeyError naming the missing id if a requested skill is absent.
    """
    if not skill_ids:
        return ""
    ids = list(order) if order is not None else sorted(skill_ids)
    texts = []
    for skill_id in ids:
        if skill_id not in registry:
            raise KeyError(skill_id)
        texts.append(registry[skill_id].text)
    return "\n\n".join(texts)
