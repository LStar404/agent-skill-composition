"""Agent configuration and YAML loading.

Budgets live in one dataclass so every rollout records the same, explicit
limits. Different turn or token caps across conditions would confound the
skill comparison.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Per-rollout budgets and sampling settings for the agent loop."""

    max_turns: int = 20
    bash_timeout: int = 60
    max_observation_chars: int = 3000
    max_completion_tokens: int = 1024
    temperature: float = 0.7
    token_cap: int = 200000
    verify_timeout: int = 120

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "AgentConfig":
        """Build from a dict. Unknown keys are ignored and missing ones use defaults.

        Being lenient means one YAML file can carry settings for other parts
        of the harness, and old configs still load after new fields are added.
        """
        d = d or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            logger.debug("AgentConfig ignoring unknown keys: %s", unknown)
        return cls(**{k: v for k, v in d.items() if k in known})


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dict.

    A missing file raises ``ValueError`` that names the path. A run that
    silently fell back to defaults would produce data that looks valid but
    used the wrong settings.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"config file not found: {p}")
    import yaml  # lazy: only needed when configs are actually loaded

    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config file {p} must contain a mapping, got {type(data).__name__}")
    return data
