"""Agent configuration and YAML loading.

Budgets live in one dataclass so every rollout records the same, explicit
limits. Different turn or token caps across conditions would confound the
skill comparison.

Sampling is part of that same contract. vLLM applies the model's own
``generation_config.json`` (Qwen3-8B ships ``top_p=0.95, top_k=20``) to any
request field that is left unset. A run whose sampler is partly chosen by an
invisible server-side default is not reproducible: two "identical" conditions
could silently sample differently depending on which server-side defaults
happened to be in effect. So every sampler field the harness cares about
(``temperature, top_p, top_k, min_p, max_tokens``) is a named, explicit field
on ``AgentConfig`` with a config-level default, and ``sampling_params()``
hands back exactly those fields so a caller never has to guess which ones to
send versus let the server decide.

``enable_thinking`` exists for the same reason, scoped to the chat template:
Qwen3-8B is a *thinking* model that, by default, opens every turn with a
``<think>...</think>`` block before any content. With a small completion cap
that block alone exhausts the budget and the model never reaches an
``<action>`` tag — in one measured run, 42 rollouts produced 0 actions and 0
successes. Raising the cap instead makes every turn slow (~2 minutes of
decode) and, worse, a long completion plus a growing transcript can exceed
``max_model_len`` a few turns in, so a run fails outright with a 400 instead
of finishing. Turning thinking off is a documented operating mode of the same
weights, applied identically to every condition, so it changes nothing about
what is being compared — it just keeps completions short enough to fit the
turn and token budgets. ``extra_body()`` turns that single flag into the
``chat_template_kwargs`` payload the server expects.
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

    max_turns: int = 16
    bash_timeout: int = 60
    max_observation_chars: int = 4000
    max_completion_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    enable_thinking: bool = False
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

    def sampling_params(self) -> dict[str, Any]:
        """Return exactly the sampler fields, ready to hand to an LLM client.

        This is the single source of truth for "what sampling parameters did
        this rollout use". Logging this dict alongside the rollout output
        means the sampler is always recorded, never just assumed from
        whatever the server's defaults happened to be.
        """
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": self.max_completion_tokens,
        }

    def extra_body(self) -> dict[str, Any]:
        """Return the ``chat_template_kwargs`` payload controlling thinking mode.

        Kept separate from ``sampling_params`` because it is not a sampler
        setting — it changes how the chat template renders the prompt, not
        how tokens are sampled from the resulting logits.
        """
        return {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}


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
