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
successes. Turning thinking off is a documented operating mode of the same
weights, applied identically to every condition, so it changes nothing about
what is being compared.

Providers
---------
``provider`` selects the backend:

* ``"vllm"`` (default) — the local vLLM/Qwen server. Its request payloads
  (``sampling_params()`` and ``extra_body()``) are byte-identical to what the
  harness sent before ``provider`` existed; any change there would silently
  invalidate comparisons with earlier runs.
* ``"stepfun"`` — StepFun Step Plan, an OpenAI-compatible hosted endpoint at
  ``https://api.stepfun.ai/step_plan/v1`` (the plain ``/v1`` channel is a
  separate pay-as-you-go quota and returns 402). Its models are *reasoning*
  models: the trace comes back in separate ``reasoning`` /
  ``reasoning_content`` fields and ``content`` can be empty when the
  completion budget was consumed by reasoning. ``step-5`` was measured at
  ~900 completion tokens per turn on a trivial prompt (887 of them
  reasoning), so ``max_tokens`` there is the TOTAL budget, reasoning plus
  answer, and defaults to ``max_completion_tokens * 8``. The visible answer
  is separately capped at parse time by ``answer_token_cap``. The OpenAI
  schema rejects the vLLM/Qwen extensions (``top_k``, ``min_p``,
  ``repetition_penalty``, ``chat_template_kwargs``), so they are never sent.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Allowed values of ``AgentConfig.provider``.
PROVIDERS: tuple[str, ...] = ("vllm", "stepfun", "opencode")

#: Hosted reasoning providers: OpenAI-schema payload only, total budget x8.
#: Both need the same handling; ``opencode`` additionally sends a session header.
_REASONING_PROVIDERS: tuple[str, ...] = ("stepfun", "opencode")

#: Multiplier applied to ``max_completion_tokens`` to derive the total
#: (reasoning + answer) budget for reasoning providers.
STEPFUN_BUDGET_MULTIPLIER: int = 8

#: Config keys that only mean something to the vLLM/Qwen backend. Under
#: ``provider: stepfun`` they are ignored (with a warning if supplied).
VLLM_ONLY_KEYS: tuple[str, ...] = (
    "top_k",
    "min_p",
    "enable_thinking",
    "repetition_penalty",
    "chat_template_kwargs",
)

_PRICE_KEYS: tuple[str, ...] = ("input", "cache_hit", "output")


def _check_provider(value: Any) -> str:
    if not isinstance(value, str) or value not in PROVIDERS:
        raise ValueError(f"unknown provider {value!r}; allowed: {sorted(PROVIDERS)}")
    return value


def _check_token_count(name: str, value: Any) -> int:
    # bool is a subclass of int; True/False are never a token count.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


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
    # --- provider selection (appended; existing defaults unchanged) -------
    #: ``"vllm"`` or ``"stepfun"``. ``"vllm"`` payloads must stay
    #: byte-identical to the pre-provider harness.
    provider: str = "vllm"
    #: TOTAL completion budget including reasoning. ``None`` = derive:
    #: stepfun -> ``max_completion_tokens * 8``; vllm -> ``max_completion_tokens``.
    max_tokens: int | None = None
    #: Cap on the *visible answer* applied at parse time, so a long reasoning
    #: trace cannot silently push the answer out of budget.
    answer_token_cap: int = 2048
    #: Transport retries. 402/429/5xx must be retried, never graded as a
    #: wrong answer.
    max_retries: int = 6
    retry_base_s: float = 2.0
    #: Guard so one pathological rollout cannot burn the budget.
    spend_cap_usd_per_rollout: float = 0.50
    #: StepFun ``step-5`` prices, USD per 1M tokens. Local bookkeeping only.
    price_per_mtok: dict[str, float] = field(
        default_factory=lambda: {"input": 1.00, "cache_hit": 0.10, "output": 2.70}
    )
    #: ``provider: opencode`` only: value of the ``x-opencode-session`` header
    #: (a stable id, not a credential). Empty = the client derives one per
    #: instance and exposes it as ``client.session_id``.
    opencode_session: str = ""

    def __post_init__(self) -> None:
        _check_provider(self.provider)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "AgentConfig":
        """Build from a dict. Unknown keys are ignored and missing ones use defaults.

        Being lenient means one YAML file can carry settings for other parts
        of the harness, and old configs still load after new fields are added.

        ``provider`` is validated: an unknown value raises ``ValueError``
        naming the allowed set. Under ``provider: stepfun``, any explicitly
        supplied vLLM-only key (see ``VLLM_ONLY_KEYS``) is logged as a
        warning and has no effect on the request payload.
        """
        d = d or {}
        provider = _check_provider(d.get("provider", "vllm"))
        if provider in _REASONING_PROVIDERS:
            for key in VLLM_ONLY_KEYS:
                if key in d:
                    logger.warning(
                        "AgentConfig: key %r is vLLM-only and is ignored for "
                        "provider 'stepfun'", key,
                    )
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            logger.debug("AgentConfig ignoring unknown keys: %s", unknown)
        return cls(**{k: v for k, v in d.items() if k in known})

    def resolved_max_tokens(self) -> int:
        """Return the TOTAL completion budget (reasoning + answer).

        An explicit ``max_tokens`` wins. Otherwise stepfun derives
        ``max_completion_tokens * 8`` (covers ~900 reasoning tokens/turn plus
        the answer, with headroom) and vllm uses ``max_completion_tokens``
        unchanged.
        """
        _check_provider(self.provider)
        if self.max_tokens is not None:
            return _check_positive_int("max_tokens", self.max_tokens)
        base = _check_positive_int("max_completion_tokens", self.max_completion_tokens)
        if self.provider in _REASONING_PROVIDERS:
            return base * STEPFUN_BUDGET_MULTIPLIER
        return base

    def sampling_params(self) -> dict[str, Any]:
        """Return exactly the sampler fields, ready to hand to an LLM client.

        This is the single source of truth for "what sampling parameters did
        this rollout use". Logging this dict alongside the rollout output
        means the sampler is always recorded, never just assumed from
        whatever the server's defaults happened to be.

        For ``vllm`` the dict (keys, order, values) is identical to the
        pre-provider harness. For ``stepfun`` only OpenAI-schema fields are
        returned: the OpenAI schema rejects ``top_k``, ``min_p`` and
        ``repetition_penalty``, so sending them would fail the request rather
        than change sampling.
        """
        if self.provider in _REASONING_PROVIDERS:
            return {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.resolved_max_tokens(),
            }
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": self.resolved_max_tokens(),
        }

    def extra_body(self) -> dict[str, Any]:
        """Return the ``chat_template_kwargs`` payload controlling thinking mode.

        Kept separate from ``sampling_params`` because it is not a sampler
        setting — it changes how the chat template renders the prompt, not how
        tokens are sampled from the resulting logits.

        For ``stepfun`` this is ``{}``: ``chat_template_kwargs`` is a vLLM
        extension the OpenAI schema rejects, and reasoning there is always on.
        """
        if self.provider in _REASONING_PROVIDERS:
            return {}
        return {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}

    def estimate_cost_usd(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate request cost in USD from token counts and ``price_per_mtok``.

        ``(prompt - cached)/1e6*input + cached/1e6*cache_hit + completion/1e6*output``.
        ``cached_tokens`` is the cache-hit subset of ``prompt_tokens``. Invalid
        counts or prices raise ``ValueError`` rather than yielding a nonsense cost.
        """
        prompt = _check_token_count("prompt_tokens", prompt_tokens)
        cached = _check_token_count("cached_tokens", cached_tokens)
        completion = _check_token_count("completion_tokens", completion_tokens)
        if cached > prompt:
            raise ValueError(
                f"cached_tokens ({cached}) cannot exceed prompt_tokens ({prompt})")
        prices = self.price_per_mtok
        if not isinstance(prices, dict):
            raise ValueError(f"price_per_mtok must be a dict, got {type(prices).__name__}")
        rates: dict[str, float] = {}
        for key in _PRICE_KEYS:
            if key not in prices:
                raise ValueError(f"price_per_mtok missing key {key!r}")
            rate = prices[key]
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
                raise ValueError(
                    f"price_per_mtok[{key!r}] must be a non-negative number, got {rate!r}")
            rates[key] = float(rate)
        return (
            (prompt - cached) / 1e6 * rates["input"]
            + cached / 1e6 * rates["cache_hit"]
            + completion / 1e6 * rates["output"]
        )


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
        raise ValueError(
            f"config file {p} must contain a mapping, got {type(data).__name__}")
    return data
