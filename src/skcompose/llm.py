"""LLM client wrappers for the skill-composition experiments.

Two implementations share one ``complete`` signature:

* ``LLMClient`` talks to any OpenAI-compatible server (for example vLLM). It is
  what real rollouts use.
* ``MockLLM`` replays a fixed script. It lets the agent loop, the logging and
  the analysis pipeline be tested without a GPU or a network. A harness bug
  that only shows up after hours of real rollouts is expensive.

The ``openai`` package is imported lazily inside ``LLMClient.__init__``. That
way the analysis machine, which never calls a model, can import this module
without installing the package.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

SUBMIT_ACTION = "<action>submit</action>"


class LLMError(Exception):
    """Raised when a completion still fails after every retry.

    Using one exception type lets the rollout runner record the attempt as an
    infrastructure failure. It is then kept out of the success statistics
    instead of being counted as a model failure.
    """


def _usage_tokens(usage: Any, name: str) -> int:
    """Read a token count from ``usage``, which may be missing or None.

    Some OpenAI-compatible servers leave out ``usage``. Treating missing usage
    as 0 keeps the rollout going. Cost analyses can filter these attempts out
    later.
    """
    if usage is None:
        return 0
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class LLMClient:
    """Thin, retrying wrapper around an OpenAI-compatible chat endpoint.

    The wrapper is kept minimal so that the experimental variable is the
    injected skill text and not hidden client behaviour. Retries exist only
    to absorb transient server errors, which would otherwise show up as noise
    in the success rates.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 600,
        max_retries: int = 3,
    ) -> None:
        # Lazy import: the analysis box may not have `openai` installed.
        import openai

        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self._not_given = openai.NOT_GIVEN
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def _create(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        stop: list[str] | str | None,
        seed: int | None,
    ) -> Any:
        """Issue a single request. Pass ``seed`` only when one is given."""
        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            extra_body={"seed": seed} if seed is not None else self._not_given,
        )

    @staticmethod
    def _parse(resp: Any) -> dict[str, Any]:
        """Turn a response into a plain dict. Missing fields become empty values.

        ``content`` can be None (for example on a length cutoff or a
        tool-call reply). ``usage`` can be absent. Neither should crash a
        rollout.
        """
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise ValueError("response contained no choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        text = getattr(message, "content", None) if message is not None else None
        usage = getattr(resp, "usage", None)
        return {
            "text": text or "",
            "prompt_tokens": _usage_tokens(usage, "prompt_tokens"),
            "completion_tokens": _usage_tokens(usage, "completion_tokens"),
            "finish_reason": getattr(choice, "finish_reason", None) or "",
        }

    def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: int | None = None,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Return ``{'text','prompt_tokens','completion_tokens','finish_reason'}``.

        The seed is sent through ``extra_body`` because seeded sampling makes
        rollouts reproducible per seed. Some compatible servers reject unknown
        fields. So when a seeded call fails, it is retried once without the
        seed before normal backoff begins. Losing reproducibility is better
        than losing the attempt.
        """
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries):
            try:
                return self._parse(self._create(messages, temperature, max_tokens, stop, seed))
            except Exception as exc:  # noqa: BLE001 - any failure is retried
                last_exc = exc
                if seed is not None:
                    logger.warning(
                        "seeded completion failed (%s); retrying once without seed", exc
                    )
                    try:
                        return self._parse(
                            self._create(messages, temperature, max_tokens, stop, None)
                        )
                    except Exception as exc2:  # noqa: BLE001
                        last_exc = exc2
                if attempt < self.max_retries - 1:
                    delay = min(0.5 * 2**attempt, 8.0)
                    logger.warning(
                        "completion attempt %d/%d failed (%s); sleeping %.1fs",
                        attempt + 1,
                        self.max_retries,
                        last_exc,
                        delay,
                    )
                    time.sleep(delay)
        raise LLMError(
            f"completion failed after {self.max_retries} attempts "
            f"(model={self.model}, base_url={self.base_url}): {last_exc}"
        ) from last_exc


class MockLLM:
    """Scripted stand-in for ``LLMClient`` with the same ``complete`` signature.

    It exists so the full agent loop can be tested without a model. When a
    list script runs out, it returns a submit action. That guarantees any loop
    driven by the mock ends, so a test can never hang.
    """

    def __init__(self, script: list[str] | Callable[[list[dict[str, Any]], int], str]) -> None:
        self.script = script
        self.call_index = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: int | None = None,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """Return the next scripted reply with rough, length-based token counts."""
        if callable(self.script):
            text = self.script(messages, self.call_index)
        elif self.call_index < len(self.script):
            text = self.script[self.call_index]
        else:
            text = SUBMIT_ACTION
        self.call_index += 1
        text = text or ""
        prompt_tokens = sum(len(m.get("content") or "") // 4 for m in messages)
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(text) // 4,
            "finish_reason": "stop",
        }
