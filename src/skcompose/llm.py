"""LLM client wrappers for the skill-composition experiments.

Two implementations share one ``complete`` signature:

* ``LLMClient`` talks to any OpenAI-compatible server (for example vLLM). It is
  what real rollouts use.
* ``MockLLM`` replays a fixed script. It lets the agent loop, the logging and
  the analysis pipeline be tested without a GPU or a network. A harness bug
  that only shows up after hours of real rollouts is expensive.

Every sampling argument on ``complete`` defaults to ``None``, meaning "do not
send this on the wire" rather than "use some built-in default". vLLM applies
the model's own ``generation_config.json`` to any field the request omits
(Qwen3-8B ships ``top_p=0.95, top_k=20``), so a client that silently fills in
its own defaults, or silently omits a field, hands sampling control to
whichever default happened to be active on the server that day. Making every
field explicit and ``None``-means-omit means the *caller* — ultimately
``AgentConfig.sampling_params()`` — decides what is sent, and a run's sampler
is exactly what was logged for it, nothing more.

``chat_template_kwargs`` (used to flip ``enable_thinking`` off for a thinking
model) travels the same way: only sent when explicitly supplied, via
``extra_body``, alongside ``seed``.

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
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
        top_k: int | None,
        min_p: float | None,
        seed: int | None,
        stop: list[str] | str | None,
        chat_template_kwargs: dict[str, Any] | None,
    ) -> Any:
        """Issue a single request, sending only the fields that were given.

        ``temperature``, ``max_tokens``, ``top_p`` and ``stop`` are native
        OpenAI-schema fields, so an omitted one is passed as ``NOT_GIVEN``.
        ``top_k``, ``min_p``, ``seed`` and ``chat_template_kwargs`` are
        vLLM/server extensions outside the official schema, so they only ever
        travel inside ``extra_body`` and only when explicitly supplied.
        """
        extra_body: dict[str, Any] = {}
        if seed is not None:
            extra_body["seed"] = seed
        if chat_template_kwargs is not None:
            extra_body["chat_template_kwargs"] = chat_template_kwargs
        if top_k is not None:
            extra_body["top_k"] = top_k
        if min_p is not None:
            extra_body["min_p"] = min_p

        kwargs: dict[str, Any] = {
            "temperature": temperature if temperature is not None else self._not_given,
            "max_tokens": max_tokens if max_tokens is not None else self._not_given,
            "top_p": top_p if top_p is not None else self._not_given,
            "stop": stop if stop is not None else self._not_given,
        }

        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            extra_body=extra_body or self._not_given,
            **kwargs,
        )

    @staticmethod
    def _parse(resp: Any) -> dict[str, Any]:
        """Turn a response into a plain dict. Missing fields become empty values.

        ``content`` can be None (for example on a length cutoff or a
        tool-call reply). ``usage`` can be absent. Neither should crash a
        rollout. ``truncated`` is derived from ``finish_reason`` because a
        completion cut off by the token cap is a mechanical failure mode of
        the run, not a wrong answer from the model, and the two must be
        counted separately per condition.
        """
        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise ValueError("response contained no choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        text = getattr(message, "content", None) if message is not None else None
        usage = getattr(resp, "usage", None)
        finish_reason = getattr(choice, "finish_reason", None) or ""
        return {
            "text": text or "",
            "prompt_tokens": _usage_tokens(usage, "prompt_tokens"),
            "completion_tokens": _usage_tokens(usage, "completion_tokens"),
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
        }

    def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return ``{'text','prompt_tokens','completion_tokens','finish_reason','truncated'}``.

        Every sampling argument defaults to ``None``, meaning "do not send
        this" rather than "use a built-in default" — the caller (typically
        ``AgentConfig.sampling_params()`` plus ``AgentConfig.extra_body()``)
        decides what the sampler actually is, instead of inheriting whatever
        the server's ``generation_config.json`` happens to set.

        ``seed``, ``chat_template_kwargs``, ``top_k`` and ``min_p`` all travel
        via ``extra_body``, which some OpenAI-compatible servers reject
        outright (unknown-field errors) rather than ignoring unknown keys. So
        when a call using any of them fails, it is retried once with
        ``extra_body`` dropped entirely before normal backoff begins. Losing
        those extras on one attempt is better than losing the attempt.
        """
        used_extra_body = (
            seed is not None
            or chat_template_kwargs is not None
            or top_k is not None
            or min_p is not None
        )
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries):
            try:
                return self._parse(
                    self._create(
                        messages, temperature, max_tokens, top_p, top_k, min_p, seed, stop,
                        chat_template_kwargs,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - any failure is retried
                last_exc = exc
                if used_extra_body:
                    logger.warning(
                        "completion with extra_body failed (%s); retrying once without it", exc
                    )
                    try:
                        return self._parse(
                            self._create(
                                messages, temperature, max_tokens, top_p, None, None, None,
                                stop, None,
                            )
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

    It accepts (and ignores) the same sampling keyword arguments as
    ``LLMClient.complete`` so test code and dry runs stay source-compatible
    with the real client, and it always reports ``truncated: False`` since it
    never actually hits a length cutoff.
    """

    def __init__(self, script: list[str] | Callable[[list[dict[str, Any]], int], str]) -> None:
        self.script = script
        self.call_index = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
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
            "truncated": False,
        }
