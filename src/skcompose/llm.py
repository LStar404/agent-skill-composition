"""LLM client wrappers for the skill-composition experiments.

Two implementations share one ``complete`` signature:

* ``LLMClient`` talks to an OpenAI-compatible server, in one of two modes:

  - ``provider="vllm"`` (default) goes through the ``openai`` package. Its
    behaviour, parsing and return shape are unchanged.
  - ``provider="stepfun"`` talks to StepFun's OpenAI-compatible reasoning
    endpoint (``STEPFUN_BASE_URL``) over a small stdlib HTTP layer
    (``_http_post``). Tests monkeypatch that layer, so they never touch the
    network.

* ``MockLLM`` replays a fixed script, so the agent loop, logging and analysis
  can be tested without a GPU or a network. A harness bug that only appears
  after hours of real rollouts is expensive.

Every sampling argument on ``complete`` defaults to ``None``, meaning "do not
send this on the wire" rather than "use some built-in default". vLLM applies
the model's own ``generation_config.json`` to any field the request omits
(Qwen3-8B ships ``top_p=0.95, top_k=20``), so a client that silently fills in
defaults — or silently omits a field — hands sampling control to whichever
default happened to be active that day. Making every field explicit and
``None``-means-omit means the *caller* (ultimately
``AgentConfig.sampling_params()``) decides what is sent, and a run's sampler
is exactly what was logged for it.

StepFun specifics (measured against the live endpoint):

* The working channel is ``/step_plan/v1``. The plain ``/v1`` channel uses a
  separate pay-as-you-go quota and answers **402** for every model. So a 402 is
  billing/quota, not a model failure. It is retried like any other transport
  failure and never graded.
* A response carries ``content`` *and* ``reasoning``/``reasoning_content``. The
  reasoning can hold many ``<action>`` blocks (17 on one trivial prompt, against
  1 in ``content``). Only ``content`` is the answer; reasoning is never
  concatenated into ``text``.
* With a small ``max_tokens`` the reasoning can consume the whole budget,
  producing ``content == ""`` with ``finish_reason == "length"``. That is a hard
  ``LLMError`` (retrying the same budget cannot help), never a wrong answer.

Failure path (intended): every StepFun transport failure (HTTP 402/408/409/425/
429/5xx, connection/timeout errors, malformed bodies) is retried with
exponential backoff; when the retries run out it is raised as ``LLMError``. The
agent turns any exception into ``stopped_reason="error"`` with ``error`` set, and
the analysis excludes those as infrastructure failures. Running out of credit
mid-run therefore turns the remaining attempts into excluded errors rather than
silently biasing the cells that ran last.

The ``openai`` package is imported lazily, and only for ``provider="vllm"``, so
the analysis machine can import this module without installing it.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

SUBMIT_ACTION = "<action>submit</action>"

STEPFUN_BASE_URL = "https://api.stepfun.ai/step_plan/v1"
STEPFUN_KEY_ENV = "STEPFUN_API_KEY"
STEPFUN_KEY_FILE = "~/.dsh/secrets/stepfun_b.key"

# OpenCode Go gateway: serves many vendors behind one OpenAI-compatible endpoint.
# It requires an x-opencode-session header or it answers HTTP 400 MissingSessionID.
OPENCODE_BASE_URL = "https://opencode.ai/inference/go/v1"
OPENCODE_KEY_ENV = "OPENCODE_API_KEY"
OPENCODE_KEY_FILE = "~/.dsh/secrets/opencode.key"
OPENCODE_SESSION_HEADER = "x-opencode-session"
PROVIDERS: tuple[str, ...] = ("vllm", "stepfun", "opencode")

# 402 = billing/quota on the wrong channel or exhausted credit: retried, never graded.
_RETRYABLE_STATUS = frozenset({402, 408, 409, 425, 429})
_MAX_BACKOFF_S = 120.0
_BODY_SNIPPET_CHARS = 300

_DEFAULT_RETRY_BASE_S = 2.0
_DEFAULT_ANSWER_TOKEN_CAP = 2048
_VLLM_DEFAULT_MAX_RETRIES = 3
_STEPFUN_DEFAULT_MAX_RETRIES = 6

_BEARER_RE = re.compile(r"(?i)bearer\s+\S+")


class LLMError(Exception):
    """Raised when a completion still fails after every retry.

    One exception type lets the runner record the attempt as an infrastructure
    failure, so it is kept out of the success statistics instead of being
    counted as a model failure.
    """


class _MalformedResponse(Exception):
    """Internal: a 2xx body that is not a usable chat-completion (retried)."""


def _usage_tokens(usage: Any, name: str) -> int:
    """Read a token count from ``usage``, which may be missing or None."""
    if usage is None:
        return 0
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _is_retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUS or 500 <= status <= 599


def _http_post(url: str, headers: dict[str, str], body: bytes,
               timeout: float) -> tuple[int, bytes]:
    """POST ``body`` and return ``(status, raw_body)``.

    HTTP error statuses are returned, not raised, so the caller decides what to
    retry. Connection and timeout failures raise ``OSError`` subclasses. Tests
    replace this function and never reach the network.
    """
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https only
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read()
        except Exception:  # noqa: BLE001
            data = b""
        return int(exc.code), data or b""


def _resolve_api_key(explicit: str | None, env: str | None = None,
                     key_file: str | None = None, label: str = "StepFun") -> str:
    """Find a provider key: explicit arg, then env var, then key file.

    ``env``/``key_file`` default to the module constants **resolved at call
    time**, not at definition time, so tests that monkeypatch them work.

    ``"EMPTY"`` (the vLLM placeholder) counts as not given. The error message
    names the three sources and never contains key material.
    """
    env = STEPFUN_KEY_ENV if env is None else env
    key_file = STEPFUN_KEY_FILE if key_file is None else key_file
    if explicit is not None and explicit.strip() and explicit.strip() != "EMPTY":
        return explicit.strip()
    env_key = os.environ.get(env, "").strip()
    if env_key:
        return env_key
    path = Path(os.path.expanduser(str(key_file)))
    try:
        file_key = path.read_text(encoding="utf-8").strip()
    except OSError:
        file_key = ""
    if file_key:
        return file_key
    raise LLMError(
        f"{label} API key not found. Set one of: (1) the api_key argument of LLMClient, "
        f"(2) the {env} environment variable, "
        f"(3) the key file {key_file}."
    )


def _resolve_stepfun_key(explicit: str | None) -> str:
    """Backward-compatible wrapper: resolve the StepFun key."""
    return _resolve_api_key(explicit)


def _content_text(content: Any) -> str:
    """Return the visible answer text from ``message.content`` (str or parts list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text", "output_text"):
                value = part.get("text")
                if value:
                    parts.append(str(value))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


class LLMClient:
    """Thin, retrying wrapper around an OpenAI-compatible chat endpoint.

    Kept minimal so the experimental variable is the injected skill text and
    not hidden client behaviour. Retries exist only to absorb transient server
    errors, which would otherwise show up as noise in the success rates.

    ``max_retries`` semantics per provider:

    * ``vllm``: total attempts, default 3 — the same as before, so the vLLM path
      behaves identically.
    * ``stepfun``: retries *after* the first attempt, default 6 (7 requests at
      most), with backoff ``retry_base_s * 2**attempt`` plus jitter.

    When ``agent_config`` is given, its ``provider``, ``max_retries``,
    ``retry_base_s``, ``spend_cap_usd_per_rollout`` and ``answer_token_cap``
    fill any argument left at its default; its ``estimate_cost_usd`` prices
    StepFun calls and its ``resolved_max_tokens()`` supplies ``max_tokens`` when
    the caller sends none. Without a config, ``cost_usd`` is 0.0.

    The StepFun key lives only in a private attribute: never logged, never shown
    by ``repr``, never in a result dict, never in an exception message.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600,
        max_retries: int | None = None,
        provider: str = "vllm",
        retry_base_s: float = _DEFAULT_RETRY_BASE_S,
        spend_cap_usd_per_rollout: float | None = None,
        answer_token_cap: int = _DEFAULT_ANSWER_TOKEN_CAP,
        agent_config: Any = None,
        session_id: str | None = None,
    ) -> None:
        cfg = agent_config
        if cfg is not None:
            if provider == "vllm":
                provider = getattr(cfg, "provider", None) or provider
            if max_retries is None:
                max_retries = getattr(cfg, "max_retries", None)
            if retry_base_s == _DEFAULT_RETRY_BASE_S:
                cfg_base = getattr(cfg, "retry_base_s", None)
                if cfg_base is not None:
                    retry_base_s = cfg_base
            if spend_cap_usd_per_rollout is None:
                spend_cap_usd_per_rollout = getattr(cfg, "spend_cap_usd_per_rollout", None)
            if answer_token_cap == _DEFAULT_ANSWER_TOKEN_CAP:
                cfg_cap = getattr(cfg, "answer_token_cap", None)
                if cfg_cap is not None:
                    answer_token_cap = cfg_cap

        provider = str(provider).strip().lower()
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; expected one of "
                             + ", ".join(repr(p) for p in PROVIDERS))

        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.agent_config = cfg
        self.retry_base_s = max(0.0, float(retry_base_s))
        self.spend_cap_usd_per_rollout = (
            None if spend_cap_usd_per_rollout is None else float(spend_cap_usd_per_rollout)
        )
        self.answer_token_cap = (
            int(answer_token_cap) if answer_token_cap and int(answer_token_cap) > 0 else None
        )
        self.spent_usd = 0.0

        if provider == "vllm":
            import openai  # lazy import: the analysis box may not have it

            self.base_url = base_url
            self.max_retries = max(
                1, int(_VLLM_DEFAULT_MAX_RETRIES if max_retries is None else max_retries))
            self._not_given = openai.NOT_GIVEN
            self._client = openai.OpenAI(
                base_url=base_url,
                api_key="EMPTY" if api_key is None else api_key,
                timeout=timeout,
            )
            return

        if self.provider == "opencode":
            self.base_url = (base_url or OPENCODE_BASE_URL).rstrip("/")
            self.__api_key = _resolve_api_key(api_key, OPENCODE_KEY_ENV,
                                             OPENCODE_KEY_FILE, "OpenCode")
            # The gateway rejects requests without this header. It is a stable id,
            # not a credential, so it is public and can be logged.
            sid = session_id or getattr(cfg, "opencode_session", "") or ""
            self.session_id = (sid.strip() or f"skcompose-{uuid.uuid4().hex[:12]}")
        else:
            self.base_url = (base_url or STEPFUN_BASE_URL).rstrip("/")
            self.__api_key = _resolve_stepfun_key(api_key)
            self.session_id = None
        self.max_retries = max(
            0, int(_STEPFUN_DEFAULT_MAX_RETRIES if max_retries is None else max_retries))
        self._sleep: Callable[[float], None] = time.sleep
        self._warned_dropped = False

    def __repr__(self) -> str:
        return (f"LLMClient(provider={self.provider!r}, model={self.model!r}, "
                f"base_url={self.base_url!r})")

    def reset_spend(self) -> None:
        """Zero the per-rollout spend counter. Call at the start of each rollout."""
        self.spent_usd = 0.0

    def _cap_message(self) -> str:
        return (f"per-rollout spend cap exceeded: ${self.spent_usd:.6f} > "
                f"${float(self.spend_cap_usd_per_rollout or 0.0):.6f}")

    def _cost(self, prompt_tokens: int, cached_tokens: int,
              completion_tokens: int) -> float:
        fn = getattr(self.agent_config, "estimate_cost_usd", None)
        if fn is None:
            return 0.0
        try:
            return float(fn(prompt_tokens, cached_tokens, completion_tokens))
        except Exception as exc:  # noqa: BLE001 - a pricing bug must not zero the guard
            raise LLMError(f"cost estimation failed: {type(exc).__name__}: {exc}") from None

    def _redact(self, text: Any) -> str:
        out = str(text)
        key = getattr(self, "_LLMClient__api_key", None)
        if key:
            out = out.replace(key, "***")
        return _BEARER_RE.sub("Bearer ***", out)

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
        """Issue one request, sending only the fields that were given.

        ``temperature``, ``max_tokens``, ``top_p`` and ``stop`` are native
        OpenAI-schema fields, so an omitted one is passed as ``NOT_GIVEN``.
        ``top_k``, ``min_p``, ``seed`` and ``chat_template_kwargs`` are
        vLLM/server extensions outside the official schema, so they travel only
        inside ``extra_body`` and only when explicitly supplied.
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
        """Turn a vLLM response into a plain dict. Missing fields become empty.

        ``content`` can be None (length cutoff, tool-call reply) and ``usage``
        can be absent; neither should crash a rollout. ``truncated`` is derived
        from ``finish_reason`` because a completion cut off by the token cap is a
        mechanical failure of the run, not a wrong answer, and the two must be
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

    @staticmethod
    def _parse_stepfun(data: Any) -> dict[str, Any]:
        """Pull the answer-only fields out of a decoded StepFun body.

        Raises ``_MalformedResponse`` (retried) if the shape is unusable.
        ``reasoning``/``reasoning_content`` is only measured, never returned as
        text.
        """
        if not isinstance(data, dict):
            raise _MalformedResponse("body is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise _MalformedResponse("response contained no choices")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise _MalformedResponse("choice has no message object")
        text = _content_text(message.get("content"))
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        ctd = usage.get("completion_tokens_details")
        ptd = usage.get("prompt_tokens_details")
        return {
            "text": text,
            "reasoning_present": bool(reasoning.strip()),
            "prompt_tokens": _as_int(usage.get("prompt_tokens")),
            "completion_tokens": _as_int(usage.get("completion_tokens")),
            "reasoning_tokens": _as_int(ctd.get("reasoning_tokens")) if isinstance(ctd, dict) else 0,
            "cached_tokens": _as_int(ptd.get("cached_tokens")) if isinstance(ptd, dict) else 0,
            "finish_reason": choice.get("finish_reason") or "",
            "model": data.get("model") or "",
        }

    def _backoff(self, attempt: int) -> float:
        base = self.retry_base_s * (2 ** attempt)
        return min(base + random.uniform(0.0, base * 0.5), _MAX_BACKOFF_S)

    def _request_with_retries(self, body: bytes) -> dict[str, Any]:
        url = self.base_url + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Some gateways sit behind Cloudflare, which rejects the default
            # Python-urllib user agent with error 1010 "access denied based on
            # your browser's signature". Identify honestly rather than spoofing.
            "User-Agent": "skcompose/1.0 (+research harness)",
            "Authorization": "Bearer " + self.__api_key,
        }
        # The OpenCode gateway rejects a request without this header (HTTP 400
        # MissingSessionID). It is a stable id, not a credential.
        if getattr(self, "session_id", None):
            headers[OPENCODE_SESSION_HEADER] = self.session_id
        attempts = self.max_retries + 1
        last = "no attempt made"
        for attempt in range(attempts):
            try:
                status, raw = _http_post(url, headers, body, self.timeout)
            except (OSError, http.client.HTTPException) as exc:
                last = f"transport error: {type(exc).__name__}: {self._redact(exc)}"
            else:
                raw_text = raw if isinstance(raw, str) else bytes(raw or b"").decode(
                    "utf-8", errors="replace")
                if 200 <= status < 300:
                    try:
                        return self._parse_stepfun(json.loads(raw_text))
                    except (ValueError, _MalformedResponse) as exc:
                        last = f"malformed response body: {self._redact(exc)}"
                else:
                    snippet = self._redact(raw_text[:_BODY_SNIPPET_CHARS])
                    if _is_retryable_status(status):
                        hint = " (billing/quota, not a model failure)" if status == 402 else ""
                        last = f"HTTP {status}{hint}: {snippet}"
                    else:
                        raise LLMError(
                            f"non-retryable HTTP {status} from StepFun "
                            f"(model={self.model}, base_url={self.base_url}): {snippet}"
                        ) from None
            if attempt < attempts - 1:
                delay = self._backoff(attempt)
                logger.warning("stepfun attempt %d/%d failed (%s); sleeping %.1fs",
                               attempt + 1, attempts, last, delay)
                self._sleep(delay)
        raise LLMError(
            f"StepFun completion failed after {attempts} attempts "
            f"(model={self.model}, base_url={self.base_url}): {last}"
        ) from None

    def _complete_stepfun(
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
    ) -> dict[str, Any]:
        cap = self.spend_cap_usd_per_rollout
        if cap is not None and self.spent_usd > cap:
            raise LLMError(self._cap_message())

        dropped = [name for name, value in (("top_k", top_k), ("min_p", min_p),
                                            ("seed", seed),
                                            ("chat_template_kwargs", chat_template_kwargs))
                   if value is not None]
        if dropped and not self._warned_dropped:
            logger.warning("stepfun provider ignores unsupported fields: %s",
                           ", ".join(dropped))
            self._warned_dropped = True

        if max_tokens is None:
            resolver = getattr(self.agent_config, "resolved_max_tokens", None)
            if callable(resolver):
                resolved = resolver()
                if resolved is not None:
                    max_tokens = int(resolved)

        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        for name, value in (("temperature", temperature), ("top_p", top_p),
                            ("max_tokens", max_tokens), ("stop", stop)):
            if value is not None:
                payload[name] = value

        parsed = self._request_with_retries(json.dumps(payload).encode("utf-8"))

        cost = self._cost(parsed["prompt_tokens"], parsed["cached_tokens"],
                          parsed["completion_tokens"])
        # Billed tokens count against the guard even when the answer is unusable.
        self.spent_usd += cost

        text = parsed["text"]
        finish_reason = parsed["finish_reason"]
        answer_empty = not text.strip()
        if answer_empty and finish_reason == "length":
            raise LLMError("reasoning exhausted the completion budget "
                           "(finish_reason=length, empty answer)")
        if answer_empty:
            text = ""

        # Character proxy for a token cap: cheap and tokenizer-free, not exact.
        answer_truncated = False
        if self.answer_token_cap is not None and len(text) > self.answer_token_cap:
            text = text[: self.answer_token_cap]
            answer_truncated = True

        result = {
            "text": text,
            "prompt_tokens": parsed["prompt_tokens"],
            "completion_tokens": parsed["completion_tokens"],
            "reasoning_tokens": parsed["reasoning_tokens"],
            "cached_tokens": parsed["cached_tokens"],
            "cost_usd": cost,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "empty_answer_reasoning_only": answer_empty and parsed["reasoning_present"],
            "answer_truncated": answer_truncated,
            "model": parsed["model"],
        }
        if cap is not None and self.spent_usd > cap:
            raise LLMError(self._cap_message())
        return result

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
        """Return a completion dict.

        vLLM: ``{'text','prompt_tokens','completion_tokens','finish_reason','truncated'}``
        (unchanged). StepFun adds ``reasoning_tokens``, ``cached_tokens``,
        ``cost_usd``, ``empty_answer_reasoning_only``, ``answer_truncated`` and
        ``model`` (the name the server echoes back, so an alias change is
        visible).

        Every sampling argument defaults to ``None``, meaning "do not send this"
        rather than "use a built-in default" — the caller decides what the
        sampler is instead of inheriting the server's
        ``generation_config.json``.

        ``seed``, ``chat_template_kwargs``, ``top_k`` and ``min_p`` travel via
        ``extra_body``, which some OpenAI-compatible servers reject outright
        (unknown-field errors) rather than ignoring. So a failing call that used
        them is retried once with ``extra_body`` dropped before normal backoff
        begins: losing those extras on one attempt beats losing the attempt.
        """
        if self.provider in ("stepfun", "opencode"):
            return self._complete_stepfun(
                messages, temperature, max_tokens, top_p, top_k, min_p, seed, stop,
                chat_template_kwargs)

        used_extra_body = (seed is not None or chat_template_kwargs is not None
                           or top_k is not None or min_p is not None)
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries):
            try:
                return self._parse(self._create(
                    messages, temperature, max_tokens, top_p, top_k, min_p, seed, stop,
                    chat_template_kwargs))
            except Exception as exc:  # noqa: BLE001 - any failure is retried
                last_exc = exc
                if used_extra_body:
                    logger.warning(
                        "completion with extra_body failed (%s); retrying once without it", exc)
                    try:
                        return self._parse(self._create(
                            messages, temperature, max_tokens, top_p, None, None, None,
                            stop, None))
                    except Exception as exc2:  # noqa: BLE001
                        last_exc = exc2
                if attempt < self.max_retries - 1:
                    delay = min(0.5 * 2 ** attempt, 8.0)
                    logger.warning("completion attempt %d/%d failed (%s); sleeping %.1fs",
                                   attempt + 1, self.max_retries, last_exc, delay)
                    time.sleep(delay)
        raise LLMError(
            f"completion failed after {self.max_retries} attempts "
            f"(model={self.model}, base_url={self.base_url}): {last_exc}"
        ) from last_exc


class MockLLM:
    """Scripted stand-in for ``LLMClient`` with the same ``complete`` signature.

    It exists so the full agent loop can be tested without a model. When a list
    script runs out it returns a submit action, which guarantees any loop driven
    by the mock ends and a test can never hang.

    It accepts (and ignores) the same sampling keyword arguments as
    ``LLMClient.complete`` so test code and dry runs stay source-compatible, and
    always reports ``truncated: False`` since it never hits a length cutoff.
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
