"""Offline tests for the StepFun channel of LLMClient. No network access."""

from __future__ import annotations

import json
import sys
import types
import urllib.request
from types import SimpleNamespace

import pytest

from skcompose import llm
from skcompose.llm import LLMClient, LLMError

FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0123456789abcdef"
PRICES = {"input": 0.5, "cache_hit": 0.1, "output": 2.0}


class FakeCfg:
    provider = "stepfun"
    max_retries = 6
    retry_base_s = 0.0
    spend_cap_usd_per_rollout = None
    answer_token_cap = 2048
    max_tokens = 4096
    price_per_mtok = PRICES

    def resolved_max_tokens(self) -> int:
        return self.max_tokens

    def estimate_cost_usd(self, prompt_tokens, cached_tokens, completion_tokens) -> float:
        p = self.price_per_mtok
        return ((prompt_tokens - cached_tokens) * p["input"]
                + cached_tokens * p["cache_hit"]
                + completion_tokens * p["output"]) / 1e6


def expected_cost(prompt, cached, completion) -> float:
    return ((prompt - cached) * 0.5 + cached * 0.1 + completion * 2.0) / 1e6


def body(content="<action>submit</action>", reasoning="", finish="stop", prompt=1000,
         cached=400, completion=600, reasoning_tokens=500, model="step-5-echo",
         reasoning_key="reasoning"):
    message = {"role": "assistant", "content": content}
    if reasoning:
        message[reasoning_key] = reasoning
    data = {
        "id": "x",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }
    return 200, json.dumps(data).encode("utf-8")


def err(status, text="error"):
    return status, json.dumps({"error": {"message": text}}).encode("utf-8")


MSGS = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)


@pytest.fixture
def transport(monkeypatch):
    state = {"responses": [], "calls": []}

    def fake_post(url, headers, payload, timeout):
        state["calls"].append({"url": url, "headers": dict(headers),
                               "body": json.loads(payload)})
        if not state["responses"]:
            raise AssertionError("no scripted response left")
        r = state["responses"].pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(llm, "_http_post", fake_post)
    return state


def make_client(monkeypatch, cfg=None, **kw):
    monkeypatch.setenv("STEPFUN_API_KEY", FAKE_KEY)
    client = LLMClient(
        llm.STEPFUN_BASE_URL, "step-5", provider="stepfun",
        agent_config=cfg or FakeCfg(), retry_base_s=0.0, **kw,
    )
    monkeypatch.setattr(client, "_sleep", lambda s: None)
    return client


def test_answer_only_parsing_and_usage(monkeypatch, transport):
    transport["responses"] = [
        body(content="<action>submit</action>",
             reasoning="thinking <action>evil</action> more <action>evil</action>")
    ]
    client = make_client(monkeypatch)
    out = client.complete(MSGS, temperature=0.6, top_p=0.95, max_tokens=1024)

    assert out["text"] == "<action>submit</action>"
    assert "evil" not in out["text"]
    assert out["text"].count("<action>") == 1
    assert out["reasoning_tokens"] == 500
    assert out["cached_tokens"] == 400
    assert out["prompt_tokens"] == 1000
    assert out["completion_tokens"] == 600
    assert out["cost_usd"] == pytest.approx(expected_cost(1000, 400, 600), abs=1e-9)
    assert out["model"] == "step-5-echo"
    assert out["finish_reason"] == "stop"
    assert out["truncated"] is False
    assert out["empty_answer_reasoning_only"] is False
    assert out["answer_truncated"] is False
    assert client.spent_usd == pytest.approx(out["cost_usd"], abs=1e-12)

    call = transport["calls"][0]
    assert call["url"] == llm.STEPFUN_BASE_URL + "/chat/completions"
    assert call["body"]["max_tokens"] == 1024
    assert set(call["body"]) == {"model", "messages", "temperature", "top_p", "max_tokens"}
    assert FAKE_KEY not in json.dumps(out)


def test_reasoning_content_key_also_ignored(monkeypatch, transport):
    transport["responses"] = [
        body(content="<action>submit</action>", reasoning="<action>evil</action>",
             reasoning_key="reasoning_content")
    ]
    out = make_client(monkeypatch).complete(MSGS)
    assert out["text"] == "<action>submit</action>"


def test_empty_content_reasoning_only_stop(monkeypatch, transport):
    transport["responses"] = [body(content="", reasoning="long thoughts", finish="stop")]
    out = make_client(monkeypatch).complete(MSGS)
    assert out["empty_answer_reasoning_only"] is True
    assert out["text"] == ""
    assert out["truncated"] is False


def test_empty_content_length_is_hard_error(monkeypatch, transport):
    transport["responses"] = [body(content="", reasoning="ran out", finish="length")]
    client = make_client(monkeypatch)
    with pytest.raises(LLMError, match="reasoning exhausted the completion budget"):
        client.complete(MSGS, max_tokens=32)
    assert len(transport["calls"]) == 1  # not retried


@pytest.mark.parametrize("status", [402, 429, 500, 503])
def test_retry_then_success(monkeypatch, transport, status):
    transport["responses"] = [err(status), body()]
    out = make_client(monkeypatch).complete(MSGS)
    assert out["text"] == "<action>submit</action>"
    assert len(transport["calls"]) == 2


@pytest.mark.parametrize("status", [402, 429, 500])
def test_retry_exhaustion_raises_without_key(monkeypatch, transport, status):
    transport["responses"] = [err(status, f"echo Bearer {FAKE_KEY}") for _ in range(7)]
    client = make_client(monkeypatch)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS)
    assert len(transport["calls"]) == 7
    assert str(status) in str(ei.value)
    assert FAKE_KEY not in str(ei.value)


def test_last_allowed_retry_succeeds(monkeypatch, transport):
    transport["responses"] = [err(402) for _ in range(6)] + [body()]
    out = make_client(monkeypatch).complete(MSGS)
    assert out["text"] == "<action>submit</action>"
    assert len(transport["calls"]) == 7


def test_connection_and_malformed_json_are_retried(monkeypatch, transport):
    transport["responses"] = [
        ConnectionResetError("reset"),
        TimeoutError("timed out"),
        (200, b"{not json"),
        (200, json.dumps({"choices": []}).encode()),
        body(),
    ]
    out = make_client(monkeypatch).complete(MSGS)
    assert out["text"] == "<action>submit</action>"
    assert len(transport["calls"]) == 5


def test_non_retryable_status_fails_fast_and_redacts(monkeypatch, transport):
    transport["responses"] = [err(401, f"bad key {FAKE_KEY}")]
    client = make_client(monkeypatch)
    with pytest.raises(LLMError) as ei:
        client.complete(MSGS)
    assert len(transport["calls"]) == 1
    assert "401" in str(ei.value)
    assert FAKE_KEY not in str(ei.value)
    assert FAKE_KEY not in repr(client)


def test_spend_guard(monkeypatch, transport):
    per_call = expected_cost(1000, 400, 600)
    transport["responses"] = [body(), body(), body()]
    client = make_client(monkeypatch, spend_cap_usd_per_rollout=0.002)
    client.complete(MSGS)
    with pytest.raises(LLMError, match=r"per-rollout spend cap exceeded: \$"):
        client.complete(MSGS)
    assert client.spent_usd == pytest.approx(2 * per_call, abs=1e-12)

    n = len(transport["calls"])
    with pytest.raises(LLMError, match="spend cap"):
        client.complete(MSGS)
    assert len(transport["calls"]) == n  # refused before sending

    client.reset_spend()
    assert client.spent_usd == 0.0
    out = client.complete(MSGS)
    assert out["text"] == "<action>submit</action>"


def test_spend_guard_tiny_cap(monkeypatch, transport):
    transport["responses"] = [body()]
    client = make_client(monkeypatch, spend_cap_usd_per_rollout=1e-9)
    with pytest.raises(LLMError, match="per-rollout spend cap exceeded"):
        client.complete(MSGS)


def _key_used(transport) -> str:
    return transport["calls"][-1]["headers"]["Authorization"].split(" ", 1)[1]


def test_key_resolution_order(monkeypatch, transport, tmp_path):
    key_file = tmp_path / "stepfun_b.key"
    key_file.write_text("  file-key-456 \n", encoding="utf-8")
    monkeypatch.setattr(llm, "STEPFUN_KEY_FILE", str(key_file))

    monkeypatch.delenv("STEPFUN_API_KEY", raising=False)
    c = LLMClient(llm.STEPFUN_BASE_URL, "step-5", provider="stepfun")
    transport["responses"] = [body()]
    c.complete(MSGS)
    assert _key_used(transport) == "file-key-456"

    monkeypatch.setenv("STEPFUN_API_KEY", "env-key-123")
    c = LLMClient(llm.STEPFUN_BASE_URL, "step-5", provider="stepfun")
    transport["responses"] = [body()]
    c.complete(MSGS)
    assert _key_used(transport) == "env-key-123"

    c = LLMClient(llm.STEPFUN_BASE_URL, "step-5", provider="stepfun",
                  api_key="explicit-789")
    transport["responses"] = [body()]
    c.complete(MSGS)
    assert _key_used(transport) == "explicit-789"
    assert "explicit-789" not in repr(c)


def test_missing_key_names_sources(monkeypatch, tmp_path):
    monkeypatch.delenv("STEPFUN_API_KEY", raising=False)
    monkeypatch.setattr(llm, "STEPFUN_KEY_FILE",
                        str(tmp_path / "absent" / "stepfun_b.key"))
    with pytest.raises(LLMError) as ei:
        LLMClient(llm.STEPFUN_BASE_URL, "step-5", provider="stepfun")
    msg = str(ei.value)
    assert "api_key" in msg
    assert "STEPFUN_API_KEY" in msg
    assert "stepfun_b.key" in msg
    assert FAKE_KEY not in msg


def test_answer_cap_trims(monkeypatch, transport):
    transport["responses"] = [body(content="x" * 50), body(content="short")]
    client = make_client(monkeypatch, answer_token_cap=10)
    out = client.complete(MSGS)
    assert out["text"] == "x" * 10
    assert out["answer_truncated"] is True
    out = client.complete(MSGS)
    assert out["text"] == "short"
    assert out["answer_truncated"] is False


class _FakeOpenAI:
    instances: list = []

    def __init__(self, base_url, api_key, timeout):
        self.base_url, self.api_key, self.timeout = base_url, api_key, timeout
        self.calls: list = []
        self.response = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        _FakeOpenAI.instances.append(self)

    def _create(self, **kw):
        self.calls.append(kw)
        return self.response


def test_vllm_path_unchanged(monkeypatch):
    def no_http(*a, **k):
        raise AssertionError("vllm path must not use the stepfun transport")

    monkeypatch.setattr(llm, "_http_post", no_http)
    fake = types.ModuleType("openai")
    fake.NOT_GIVEN = object()
    fake.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)

    client = LLMClient("http://localhost:8000/v1", "Qwen3-8B")
    assert client.provider == "vllm"
    assert client.max_retries == 3
    inner = client._client
    assert inner.api_key == "EMPTY"

    text = "<think>plan</think>\n<action>submit</action>"
    inner.response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                 finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=123, completion_tokens=45),
    )
    out = client.complete(MSGS, temperature=0.7,
                          chat_template_kwargs={"enable_thinking": False})
    assert out == {
        "text": text,
        "prompt_tokens": 123,
        "completion_tokens": 45,
        "finish_reason": "stop",
        "truncated": False,
    }
    sent = inner.calls[-1]
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert sent["top_p"] is fake.NOT_GIVEN
    assert sent["max_tokens"] is fake.NOT_GIVEN

    inner.response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None),
                                 finish_reason="length")],
        usage=None,
    )
    out = client.complete(MSGS)
    assert out == {
        "text": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "finish_reason": "length",
        "truncated": True,
    }
    assert inner.calls[-1]["extra_body"] is fake.NOT_GIVEN
