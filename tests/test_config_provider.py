"""Provider-specific behaviour of AgentConfig (vllm vs stepfun)."""

from __future__ import annotations

import json
import logging

import pytest

from skcompose.config import AgentConfig

# Exact payloads the harness sent before `provider` existed.
LEGACY_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "max_tokens": 2048,
}
LEGACY_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}

VLLM_ONLY = ("top_k", "min_p", "repetition_penalty", "chat_template_kwargs")


def test_vllm_default_dicts_byte_identical():
    cfg = AgentConfig()
    assert cfg.provider == "vllm"
    sp = cfg.sampling_params()
    eb = cfg.extra_body()
    assert sp == LEGACY_SAMPLING
    assert eb == LEGACY_EXTRA_BODY
    assert list(sp) == list(LEGACY_SAMPLING)
    assert json.dumps(sp) == json.dumps(LEGACY_SAMPLING)
    assert json.dumps(eb) == json.dumps(LEGACY_EXTRA_BODY)


def test_vllm_from_legacy_dict_byte_identical():
    legacy = {
        "max_completion_tokens": 1024,
        "temperature": 0.6,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "enable_thinking": True,
    }
    cfg = AgentConfig.from_dict(legacy)
    expected_sp = {
        "temperature": 0.6,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "max_tokens": 1024,
    }
    expected_eb = {"chat_template_kwargs": {"enable_thinking": True}}
    assert json.dumps(cfg.sampling_params()) == json.dumps(expected_sp)
    assert json.dumps(cfg.extra_body()) == json.dumps(expected_eb)


def test_stepfun_dicts_omit_vllm_keys():
    cfg = AgentConfig.from_dict({"provider": "stepfun"})
    sp = cfg.sampling_params()
    assert sp == {"temperature": 0.7, "top_p": 0.8, "max_tokens": 2048 * 8}
    for key in VLLM_ONLY:
        assert key not in sp
    assert "max_tokens" in sp
    assert cfg.extra_body() == {}


def test_stepfun_explicit_max_tokens_used():
    cfg = AgentConfig.from_dict({"provider": "stepfun", "max_tokens": 6000})
    assert cfg.sampling_params()["max_tokens"] == 6000


def test_resolved_max_tokens_derivation():
    assert AgentConfig().resolved_max_tokens() == 2048
    assert AgentConfig(max_completion_tokens=512).resolved_max_tokens() == 512
    assert AgentConfig(provider="stepfun").resolved_max_tokens() == 16384
    assert (AgentConfig(provider="stepfun", max_completion_tokens=512)
            .resolved_max_tokens() == 4096)
    assert AgentConfig(provider="stepfun", max_tokens=9000).resolved_max_tokens() == 9000
    assert AgentConfig(provider="vllm", max_tokens=3000).resolved_max_tokens() == 3000


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "100"])
def test_resolved_max_tokens_rejects_bad_explicit(bad):
    with pytest.raises(ValueError):
        AgentConfig(provider="stepfun", max_tokens=bad).resolved_max_tokens()


def test_estimate_cost_no_cache():
    cfg = AgentConfig(provider="stepfun")
    # 1000/1e6*1.00 + 0 + 900/1e6*2.70 = 0.001 + 0.00243
    assert cfg.estimate_cost_usd(1000, 0, 900) == pytest.approx(0.00343)


def test_estimate_cost_with_cache_hit():
    cfg = AgentConfig(provider="stepfun")
    # (10000-4000)/1e6*1.00 = 0.006
    # 4000/1e6*0.10        = 0.0004
    # 900/1e6*2.70         = 0.00243
    assert cfg.estimate_cost_usd(10000, 4000, 900) == pytest.approx(0.00883)


def test_estimate_cost_returns_float():
    assert isinstance(AgentConfig().estimate_cost_usd(0, 0, 0), float)


@pytest.mark.parametrize(
    "args",
    [(-1, 0, 0), (10, -1, 0), (10, 0, -5), (1.5, 0, 0), (10, True, 0), ("10", 0, 0)],
)
def test_estimate_cost_rejects_bad_counts(args):
    with pytest.raises(ValueError):
        AgentConfig().estimate_cost_usd(*args)


def test_estimate_cost_rejects_cached_over_prompt():
    with pytest.raises(ValueError):
        AgentConfig().estimate_cost_usd(100, 200, 0)


def test_bad_provider_raises():
    with pytest.raises(ValueError) as exc:
        AgentConfig.from_dict({"provider": "openai"})
    msg = str(exc.value)
    assert "vllm" in msg and "stepfun" in msg
    with pytest.raises(ValueError):
        AgentConfig(provider="bogus")


def test_stepfun_vllm_only_key_warns(caplog):
    caplog.set_level(logging.WARNING, logger="skcompose.config")
    cfg = AgentConfig.from_dict({"provider": "stepfun", "top_k": 50,
                                 "repetition_penalty": 1.1})
    warned = " ".join(r.getMessage() for r in caplog.records
                      if r.levelno == logging.WARNING)
    assert "top_k" in warned
    assert "repetition_penalty" in warned
    assert "top_k" not in cfg.sampling_params()
    assert "repetition_penalty" not in cfg.sampling_params()


def test_vllm_keys_do_not_warn_under_vllm(caplog):
    caplog.set_level(logging.WARNING, logger="skcompose.config")
    AgentConfig.from_dict({"top_k": 50, "min_p": 0.1})
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
