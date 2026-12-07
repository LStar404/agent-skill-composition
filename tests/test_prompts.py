"""Tests for prompt building, action parsing, config and the mock LLM."""

from __future__ import annotations

from skcompose.config import AgentConfig
from skcompose.llm import MockLLM
from skcompose.prompts import (
    SYSTEM_PREAMBLE,
    build_system_prompt,
    parse_action,
)


def test_empty_skill_block_is_exact_preamble() -> None:
    assert build_system_prompt("") == SYSTEM_PREAMBLE


def test_nonempty_skill_block_appended() -> None:
    block = "## Skill\nDo things."
    out = build_system_prompt(block)
    assert out == SYSTEM_PREAMBLE + "\n\n" + block
    assert out.startswith(SYSTEM_PREAMBLE)


def test_parse_normal_block() -> None:
    assert parse_action("notes <action>ls -la</action>") == ("bash", "ls -la")


def test_parse_last_block_wins() -> None:
    text = "<action>echo one</action> then <action>echo two</action>"
    assert parse_action(text) == ("bash", "echo two")


def test_parse_uppercase_tags() -> None:
    assert parse_action("<ACTION>pwd</ACTION>") == ("bash", "pwd")


def test_parse_whitespace_payload() -> None:
    assert parse_action("<action>   \n\t </action>") == (None, None)


def test_parse_submit_with_spaces() -> None:
    assert parse_action("<action> submit </action>") == ("submit", None)


def test_parse_no_block() -> None:
    assert parse_action("just thinking out loud") == (None, None)


def test_parse_multiline_payload_keeps_newlines() -> None:
    text = "<action>\ncd src\npython -m pytest -q\n</action>"
    kind, payload = parse_action(text)
    assert kind == "bash"
    assert payload == "cd src\npython -m pytest -q"
    assert "\n" in payload


def test_agent_config_from_dict() -> None:
    cfg = AgentConfig.from_dict({"max_turns": 5, "bogus": 1})
    defaults = AgentConfig()
    assert cfg.max_turns == 5
    assert cfg.bash_timeout == defaults.bash_timeout
    assert cfg.max_observation_chars == defaults.max_observation_chars
    assert cfg.max_completion_tokens == defaults.max_completion_tokens
    assert cfg.temperature == defaults.temperature
    assert cfg.token_cap == defaults.token_cap
    assert cfg.verify_timeout == defaults.verify_timeout


def test_mock_llm_script_then_submit() -> None:
    llm = MockLLM(["<action>ls</action>", "<action>cat a.py</action>"])
    msgs = [{"role": "user", "content": "hello world!"}]
    r1 = llm.complete(msgs)
    r2 = llm.complete(msgs)
    r3 = llm.complete(msgs)
    r4 = llm.complete(msgs)
    assert r1["text"] == "<action>ls</action>"
    assert r2["text"] == "<action>cat a.py</action>"
    assert r3["text"] == "<action>submit</action>"
    assert r4["text"] == "<action>submit</action>"
    assert r1["prompt_tokens"] == len("hello world!") // 4
    assert r1["completion_tokens"] == len(r1["text"]) // 4
    assert r1["finish_reason"] == "stop"
    assert llm.call_index == 4
