from __future__ import annotations

import asyncio
import importlib
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import agentic.llm as llm_module
from agentic.llm import (
    LLMClient,
    LLMConfig,
    OfflineChatModel,
    create_dspy_lm,
    create_llm,
    hash_safety_identifier,
    timed_llm_call,
)
from agentic.tools import ToolDefinition, ToolPayload, ToolRegistry


def test_llm_client_uses_offline_fallback_without_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The LLM wrapper remains usable without an API key."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = LLMClient(config=LLMConfig(model="test-model"))

    output = client.call("  hello  ")

    assert "[offline-fallback]" in output
    assert "model=test-model" in output
    assert "prompt_len=5" in output


def test_llm_client_lists_tools_in_offline_tool_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool mode surfaces the configured tool names in fallback mode."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = LLMClient(config=LLMConfig(model="test-model"))

    output = client.call_with_tools(
        "weather in Bengaluru",
        hosted_tools=[{"type": "web_search"}],
    )

    assert "tools=get_current_utc_time, get_weather, web_search" in output


def test_llm_config_reads_new_responses_runtime_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses runtime options are environment-configurable."""
    monkeypatch.setenv("OPENAI_TEXT_VERBOSITY", "low")
    monkeypatch.setenv("OPENAI_MAX_TOOL_CALLS", "7")
    monkeypatch.setenv("OPENAI_PARALLEL_TOOL_CALLS", "true")
    monkeypatch.setenv("OPENAI_REASONING_MODE", "pro")
    monkeypatch.setenv("OPENAI_REASONING_CONTEXT", "all_turns")
    monkeypatch.setenv("OPENAI_PROMPT_CACHE_KEY", "agentic-v1")
    monkeypatch.setenv("OPENAI_PROMPT_CACHE_MODE", "explicit")
    monkeypatch.setenv("OPENAI_PROMPT_CACHE_TTL", "30m")
    monkeypatch.setenv("OPENAI_SAFETY_IDENTIFIER", "hashed-user")
    monkeypatch.setenv("OPENAI_STORE", "false")
    monkeypatch.setenv("OPENAI_INCLUDE_ENCRYPTED_REASONING", "true")

    config = LLMConfig.from_env()

    assert config.text_verbosity == "low"
    assert config.max_tool_calls == 7
    assert config.parallel_tool_calls is True
    assert config.reasoning_mode == "pro"
    assert config.reasoning_context == "all_turns"
    assert config.prompt_cache_key == "agentic-v1"
    assert config.prompt_cache_mode == "explicit"
    assert config.prompt_cache_ttl == "30m"
    assert config.safety_identifier == "hashed-user"
    assert config.store is False
    assert config.include_encrypted_reasoning is True


def test_llm_builds_gpt_56_request_with_explicit_cache_breakpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Current Responses controls are composed into one well-formed request."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    config = LLMConfig(
        model="gpt-5.6",
        reasoning_effort="max",
        reasoning_mode="pro",
        reasoning_context="all_turns",
        prompt_cache_mode="explicit",
        prompt_cache_ttl="30m",
        safety_identifier="safe-user",
        previous_response_id="resp_previous",
        max_tool_calls=4,
        parallel_tool_calls=True,
        store=False,
    )
    client = LLMClient(config=config)

    request = client._build_response_request(
        input_items="Do the work.",
        instructions="Stable agent policy.",
        tools=[{"type": "web_search"}],
        background=True,
    )

    assert request["reasoning"] == {
        "effort": "max",
        "mode": "pro",
        "context": "all_turns",
    }
    assert request["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
    assert request["input"][0]["role"] == "developer"
    cache_breakpoint = request["input"][0]["content"][0]["prompt_cache_breakpoint"]
    assert cache_breakpoint == {"mode": "explicit"}
    assert request["safety_identifier"] == "safe-user"
    assert request["previous_response_id"] == "resp_previous"
    assert request["max_tool_calls"] == 4
    assert request["parallel_tool_calls"] is True
    assert request["background"] is True
    assert request["store"] is True


def test_tool_loop_preserves_call_id_and_fails_closed_for_program_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider caller linkage reaches the host policy instead of becoming direct."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = LLMClient(config=LLMConfig(model="test-model"), offline=True)
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="direct_only",
            description="A direct-call-only local tool.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: {"ok": True},
            read_only=True,
            destructive=False,
            allowed_callers=("direct",),
        )
    )
    responses = iter(
        (
            SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="direct_only",
                        arguments="{}",
                        call_id="call-program-1",
                        caller={"type": "program"},
                    )
                ],
                output_text="",
            ),
            SimpleNamespace(output=[], output_text="finished safely"),
        )
    )

    def fake_create_response(
        input_items: str | list[Any],
        instructions: str | None,
        tools: list[ToolPayload],
        *,
        background: bool = False,
        include_previous_response: bool = True,
    ) -> object:
        _ = (input_items, instructions, tools, background, include_previous_response)
        return next(responses)

    monkeypatch.setattr(client, "_create_response", fake_create_response)

    output = client._run_tool_loop("run it", None, registry, [])

    assert output == "finished safely"
    record = registry.call_records()[0]
    assert record.call_id == "call-program-1"
    assert record.caller == "programmatic"
    assert record.outcome == "blocked"
    assert record.policy.outcome == "deny"


def test_background_response_is_deterministic_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit offline mode prevents paid calls even when credentials exist."""
    monkeypatch.setenv("OPENAI_API_KEY", "configured-but-unused")
    client = LLMClient(config=LLMConfig(model="test-model"), offline=True)

    first = client.start_background("Research agent protocols.")
    second = client.start_background("Research agent protocols.")

    assert first == second
    assert first.status == "completed"
    assert first.terminal is True
    assert first.source == "offline-fallback"
    assert first.output is not None


def test_safety_identifier_is_stable_and_privacy_preserving() -> None:
    """Raw application user IDs are never sent as safety identifiers."""
    identifier = hash_safety_identifier("person@example.com")

    assert identifier == hash_safety_identifier("person@example.com")
    assert identifier != "person@example.com"
    assert len(identifier) == 64


def test_timed_llm_call_reports_fallback_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timing metadata identifies offline fallback calls."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = LLMClient(config=LLMConfig(model="test-model"))

    result = timed_llm_call(client, "hello")

    assert result.source == "offline-fallback"
    assert result.output_length > 0


def test_create_llm_returns_offline_model_without_openai_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notebook LLM factory has a deterministic credential-free path."""
    monkeypatch.setenv("OPENAI_API_KEY", "")

    model = create_llm()

    assert isinstance(model, OfflineChatModel)


def test_create_dspy_lm_falls_back_when_optional_dependency_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSPy-specific notebooks remain importable without the DSPy extra."""
    monkeypatch.setattr(llm_module, "import_module", _missing_optional_module("dspy"))

    model = asyncio.run(create_dspy_lm())

    assert isinstance(model, OfflineChatModel)


def _missing_optional_module(module_name: str) -> Callable[..., ModuleType]:
    def import_or_raise(name: str, package: str | None = None) -> ModuleType:
        if name == module_name:
            raise ImportError(name)
        return importlib.import_module(name, package)

    return import_or_raise
