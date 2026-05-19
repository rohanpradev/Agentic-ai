from __future__ import annotations

import pytest

from agentic.llm import LLMClient, LLMConfig, OfflineChatModel, create_llm, timed_llm_call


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

    output = client.call_with_tools("weather in Bengaluru")

    assert "tools=get_current_utc_time, get_weather" in output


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
