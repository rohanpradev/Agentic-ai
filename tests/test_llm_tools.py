from __future__ import annotations

import json

import pytest

from agentic.tools import (
    ToolRegistry,
    default_tool_registry,
    get_weather,
    search_flights,
    search_hotels,
)


def test_weather_without_api_key_uses_clear_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weather returns a deterministic configuration result without secrets."""
    monkeypatch.setenv("OPENWEATHER_API_KEY", "")

    result = get_weather("Bengaluru")

    assert result["ok"] is False
    assert result["source"] == "offline-fallback"
    assert result["error"] == "OPENWEATHER_API_KEY is not configured"


def test_default_tool_registry_exposes_weather_tool() -> None:
    """The default registry exposes the simple local tools."""
    tool_names = {tool["name"] for tool in default_tool_registry().openai_tools()}

    assert "get_weather" in tool_names
    assert "get_current_utc_time" in tool_names


def test_registry_returns_json_for_unknown_tool() -> None:
    """Unknown tools are serialized as safe JSON errors."""
    result = json.loads(ToolRegistry().run("missing_tool", {}))

    assert result["ok"] is False
    assert result["error"] == "Unknown tool"


def test_travel_tools_return_deterministic_demo_data() -> None:
    """Travel notebook tools do not require external services."""
    assert "New York to Tokyo" in search_flights("New York", "Tokyo")
    assert "Tokyo" in search_hotels("Tokyo")
