from __future__ import annotations

import json

import pytest

from agentic.tools import (
    ToolDefinition,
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


def test_default_tool_registry_exposes_mcp_metadata() -> None:
    """The default registry can expose tools in MCP-compatible metadata form."""
    tool = next(
        item for item in default_tool_registry().mcp_tools() if item["name"] == "get_weather"
    )
    input_schema = tool["inputSchema"]

    assert isinstance(input_schema, dict)
    assert input_schema["type"] == "object"
    assert "location" in str(input_schema["properties"])
    assert tool["title"] == "Current weather"
    assert tool["annotations"] == {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    }
    assert tool["execution"] == {"taskSupport": "forbidden"}
    output_schema = tool["outputSchema"]
    assert isinstance(output_schema, dict)
    assert output_schema["type"] == "object"


def test_openai_tool_metadata_supports_programmatic_callers() -> None:
    """Safe local tools advertise current structured-output and caller metadata."""
    tool = next(
        item
        for item in default_tool_registry().openai_tools()
        if item["name"] == "get_current_utc_time"
    )

    assert tool["allowed_callers"] == ["direct", "programmatic"]
    output_schema = tool["output_schema"]
    assert isinstance(output_schema, dict)
    assert output_schema["additionalProperties"] is False


def test_registry_blocks_approval_gated_tool_until_approved() -> None:
    """Side-effecting tools fail closed unless the caller records approval."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="publish",
            description="Publish a draft.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=lambda: {"published": True},
            requires_approval=True,
        )
    )

    blocked = json.loads(registry.run("publish", {}))
    approved = json.loads(registry.run("publish", {}, approved=True))

    assert blocked["approval_required"] is True
    assert blocked["ok"] is False
    assert approved["ok"] is True
    assert approved["result"] == {"published": True}


def test_registry_metadata_order_is_deterministic() -> None:
    """Tool discovery order does not depend on registration order."""
    registry = ToolRegistry()
    for name in ("zeta", "alpha"):
        registry.register(
            ToolDefinition(
                name=name,
                description=name,
                parameters={"type": "object", "properties": {}},
                handler=lambda: {"ok": True},
            )
        )

    assert [tool["name"] for tool in registry.openai_tools()] == ["alpha", "zeta"]
    assert [tool["name"] for tool in registry.mcp_tools()] == ["alpha", "zeta"]


def test_registry_returns_json_for_unknown_tool() -> None:
    """Unknown tools are serialized as safe JSON errors."""
    result = json.loads(ToolRegistry().run("missing_tool", {}))

    assert result["ok"] is False
    assert result["error"] == "Unknown tool"


def test_travel_tools_return_deterministic_demo_data() -> None:
    """Travel notebook tools do not require external services."""
    assert "New York to Tokyo" in search_flights("New York", "Tokyo")
    assert "Tokyo" in search_hotels("Tokyo")
