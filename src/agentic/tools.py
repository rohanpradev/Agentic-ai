"""Small, typed tools that can be exposed to an LLM."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import httpx
from dotenv import load_dotenv

ToolArguments = dict[str, object]
ToolPayload = dict[str, object]
ToolHandler = Callable[..., ToolPayload]
WeatherUnits = Literal["celsius", "fahrenheit"]
ToolCaller = Literal["direct", "programmatic"]
ToolTaskSupport = Literal["forbidden", "optional", "required"]

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """OpenAI-compatible function tool metadata and local handler."""

    name: str
    description: str
    parameters: ToolPayload
    handler: ToolHandler
    output_schema: ToolPayload | None = None
    title: str | None = None
    read_only: bool = False
    destructive: bool = True
    idempotent: bool = False
    open_world: bool = True
    requires_approval: bool = False
    allowed_callers: tuple[ToolCaller, ...] = ("direct",)
    defer_loading: bool = False
    task_support: ToolTaskSupport = "forbidden"

    def to_openai_tool(self) -> ToolPayload:
        """Return the JSON schema shape expected by the Responses API."""
        payload: ToolPayload = {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }
        if self.output_schema is not None:
            payload["output_schema"] = self.output_schema
        if self.allowed_callers:
            payload["allowed_callers"] = list(self.allowed_callers)
        if self.defer_loading:
            payload["defer_loading"] = True
        return payload

    def to_mcp_tool(self) -> ToolPayload:
        """Return MCP-style tool metadata for interoperable agent clients."""
        payload: ToolPayload = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "idempotentHint": self.idempotent,
                "openWorldHint": self.open_world,
            },
            "execution": {"taskSupport": self.task_support},
        }
        if self.title is not None:
            payload["title"] = self.title
        if self.output_schema is not None:
            payload["outputSchema"] = self.output_schema
        return payload


class ToolRegistry:
    """A small registry that maps model tool calls to local Python functions."""

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        """Register a tool definition by name."""
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        self._tools[definition.name] = definition

    def openai_tools(self) -> list[ToolPayload]:
        """Return all registered tools in OpenAI Responses API format."""
        return [self._tools[name].to_openai_tool() for name in sorted(self._tools)]

    def mcp_tools(self) -> list[ToolPayload]:
        """Return all registered tools in MCP-compatible metadata format."""
        return [self._tools[name].to_mcp_tool() for name in sorted(self._tools)]

    def run(
        self,
        name: str,
        arguments: Mapping[str, object] | str | None,
        *,
        approved: bool = False,
    ) -> str:
        """Run a tool and return a JSON string suitable for function_call_output."""
        tool = self._tools.get(name)
        if tool is None:
            return _json({"ok": False, "tool": name, "error": "Unknown tool"})
        if tool.requires_approval and not approved:
            return _json(
                {
                    "ok": False,
                    "tool": name,
                    "error": "Approval required",
                    "approval_required": True,
                }
            )

        try:
            parsed_arguments = _parse_arguments(arguments)
            result = tool.handler(**parsed_arguments)
        except (TypeError, ValueError) as exc:
            return _json({"ok": False, "tool": name, "error": str(exc)})
        except Exception as exc:  # pragma: no cover
            return _json({"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"})

        return _json({"ok": True, "tool": name, "result": result})


def get_current_utc_time() -> ToolPayload:
    """Return the current UTC time without requiring any external service."""
    return {
        "ok": True,
        "source": "system-clock",
        "timezone": "UTC",
        "iso8601": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def get_weather(location: str, units: WeatherUnits = "celsius") -> ToolPayload:
    """Return current weather from OpenWeather when configured."""
    load_dotenv()
    normalized_location = location.strip()
    normalized_units = _normalize_units(units)

    if not normalized_location:
        return {"ok": False, "source": "validation", "error": "location is required"}

    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {
            "ok": False,
            "source": "offline-fallback",
            "location": normalized_location,
            "units": normalized_units,
            "error": "OPENWEATHER_API_KEY is not configured",
        }

    try:
        data = _fetch_openweather(normalized_location, normalized_units, api_key)
    except httpx.HTTPStatusError as exc:
        return {
            "ok": False,
            "source": "openweather",
            "location": normalized_location,
            "status_code": exc.response.status_code,
            "error": "OpenWeather request failed",
        }
    except (httpx.HTTPError, ValueError) as exc:
        return {
            "ok": False,
            "source": "openweather",
            "location": normalized_location,
            "error": str(exc),
        }

    return _weather_payload(data, normalized_location, normalized_units)


def search_flights(
    origin: str,
    destination: str,
    departure_date: str | None = None,
    return_date: str | None = None,
) -> str:
    """Return deterministic sample flight options for notebook tool demos."""
    dates = f" departing {departure_date}" if departure_date else ""
    if return_date:
        dates = f"{dates} returning {return_date}"
    return (
        f"Sample flights from {origin} to {destination}{dates}: "
        "AI101 at 09:30, AI205 at 14:10, AI309 at 20:45."
    )


def search_hotels(location: str, nights: int = 5, budget_usd: float | None = None) -> str:
    """Return deterministic sample hotel options for notebook tool demos."""
    budget = f" under ${budget_usd:,.0f}" if budget_usd else ""
    return (
        f"Sample hotels in {location} for {nights} nights{budget}: "
        "Central Studio, Transit Business Hotel, Riverside Suites."
    )


def default_tool_registry() -> ToolRegistry:
    """Create the default local tool registry for LLM calls."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="get_current_utc_time",
            description="Get the current date and time in UTC.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=get_current_utc_time,
            output_schema={
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "source": {"type": "string"},
                    "timezone": {"type": "string"},
                    "iso8601": {"type": "string"},
                },
                "required": ["ok", "source", "timezone", "iso8601"],
                "additionalProperties": False,
            },
            title="Current UTC time",
            read_only=True,
            destructive=False,
            idempotent=False,
            open_world=False,
            allowed_callers=("direct", "programmatic"),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_weather",
            description=(
                "Get current weather for a city or place using OpenWeather. "
                "Returns a configuration error when OPENWEATHER_API_KEY is missing."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or place name, for example Bengaluru or New York.",
                    },
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit to return.",
                    },
                },
                "required": ["location", "units"],
                "additionalProperties": False,
            },
            handler=get_weather,
            output_schema={
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "source": {"type": "string"},
                    "location": {"type": "string"},
                    "units": {"type": "string"},
                    "error": {"type": "string"},
                },
                "required": ["ok", "source"],
                "additionalProperties": True,
            },
            title="Current weather",
            read_only=True,
            destructive=False,
            idempotent=True,
            open_world=True,
            allowed_callers=("direct", "programmatic"),
        )
    )
    return registry


def _fetch_openweather(location: str, units: WeatherUnits, api_key: str) -> Mapping[str, object]:
    openweather_units = "imperial" if units == "fahrenheit" else "metric"
    params = {
        "q": location,
        "appid": api_key,
        "units": openweather_units,
    }
    timeout_seconds = _env_float("OPENWEATHER_TIMEOUT_SECONDS", 10.0)
    base_url = os.getenv("OPENWEATHER_BASE_URL", OPENWEATHER_URL)

    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()

    if not isinstance(data, Mapping):
        raise ValueError("OpenWeather returned an unexpected payload")
    return data


def _weather_payload(
    data: Mapping[str, object],
    location: str,
    units: WeatherUnits,
) -> ToolPayload:
    main = _as_mapping(data.get("main"))
    wind = _as_mapping(data.get("wind"))
    sys = _as_mapping(data.get("sys"))
    weather_items = data.get("weather")
    description = None

    if isinstance(weather_items, list) and weather_items:
        first_weather = _as_mapping(weather_items[0])
        description_value = first_weather.get("description")
        if isinstance(description_value, str):
            description = description_value

    name_value = data.get("name")
    name = name_value if isinstance(name_value, str) and name_value else location
    country_value = sys.get("country")
    country = country_value if isinstance(country_value, str) else None

    return {
        "ok": True,
        "source": "openweather",
        "location": {"query": location, "name": name, "country": country},
        "units": units,
        "temperature": _number(main, "temp"),
        "feels_like": _number(main, "feels_like"),
        "humidity": _number(main, "humidity"),
        "wind_speed": _number(wind, "speed"),
        "description": description,
    }


def _parse_arguments(arguments: Mapping[str, object] | str | None) -> ToolArguments:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        if not arguments.strip():
            return {}
        decoded = json.loads(arguments)
        if not isinstance(decoded, Mapping):
            raise ValueError("Tool arguments must decode to an object")
        return {str(key): value for key, value in decoded.items()}
    return {str(key): value for key, value in arguments.items()}


def _json(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, default=str, sort_keys=True)


def _normalize_units(units: str) -> WeatherUnits:
    normalized = units.strip().lower()
    if normalized in {"fahrenheit", "imperial"}:
        return "fahrenheit"
    return "celsius"


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _as_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    return {}


def _number(mapping: Mapping[str, object], key: str) -> float | None:
    value = mapping.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None
