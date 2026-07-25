"""Small, typed tools that can be exposed to an LLM."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Literal

import httpx
from dotenv import load_dotenv

ToolArguments = dict[str, object]
ToolPayload = dict[str, object]
ToolHandler = Callable[..., ToolPayload]
WeatherUnits = Literal["celsius", "fahrenheit"]
ToolCaller = Literal["direct", "programmatic"]
ToolTaskSupport = Literal["forbidden", "optional", "required"]
ToolPolicyOutcome = Literal["allow", "deny", "require_approval"]
ToolCallOutcome = Literal["executed", "replayed", "blocked"]

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Trusted application context used to authorize one tool call.

    Keep this context outside model-generated arguments. A host or control plane
    should populate it from authenticated identity, approval, and run state.
    """

    run_id: str
    principal_id: str
    caller: ToolCaller = "direct"
    scopes: frozenset[str] = field(default_factory=frozenset)
    approval_id: str | None = None
    idempotency_key: str | None = None
    max_tool_calls: int | None = None
    call_id: str | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous execution identities and invalid budgets."""
        if not self.run_id.strip():
            raise ValueError("run_id is required")
        if not self.principal_id.strip():
            raise ValueError("principal_id is required")
        if self.max_tool_calls is not None and self.max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive when provided")


@dataclass(frozen=True, slots=True)
class ToolPolicyDecision:
    """One explicit authorization decision made before tool execution."""

    outcome: ToolPolicyOutcome
    reason: str
    missing_scopes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """Audit-safe record of a governed tool-call attempt."""

    sequence: int
    run_id: str
    call_id: str | None
    principal_id: str
    tool_name: str
    caller: ToolCaller
    policy: ToolPolicyDecision
    outcome: ToolCallOutcome
    approved: bool
    idempotency_key_present: bool
    ok: bool
    duration_seconds: float

    def to_otel_attributes(self) -> dict[str, str | int | float | bool]:
        """Return dependency-free OpenTelemetry GenAI-style span attributes."""
        attributes: dict[str, str | int | float | bool] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": self.tool_name,
            "gen_ai.tool.type": "function",
            "agentic.run.id": self.run_id,
            "agentic.tool.caller": self.caller,
            "agentic.tool.policy.outcome": self.policy.outcome,
            "agentic.tool.call.outcome": self.outcome,
            "agentic.tool.approved": self.approved,
            "agentic.tool.ok": self.ok,
            "agentic.tool.duration_seconds": self.duration_seconds,
        }
        if self.call_id is not None:
            attributes["gen_ai.tool.call.id"] = self.call_id
        return attributes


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
    required_scopes: tuple[str, ...] = ()
    requires_idempotency_key: bool = False

    def __post_init__(self) -> None:
        """Validate policy metadata when a trusted host registers a tool."""
        if not self.name.strip():
            raise ValueError("tool name is required")
        if not self.allowed_callers:
            raise ValueError("allowed_callers must not be empty")
        if self.requires_idempotency_key and not self.idempotent:
            raise ValueError("requires_idempotency_key requires idempotent=True")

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
    """Map model tool calls to local handlers with host-enforced policy."""

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, ToolDefinition] = {}
        self._run_call_counts: dict[str, int] = {}
        self._seen_idempotency_keys: set[tuple[str, str, str]] = set()
        self._idempotent_results: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._call_records: list[ToolCallRecord] = []

    def register(self, definition: ToolDefinition) -> None:
        """Register a tool definition by name."""
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        self._tools[definition.name] = definition

    def definition(self, name: str) -> ToolDefinition | None:
        """Return trusted local metadata for a registered tool."""
        return self._tools.get(name)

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
        execution_context: ToolExecutionContext | None = None,
    ) -> str:
        """Run a tool with compatibility support for the legacy approval flag.

        New application code should pass ``execution_context`` so identity,
        scopes, caller eligibility, budgets, approval, and idempotency are
        enforced together. ``approved`` remains for existing local examples.
        """
        context = execution_context or _legacy_execution_context(approved)
        if approved and context.approval_id is None:
            context = replace(context, approval_id="legacy-approved")
        return self.execute(name, arguments, context=context)

    def execute(
        self,
        name: str,
        arguments: Mapping[str, object] | str | None,
        *,
        context: ToolExecutionContext,
    ) -> str:
        """Authorize, execute, and audit one tool call."""
        started = perf_counter()
        call_number = self._run_call_counts.get(context.run_id, 0) + 1
        self._run_call_counts[context.run_id] = call_number
        tool = self._tools.get(name)
        if tool is None:
            policy = ToolPolicyDecision(outcome="deny", reason="Unknown tool")
            output = _blocked_output(name, policy)
            self._record_call(
                context=context,
                tool_name=name,
                policy=policy,
                outcome="blocked",
                ok=False,
                started=started,
            )
            return output

        policy = self._policy_decision(tool, context, call_number=call_number)
        if policy.outcome != "allow":
            output = _blocked_output(name, policy)
            self._record_call(
                context=context,
                tool_name=name,
                policy=policy,
                outcome="blocked",
                ok=False,
                started=started,
            )
            return output

        try:
            parsed_arguments = _parse_arguments(arguments)
        except (TypeError, ValueError) as exc:
            output = _json({"ok": False, "tool": name, "error": str(exc)})
            self._record_call(
                context=context,
                tool_name=name,
                policy=policy,
                outcome="executed",
                ok=False,
                started=started,
            )
            return output

        key = _idempotency_identity(tool, context)
        argument_fingerprint = _argument_fingerprint(parsed_arguments)
        if key is not None and key in self._seen_idempotency_keys:
            if tool.idempotent:
                cached_fingerprint, cached = self._idempotent_results[key]
                if argument_fingerprint != cached_fingerprint:
                    policy = ToolPolicyDecision(
                        outcome="deny",
                        reason="Idempotency key was reused with different tool arguments.",
                    )
                    output = _blocked_output(name, policy)
                    self._record_call(
                        context=context,
                        tool_name=name,
                        policy=policy,
                        outcome="blocked",
                        ok=False,
                        started=started,
                    )
                    return output
                output = _mark_replayed(cached)
                self._record_call(
                    context=context,
                    tool_name=name,
                    policy=policy,
                    outcome="replayed",
                    ok=_tool_output_ok(output) is True,
                    started=started,
                )
                return output

            policy = ToolPolicyDecision(
                outcome="deny",
                reason="Idempotency key was already used for a non-idempotent tool.",
            )
            output = _blocked_output(name, policy)
            self._record_call(
                context=context,
                tool_name=name,
                policy=policy,
                outcome="blocked",
                ok=False,
                started=started,
            )
            return output

        try:
            result = tool.handler(**parsed_arguments)
        except (TypeError, ValueError) as exc:
            output = _json({"ok": False, "tool": name, "error": str(exc)})
        except Exception as exc:  # pragma: no cover
            output = _json({"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"})
        else:
            output = _json({"ok": True, "tool": name, "result": result})

        if key is not None:
            self._seen_idempotency_keys.add(key)
            if tool.idempotent:
                self._idempotent_results[key] = (argument_fingerprint, output)
        self._record_call(
            context=context,
            tool_name=name,
            policy=policy,
            outcome="executed",
            ok=_tool_output_ok(output) is True,
            started=started,
        )
        return output

    def call_records(self, *, run_id: str | None = None) -> tuple[ToolCallRecord, ...]:
        """Return immutable policy and execution records, optionally for one run."""
        if run_id is None:
            return tuple(self._call_records)
        return tuple(record for record in self._call_records if record.run_id == run_id)

    def clear_run(self, run_id: str) -> None:
        """Release one run's budget counter after its trace has been exported."""
        self._run_call_counts.pop(run_id, None)

    @staticmethod
    def _policy_decision(
        tool: ToolDefinition,
        context: ToolExecutionContext,
        *,
        call_number: int,
    ) -> ToolPolicyDecision:
        if context.max_tool_calls is not None and call_number > context.max_tool_calls:
            return ToolPolicyDecision(
                outcome="deny",
                reason=f"Tool-call budget exhausted at {context.max_tool_calls} calls.",
            )
        if context.caller not in tool.allowed_callers:
            return ToolPolicyDecision(
                outcome="deny",
                reason=f"Caller '{context.caller}' is not allowed for this tool.",
            )
        missing_scopes = tuple(
            scope for scope in tool.required_scopes if scope not in context.scopes
        )
        if missing_scopes:
            return ToolPolicyDecision(
                outcome="deny",
                reason="The principal lacks required tool scopes.",
                missing_scopes=missing_scopes,
            )
        if tool.requires_approval and context.approval_id is None:
            return ToolPolicyDecision(
                outcome="require_approval",
                reason="A trusted approval record is required before execution.",
            )
        if tool.requires_idempotency_key and context.idempotency_key is None:
            return ToolPolicyDecision(
                outcome="deny",
                reason="An idempotency key is required for this side-effecting tool.",
            )
        return ToolPolicyDecision(outcome="allow", reason="Host policy allowed execution.")

    def _record_call(
        self,
        *,
        context: ToolExecutionContext,
        tool_name: str,
        policy: ToolPolicyDecision,
        outcome: ToolCallOutcome,
        ok: bool,
        started: float,
    ) -> None:
        self._call_records.append(
            ToolCallRecord(
                sequence=len(self._call_records) + 1,
                run_id=context.run_id,
                call_id=context.call_id,
                principal_id=context.principal_id,
                tool_name=tool_name,
                caller=context.caller,
                policy=policy,
                outcome=outcome,
                approved=context.approval_id is not None,
                idempotency_key_present=context.idempotency_key is not None,
                ok=ok,
                duration_seconds=perf_counter() - started,
            )
        )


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


def _legacy_execution_context(approved: bool) -> ToolExecutionContext:
    return ToolExecutionContext(
        run_id="legacy-local-run",
        principal_id="legacy-local-caller",
        approval_id="legacy-approved" if approved else None,
    )


def _blocked_output(name: str, policy: ToolPolicyDecision) -> str:
    payload: dict[str, object] = {
        "ok": False,
        "tool": name,
        "error": policy.reason,
        "policy_outcome": policy.outcome,
    }
    if policy.outcome == "require_approval":
        payload["approval_required"] = True
    if policy.missing_scopes:
        payload["missing_scopes"] = list(policy.missing_scopes)
    return _json(payload)


def _idempotency_identity(
    tool: ToolDefinition,
    context: ToolExecutionContext,
) -> tuple[str, str, str] | None:
    if context.idempotency_key is None:
        return None
    return (context.principal_id, tool.name, context.idempotency_key)


def _argument_fingerprint(arguments: Mapping[str, object]) -> str:
    return json.dumps(arguments, default=str, separators=(",", ":"), sort_keys=True)


def _mark_replayed(output: str) -> str:
    try:
        decoded = json.loads(output)
    except json.JSONDecodeError:
        return output
    if not isinstance(decoded, dict):
        return output
    decoded["replayed"] = True
    return _json(decoded)


def _tool_output_ok(output: str) -> bool | None:
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    ok = payload.get("ok")
    return ok if isinstance(ok, bool) else None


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
