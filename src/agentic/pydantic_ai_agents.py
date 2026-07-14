"""Pydantic AI typed-agent integration for structured agent workflows."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.test import TestModel

from agentic.agents import AgentSpec, InMemoryAgentMemory, MemoryRecord, build_agent_instructions
from agentic.config import AgenticConfig
from agentic.tools import ToolRegistry, WeatherUnits, default_tool_registry

PydanticAISource = Literal["pydantic-ai-openai", "pydantic-ai-testmodel"]


class TypedAgentAction(BaseModel):
    """One typed action proposed or completed by the agent."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="Concrete action, check, or next step.")
    requires_approval: bool = Field(
        default=False,
        description="Whether this action needs human approval before execution.",
    )


class TypedAgentOutput(BaseModel):
    """Validated final output from the Pydantic AI agent."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="Direct answer for the user.")
    actions: list[TypedAgentAction] = Field(
        default_factory=list,
        description="Concrete actions the agent took or recommends.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Agent confidence in the answer after tool and context checks.",
    )
    needs_human_review: bool = Field(
        default=False,
        description="Whether the workflow should pause for human review.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Source URLs, document IDs, or tool names used as evidence.",
    )


class LocalToolOutput(BaseModel):
    """Validated local tool result exposed to Pydantic AI."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    tool: str
    payload: dict[str, object] = Field(default_factory=dict)
    error: str | None = None


class PydanticAIRunResult(BaseModel):
    """Serializable result from the typed Pydantic AI path."""

    model_config = ConfigDict(extra="forbid")

    output: TypedAgentOutput
    source: PydanticAISource
    model: str
    framework: str
    framework_version: str
    local_tools: tuple[str, ...]
    memory_context: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PydanticAIDeps:
    """Typed runtime dependencies available to instructions and tools."""

    tool_registry: ToolRegistry
    local_tool_names: tuple[str, ...]
    memory_context: tuple[str, ...]
    success_criteria: tuple[str, ...]


async def run_pydantic_ai_agent(
    prompt: str,
    *,
    config: AgenticConfig | None = None,
    tool_registry: ToolRegistry | None = None,
    memory: InMemoryAgentMemory | None = None,
    thread_id: str = "default",
    memory_namespace: str | None = None,
    model: str | None = None,
    instructions: str | None = None,
    success_criteria: Sequence[str] = (),
    store_interactions: bool = True,
) -> PydanticAIRunResult:
    """Run a typed Pydantic AI agent with OpenAI or deterministic TestModel fallback."""
    runtime_config = config or AgenticConfig.from_env()
    registry = tool_registry or default_tool_registry()
    selected_model = model or runtime_config.active_model
    namespace = memory_namespace or thread_id
    memory_records: tuple[MemoryRecord, ...] = ()
    if memory is not None:
        memory_records = memory.recall(prompt, namespace=namespace)

    criteria = tuple(success_criteria) or AgentSpec().success_criteria
    spec = AgentSpec(
        instructions=instructions or AgentSpec().instructions,
        success_criteria=criteria,
    )
    deps = PydanticAIDeps(
        tool_registry=registry,
        local_tool_names=tuple(str(tool["name"]) for tool in registry.openai_tools()),
        memory_context=tuple(record.content for record in memory_records),
        success_criteria=criteria,
    )
    use_live_openai = runtime_config.has_openai_key
    agent = create_typed_agent(
        model=selected_model,
        spec=spec,
        use_test_model=not use_live_openai,
    )

    result = await agent.run(prompt, deps=deps)
    source: PydanticAISource = "pydantic-ai-openai" if use_live_openai else "pydantic-ai-testmodel"

    output = result.output
    if memory is not None and store_interactions:
        memory.remember(
            f"User: {prompt.strip()}\nAssistant: {output.answer}",
            namespace=namespace,
            metadata={"agent": "pydantic-ai", "thread_id": thread_id},
        )

    return PydanticAIRunResult(
        output=output,
        source=source,
        model=selected_model,
        framework="pydantic-ai",
        framework_version=_pydantic_ai_version(),
        local_tools=deps.local_tool_names,
        memory_context=deps.memory_context,
    )


def create_typed_agent(
    *,
    model: str,
    spec: AgentSpec,
    use_test_model: bool = False,
) -> Agent[PydanticAIDeps, TypedAgentOutput]:
    """Create a reusable typed Pydantic AI agent."""
    agent_model = TestModel() if use_test_model else f"openai:{model}"
    agent = Agent(
        agent_model,
        deps_type=PydanticAIDeps,
        output_type=TypedAgentOutput,
        instructions=build_agent_instructions(spec, ()),
    )

    @agent.instructions
    def runtime_context(ctx: RunContext[PydanticAIDeps]) -> str:
        """Append request-scoped memory and tool inventory to stable instructions."""
        sections: list[str] = []
        if ctx.deps.memory_context:
            lines = ["Relevant memory:"]
            lines.extend(f"- {item}" for item in ctx.deps.memory_context)
            sections.append("\n".join(lines))
        if ctx.deps.local_tool_names:
            tools = ", ".join(ctx.deps.local_tool_names)
            sections.append(f"Available local tools: {tools}.")
        if ctx.deps.success_criteria:
            criteria = "\n".join(f"- {item}" for item in ctx.deps.success_criteria)
            sections.append(f"Request success criteria:\n{criteria}")
        return "\n\n".join(sections)

    @agent.tool
    def current_utc_time(ctx: RunContext[PydanticAIDeps]) -> LocalToolOutput:
        """Return the current UTC date and time from the local tool registry."""
        return _run_registry_tool(ctx.deps.tool_registry, "get_current_utc_time", {})

    @agent.tool
    def current_weather(
        ctx: RunContext[PydanticAIDeps],
        location: str,
        units: WeatherUnits = "celsius",
    ) -> LocalToolOutput:
        """Return current weather for a location.

        Args:
            ctx: Runtime dependencies supplied by Pydantic AI.
            location: City or place name, for example Bengaluru or New York.
            units: Temperature unit to return.
        """
        return _run_registry_tool(
            ctx.deps.tool_registry,
            "get_weather",
            {"location": location, "units": units},
        )

    return agent


def _run_registry_tool(
    registry: ToolRegistry,
    tool_name: str,
    arguments: Mapping[str, object],
) -> LocalToolOutput:
    parsed = json.loads(registry.run(tool_name, arguments))
    if not isinstance(parsed, dict):
        return LocalToolOutput(ok=False, tool=tool_name, error="Tool returned invalid JSON")

    payload = parsed.get("result")
    payload_dict: dict[str, object]
    if isinstance(payload, dict):
        payload_dict = {str(key): value for key, value in payload.items()}
    else:
        payload_dict = {}

    return LocalToolOutput(
        ok=parsed.get("ok") is True,
        tool=str(parsed.get("tool", tool_name)),
        payload=payload_dict,
        error=str(parsed["error"]) if "error" in parsed else None,
    )


def _pydantic_ai_version() -> str:
    for package in ("pydantic-ai-slim", "pydantic-ai"):
        try:
            return version(package)
        except PackageNotFoundError:
            continue
    return "unknown"
