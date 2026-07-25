"""FastAPI backend exposing the agentic workspace as an AI service."""

from __future__ import annotations

import json
import sys
from asyncio import sleep
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Annotated, Literal

from openai import OpenAIError
from pydantic import BaseModel, Field, model_validator

from agentic.advanced import (
    AdvancedWorkflowEvent,
    AdvancedWorkflowInput,
    AdvancedWorkflowResult,
    ContextChunk,
    EvalReportRequest,
    MemorySearchRequest,
    MemoryWriteRequest,
    MemoryWriteResponse,
    WorkflowEvaluation,
    evaluate_output,
    remember_context,
    run_advanced_workflow,
    semantic_memory_search,
    stream_advanced_workflow,
)
from agentic.agents import (
    AgentEventKind,
    AgentRunner,
    AgentSpec,
    GuardrailSeverity,
    InMemoryAgentMemory,
)
from agentic.background import InMemoryBackgroundResponseStore
from agentic.config import DEFAULT_OPENAI_MODEL, AgenticConfig
from agentic.embeddings import EmbeddingClient, EmbeddingConfig
from agentic.incident_workflow import (
    ApprovalDecision,
    IncidentAlreadyExistsError,
    IncidentNotAwaitingApprovalError,
    IncidentNotFoundError,
    IncidentRunRequest,
    IncidentRunSnapshot,
    IncidentWorkflow,
)
from agentic.llm import BackgroundResponse, LLMClient, LLMConfig, hash_safety_identifier
from agentic.pydantic_ai_agents import PydanticAIRunResult, run_pydantic_ai_agent
from agentic.tools import ToolPayload, ToolRegistry, default_tool_registry

try:  # pragma: no cover - exercised in backend-extra tests.
    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from scalar_fastapi import AgentScalarConfig, Layout, get_scalar_api_reference
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "The API backend requires the backend extra. Install it with "
        "`uv sync --extra dev --extra backend`."
    ) from exc

HostedToolName = Literal["web_search"]
ModelWorkload = Literal["balanced", "complex", "low_latency", "agentic", "quality_first"]

BACKEND_VERSION = "0.3.0"
CURRENT_TRENDS = (
    "GPT-5.6 model-family routing across flagship, balanced, and high-volume workloads.",
    "Responses API-first flows with persisted reasoning and explicit prompt-cache controls.",
    "Stored background responses for long-running, resumable, and cancellable work.",
    "Host-enforced tool identity, scopes, approvals, idempotency, budgets, and audit records.",
    "Pydantic AI typed agents for dependency injection and validated structured outputs.",
    "Graph/state-machine workflows for plan, retrieval, generation, and evaluation stages.",
    "LangGraph 1.2 durable checkpoints and interrupt/resume for long-running operator workflows.",
    "SSE/UI event streams so agent progress is observable in real time.",
    "RAG-style semantic memory over embeddings for context-aware responses.",
    "MCP 2025-11-25 tool schemas with explicit experimental task-support metadata.",
    "Runtime guardrails around user input and tool execution before side effects occur.",
    "Outcome-first agent evals with deterministic trajectory, safety, and efficiency graders.",
    "Context engineering: stable instructions first, dynamic memory and user context last.",
)
SOURCE_URLS = (
    "https://developers.openai.com/api/docs/guides/latest-model",
    "https://developers.openai.com/api/docs/guides/background",
    "https://developers.openai.com/api/docs/guides/conversation-state",
    "https://developers.openai.com/api/docs/guides/tools-connectors-mcp",
    "https://openai.github.io/openai-agents-python/human_in_the_loop/",
    "https://openai.github.io/openai-agents-python/tracing/",
    "https://docs.langchain.com/oss/python/langgraph/overview",
    "https://docs.langchain.com/oss/python/langgraph/interrupts",
    "https://docs.langchain.com/oss/python/langgraph/persistence",
    "https://ai.pydantic.dev/",
    "https://ai.pydantic.dev/graph/",
    "https://scalar.com/products/api-references/integrations/fastapi",
    "https://modelcontextprotocol.io/specification/2025-11-25/server/tools",
    "https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks",
    "https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization",
    "https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/",
    "https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/",
)


class HealthResponse(BaseModel):
    """Health and runtime status."""

    ok: bool
    service: str
    version: str
    model: str
    openai_configured: bool


class ModelRecommendation(BaseModel):
    """Recommended model profile for a workload."""

    workload: ModelWorkload
    model: str
    reasoning_effort: str | None = None
    reasoning_mode: Literal["standard", "pro"] = "standard"
    why: str


class CapabilitiesResponse(BaseModel):
    """Backend capabilities and current trend guidance."""

    service: str
    version: str
    default_model: str
    openai_configured: bool
    endpoints: tuple[str, ...]
    hosted_tools: tuple[HostedToolName, ...]
    local_tools: tuple[str, ...]
    trends: tuple[str, ...]
    model_recommendations: tuple[ModelRecommendation, ...]
    source_urls: tuple[str, ...]


class ResponseRequest(BaseModel):
    """Request for a direct Responses-style model call."""

    prompt: Annotated[str, Field(min_length=1, max_length=100_000)]
    instructions: str | None = None
    model: str | None = None
    max_output_tokens: Annotated[int | None, Field(gt=0, le=128_000)] = None
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] | None = None
    reasoning_mode: Literal["standard", "pro"] | None = None
    reasoning_context: Literal["auto", "current_turn", "all_turns"] | None = None
    text_verbosity: Literal["low", "medium", "high"] | None = None
    max_tool_calls: Annotated[int | None, Field(gt=0, le=128)] = None
    parallel_tool_calls: bool | None = None
    prompt_cache_mode: Literal["implicit", "explicit"] | None = None
    prompt_cache_ttl: Literal["30m"] | None = None
    end_user_id: Annotated[str | None, Field(min_length=1, max_length=512)] = None
    store: bool | None = None
    use_local_tools: bool = True
    hosted_tools: tuple[HostedToolName, ...] = ()

    @model_validator(mode="after")
    def validate_explicit_cache(self) -> ResponseRequest:
        """Require a stable instruction prefix when explicit caching is requested."""
        if self.prompt_cache_mode == "explicit" and not self.instructions:
            raise ValueError("explicit prompt caching requires instructions")
        return self


class BackgroundResponseRequest(ResponseRequest):
    """Request for a stored, asynchronously processed model response."""

    use_local_tools: Literal[False] = False
    previous_response_id: str | None = None


class BackgroundResponseEnvelope(BaseModel):
    """Serializable lifecycle snapshot for a background response."""

    id: str
    status: str
    terminal: bool
    model: str
    output: str | None
    error: str | None
    source: str

    @classmethod
    def from_snapshot(cls, snapshot: BackgroundResponse) -> BackgroundResponseEnvelope:
        """Build an API envelope from a provider-neutral snapshot."""
        return cls(
            id=snapshot.id,
            status=snapshot.status,
            terminal=snapshot.terminal,
            model=snapshot.model,
            output=snapshot.output,
            error=snapshot.error,
            source=snapshot.source,
        )


class ResponseEnvelope(BaseModel):
    """Direct model response envelope."""

    output: str
    source: str
    model: str
    tools: tuple[str, ...]


class AgentRunRequest(BaseModel):
    """Request for the higher-level agent runtime."""

    prompt: Annotated[str, Field(min_length=1, max_length=100_000)]
    thread_id: str = "default"
    memory_namespace: str | None = None
    use_tools: bool = True
    store_interactions: bool = True
    instructions: str | None = None
    success_criteria: tuple[str, ...] = ()


class PydanticAIRunRequest(BaseModel):
    """Request for a Pydantic AI typed agent run."""

    prompt: Annotated[str, Field(min_length=1, max_length=100_000)]
    thread_id: str = "default"
    memory_namespace: str | None = None
    model: str | None = None
    instructions: str | None = None
    success_criteria: tuple[str, ...] = ()
    store_interactions: bool = True


class MemoryRecordResponse(BaseModel):
    """Serialized recalled memory record."""

    id: str
    namespace: str
    content: str
    metadata: dict[str, object]
    created_at: datetime


class AgentEventResponse(BaseModel):
    """Serialized agent trace event."""

    kind: AgentEventKind
    message: str
    elapsed_seconds: float
    metadata: dict[str, object]


class GuardrailResultResponse(BaseModel):
    """Serialized guardrail result."""

    name: str
    passed: bool
    reason: str
    severity: GuardrailSeverity
    metadata: dict[str, object]


class AgentEvalResponse(BaseModel):
    """Typed agent evaluation snapshot."""

    source: str
    blocked: bool
    duration_seconds: float
    output_length: int
    memory_recall_count: int
    tool_call_count: int
    guardrails: list[GuardrailResultResponse]


class AgentRunEnvelope(BaseModel):
    """Serializable agent run output."""

    output: str
    blocked: bool
    memory_context: list[MemoryRecordResponse]
    events: list[AgentEventResponse]
    eval: AgentEvalResponse


class EmbeddingRequest(BaseModel):
    """Request for embedding one or more texts."""

    texts: Annotated[list[str], Field(min_length=1, max_length=128)]
    model: str | None = None
    dimensions: Annotated[int | None, Field(gt=0, le=3072)] = None


class EmbeddingResponse(BaseModel):
    """Embedding response with source metadata."""

    model: str
    dimensions: int
    embeddings: list[list[float]]
    source: str


class ToolListResponse(BaseModel):
    """Local tools in OpenAI and MCP-compatible forms."""

    openai: list[ToolPayload]
    mcp: list[ToolPayload]


class MemorySearchResponse(BaseModel):
    """Semantic memory search response."""

    query: str
    namespace: str
    results: list[ContextChunk]


class ToolRunRequest(BaseModel):
    """Request for a local tool invocation."""

    arguments: Mapping[str, object] = Field(default_factory=dict)


class ToolRunResponse(BaseModel):
    """Parsed local tool result."""

    ok: bool
    tool: str
    result: object | None = None
    error: str | None = None
    approval_required: bool = False

    @model_validator(mode="after")
    def require_result_or_error(self) -> ToolRunResponse:
        """Ensure successful and failed tool calls are clear."""
        if self.ok and self.result is None:
            raise ValueError("successful tool responses require result")
        if not self.ok and not self.error:
            raise ValueError("failed tool responses require error")
        return self


def create_app(
    *,
    config: AgenticConfig | None = None,
    memory: InMemoryAgentMemory | None = None,
    tool_registry: ToolRegistry | None = None,
    background_store: InMemoryBackgroundResponseStore | None = None,
    incident_workflow: IncidentWorkflow | None = None,
) -> FastAPI:
    """Create the FastAPI app."""
    runtime_config = config or AgenticConfig.from_env()
    app_memory = memory or InMemoryAgentMemory()
    registry = tool_registry or default_tool_registry()
    response_store = background_store or InMemoryBackgroundResponseStore()
    incident_service = incident_workflow or IncidentWorkflow()

    app = FastAPI(
        title="Agentic AI Engineering API",
        summary="Next-generation AI backend for Responses, agents, tools, and embeddings.",
        version=BACKEND_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_tags=[
            {"name": "runtime", "description": "Health and capability discovery."},
            {"name": "models", "description": "Model and workload recommendations."},
            {"name": "ai", "description": "Direct Responses and agent endpoints."},
            {"name": "background", "description": "Long-running response lifecycle."},
            {"name": "advanced", "description": "Graph workflows, memory, streams, and evals."},
            {
                "name": "incidents",
                "description": "Durable incident triage, approval, and remediation handoffs.",
            },
            {"name": "tools", "description": "Local function tools and MCP metadata."},
            {"name": "embeddings", "description": "Embedding generation."},
        ],
    )

    def get_registry() -> ToolRegistry:
        return registry

    def get_memory() -> InMemoryAgentMemory:
        return app_memory

    def provide_incident_workflow() -> IncidentWorkflow:
        return incident_service

    registry_dependency = Depends(get_registry)
    memory_dependency = Depends(get_memory)
    incident_dependency = Depends(provide_incident_workflow)

    @app.get("/docs", include_in_schema=False)
    async def scalar_docs() -> object:
        return get_scalar_api_reference(
            openapi_url=app.openapi_url,
            title="Agentic AI Engineering API",
            layout=Layout.MODERN,
            agent=AgentScalarConfig(disabled=True),
            scalar_proxy_url="https://proxy.scalar.com",
        )

    @app.get("/healthz", response_model=HealthResponse, tags=["runtime"])
    async def healthz() -> HealthResponse:
        """Return service health."""
        return HealthResponse(
            ok=True,
            service="agentic-ai-engineering-api",
            version=BACKEND_VERSION,
            model=runtime_config.active_model,
            openai_configured=runtime_config.has_openai_key,
        )

    @app.get("/v1/capabilities", response_model=CapabilitiesResponse, tags=["runtime"])
    async def capabilities(
        current_registry: ToolRegistry = registry_dependency,
    ) -> CapabilitiesResponse:
        """Return available endpoints, tools, model recommendations, and trend guidance."""
        return CapabilitiesResponse(
            service="agentic-ai-engineering-api",
            version=BACKEND_VERSION,
            default_model=runtime_config.active_model,
            openai_configured=runtime_config.has_openai_key,
            endpoints=(
                "GET /healthz",
                "GET /docs",
                "GET /openapi.json",
                "GET /v1/capabilities",
                "GET /v1/models/recommendations",
                "POST /v1/responses",
                "POST /v1/background/responses",
                "GET /v1/background/responses/{response_id}",
                "POST /v1/background/responses/{response_id}/cancel",
                "POST /v1/agents/runs",
                "POST /v1/pydantic-ai/runs",
                "POST /v1/advanced/workflows",
                "POST /v1/advanced/workflows/stream",
                "POST /v1/incidents/runs",
                "GET /v1/incidents/runs/{incident_id}",
                "POST /v1/incidents/runs/{incident_id}/decision",
                "POST /v1/memory",
                "POST /v1/memory/search",
                "POST /v1/evals/report",
                "POST /v1/embeddings",
                "GET /v1/tools",
                "POST /v1/tools/{tool_name}",
            ),
            hosted_tools=("web_search",),
            local_tools=tuple(str(tool["name"]) for tool in current_registry.openai_tools()),
            trends=CURRENT_TRENDS,
            model_recommendations=model_recommendations(),
            source_urls=SOURCE_URLS,
        )

    @app.get(
        "/v1/models/recommendations",
        response_model=tuple[ModelRecommendation, ...],
        tags=["models"],
    )
    async def recommend_models() -> tuple[ModelRecommendation, ...]:
        """Return model routing recommendations for common backend workloads."""
        return model_recommendations()

    @app.post("/v1/responses", response_model=ResponseEnvelope, tags=["ai"])
    async def create_response(
        payload: ResponseRequest,
        current_registry: ToolRegistry = registry_dependency,
    ) -> ResponseEnvelope:
        """Run one model response with optional local tools and hosted web search."""
        llm_config = _llm_config_from_payload(runtime_config, payload)
        client = LLMClient(config=llm_config, tool_registry=current_registry)
        hosted_tools = _hosted_tools(payload.hosted_tools)

        if payload.use_local_tools:
            output = client.call_with_tools(
                payload.prompt,
                instructions=payload.instructions,
                hosted_tools=hosted_tools,
            )
            local_tools = tuple(str(tool["name"]) for tool in current_registry.openai_tools())
        else:
            output = client.call(
                payload.prompt,
                instructions=payload.instructions,
                hosted_tools=hosted_tools,
            )
            local_tools = ()

        hosted_tool_names = tuple(str(tool["type"]) for tool in hosted_tools)
        source = "offline-fallback"
        if client.openai_available:
            source = "openai-tools" if payload.use_local_tools or hosted_tools else "openai"
        return ResponseEnvelope(
            output=output,
            source=source,
            model=llm_config.model,
            tools=local_tools + hosted_tool_names,
        )

    @app.post(
        "/v1/background/responses",
        response_model=BackgroundResponseEnvelope,
        tags=["background"],
    )
    async def start_background_response(
        payload: BackgroundResponseRequest,
    ) -> BackgroundResponseEnvelope:
        """Start long-running hosted work and return a pollable response snapshot."""
        llm_config = replace(
            _llm_config_from_payload(runtime_config, payload),
            previous_response_id=payload.previous_response_id,
            store=True,
        )
        client = LLMClient(config=llm_config)
        try:
            snapshot = client.start_background(
                payload.prompt,
                instructions=payload.instructions,
                hosted_tools=_hosted_tools(payload.hosted_tools),
            )
        except OpenAIError as exc:  # pragma: no cover - provider boundary
            raise HTTPException(status_code=502, detail="Background start failed") from exc
        response_store.save(snapshot)
        return BackgroundResponseEnvelope.from_snapshot(snapshot)

    @app.get(
        "/v1/background/responses/{response_id}",
        response_model=BackgroundResponseEnvelope,
        tags=["background"],
    )
    async def get_background_response(response_id: str) -> BackgroundResponseEnvelope:
        """Poll a background response previously started by this service."""
        snapshot = response_store.get(response_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail=f"Unknown response: {response_id}")
        if snapshot.source == "openai-background" and not snapshot.terminal:
            try:
                snapshot = LLMClient(
                    config=LLMConfig.from_agentic_config(runtime_config)
                ).retrieve_background(response_id)
            except OpenAIError as exc:  # pragma: no cover - provider boundary
                raise HTTPException(status_code=502, detail="Background retrieval failed") from exc
            response_store.save(snapshot)
        return BackgroundResponseEnvelope.from_snapshot(snapshot)

    @app.post(
        "/v1/background/responses/{response_id}/cancel",
        response_model=BackgroundResponseEnvelope,
        tags=["background"],
    )
    async def cancel_background_response(response_id: str) -> BackgroundResponseEnvelope:
        """Cancel a tracked background response; terminal responses are idempotent."""
        snapshot = response_store.get(response_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail=f"Unknown response: {response_id}")
        if snapshot.source == "openai-background" and not snapshot.terminal:
            try:
                snapshot = LLMClient(
                    config=LLMConfig.from_agentic_config(runtime_config)
                ).cancel_background(response_id)
            except OpenAIError as exc:  # pragma: no cover - provider boundary
                raise HTTPException(
                    status_code=502, detail="Background cancellation failed"
                ) from exc
            response_store.save(snapshot)
        return BackgroundResponseEnvelope.from_snapshot(snapshot)

    @app.post("/v1/agents/runs", response_model=AgentRunEnvelope, tags=["ai"])
    async def run_agent_endpoint(
        payload: AgentRunRequest,
        current_registry: ToolRegistry = registry_dependency,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> AgentRunEnvelope:
        """Run the typed agent runtime with guardrails, memory, tools, traces, and eval data."""
        spec = AgentSpec(
            instructions=payload.instructions or AgentSpec().instructions,
            success_criteria=payload.success_criteria or AgentSpec().success_criteria,
            use_tools=payload.use_tools,
            store_interactions=payload.store_interactions,
        )
        runner = AgentRunner(spec=spec, tool_registry=current_registry, memory=current_memory)
        result = runner.run(
            payload.prompt,
            thread_id=payload.thread_id,
            memory_namespace=payload.memory_namespace,
            use_tools=payload.use_tools,
        )
        return AgentRunEnvelope(
            output=result.output,
            blocked=result.blocked,
            memory_context=[
                MemoryRecordResponse(
                    id=item.id,
                    namespace=item.namespace,
                    content=item.content,
                    metadata=dict(item.metadata),
                    created_at=item.created_at,
                )
                for item in result.memory_context
            ],
            events=[
                AgentEventResponse(
                    kind=event.kind,
                    message=event.message,
                    elapsed_seconds=event.elapsed_seconds,
                    metadata=dict(event.metadata),
                )
                for event in result.events
            ],
            eval=AgentEvalResponse(
                source=result.eval_snapshot.source,
                blocked=result.eval_snapshot.blocked,
                duration_seconds=result.eval_snapshot.duration_seconds,
                output_length=result.eval_snapshot.output_length,
                memory_recall_count=result.eval_snapshot.memory_recall_count,
                tool_call_count=result.eval_snapshot.tool_call_count,
                guardrails=[
                    GuardrailResultResponse(
                        name=guardrail.name,
                        passed=guardrail.passed,
                        reason=guardrail.reason,
                        severity=guardrail.severity,
                        metadata=dict(guardrail.metadata),
                    )
                    for guardrail in result.eval_snapshot.guardrail_results
                ],
            ),
        )

    @app.post("/v1/pydantic-ai/runs", response_model=PydanticAIRunResult, tags=["ai"])
    async def run_pydantic_ai_endpoint(
        payload: PydanticAIRunRequest,
        current_registry: ToolRegistry = registry_dependency,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> PydanticAIRunResult:
        """Run the Pydantic AI typed-agent path with validated structured output."""
        return await run_pydantic_ai_agent(
            payload.prompt,
            config=runtime_config,
            tool_registry=current_registry,
            memory=current_memory,
            thread_id=payload.thread_id,
            memory_namespace=payload.memory_namespace,
            model=payload.model,
            instructions=payload.instructions,
            success_criteria=payload.success_criteria,
            store_interactions=payload.store_interactions,
        )

    @app.post(
        "/v1/advanced/workflows",
        response_model=AdvancedWorkflowResult,
        tags=["advanced"],
    )
    async def run_advanced_workflow_endpoint(
        payload: AdvancedWorkflowInput,
        current_registry: ToolRegistry = registry_dependency,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> AdvancedWorkflowResult:
        """Run a graph-backed plan/retrieve/generate/evaluate workflow."""
        return await run_advanced_workflow(
            payload,
            config=runtime_config,
            memory=current_memory,
            tool_registry=current_registry,
        )

    @app.post(
        "/v1/advanced/workflows/stream",
        response_class=StreamingResponse,
        tags=["advanced"],
    )
    async def stream_advanced_workflow_endpoint(
        payload: AdvancedWorkflowInput,
        current_registry: ToolRegistry = registry_dependency,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> StreamingResponse:
        """Stream graph workflow events as Server-Sent Events."""
        events = stream_advanced_workflow(
            payload,
            config=runtime_config,
            memory=current_memory,
            tool_registry=current_registry,
        )
        return StreamingResponse(_sse(events), media_type="text/event-stream")

    @app.post(
        "/v1/incidents/runs",
        response_model=IncidentRunSnapshot,
        tags=["incidents"],
    )
    async def start_incident_workflow(
        payload: IncidentRunRequest,
        workflow: IncidentWorkflow = incident_dependency,
    ) -> IncidentRunSnapshot:
        """Triage an incident and run until a verified plan or approval interrupt."""
        try:
            return workflow.start(payload)
        except IncidentAlreadyExistsError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Incident already exists: {payload.incident_id}",
            ) from exc

    @app.get(
        "/v1/incidents/runs/{incident_id}",
        response_model=IncidentRunSnapshot,
        tags=["incidents"],
    )
    async def get_incident_run(
        incident_id: str,
        workflow: IncidentWorkflow = incident_dependency,
    ) -> IncidentRunSnapshot:
        """Read the latest checkpoint and audit trail for an incident."""
        try:
            return workflow.get(incident_id)
        except IncidentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown incident: {incident_id}") from exc

    @app.post(
        "/v1/incidents/runs/{incident_id}/decision",
        response_model=IncidentRunSnapshot,
        tags=["incidents"],
    )
    async def decide_incident_workflow(
        incident_id: str,
        payload: ApprovalDecision,
        workflow: IncidentWorkflow = incident_dependency,
    ) -> IncidentRunSnapshot:
        """Record an operator decision and resume the exact paused checkpoint."""
        try:
            return workflow.decide(incident_id, payload)
        except IncidentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown incident: {incident_id}") from exc
        except IncidentNotAwaitingApprovalError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Incident is not awaiting approval: {incident_id}",
            ) from exc

    @app.post("/v1/memory", response_model=MemoryWriteResponse, tags=["advanced"])
    async def write_memory(
        payload: MemoryWriteRequest,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> MemoryWriteResponse:
        """Store local context for future semantic retrieval."""
        return remember_context(payload, memory=current_memory)

    @app.post("/v1/memory/search", response_model=MemorySearchResponse, tags=["advanced"])
    async def search_memory(
        payload: MemorySearchRequest,
        current_memory: InMemoryAgentMemory = memory_dependency,
    ) -> MemorySearchResponse:
        """Search local memory with embedding similarity."""
        return MemorySearchResponse(
            query=payload.query,
            namespace=payload.namespace,
            results=semantic_memory_search(
                payload.query,
                memory=current_memory,
                namespace=payload.namespace,
                limit=payload.limit,
            ),
        )

    @app.post("/v1/evals/report", response_model=WorkflowEvaluation, tags=["advanced"])
    async def create_eval_report(payload: EvalReportRequest) -> WorkflowEvaluation:
        """Evaluate an existing output with the local deterministic rubric."""
        return evaluate_output(payload)

    @app.post("/v1/embeddings", response_model=EmbeddingResponse, tags=["embeddings"])
    async def create_embeddings(payload: EmbeddingRequest) -> EmbeddingResponse:
        """Embed one or more texts with OpenAI or the deterministic offline fallback."""
        base_config = EmbeddingConfig.from_env()
        embedding_config = replace(
            base_config,
            model=payload.model or base_config.model,
            dimensions=payload.dimensions,
        )
        client = EmbeddingClient(config=embedding_config)
        embeddings = client.embed_texts(payload.texts)
        dimensions = len(embeddings[0]) if embeddings else 0
        return EmbeddingResponse(
            model=embedding_config.model,
            dimensions=dimensions,
            embeddings=embeddings,
            source="openai" if client.openai_available else "offline-fallback",
        )

    @app.get("/v1/tools", response_model=ToolListResponse, tags=["tools"])
    async def list_tools(
        current_registry: ToolRegistry = registry_dependency,
    ) -> ToolListResponse:
        """Return local tool metadata in OpenAI and MCP-compatible forms."""
        return ToolListResponse(
            openai=current_registry.openai_tools(),
            mcp=current_registry.mcp_tools(),
        )

    @app.post("/v1/tools/{tool_name}", response_model=ToolRunResponse, tags=["tools"])
    async def run_tool(
        tool_name: str,
        payload: ToolRunRequest,
        current_registry: ToolRegistry = registry_dependency,
    ) -> ToolRunResponse:
        """Execute a registered local tool."""
        raw_result = current_registry.run(tool_name, payload.arguments)
        parsed = json.loads(raw_result)
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=500, detail="Tool returned an invalid payload")

        ok = parsed.get("ok")
        if not isinstance(ok, bool):
            raise HTTPException(status_code=500, detail="Tool returned an invalid status")

        if not ok and parsed.get("error") == "Unknown tool":
            raise HTTPException(status_code=404, detail=f"Unknown tool: {tool_name}")

        return ToolRunResponse(
            ok=ok,
            tool=str(parsed.get("tool", tool_name)),
            result=parsed.get("result"),
            error=str(parsed["error"]) if "error" in parsed else None,
            approval_required=parsed.get("approval_required") is True,
        )

    return app


def model_recommendations() -> tuple[ModelRecommendation, ...]:
    """Return current model recommendations for backend workloads."""
    return (
        ModelRecommendation(
            workload="balanced",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
            why="Strong quality-to-cost default for production assistants and mixed workloads.",
        ),
        ModelRecommendation(
            workload="complex",
            model=DEFAULT_OPENAI_MODEL,
            reasoning_effort="high",
            why="Flagship route for deep planning, coding, and difficult professional work.",
        ),
        ModelRecommendation(
            workload="low_latency",
            model="gpt-5.6-luna",
            reasoning_effort="low",
            why="Efficient route for extraction, classification, simple tools, and high volume.",
        ),
        ModelRecommendation(
            workload="agentic",
            model="gpt-5.6-terra",
            reasoning_effort="medium",
            why="Balanced route for tool-heavy workflows with state, guardrails, and evals.",
        ),
        ModelRecommendation(
            workload="quality_first",
            model=DEFAULT_OPENAI_MODEL,
            reasoning_effort="max",
            reasoning_mode="pro",
            why="Use only when representative evals justify the additional latency and cost.",
        ),
    )


def app_factory() -> FastAPI:
    """Application factory for ASGI servers."""
    return create_app()


app = create_app()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the backend with uvicorn."""
    args = list(sys.argv[1:] if argv is None else argv)
    host = _arg_value(args, "--host", "127.0.0.1")
    port = int(_arg_value(args, "--port", "8000"))

    import uvicorn

    uvicorn.run("agentic.backend:app", host=host, port=port, reload="--reload" in args)
    return 0


def _llm_config_from_payload(config: AgenticConfig, payload: ResponseRequest) -> LLMConfig:
    base = LLMConfig.from_agentic_config(config)
    return replace(
        base,
        model=payload.model or base.model,
        max_output_tokens=payload.max_output_tokens or base.max_output_tokens,
        reasoning_effort=payload.reasoning_effort or base.reasoning_effort,
        reasoning_mode=payload.reasoning_mode or base.reasoning_mode,
        reasoning_context=payload.reasoning_context or base.reasoning_context,
        text_verbosity=payload.text_verbosity or base.text_verbosity,
        max_tool_calls=payload.max_tool_calls or base.max_tool_calls,
        parallel_tool_calls=(
            payload.parallel_tool_calls
            if payload.parallel_tool_calls is not None
            else base.parallel_tool_calls
        ),
        prompt_cache_mode=payload.prompt_cache_mode or base.prompt_cache_mode,
        prompt_cache_ttl=payload.prompt_cache_ttl or base.prompt_cache_ttl,
        safety_identifier=(
            hash_safety_identifier(payload.end_user_id)
            if payload.end_user_id is not None
            else base.safety_identifier
        ),
        store=payload.store if payload.store is not None else base.store,
    )


def _hosted_tools(tool_names: Sequence[HostedToolName]) -> list[ToolPayload]:
    return [{"type": name} for name in tool_names]


async def _sse(events: AsyncIterator[AdvancedWorkflowEvent]) -> AsyncIterator[str]:
    async for event in events:
        yield f"event: {event.event}\ndata: {event.model_dump_json()}\n\n"
        await sleep(0)


def _arg_value(args: Sequence[str], name: str, default: str) -> str:
    try:
        index = args.index(name)
    except ValueError:
        return default
    next_index = index + 1
    if next_index >= len(args):
        return default
    return args[next_index]


if __name__ == "__main__":
    raise SystemExit(main())
