# Agentic AI Engineering Workspace

Fast `uv` workspace for Python foundations, OpenAI LLM setup, typed agent
runtime patterns, Pydantic AI typed agents, tool calling, embeddings, and
agentic AI notebooks.

## Project Layout

```text
.
|-- src/agentic/              # Importable Python package
|   |-- advanced.py           # RAG memory, graph workflows, SSE events, eval reports
|   |-- background.py         # Thread-safe background response snapshot store
|   |-- config.py             # Env-driven runtime config
|   |-- agents.py             # Memory, guardrails, tracing, and eval snapshots
|   |-- evals.py              # Outcome, trajectory, safety, and efficiency graders
|   |-- llm.py                # OpenAI Responses client and notebook LLM factory
|   |-- pydantic_ai_agents.py # Pydantic AI typed-agent integration
|   |-- incident_workflow.py  # LangGraph incident triage, approval, and handoff
|   |-- embeddings.py         # text-embedding-3-small helper with offline fallback
|   |-- tools.py              # Governed tools with OpenAI/MCP metadata and audit records
|   `-- foundations/          # Beginner Python examples
|-- notebooks/                # Learning notebooks by module
|-- examples/                 # Small runnable examples
|-- scripts/                  # Local validation scripts
|-- tests/                    # Fast unit tests and notebook static checks
|-- .env.example              # Tracked placeholder configuration
`-- .env                      # Local ignored secrets file
```

## Setup

Install the normal runtime:

```powershell
uv sync
```

Install development tools:

```powershell
uv sync --extra dev
```

Create `.env` from `.env.example` and set only the keys you need:

```powershell
Copy-Item .env.example .env
```

Useful variables:

- `OPENAI_API_KEY`: enables live OpenAI calls.
- `OPENAI_MODEL`: default `gpt-5.6` (the flagship `gpt-5.6-sol` alias).
- `OPENAI_EMBEDDING_MODEL`: default `text-embedding-3-small`.
- `OPENAI_REASONING_EFFORT`: `none`, `low`, `medium`, `high`, `xhigh`, or `max`.
- `OPENAI_REASONING_MODE`: optional `standard` or quality-first `pro` mode.
- `OPENAI_REASONING_CONTEXT`: optional `auto`, `current_turn`, or `all_turns`
  persisted-reasoning policy.
- `OPENAI_TEXT_VERBOSITY`: optional Responses API text verbosity.
- `OPENAI_PROMPT_CACHE_KEY`: optional stable key for repeated prompt-cache prefixes.
- `OPENAI_PROMPT_CACHE_MODE`: optional `implicit` or `explicit` cache policy. Explicit
  mode requires stable instructions and marks them with a cache breakpoint.
- `OPENAI_PROMPT_CACHE_TTL`: optional cache lifetime; GPT-5.6 currently supports `30m`.
- `OPENAI_MAX_TOOL_CALLS`: optional hosted-tool budget for one response.
- `OPENAI_PARALLEL_TOOL_CALLS`: optional parallel tool execution switch.
- `OPENAI_SAFETY_IDENTIFIER`: optional pre-hashed, privacy-preserving end-user ID.
- `OPENAI_STORE`: optional boolean for stateful Responses storage.
- `OPENAI_INCLUDE_ENCRYPTED_REASONING`: include encrypted reasoning items for stateless
  reasoning continuation.
- `OPENWEATHER_API_KEY`: enables live weather tool data.

Without API keys, package helpers return deterministic offline fallback output.

## Current AI Features

The implementation was verified against primary documentation on 2026-07-25 and
keeps experimental capabilities behind explicit request options:

- GPT-5.6 workload routing: `gpt-5.6` for flagship quality, `gpt-5.6-terra` for a
  quality/cost balance, and `gpt-5.6-luna` for efficient high-volume work.
- Persisted reasoning with `reasoning.context`, independent reasoning effort and pro
  mode, encrypted reasoning continuation for stateless/ZDR-compatible flows, and
  explicit prompt-cache breakpoints.
- Stored background responses with start, poll, cancel, and `previous_response_id`
  continuation. Offline runs complete immediately with deterministic snapshots.
- Stable privacy-preserving safety identifiers via `hash_safety_identifier`.
- Structured OpenAI tool outputs plus MCP titles, JSON schemas, deterministic tool
  ordering, caller eligibility, and behavior annotations.
- Host-enforced local tool policy for caller eligibility, least-privilege scopes,
  human approval provenance, per-run call budgets, and idempotent write replay.
- Dependency-free OpenTelemetry GenAI-style tool span attributes and deterministic
  graders for outcomes, trajectories, safety policy, latency, and tool budgets.
- LangGraph checkpoint/interrupt workflows that pause for operator approval and
  resume the same incident thread.

Primary design sources:

- [OpenAI GPT-5.6 model guidance](https://developers.openai.com/api/docs/guides/latest-model)
- [OpenAI background mode](https://developers.openai.com/api/docs/guides/background)
- [OpenAI conversation state](https://developers.openai.com/api/docs/guides/conversation-state)
- [OpenAI MCP and connectors](https://developers.openai.com/api/docs/guides/tools-connectors-mcp)
- [OpenAI Agents SDK human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop/)
- [OpenAI Agents SDK tracing](https://openai.github.io/openai-agents-python/tracing/)
- [Anthropic agent evaluation guidance](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [MCP 2025-11-25 tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks)
- [MCP 2025-11-25 tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
- [MCP authorization](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization)
- [MCP tool-annotation trust boundaries](https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/)
- [OpenTelemetry GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/)
- [OWASP Top 10 for Agentic Applications 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)

## Agent Runtime

The core package includes a lightweight `AgentRunner` that keeps the production
agent concerns explicit:

- input guardrails before model work starts,
- short-term/local memory recall and write-back,
- OpenAI Responses tool calling through the existing registry,
- trace events for guardrails, memory, policy decisions, tool calls, and final output,
- eval snapshots that track source, latency, output length, memory recalls, and tool calls.

`ToolExecutionContext` is trusted host context, not model-generated input. It binds a
call to a run and principal, carries scopes and approval provenance, caps calls, and
supports idempotency keys. `ToolCallRecord` makes every allow, deny, approval request,
execution, and replay observable. `evaluate_agent_trial` grades the real end state first
and then checks the trajectory, policy controls, and efficiency budget.

Run the offline-friendly examples:

```powershell
uv run python examples/agent_runtime.py
uv run python examples/governed_agent_runtime.py
```

## Next-Gen AI Backend

Install and run the optional FastAPI backend with Scalar docs:

```powershell
uv sync --extra dev --extra backend
uv run --extra backend agentic-api --host 127.0.0.1 --port 8000 --reload
```

Open the Scalar API reference at `http://127.0.0.1:8000/docs`.

Main endpoints:

- `GET /healthz`: service and model readiness.
- `GET /v1/capabilities`: current AI backend capabilities, trends, tool inventory, and sources.
- `GET /v1/models/recommendations`: model routing defaults for balanced, complex,
  low-latency, agentic, and quality-first workloads.
- `POST /v1/responses`: direct Responses-style calls with optional local function tools and hosted `web_search`.
- `POST /v1/background/responses`: start stored long-running work with optional hosted
  `web_search` and prior-response continuation.
- `GET /v1/background/responses/{response_id}`: poll a tracked response.
- `POST /v1/background/responses/{response_id}/cancel`: idempotently cancel a tracked
  response.
- `POST /v1/agents/runs`: guardrailed agent runs with memory, traces, tool-call counts, and eval snapshots.
- `POST /v1/pydantic-ai/runs`: Pydantic AI typed-agent runs with dependency injection, local tool wrappers, and validated structured output.
- `POST /v1/advanced/workflows`: graph-style plan -> retrieve -> generate -> evaluate workflow with typed events.
- `POST /v1/advanced/workflows/stream`: Server-Sent Events stream for workflow progress.
- `POST /v1/incidents/runs`: triage an incident, construct an evidence-backed
  hypothesis and reversible plan, then complete or pause at an approval interrupt.
- `GET /v1/incidents/runs/{incident_id}`: inspect the latest checkpoint and audit trail.
- `POST /v1/incidents/runs/{incident_id}/decision`: approve or reject risky actions
  and resume the exact paused checkpoint.
- `POST /v1/memory` and `POST /v1/memory/search`: local RAG memory ingestion and semantic retrieval.
- `POST /v1/evals/report`: deterministic rubric evaluation for agent outputs.
- `POST /v1/embeddings`: OpenAI embeddings with deterministic offline fallback.
- `GET /v1/tools` and `POST /v1/tools/{tool_name}`: local tools with OpenAI and MCP-compatible metadata.

## Framework Research and Decision

The framework choice was re-evaluated on 2026-07-25 using current official docs and
package metadata. LangGraph 1.2.9 was selected for the new endpoint because this use case
needs explicit state transitions, checkpoints, replayable audit state, and long-lived human
approval—not another opaque role-playing loop.

| Candidate | Current finding | Decision for this repository |
|---|---|---|
| [LangGraph 1.2.9](https://pypi.org/project/langgraph/) | Production/stable runtime with persistence, interrupts, streaming, and low-level orchestration | Selected; matches the existing FastAPI/Pydantic architecture and Python range |
| [Strands Agents](https://strandsagents.com/docs/user-guide/quickstart/overview/) | Strong graphs, sessions, typed interventions, OpenTelemetry, A2A, and evals | Capable, but would duplicate the orchestration layer and introduce AWS-oriented defaults |
| [CrewAI 1.15.2](https://pypi.org/project/crewai/) | Mature Crews/Flows, persistence, and HITL, but currently requires Python `<3.14` | Rejected because this package supports and type-checks Python 3.14 |
| [Google ADK 2.4.0](https://pypi.org/project/google-adk/) | New graph workflow runtime, Task API, HITL, sessions, and evaluation | Strong option for a Google/Vertex-centered service; too much parallel stack here |
| [Microsoft Agent Framework 1.11.0](https://pypi.org/project/agent-framework-core/) | Stable typed agents and checkpointed workflows with HITL | Strong option for Azure/.NET estates; no repository-specific advantage here |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | Lightweight agents, handoffs, guardrails, sessions, serializable HITL state, and tracing | Kept current at 0.18.3 for notebooks; LangGraph is a better fit for this deterministic control plane |
| [Pydantic AI](https://ai.pydantic.dev/) | Typed model/tool integration plus several durable-runtime integrations | Retained and upgraded to 2.18.0; complements LangGraph instead of replacing it |

### Incident-response workflow

The incident workflow is deliberately operational rather than conversational:

1. Triage derives severity and a bounded risk score from environment, symptoms, signals,
   declared impact, and recent changes.
2. Investigation produces a typed hypothesis with confidence, evidence, and unknowns.
3. Planning creates reversible diagnostic/remediation actions and applies approval policy.
4. Risky actions pause through a real LangGraph `interrupt`; the checkpoint remains pollable.
5. An approval or rejection resumes that exact thread. Approved runs produce a verified,
   rollback-ready handoff for a trusted control plane. The API never mutates production itself.

Run the complete offline lifecycle:

```powershell
uv run --extra backend python examples/incident_response.py
```

The default `InMemorySaver` preserves checkpoints across HTTP requests in one process, which
keeps examples and tests deterministic. `IncidentWorkflow(checkpointer=...)` accepts another
LangGraph checkpointer; a deployed multi-worker service should supply PostgreSQL or SQLite and
enforce authentication/authorization on the decision endpoint before accepting real approvals.

## Jupyter Notebooks

Install the base notebook environment:

```powershell
uv sync --extra dev --extra notebook
```

Register a Jupyter kernel:

```powershell
uv run --extra notebook python -m ipykernel install --user --name agentic-ai-engineering --display-name "Agentic AI Engineering"
```

Start JupyterLab:

```powershell
uv run --extra notebook jupyter lab
```

Open notebooks from:

- `notebooks/m1_foundations/`
- `notebooks/m2_multi_agent/`
- `notebooks/m3_advanced/`
- `notebooks/agentic_ai/`

Start with `notebooks/agentic_ai/07_governed_tools_and_outcome_evals.ipynb`
for the newest offline production pattern: identity-bound tools, scopes, approval,
idempotency, call budgets, portable trace attributes, and outcome-first grading.

### Framework-Specific Notebook

DSPy is kept as the advanced framework-specific dependency. CrewAI was removed
from the installable project because current CrewAI 1.15.2 excludes Python 3.14,
and the repository already covers orchestration with LangGraph and the OpenAI
Agents SDK.

Install and open the DSPy notebook:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-dspy"
uv sync --extra dev --extra notebook --extra dspy
uv run --extra notebook --extra dspy python -m ipykernel install --user --name agentic-ai-dspy --display-name "Agentic AI Engineering (DSPy)"
uv run --extra notebook --extra dspy jupyter lab
Remove-Item Env:\UV_PROJECT_ENVIRONMENT
```

## Notebook Status

The notebooks were statically checked for Python syntax and package import
references. There are no syntax errors, and all `from agentic import ...`
references resolve against `src/agentic`.

Notebook dependency groups:

- Base notebook extra: all `m1_foundations`, all `m2_multi_agent`, `m3_advanced`
  except the DSPy framework-specific notebook, and all `agentic_ai` notebooks.
- DSPy extra: `m3_advanced/02_dspy_programming.ipynb`.

## Smoke Tests

LLM wrapper:

```powershell
uv run agentic-llm "Say hello in one short sentence."
uv run agentic-llm --tools "What is the weather in Bengaluru?"
uv run python examples/agent_runtime.py
uv run python examples/governed_agent_runtime.py
uv run python examples/background_response.py
uv run --extra backend agentic-api --host 127.0.0.1 --port 8000
```

Python foundations example:

```powershell
uv run python examples/python_foundations.py
```

## Quality Checks

Run the full local gate in a disposable `.venv-check` environment:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\check.ps1
```

Or run checks individually:

```powershell
uv run --extra dev ruff format --check .
uv run --extra dev ruff check src tests examples scripts
uv run --extra dev mypy src tests
uv run --extra dev python -m codespell_lib .
uv run --extra dev pytest
```

Notebook environment resolution checks:

```powershell
uv sync --extra dev --extra notebook --dry-run
uv sync --extra dev --extra notebook --extra dspy --dry-run
```

GitHub Actions runs the same quality gate on pushes and pull requests. Dependabot
is configured for both `uv.lock` and GitHub Actions updates.
