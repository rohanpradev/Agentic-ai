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
|   |-- llm.py                # OpenAI Responses client and notebook LLM factory
|   |-- pydantic_ai_agents.py # Pydantic AI typed-agent integration
|   |-- embeddings.py         # text-embedding-3-small helper with offline fallback
|   |-- tools.py              # Function-tool registry with OpenAI and MCP metadata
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

The implementation was verified against primary documentation on 2026-07-14 and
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
- Approval-gated local tools that fail closed until trusted application code records
  a human or policy decision.

Primary design sources:

- [OpenAI GPT-5.6 model guidance](https://developers.openai.com/api/docs/guides/latest-model)
- [OpenAI background mode](https://developers.openai.com/api/docs/guides/background)
- [OpenAI conversation state](https://developers.openai.com/api/docs/guides/conversation-state)
- [OpenAI MCP and connectors](https://developers.openai.com/api/docs/guides/tools-connectors-mcp)
- [OpenAI Agents SDK human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop/)
- [MCP 2025-11-25 tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks)
- [MCP 2025-11-25 tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

## Agent Runtime

The core package includes a lightweight `AgentRunner` that keeps the production
agent concerns explicit:

- input guardrails before model work starts,
- short-term/local memory recall and write-back,
- OpenAI Responses tool calling through the existing registry,
- trace events for guardrails, memory, tool calls, and final output,
- eval snapshots that track source, latency, output length, memory recalls, and tool calls.

Run the offline-friendly example:

```powershell
uv run python examples/agent_runtime.py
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
- `POST /v1/memory` and `POST /v1/memory/search`: local RAG memory ingestion and semantic retrieval.
- `POST /v1/evals/report`: deterministic rubric evaluation for agent outputs.
- `POST /v1/embeddings`: OpenAI embeddings with deterministic offline fallback.
- `GET /v1/tools` and `POST /v1/tools/{tool_name}`: local tools with OpenAI and MCP-compatible metadata.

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

### Framework-Specific Notebook

DSPy is kept as the advanced framework-specific dependency. CrewAI was removed
from the installable project because CrewAI 1.x and DSPy 3.x have incompatible
upstream `json-repair` requirements, and the repository already covers
orchestration with LangGraph and the OpenAI Agents SDK.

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
