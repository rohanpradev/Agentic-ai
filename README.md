# Agentic AI Engineering Workspace

Fast `uv` workspace for Python foundations, OpenAI LLM setup, tool calling,
embeddings, and agentic AI notebooks.

## Project Layout

```text
.
|-- src/agentic/              # Importable Python package
|   |-- config.py             # Env-driven runtime config
|   |-- llm.py                # OpenAI Responses client and notebook LLM factory
|   |-- embeddings.py         # text-embedding-3-small helper with offline fallback
|   |-- tools.py              # Function-tool registry and simple tools
|   `-- foundations/          # Beginner Python examples
|-- notebooks/                # Learning notebooks by module
|-- examples/                 # Small runnable examples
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
- `OPENAI_MODEL`: default `gpt-5-mini`.
- `OPENAI_EMBEDDING_MODEL`: default `text-embedding-3-small`.
- `OPENWEATHER_API_KEY`: enables live weather tool data.

Without API keys, package helpers return deterministic offline fallback output.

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

Framework-specific notebooks:

- `notebooks/m3_advanced/02_crewai_orchestration.ipynb`

  ```powershell
  uv sync --extra dev --extra notebook --extra crewai
  uv run --extra notebook --extra crewai jupyter lab
  ```

- `notebooks/m3_advanced/03_dspy_programming.ipynb`

  ```powershell
  uv sync --extra dev --extra notebook --extra dspy
  uv run --extra notebook --extra dspy jupyter lab
  ```

Use only one of `crewai` or `dspy` in the same environment. Their current
upstream dependencies require incompatible `json-repair` versions, so the
project declares those extras as conflicting.

## Notebook Status

The notebooks were statically checked for Python syntax and package import
references. There are no syntax errors, and all `from agentic import ...`
references resolve against `src/agentic`.

Notebook dependency groups:

- Base notebook extra: all `m1_foundations`, all `m2_multi_agent`, `m3_advanced`
  except the two framework-specific notebooks, and all `agentic_ai` notebooks.
- CrewAI extra: `m3_advanced/02_crewai_orchestration.ipynb`.
- DSPy extra: `m3_advanced/03_dspy_programming.ipynb`.

## Smoke Tests

LLM wrapper:

```powershell
uv run agentic-llm "Say hello in one short sentence."
uv run agentic-llm --tools "What is the weather in Bengaluru?"
```

Python foundations example:

```powershell
uv run python examples/python_foundations.py
```

## Quality Checks

```powershell
uv run --extra dev pytest
uv run --extra dev ruff check src tests examples
uv run --extra dev mypy src tests
```

Notebook environment resolution checks:

```powershell
uv sync --extra dev --extra notebook --dry-run
uv sync --extra dev --extra notebook --extra crewai --dry-run
uv sync --extra dev --extra notebook --extra dspy --dry-run
```
