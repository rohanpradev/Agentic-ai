# Agentic AI Engineering Instructions

This is a `uv`-based Python package for agentic AI engineering examples, notebooks, and reusable helpers.

## Project Shape

- Core package code lives in `src/agentic`.
- Fast tests live in `tests`.
- Runnable examples live in `examples`.
- Notebooks should remain importable without paid API keys by using deterministic offline fallbacks.

## Implementation Rules

- Prefer typed, dependency-light helpers in the core package.
- Keep live OpenAI calls optional. Tests should pass with `OPENAI_API_KEY` unset.
- Put tool behavior in explicit tool metadata and local handlers.
- Preserve traceability for agent loops: guardrail decisions, memory reads/writes, tool calls, and eval metrics should be observable.

## Validation

Use the local quality gate when possible:

```powershell
uv run --extra dev ruff format --check .
uv run --extra dev ruff check src tests examples scripts
uv run --extra dev mypy src tests
uv run --extra dev pytest
```
