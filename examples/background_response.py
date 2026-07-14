"""Start a long-running Responses API task with a deterministic offline fallback."""

from __future__ import annotations

from agentic import LLMClient


def main() -> int:
    """Start background work and print its pollable lifecycle snapshot."""
    response = LLMClient(offline=True).start_background(
        "Compare durable task semantics for production agent workflows.",
        instructions="Return a concise, evidence-oriented engineering recommendation.",
        hosted_tools=[{"type": "web_search"}],
    )
    print(
        {
            "id": response.id,
            "status": response.status,
            "terminal": response.terminal,
            "source": response.source,
            "output": response.output,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
