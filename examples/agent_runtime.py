"""Run the local agent runtime with memory, guardrails, and tracing."""

from __future__ import annotations

from agentic import AgentRunner, InMemoryAgentMemory


def main() -> int:
    """Run a small offline-friendly agent example."""
    memory = InMemoryAgentMemory()
    memory.remember(
        "The user prefers concise answers with concrete next steps.",
        namespace="demo",
    )
    runner = AgentRunner(memory=memory)
    result = runner.run("What is the current UTC time?", thread_id="demo")

    print(result.output)
    print(result.eval_snapshot.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
