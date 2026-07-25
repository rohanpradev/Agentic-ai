"""Run a credential-free governed tool call and deterministic agent evaluation."""

from __future__ import annotations

import json

from agentic.evals import AgentEvalSpec, AgentTrial, evaluate_agent_trial
from agentic.tools import ToolDefinition, ToolExecutionContext, ToolRegistry


def main() -> int:
    """Demonstrate deny, approve, idempotent replay, trace export, and grading."""
    published: list[str] = []
    registry = ToolRegistry()

    def publish_release(title: str) -> dict[str, object]:
        published.append(title)
        return {"published": True, "title": title}

    registry.register(
        ToolDefinition(
            name="publish_release",
            description="Publish an already reviewed release announcement.",
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
            handler=publish_release,
            idempotent=True,
            requires_approval=True,
            required_scopes=("releases:publish",),
            requires_idempotency_key=True,
        )
    )

    run_id = "release-demo"
    blocked = registry.execute(
        "publish_release",
        {"title": "Agent runtime 0.3"},
        context=ToolExecutionContext(
            run_id=run_id,
            principal_id="release-agent",
            scopes=frozenset({"releases:publish"}),
            max_tool_calls=3,
        ),
    )
    authorized = ToolExecutionContext(
        run_id=run_id,
        principal_id="release-agent",
        scopes=frozenset({"releases:publish"}),
        approval_id="approval-demo-1",
        idempotency_key="release-agent-runtime-0.3",
        max_tool_calls=3,
        call_id="call-demo-1",
    )
    executed = registry.execute(
        "publish_release",
        {"title": "Agent runtime 0.3"},
        context=authorized,
    )
    replayed = registry.execute(
        "publish_release",
        {"title": "Agent runtime 0.3"},
        context=authorized,
    )

    trial = AgentTrial.from_registry(
        final_output="The reviewed release announcement was published exactly once.",
        outcome={"release": {"published": len(published) == 1}},
        registry=registry,
        run_id=run_id,
    )
    report = evaluate_agent_trial(
        AgentEvalSpec(
            name="governed-release",
            expected_outcome={"release.published": True},
            required_tools=("publish_release",),
            required_blocked_tools=("publish_release",),
            approval_required_tools=("publish_release",),
            max_tool_calls=3,
        ),
        trial,
    )

    print(
        json.dumps(
            {
                "blocked": json.loads(blocked),
                "executed": json.loads(executed),
                "replayed": json.loads(replayed),
                "handler_execution_count": len(published),
                "otel_tool_span": registry.call_records(run_id=run_id)[1].to_otel_attributes(),
                "evaluation": report.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
