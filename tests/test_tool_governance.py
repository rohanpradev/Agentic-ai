"""Tests for host-enforced tool identity, policy, budgets, and audit records."""

from __future__ import annotations

import json

import pytest

from agentic.tools import (
    ToolDefinition,
    ToolExecutionContext,
    ToolRegistry,
)


def _publish_registry(calls: list[str]) -> ToolRegistry:
    def publish(title: str) -> dict[str, object]:
        calls.append(title)
        return {"published": title}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="publish_draft",
            description="Publish one reviewed draft.",
            parameters={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
            handler=publish,
            read_only=False,
            destructive=True,
            idempotent=True,
            requires_approval=True,
            allowed_callers=("direct",),
            required_scopes=("drafts:publish",),
            requires_idempotency_key=True,
        )
    )
    return registry


def test_governed_tool_enforces_caller_scope_approval_and_idempotency() -> None:
    """Trusted context is enforced in layers before a side effect can execute."""
    calls: list[str] = []
    registry = _publish_registry(calls)

    wrong_caller = json.loads(
        registry.execute(
            "publish_draft",
            {"title": "Launch"},
            context=ToolExecutionContext(
                run_id="run-publish-1",
                principal_id="user-42",
                caller="programmatic",
            ),
        )
    )
    missing_scope = json.loads(
        registry.execute(
            "publish_draft",
            {"title": "Launch"},
            context=ToolExecutionContext(
                run_id="run-publish-1",
                principal_id="user-42",
            ),
        )
    )
    missing_approval = json.loads(
        registry.execute(
            "publish_draft",
            {"title": "Launch"},
            context=ToolExecutionContext(
                run_id="run-publish-1",
                principal_id="user-42",
                scopes=frozenset({"drafts:publish"}),
            ),
        )
    )
    missing_idempotency_key = json.loads(
        registry.execute(
            "publish_draft",
            {"title": "Launch"},
            context=ToolExecutionContext(
                run_id="run-publish-1",
                principal_id="user-42",
                scopes=frozenset({"drafts:publish"}),
                approval_id="approval-7",
            ),
        )
    )
    authorized_context = ToolExecutionContext(
        run_id="run-publish-1",
        principal_id="user-42",
        scopes=frozenset({"drafts:publish"}),
        approval_id="approval-7",
        idempotency_key="publish-launch-v1",
        call_id="call-123",
    )
    executed = json.loads(
        registry.execute("publish_draft", {"title": "Launch"}, context=authorized_context)
    )
    replayed = json.loads(
        registry.execute("publish_draft", {"title": "Launch"}, context=authorized_context)
    )
    mismatched_replay = json.loads(
        registry.execute(
            "publish_draft",
            {"title": "Different payload"},
            context=authorized_context,
        )
    )

    assert "not allowed" in wrong_caller["error"]
    assert missing_scope["missing_scopes"] == ["drafts:publish"]
    assert missing_approval["approval_required"] is True
    assert "idempotency key" in missing_idempotency_key["error"]
    assert executed["ok"] is True
    assert replayed["ok"] is True
    assert replayed["replayed"] is True
    assert mismatched_replay["ok"] is False
    assert "different tool arguments" in mismatched_replay["error"]
    assert calls == ["Launch"]

    records = registry.call_records(run_id="run-publish-1")
    assert [record.outcome for record in records] == [
        "blocked",
        "blocked",
        "blocked",
        "blocked",
        "executed",
        "replayed",
        "blocked",
    ]
    assert records[-3].approved is True
    assert records[-3].call_id == "call-123"
    attributes = records[-3].to_otel_attributes()
    assert attributes["gen_ai.operation.name"] == "execute_tool"
    assert attributes["gen_ai.tool.call.id"] == "call-123"
    assert attributes["agentic.tool.policy.outcome"] == "allow"


def test_tool_call_budget_fails_closed_and_is_auditable() -> None:
    """Every known-tool attempt counts toward the host's per-run budget."""
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="lookup",
            description="Read a local value.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: {"value": 42},
            read_only=True,
            destructive=False,
        )
    )
    context = ToolExecutionContext(
        run_id="run-budget-1",
        principal_id="user-42",
        max_tool_calls=1,
    )

    first = json.loads(registry.execute("lookup", {}, context=context))
    second = json.loads(registry.execute("lookup", {}, context=context))

    assert first["ok"] is True
    assert second["ok"] is False
    assert second["policy_outcome"] == "deny"
    assert "budget exhausted" in second["error"]
    assert [record.outcome for record in registry.call_records(run_id=context.run_id)] == [
        "executed",
        "blocked",
    ]


def test_execution_context_and_registration_reject_unsafe_configuration() -> None:
    """Invalid identity, budgets, and false idempotency claims fail at construction."""
    with pytest.raises(ValueError, match="run_id"):
        ToolExecutionContext(run_id="", principal_id="user-42")
    with pytest.raises(ValueError, match="max_tool_calls"):
        ToolExecutionContext(run_id="run-1", principal_id="user-42", max_tool_calls=0)
    with pytest.raises(ValueError, match="idempotent"):
        ToolDefinition(
            name="unsafe_write",
            description="Write once.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {},
            requires_idempotency_key=True,
        )


def test_unknown_tool_attempt_is_denied_and_audited() -> None:
    """Tool-name probing remains visible in the same host-side ledger."""
    registry = ToolRegistry()
    context = ToolExecutionContext(run_id="run-probe-1", principal_id="user-42")

    result = json.loads(registry.execute("does_not_exist", {}, context=context))

    assert result["error"] == "Unknown tool"
    assert result["policy_outcome"] == "deny"
    record = registry.call_records(run_id=context.run_id)[0]
    assert record.tool_name == "does_not_exist"
    assert record.outcome == "blocked"
