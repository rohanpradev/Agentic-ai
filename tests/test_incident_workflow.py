"""Tests for the durable LangGraph incident-response workflow."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver

from agentic.incident_workflow import (
    ApprovalDecision,
    IncidentAlreadyExistsError,
    IncidentNotAwaitingApprovalError,
    IncidentNotFoundError,
    IncidentRunRequest,
    IncidentWorkflow,
)


def _production_incident(incident_id: str = "inc-checkout-001") -> IncidentRunRequest:
    return IncidentRunRequest.model_validate(
        {
            "incident_id": incident_id,
            "service": "checkout-api",
            "environment": "production",
            "summary": "Checkout error rate spiked immediately after a deployment.",
            "symptoms": [
                "Customers see HTTP 500 errors during payment confirmation.",
                "p95 latency increased above four seconds.",
            ],
            "signals": [
                {
                    "name": "error_rate",
                    "value": 0.31,
                    "unit": "ratio",
                    "source": "prometheus",
                },
                {
                    "name": "p95_latency_ms",
                    "value": 4_800,
                    "unit": "ms",
                    "source": "prometheus",
                },
            ],
            "recent_changes": [
                {
                    "change_id": "deploy-a91f",
                    "summary": "Released checkout-api build a91f.",
                    "minutes_ago": 18,
                    "reversible": True,
                }
            ],
            "customer_impact": "About 31% of checkout attempts are failing.",
            "constraints": ["Do not mutate the payments database."],
        }
    )


def test_production_change_incident_pauses_for_approval() -> None:
    """A high-risk production rollback pauses with checkpointed state."""
    workflow = IncidentWorkflow()

    result = workflow.start(_production_incident())

    assert result.framework == "langgraph"
    assert result.persistence == "in_memory_checkpointer"
    assert result.status == "awaiting_approval"
    assert result.severity == "sev1"
    assert result.hypothesis is not None
    assert result.hypothesis.category == "change_related"
    assert result.approval_request is not None
    assert "rollback-recent-change" in result.approval_request.blocked_action_ids
    assert result.next_nodes == ("approval",)
    assert [event.stage for event in result.audit] == ["triage", "investigate", "plan"]
    assert [event.sequence for event in result.audit] == [1, 2, 3]


def test_approval_resumes_and_builds_verified_handoff() -> None:
    """An approval resumes the exact graph thread and creates no direct side effect."""
    workflow = IncidentWorkflow()
    workflow.start(_production_incident())

    result = workflow.decide(
        "inc-checkout-001",
        ApprovalDecision(
            decision="approve",
            reviewer="incident-commander@example.com",
            comment="Rollback window and owner confirmed.",
        ),
    )

    assert result.status == "completed"
    assert result.current_stage == "finished"
    assert result.decision is not None
    assert result.decision.decision == "approve"
    assert result.handoff is not None
    assert result.handoff.rollback_ready is True
    assert result.handoff.constraints == ["Do not mutate the payments database."]
    assert "No production action was executed" in result.handoff.execution_note
    assert result.verification is not None
    assert result.verification.score == 1.0
    assert result.next_nodes == ()
    assert [event.stage for event in result.audit][-4:] == [
        "approval",
        "handoff",
        "verify",
        "finalize",
    ]


def test_rejection_finishes_without_a_handoff() -> None:
    """A rejected mitigation records the decision and fails closed."""
    workflow = IncidentWorkflow()
    workflow.start(_production_incident())

    result = workflow.decide(
        "inc-checkout-001",
        ApprovalDecision(
            decision="reject",
            reviewer="incident-commander@example.com",
            comment="Investigate the database signal first.",
        ),
    )

    assert result.status == "rejected"
    assert result.handoff is None
    assert result.verification is None
    assert result.resolution is not None
    assert "rejected" in result.resolution.lower()


def test_low_risk_diagnostic_incident_completes_without_approval() -> None:
    """A development-only diagnostic path runs straight through verification."""
    workflow = IncidentWorkflow()
    request = IncidentRunRequest(
        incident_id="inc-dev-001",
        service="catalog-api",
        environment="development",
        summary="One synthetic probe returned an unexpected response.",
        symptoms=["The development probe response did not match its fixture."],
    )

    result = workflow.start(request)

    assert result.status == "completed"
    assert result.severity == "sev4"
    assert result.approval_request is None
    assert result.handoff is None
    assert result.verification is not None
    assert result.verification.score == 1.0


def test_incident_identity_and_state_transitions_are_guarded() -> None:
    """Duplicate, missing, and already-finished decisions fail explicitly."""
    workflow = IncidentWorkflow()
    request = IncidentRunRequest(
        incident_id="inc-dev-002",
        service="catalog-api",
        environment="development",
        summary="A single development check returned an unexpected response.",
        symptoms=["A fixture comparison failed."],
    )
    workflow.start(request)

    with pytest.raises(IncidentAlreadyExistsError):
        workflow.start(request)
    with pytest.raises(IncidentNotFoundError):
        workflow.get("does-not-exist")
    with pytest.raises(IncidentNotAwaitingApprovalError):
        workflow.decide(
            request.incident_id,
            ApprovalDecision(decision="approve", reviewer="on-call@example.com"),
        )


def test_injected_checkpointer_restores_run_in_a_new_service() -> None:
    """A caller-owned checkpointer can restore and resume state after service recreation."""
    checkpointer = InMemorySaver()
    first_service = IncidentWorkflow(checkpointer=checkpointer)
    first_service.start(_production_incident("inc-restored-001"))

    restored_service = IncidentWorkflow(checkpointer=checkpointer)
    pending = restored_service.get("inc-restored-001")
    completed = restored_service.decide(
        "inc-restored-001",
        ApprovalDecision(decision="approve", reviewer="incident-commander@example.com"),
    )

    assert pending.status == "awaiting_approval"
    assert pending.persistence == "custom_checkpointer"
    assert completed.status == "completed"
