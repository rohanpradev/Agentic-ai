"""Run a checkpointed incident triage and approval workflow without API keys."""

from __future__ import annotations

from agentic import ApprovalDecision, IncidentRunRequest, IncidentWorkflow


def main() -> int:
    """Start a production incident, inspect its pause, then approve the handoff."""
    workflow = IncidentWorkflow()
    incident = IncidentRunRequest.model_validate(
        {
            "incident_id": "inc-checkout-demo",
            "service": "checkout-api",
            "environment": "production",
            "summary": "Checkout errors increased immediately after a deployment.",
            "symptoms": ["Payment confirmation returns HTTP 500 for many customers."],
            "signals": [
                {
                    "name": "error_rate",
                    "value": 0.27,
                    "unit": "ratio",
                    "source": "prometheus",
                }
            ],
            "recent_changes": [
                {
                    "change_id": "deploy-a91f",
                    "summary": "Released checkout-api build a91f.",
                    "minutes_ago": 14,
                }
            ],
            "customer_impact": "Customers cannot complete checkout.",
        }
    )

    pending = workflow.start(incident)
    print(pending.model_dump_json(indent=2))

    completed = workflow.decide(
        incident.incident_id,
        ApprovalDecision(
            decision="approve",
            reviewer="demo-incident-commander",
            comment="Rollback owner and monitoring window confirmed.",
        ),
    )
    print(completed.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
