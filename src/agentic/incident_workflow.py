"""Durable incident-response orchestration built on LangGraph.

The workflow deliberately stops at a verified remediation handoff. It never
executes production changes itself; risky actions must be approved and then
dispatched by a trusted control plane.
"""

from __future__ import annotations

from operator import add
from threading import RLock
from typing import Annotated, Literal, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field

IncidentEnvironment = Literal["development", "staging", "production"]
IncidentSeverity = Literal["sev1", "sev2", "sev3", "sev4"]
IncidentStatus = Literal["running", "awaiting_approval", "approved", "completed", "rejected"]
HypothesisCategory = Literal["change_related", "dependency", "saturation", "auth", "unknown"]
ActionRisk = Literal["low", "medium", "high", "critical"]
ApprovalChoice = Literal["approve", "reject"]


class IncidentSignal(BaseModel):
    """One normalized monitoring or telemetry signal."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    value: float | str
    unit: str | None = Field(default=None, max_length=40)
    source: str = Field(default="unknown", min_length=1, max_length=100)


class RecentChange(BaseModel):
    """A recent deploy, configuration edit, or infrastructure change."""

    model_config = ConfigDict(extra="forbid")

    change_id: str = Field(min_length=1, max_length=100)
    summary: str = Field(min_length=3, max_length=1_000)
    minutes_ago: int = Field(ge=0, le=100_000)
    reversible: bool = True


class IncidentRunRequest(BaseModel):
    """Operational context used to start an incident-response workflow."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(
        min_length=3,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$",
    )
    service: str = Field(min_length=1, max_length=200)
    environment: IncidentEnvironment
    summary: str = Field(min_length=5, max_length=2_000)
    symptoms: list[str] = Field(min_length=1, max_length=50)
    signals: list[IncidentSignal] = Field(default_factory=list, max_length=100)
    recent_changes: list[RecentChange] = Field(default_factory=list, max_length=50)
    customer_impact: str | None = Field(default=None, max_length=2_000)
    constraints: list[str] = Field(default_factory=list, max_length=50)
    severity: IncidentSeverity | None = None


class RootCauseHypothesis(BaseModel):
    """Evidence-backed working hypothesis produced by the investigation node."""

    model_config = ConfigDict(extra="forbid")

    category: HypothesisCategory
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str]
    unknowns: list[str]


class MitigationAction(BaseModel):
    """One bounded remediation or evidence-gathering action."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    title: str
    description: str
    risk: ActionRisk
    reversible: bool
    approval_required: bool
    rollback: str


class ApprovalRequest(BaseModel):
    """Serializable approval interrupt surfaced to an operator."""

    model_config = ConfigDict(extra="forbid")

    question: str
    blocked_action_ids: list[str]
    risk_summary: str
    required_role: str


class ApprovalDecision(BaseModel):
    """Human decision used to resume a paused incident workflow."""

    model_config = ConfigDict(extra="forbid")

    decision: ApprovalChoice
    reviewer: str = Field(min_length=2, max_length=200)
    comment: str | None = Field(default=None, max_length=2_000)


class IncidentAuditEvent(BaseModel):
    """Observable state transition in the incident workflow."""

    model_config = ConfigDict(extra="forbid")

    sequence: int = Field(ge=1)
    stage: str
    message: str
    data: dict[str, object] = Field(default_factory=dict)


class RemediationHandoff(BaseModel):
    """Verified handoff artifact for a trusted execution system or operator."""

    model_config = ConfigDict(extra="forbid")

    owner_role: str
    action_ids: list[str]
    constraints: list[str]
    rollback_ready: bool
    execution_note: str


class WorkflowVerification(BaseModel):
    """Deterministic policy and completeness checks for the proposed response."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    checks: dict[str, bool]


class IncidentRunSnapshot(BaseModel):
    """Current checkpointed view of an incident workflow."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    service: str
    environment: IncidentEnvironment
    severity: IncidentSeverity
    risk_score: int = Field(ge=0, le=100)
    status: IncidentStatus
    current_stage: str
    framework: Literal["langgraph"] = "langgraph"
    persistence: Literal["in_memory_checkpointer", "custom_checkpointer"]
    hypothesis: RootCauseHypothesis | None = None
    mitigation_plan: list[MitigationAction]
    approval_request: ApprovalRequest | None = None
    decision: ApprovalDecision | None = None
    handoff: RemediationHandoff | None = None
    verification: WorkflowVerification | None = None
    resolution: str | None = None
    next_nodes: tuple[str, ...] = ()
    audit: list[IncidentAuditEvent]


class IncidentState(TypedDict, total=False):
    """JSON-serializable LangGraph state for one incident thread."""

    incident_id: str
    service: str
    environment: IncidentEnvironment
    summary: str
    symptoms: list[str]
    signals: list[dict[str, object]]
    recent_changes: list[dict[str, object]]
    customer_impact: str | None
    constraints: list[str]
    requested_severity: IncidentSeverity | None
    severity: IncidentSeverity
    risk_score: int
    status: IncidentStatus
    current_stage: str
    hypothesis: dict[str, object]
    mitigation_plan: list[dict[str, object]]
    approval_request: dict[str, object] | None
    decision: dict[str, object] | None
    handoff: dict[str, object] | None
    verification: dict[str, object] | None
    resolution: str | None
    audit: Annotated[list[dict[str, object]], add]


class IncidentNotFoundError(LookupError):
    """Raised when an incident thread is unknown to this workflow service."""


class IncidentAlreadyExistsError(ValueError):
    """Raised when an incident ID would overwrite an existing thread."""


class IncidentNotAwaitingApprovalError(ValueError):
    """Raised when a decision is sent to a workflow that is not paused."""


class IncidentWorkflow:
    """Checkpointed LangGraph incident workflow with interrupt/resume approval."""

    def __init__(self, *, checkpointer: BaseCheckpointSaver[str] | None = None) -> None:
        """Build the graph with an in-memory or caller-supplied checkpointer."""
        builder = StateGraph(IncidentState)
        builder.add_node("triage", _triage_incident)
        builder.add_node("investigate", _investigate_incident)
        builder.add_node("plan", _plan_mitigation)
        builder.add_node("approval", _request_approval)
        builder.add_node("prepare_handoff", _prepare_handoff)
        builder.add_node("verify", _verify_plan)
        builder.add_node("finalize", _finalize_incident)
        builder.add_edge(START, "triage")
        builder.add_edge("triage", "investigate")
        builder.add_edge("investigate", "plan")
        builder.add_conditional_edges(
            "plan",
            _route_after_plan,
            {"approval": "approval", "verify": "verify"},
        )
        builder.add_conditional_edges(
            "approval",
            _route_after_approval,
            {"prepare_handoff": "prepare_handoff", "finalize": "finalize"},
        )
        builder.add_edge("prepare_handoff", "verify")
        builder.add_edge("verify", "finalize")
        builder.add_edge("finalize", END)
        self._graph = builder.compile(checkpointer=checkpointer or InMemorySaver())
        self._persistence: Literal["in_memory_checkpointer", "custom_checkpointer"] = (
            "custom_checkpointer" if checkpointer is not None else "in_memory_checkpointer"
        )
        self._lock = RLock()

    def start(self, payload: IncidentRunRequest) -> IncidentRunSnapshot:
        """Start a unique incident thread and run until completion or approval."""
        with self._lock:
            try:
                self._snapshot(payload.incident_id)
            except IncidentNotFoundError:
                pass
            else:
                raise IncidentAlreadyExistsError(payload.incident_id)
            self._graph.invoke(
                _initial_state(payload),
                _thread_config(payload.incident_id),
            )
            return self._snapshot(payload.incident_id)

    def get(self, incident_id: str) -> IncidentRunSnapshot:
        """Return the latest checkpoint for an incident thread."""
        with self._lock:
            return self._snapshot(incident_id)

    def decide(
        self,
        incident_id: str,
        decision: ApprovalDecision,
    ) -> IncidentRunSnapshot:
        """Approve or reject pending actions and resume the exact checkpoint."""
        with self._lock:
            current = self.get(incident_id)
            if current.status != "awaiting_approval":
                raise IncidentNotAwaitingApprovalError(incident_id)
            self._graph.invoke(
                Command[object](resume=decision.model_dump(mode="json")),
                _thread_config(incident_id),
            )
            return self._snapshot(incident_id)

    def _snapshot(self, incident_id: str) -> IncidentRunSnapshot:
        checkpoint = self._graph.get_state(_thread_config(incident_id))
        if not checkpoint.values:
            raise IncidentNotFoundError(incident_id)
        state = cast(IncidentState, checkpoint.values)
        return _snapshot_from_state(
            state,
            next_nodes=tuple(checkpoint.next),
            persistence=self._persistence,
        )


def _initial_state(payload: IncidentRunRequest) -> IncidentState:
    data = payload.model_dump(mode="json")
    return IncidentState(
        incident_id=payload.incident_id,
        service=payload.service,
        environment=payload.environment,
        summary=payload.summary,
        symptoms=list(payload.symptoms),
        signals=cast(list[dict[str, object]], data["signals"]),
        recent_changes=cast(list[dict[str, object]], data["recent_changes"]),
        customer_impact=payload.customer_impact,
        constraints=list(payload.constraints),
        requested_severity=payload.severity,
        status="running",
        current_stage="intake",
        mitigation_plan=[],
        approval_request=None,
        decision=None,
        handoff=None,
        verification=None,
        resolution=None,
        audit=[],
    )


def _thread_config(incident_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": incident_id}}


def _triage_incident(state: IncidentState) -> IncidentState:
    score = _risk_score(state)
    severity = _severity_from_score(score)
    event = _event(
        state,
        "triage",
        "Classified incident severity and operational risk.",
        {"risk_score": score, "severity": severity},
    )
    return IncidentState(
        risk_score=score,
        severity=severity,
        status="running",
        current_stage="triage",
        audit=[event],
    )


def _investigate_incident(state: IncidentState) -> IncidentState:
    text = _incident_text(state)
    changes = sorted(state.get("recent_changes", []), key=_minutes_ago)
    recent_change = changes[0] if changes and _minutes_ago(changes[0]) <= 120 else None

    category: HypothesisCategory = "unknown"
    summary = "The available evidence is insufficient to name a dominant failure mode."
    confidence = 0.4
    evidence = _signal_evidence(state)
    unknowns: list[str] = []

    if recent_change is not None:
        category = "change_related"
        change_summary = str(recent_change.get("summary", "recent change"))
        summary = f"A recent change is temporally correlated with the incident: {change_summary}"
        confidence = 0.78 if evidence else 0.68
        evidence.append(
            f"Change {recent_change.get('change_id', 'unknown')} occurred "
            f"{_minutes_ago(recent_change)} minutes ago."
        )
    elif any(term in text for term in ("timeout", "upstream", "dependency", "dns", "gateway")):
        category = "dependency"
        summary = "Dependency degradation is the leading hypothesis based on timeout signals."
        confidence = 0.67
    elif any(term in text for term in ("cpu", "memory", "queue", "saturation", "throttle")):
        category = "saturation"
        summary = "Resource saturation is the leading hypothesis based on capacity signals."
        confidence = 0.66
    elif any(term in text for term in ("auth", "token", "credential", "permission", "401", "403")):
        category = "auth"
        summary = "An authentication or authorization regression is the leading hypothesis."
        confidence = 0.64

    if not state.get("signals"):
        unknowns.append("No normalized telemetry signals were supplied.")
    if recent_change is None:
        unknowns.append("No change inside the two-hour correlation window was supplied.")
    if not state.get("customer_impact"):
        unknowns.append("Customer impact has not been quantified.")

    hypothesis = RootCauseHypothesis(
        category=category,
        summary=summary,
        confidence=confidence,
        evidence=evidence,
        unknowns=unknowns,
    )
    event = _event(
        state,
        "investigate",
        "Built an evidence-backed root-cause hypothesis.",
        {"category": category, "confidence": confidence, "evidence_count": len(evidence)},
    )
    return IncidentState(
        hypothesis=hypothesis.model_dump(mode="json"),
        current_stage="investigate",
        audit=[event],
    )


def _plan_mitigation(state: IncidentState) -> IncidentState:
    hypothesis = RootCauseHypothesis.model_validate(state["hypothesis"])
    environment = state["environment"]
    actions = [
        _action(
            "correlate-evidence",
            "Correlate traces, logs, and metrics",
            "Build a shared timeline around the first symptom and retain links as evidence.",
            risk="low",
            reversible=True,
            environment=environment,
            rollback="No rollback is needed for this read-only action.",
        )
    ]

    if hypothesis.category == "change_related":
        changes = sorted(state.get("recent_changes", []), key=_minutes_ago)
        change = changes[0]
        reversible = bool(change.get("reversible", True))
        actions.append(
            _action(
                "rollback-recent-change",
                "Prepare rollback of the correlated change",
                f"Prepare a bounded rollback for {change.get('change_id', 'the recent change')}.",
                risk="high" if reversible else "critical",
                reversible=reversible,
                environment=environment,
                rollback="Re-apply the prior known-good artifact after health verification.",
            )
        )
    elif hypothesis.category == "dependency":
        actions.append(
            _action(
                "isolate-dependency",
                "Prepare dependency isolation",
                "Route a controlled traffic slice away from the suspected dependency.",
                risk="high",
                reversible=True,
                environment=environment,
                rollback="Restore the previous routing weights.",
            )
        )
    elif hypothesis.category == "saturation":
        actions.append(
            _action(
                "scale-service",
                "Prepare a bounded capacity increase",
                "Increase capacity one step while monitoring saturation and error rate.",
                risk="high",
                reversible=True,
                environment=environment,
                rollback="Return capacity to the pre-incident setting.",
            )
        )
    elif hypothesis.category == "auth":
        actions.append(
            _action(
                "revert-auth-config",
                "Prepare authentication configuration rollback",
                "Restore the last known-good authentication configuration or secret reference.",
                risk="critical",
                reversible=True,
                environment=environment,
                rollback="Restore the current configuration snapshot if validation regresses.",
            )
        )
    else:
        actions.append(
            _action(
                "increase-diagnostic-sampling",
                "Increase bounded diagnostic sampling",
                "Collect a short, privacy-filtered sample before choosing a mutating action.",
                risk="medium",
                reversible=True,
                environment=environment,
                rollback="Return sampling to the previous rate.",
            )
        )

    if state["severity"] in ("sev1", "sev2"):
        actions.append(
            _action(
                "publish-incident-update",
                "Draft a stakeholder incident update",
                "Summarize impact, evidence, next checkpoint, and current mitigation status.",
                risk="low",
                reversible=True,
                environment=environment,
                rollback="Keep the draft unpublished until the communication owner reviews it.",
            )
        )

    blocked = [action.action_id for action in actions if action.approval_required]
    approval_request: ApprovalRequest | None = None
    status: IncidentStatus = "running"
    if blocked:
        status = "awaiting_approval"
        approval_request = ApprovalRequest(
            question="Approve the risky remediation actions for handoff?",
            blocked_action_ids=blocked,
            risk_summary=(
                "The plan includes production-impacting or high-risk actions. Approval records "
                "intent but this service will not execute external changes."
            ),
            required_role=(
                "incident_commander" if environment == "production" else "on_call_engineer"
            ),
        )

    event = _event(
        state,
        "plan",
        "Created a reversible mitigation plan and evaluated approval policy.",
        {"action_count": len(actions), "blocked_action_ids": blocked},
    )
    return IncidentState(
        mitigation_plan=[action.model_dump(mode="json") for action in actions],
        approval_request=(
            approval_request.model_dump(mode="json") if approval_request is not None else None
        ),
        status=status,
        current_stage="approval" if blocked else "verification",
        audit=[event],
    )


def _request_approval(state: IncidentState) -> IncidentState:
    resume_payload = interrupt(state["approval_request"])
    decision = ApprovalDecision.model_validate(resume_payload)
    status: IncidentStatus = "approved" if decision.decision == "approve" else "rejected"
    decision_verb = "approved" if decision.decision == "approve" else "rejected"
    event = _event(
        state,
        "approval",
        f"Reviewer {decision.reviewer} {decision_verb} the remediation handoff.",
        {"decision": decision.decision, "reviewer": decision.reviewer},
    )
    return IncidentState(
        decision=decision.model_dump(mode="json"),
        status=status,
        current_stage="handoff" if status == "approved" else "finalize",
        audit=[event],
    )


def _prepare_handoff(state: IncidentState) -> IncidentState:
    actions = [MitigationAction.model_validate(item) for item in state["mitigation_plan"]]
    handoff = RemediationHandoff(
        owner_role=(
            "incident_commander" if state["environment"] == "production" else "on_call_engineer"
        ),
        action_ids=[action.action_id for action in actions],
        constraints=list(state.get("constraints", [])),
        rollback_ready=all(action.reversible and bool(action.rollback) for action in actions),
        execution_note=(
            "Plan is approved and ready for a trusted control plane or operator. "
            "No production action was executed by the agent service."
        ),
    )
    event = _event(
        state,
        "handoff",
        "Prepared an approved, rollback-aware remediation handoff.",
        {"action_ids": handoff.action_ids, "owner_role": handoff.owner_role},
    )
    return IncidentState(
        handoff=handoff.model_dump(mode="json"),
        current_stage="verification",
        audit=[event],
    )


def _verify_plan(state: IncidentState) -> IncidentState:
    actions = [MitigationAction.model_validate(item) for item in state["mitigation_plan"]]
    approval_required = any(action.approval_required for action in actions)
    decision = state.get("decision")
    handoff = state.get("handoff")
    checks = {
        "hypothesis_present": bool(state.get("hypothesis")),
        "plan_present": bool(actions),
        "risky_actions_have_rollback": all(
            action.risk == "low" or (action.reversible and bool(action.rollback))
            for action in actions
        ),
        "approval_recorded_when_required": (
            not approval_required or bool(decision and decision.get("decision") == "approve")
        ),
        "external_execution_is_delegated": (not approval_required or bool(handoff)),
        "constraints_preserved": (
            not handoff or handoff.get("constraints") == state.get("constraints", [])
        ),
    }
    verification = WorkflowVerification(
        score=sum(checks.values()) / len(checks),
        checks=checks,
    )
    event = _event(
        state,
        "verify",
        "Evaluated safety, approval, rollback, and handoff completeness.",
        {"score": verification.score, "checks": checks},
    )
    return IncidentState(
        verification=verification.model_dump(mode="json"),
        current_stage="finalize",
        audit=[event],
    )


def _finalize_incident(state: IncidentState) -> IncidentState:
    rejected = state.get("status") == "rejected"
    if rejected:
        resolution = "The reviewer rejected the risky remediation plan; no handoff was created."
        status: IncidentStatus = "rejected"
    elif state.get("handoff"):
        resolution = (
            "The approved remediation plan passed verification and is ready for trusted execution."
        )
        status = "completed"
    else:
        resolution = "The low-risk diagnostic plan passed verification without requiring approval."
        status = "completed"
    event = _event(
        state,
        "finalize",
        resolution,
        {"status": status},
    )
    return IncidentState(
        resolution=resolution,
        status=status,
        current_stage="finished",
        audit=[event],
    )


def _route_after_plan(state: IncidentState) -> Literal["approval", "verify"]:
    return "approval" if state.get("status") == "awaiting_approval" else "verify"


def _route_after_approval(state: IncidentState) -> Literal["prepare_handoff", "finalize"]:
    return "prepare_handoff" if state.get("status") == "approved" else "finalize"


def _action(
    action_id: str,
    title: str,
    description: str,
    *,
    risk: ActionRisk,
    reversible: bool,
    environment: IncidentEnvironment,
    rollback: str,
) -> MitigationAction:
    approval_required = risk in ("high", "critical") or (
        environment == "production" and risk == "medium"
    )
    return MitigationAction(
        action_id=action_id,
        title=title,
        description=description,
        risk=risk,
        reversible=reversible,
        approval_required=approval_required,
        rollback=rollback,
    )


def _risk_score(state: IncidentState) -> int:
    score = {"development": 5, "staging": 15, "production": 30}[state["environment"]]
    if state.get("customer_impact"):
        score += 20
    text = _incident_text(state)
    if any(term in text for term in ("outage", "unavailable", "data loss", "all users")):
        score += 20
    if any(term in text for term in ("degraded", "latency", "timeout", "errors")):
        score += 10
    if state.get("recent_changes"):
        score += 10

    for signal in state.get("signals", []):
        name = str(signal.get("name", "")).lower().replace("-", "_")
        numeric = _numeric_value(signal.get("value"))
        if numeric is None:
            continue
        if "error_rate" in name:
            ratio = numeric / 100 if numeric > 1 else numeric
            if ratio >= 0.1:
                score += 20
            elif ratio >= 0.03:
                score += 10
        elif "availability" in name:
            ratio = numeric / 100 if numeric > 1 else numeric
            if ratio < 0.95:
                score += 20
            elif ratio < 0.99:
                score += 10
        elif "latency" in name and numeric >= 2_000:
            score += 10

    requested = state.get("requested_severity")
    minimum = {"sev1": 85, "sev2": 60, "sev3": 35, "sev4": 0}.get(requested or "sev4", 0)
    return min(100, max(score, minimum))


def _severity_from_score(score: int) -> IncidentSeverity:
    if score >= 85:
        return "sev1"
    if score >= 60:
        return "sev2"
    if score >= 35:
        return "sev3"
    return "sev4"


def _signal_evidence(state: IncidentState) -> list[str]:
    evidence: list[str] = []
    for signal in state.get("signals", [])[:8]:
        unit = f" {signal['unit']}" if signal.get("unit") else ""
        evidence.append(
            f"{signal.get('name', 'signal')}={signal.get('value', 'unknown')}{unit} "
            f"from {signal.get('source', 'unknown')}."
        )
    return evidence


def _incident_text(state: IncidentState) -> str:
    return " ".join(
        [state.get("summary", ""), *state.get("symptoms", []), state.get("customer_impact") or ""]
    ).lower()


def _minutes_ago(change: dict[str, object]) -> int:
    value = change.get("minutes_ago", 100_000)
    return int(value) if isinstance(value, int | float) else 100_000


def _numeric_value(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.rstrip("%"))
        except ValueError:
            return None
    return None


def _event(
    state: IncidentState,
    stage: str,
    message: str,
    data: dict[str, object],
) -> dict[str, object]:
    return IncidentAuditEvent(
        sequence=len(state.get("audit", [])) + 1,
        stage=stage,
        message=message,
        data=data,
    ).model_dump(mode="json")


def _snapshot_from_state(
    state: IncidentState,
    *,
    next_nodes: tuple[str, ...],
    persistence: Literal["in_memory_checkpointer", "custom_checkpointer"],
) -> IncidentRunSnapshot:
    hypothesis = state.get("hypothesis")
    approval_request = state.get("approval_request")
    decision = state.get("decision")
    handoff = state.get("handoff")
    verification = state.get("verification")
    return IncidentRunSnapshot(
        incident_id=state["incident_id"],
        service=state["service"],
        environment=state["environment"],
        severity=state["severity"],
        risk_score=state["risk_score"],
        status=state["status"],
        current_stage=state["current_stage"],
        persistence=persistence,
        hypothesis=(
            RootCauseHypothesis.model_validate(hypothesis) if hypothesis is not None else None
        ),
        mitigation_plan=[
            MitigationAction.model_validate(item) for item in state.get("mitigation_plan", [])
        ],
        approval_request=(
            ApprovalRequest.model_validate(approval_request)
            if approval_request is not None
            else None
        ),
        decision=ApprovalDecision.model_validate(decision) if decision is not None else None,
        handoff=RemediationHandoff.model_validate(handoff) if handoff is not None else None,
        verification=(
            WorkflowVerification.model_validate(verification) if verification is not None else None
        ),
        resolution=state.get("resolution"),
        next_nodes=next_nodes,
        audit=[IncidentAuditEvent.model_validate(item) for item in state.get("audit", [])],
    )
