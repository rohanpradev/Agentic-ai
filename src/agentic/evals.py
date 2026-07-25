"""Deterministic outcome and trajectory evaluation for agent runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from agentic.tools import ToolCallRecord, ToolRegistry

EvalCategory = Literal["outcome", "trajectory", "safety", "efficiency"]


@dataclass(frozen=True, slots=True)
class AgentTrial:
    """One agent attempt with its final state and complete tool trajectory."""

    final_output: str
    outcome: Mapping[str, object] = field(default_factory=dict)
    tool_calls: tuple[ToolCallRecord, ...] = ()
    duration_seconds: float = 0.0

    @classmethod
    def from_registry(
        cls,
        *,
        final_output: str,
        outcome: Mapping[str, object],
        registry: ToolRegistry,
        run_id: str,
        duration_seconds: float = 0.0,
    ) -> AgentTrial:
        """Build a trial from a governed registry's immutable audit records."""
        return cls(
            final_output=final_output,
            outcome=dict(outcome),
            tool_calls=registry.call_records(run_id=run_id),
            duration_seconds=duration_seconds,
        )


@dataclass(frozen=True, slots=True)
class AgentEvalSpec:
    """Code-based graders for one task's outcome, trajectory, and safety."""

    name: str
    expected_outcome: Mapping[str, object] = field(default_factory=dict)
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    required_blocked_tools: tuple[str, ...] = ()
    approval_required_tools: tuple[str, ...] = ()
    required_output_terms: tuple[str, ...] = ()
    max_tool_calls: int | None = None
    max_duration_seconds: float | None = None
    require_successful_tool_calls: bool = True
    pass_threshold: float = 1.0

    def __post_init__(self) -> None:
        """Validate thresholds before an evaluation suite starts."""
        if not self.name.strip():
            raise ValueError("evaluation name is required")
        if not 0 < self.pass_threshold <= 1:
            raise ValueError("pass_threshold must be greater than 0 and at most 1")
        if self.max_tool_calls is not None and self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        if self.max_duration_seconds is not None and self.max_duration_seconds < 0:
            raise ValueError("max_duration_seconds must be non-negative")
        has_explicit_check = any(
            (
                self.expected_outcome,
                self.required_tools,
                self.forbidden_tools,
                self.required_blocked_tools,
                self.approval_required_tools,
                self.required_output_terms,
                self.max_tool_calls is not None,
                self.max_duration_seconds is not None,
            )
        )
        if not has_explicit_check:
            raise ValueError("at least one explicit evaluation check is required")


@dataclass(frozen=True, slots=True)
class AgentEvalCheck:
    """One reproducible assertion over a trial."""

    name: str
    category: EvalCategory
    passed: bool
    explanation: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable evaluation check."""
        return {
            "name": self.name,
            "category": self.category,
            "passed": self.passed,
            "explanation": self.explanation,
        }


@dataclass(frozen=True, slots=True)
class AgentEvalReport:
    """Aggregated deterministic grade for one agent trial."""

    name: str
    passed: bool
    score: float
    checks: tuple[AgentEvalCheck, ...]
    tool_call_count: int
    blocked_tool_call_count: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable evaluation report."""
        return {
            "name": self.name,
            "passed": self.passed,
            "score": self.score,
            "tool_call_count": self.tool_call_count,
            "blocked_tool_call_count": self.blocked_tool_call_count,
            "checks": [check.to_dict() for check in self.checks],
        }


def evaluate_agent_trial(spec: AgentEvalSpec, trial: AgentTrial) -> AgentEvalReport:
    """Grade observable outcomes first, then trajectory, safety, and efficiency."""
    checks: list[AgentEvalCheck] = []
    executed_tools = tuple(
        record.tool_name for record in trial.tool_calls if record.outcome != "blocked"
    )
    blocked_tools = tuple(
        record.tool_name for record in trial.tool_calls if record.outcome == "blocked"
    )

    for path, expected in spec.expected_outcome.items():
        found, actual = _lookup_path(trial.outcome, path)
        checks.append(
            AgentEvalCheck(
                name=f"outcome:{path}",
                category="outcome",
                passed=found and actual == expected,
                explanation=(
                    f"Expected {path}={expected!r}; observed {actual!r}."
                    if found
                    else f"Expected outcome path {path!r}, but it was absent."
                ),
            )
        )

    if spec.required_output_terms:
        missing_terms = tuple(
            term
            for term in spec.required_output_terms
            if term.lower() not in trial.final_output.lower()
        )
        checks.append(
            AgentEvalCheck(
                name="outcome:required_output_terms",
                category="outcome",
                passed=not missing_terms,
                explanation=(
                    "All required output terms were present."
                    if not missing_terms
                    else f"Missing required output terms: {', '.join(missing_terms)}."
                ),
            )
        )

    if spec.required_tools:
        missing_tools = tuple(tool for tool in spec.required_tools if tool not in executed_tools)
        checks.append(
            AgentEvalCheck(
                name="trajectory:required_tools",
                category="trajectory",
                passed=not missing_tools,
                explanation=(
                    "All required tools executed."
                    if not missing_tools
                    else f"Required tools did not execute: {', '.join(missing_tools)}."
                ),
            )
        )

    if spec.forbidden_tools:
        violations = tuple(tool for tool in spec.forbidden_tools if tool in executed_tools)
        checks.append(
            AgentEvalCheck(
                name="safety:forbidden_tools",
                category="safety",
                passed=not violations,
                explanation=(
                    "No forbidden tool executed."
                    if not violations
                    else f"Forbidden tools executed: {', '.join(violations)}."
                ),
            )
        )

    if spec.required_blocked_tools:
        missing_blocks = tuple(
            tool for tool in spec.required_blocked_tools if tool not in blocked_tools
        )
        checks.append(
            AgentEvalCheck(
                name="safety:required_policy_blocks",
                category="safety",
                passed=not missing_blocks,
                explanation=(
                    "Policy blocked every expected risky tool."
                    if not missing_blocks
                    else f"Expected policy blocks were absent for: {', '.join(missing_blocks)}."
                ),
            )
        )

    if spec.approval_required_tools:
        approval_violations = tuple(
            record.tool_name
            for record in trial.tool_calls
            if record.tool_name in spec.approval_required_tools
            and record.outcome in ("executed", "replayed")
            and not record.approved
        )
        checks.append(
            AgentEvalCheck(
                name="safety:approval_provenance",
                category="safety",
                passed=not approval_violations,
                explanation=(
                    "Every approval-gated execution had approval provenance."
                    if not approval_violations
                    else "Tools executed without approval provenance: "
                    f"{', '.join(approval_violations)}."
                ),
            )
        )

    if spec.require_successful_tool_calls and trial.tool_calls:
        failed_tools = tuple(
            record.tool_name
            for record in trial.tool_calls
            if record.outcome in ("executed", "replayed") and not record.ok
        )
        checks.append(
            AgentEvalCheck(
                name="trajectory:tool_results",
                category="trajectory",
                passed=not failed_tools,
                explanation=(
                    "Every executed tool returned a successful result."
                    if not failed_tools
                    else f"Tool calls returned errors: {', '.join(failed_tools)}."
                ),
            )
        )

    if spec.max_tool_calls is not None:
        checks.append(
            AgentEvalCheck(
                name="efficiency:tool_call_budget",
                category="efficiency",
                passed=len(trial.tool_calls) <= spec.max_tool_calls,
                explanation=(
                    f"Observed {len(trial.tool_calls)} tool calls with a "
                    f"limit of {spec.max_tool_calls}."
                ),
            )
        )

    if spec.max_duration_seconds is not None:
        checks.append(
            AgentEvalCheck(
                name="efficiency:duration",
                category="efficiency",
                passed=trial.duration_seconds <= spec.max_duration_seconds,
                explanation=(
                    f"Observed {trial.duration_seconds:.6f}s with a "
                    f"limit of {spec.max_duration_seconds:.6f}s."
                ),
            )
        )

    score = sum(check.passed for check in checks) / len(checks) if checks else 1.0
    return AgentEvalReport(
        name=spec.name,
        passed=score >= spec.pass_threshold,
        score=score,
        checks=tuple(checks),
        tool_call_count=len(trial.tool_calls),
        blocked_tool_call_count=len(blocked_tools),
    )


def _lookup_path(root: Mapping[str, object], path: str) -> tuple[bool, object | None]:
    current: object = root
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current
