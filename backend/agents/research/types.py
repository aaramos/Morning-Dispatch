"""Domain types and models for Agentic 0.2 research orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from typing import Any, Dict, List, Optional


class ChangeAuthority(str, Enum):
    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"


class PlannerActionKind(str, Enum):
    INFER = "infer"
    ASK = "ask"
    PROBE_SEARCH = "probe_search"
    REVISE_STRATEGY = "revise_strategy"
    START_BUILD = "start_build"
    REPORT_BLOCKER = "report_blocker"


class UncertaintyKind(str, Enum):
    GOAL_OR_DECISION = "goal_or_decision"
    AUDIENCE_OR_USE = "audience_or_use"
    SCOPE_BOUNDARY = "scope_boundary"
    RESOURCE_CONSTRAINT = "resource_constraint"
    OUTPUT_PREFERENCE = "output_preference"
    EVIDENCE_PREFERENCE = "evidence_preference"
    SOURCE_QUALITY_PREFERENCE = "source_quality_preference"
    DEPTH_PREFERENCE = "depth_preference"
    SUBTOPIC_FOCUS = "subtopic_focus"
    RECENCY_PREFERENCE = "recency_preference"
    ENTITY_EXCLUSION = "entity_exclusion"


class UncertaintyState(str, Enum):
    OPEN = "open"
    ANSWERED = "answered"
    REJECTED = "rejected"
    RESOLVED = "resolved"
    REOPENED = "reopened"


@dataclass(frozen=True)
class ResearchBudgetLimits:
    """Hard upper bounds for one autonomous research cycle."""

    max_actions: int = 4
    max_planner_calls: int = 4
    max_probe_actions: int = 2
    max_model_calls: int = 8

    def __post_init__(self) -> None:
        for field_name in (
            "max_actions",
            "max_planner_calls",
            "max_probe_actions",
            "max_model_calls",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass
class ResearchExecutionBudget:
    """Mutable counters shared across every planner turn in one cycle."""

    limits: ResearchBudgetLimits = field(default_factory=ResearchBudgetLimits)
    actions: int = 0
    planner_calls: int = 0
    probe_actions: int = 0
    model_calls: int = 0

    def consume(self, counter: str) -> bool:
        limit_name = f"max_{counter}"
        if not hasattr(self, counter) or not hasattr(self.limits, limit_name):
            raise ValueError(f"Unknown research budget counter: {counter}")
        used = int(getattr(self, counter))
        limit = int(getattr(self.limits, limit_name))
        if used >= limit:
            return False
        setattr(self, counter, used + 1)
        return True

    def snapshot(self) -> Dict[str, int]:
        return {
            "actions": self.actions,
            "planner_calls": self.planner_calls,
            "probe_actions": self.probe_actions,
            "model_calls": self.model_calls,
            "max_actions": self.limits.max_actions,
            "max_planner_calls": self.limits.max_planner_calls,
            "max_probe_actions": self.limits.max_probe_actions,
            "max_model_calls": self.limits.max_model_calls,
        }


@dataclass
class ResearchConstraint:
    field: str
    value: Any
    authority: ChangeAuthority
    is_hard: bool = True


@dataclass
class ResearchUncertainty:
    id: str
    kind: UncertaintyKind
    target: str
    purpose_key: str = ""
    question: str = ""
    reason: str = ""
    expected_information_gain: float = 0.5
    state: UncertaintyState = UncertaintyState.OPEN
    answer: Optional[str] = None


@dataclass
class StrategyDelta:
    add_keywords: List[str] = field(default_factory=list)
    remove_keywords: List[str] = field(default_factory=list)
    adjust_sources: Dict[str, bool] = field(default_factory=dict)
    weight_adjustments: Dict[str, float] = field(default_factory=dict)
    reasoning: str = ""


@dataclass
class StrategyMutationResult:
    applied_changes: List[str] = field(default_factory=list)
    rejected_changes: List[str] = field(default_factory=list)
    approval_required: List[str] = field(default_factory=list)


@dataclass
class SearchStrategyVersion:
    version_id: str
    topic_id: str
    version_number: int
    created_at: str
    profile_snapshot: Dict[str, Any]
    query_configs: Dict[str, Any] = field(default_factory=dict)
    is_active: bool = False
    deactivated_at: Optional[str] = None


@dataclass
class PlannerAction:
    id: str
    session_id: str
    action_kind: PlannerActionKind
    uncertainty: Optional[ResearchUncertainty] = None
    strategy_delta: Optional[StrategyDelta] = None
    profile_patch: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    summary: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class QueryAttempt:
    attempt_id: str
    session_id: str
    source: str
    query: str
    intent: str
    parent_attempt_id: Optional[str] = None
    mutation_type: Optional[str] = None
    expected_gain: float = 0.0
    measured_count: int = 0
    stop_reason: Optional[str] = None
    included_count: int = 0


@dataclass
class SourceObservation:
    source: str
    result_count: int
    in_window_count: int
    unique_urls: int
    topic_relevance: float
    duplicate_rate: float
    elapsed_time_ms: int


@dataclass
class BriefEvaluation:
    evaluation_id: str
    exploration_id: str
    objective_coverage: float
    evidence_quality: float
    source_diversity: float
    duplication_score: float
    uniqueness_score: float = 0.0
    novelty_score: float = 0.0
    unsupported_claim_rate: float = 0.0
    query_efficiency: float = 0.0
    source_failure_rate: float = 0.0
    reading_target_adherence: float = 0.0
    user_feedback_score: Optional[float] = None
    model_cost: float = 0.0
    time_cost_seconds: float = 0.0
    composite_score: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    user_rating: Optional[int] = None
    feedback_reason: Optional[str] = None
    evaluated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
