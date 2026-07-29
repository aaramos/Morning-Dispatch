"""Pipeline budget tracker for model calls and stage limits."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from time import monotonic
from typing import Iterator, Mapping


_MODEL_STAGE_ORDER = {
    "refinement": 0,
    "foreign_media": 0,
    "librarian": 10,
    "translation": 10,
    "source_audit": 20,
    "editorial": 30,
    "critic": 40,
}


class ModelCallBudgetExceeded(RuntimeError):
    """Typed aggregate or stage model-call budget exhaustion."""

    def __init__(
        self,
        *,
        stage: str | None,
        reason: str,
        used: int,
        limit: int,
        required: int = 1,
        available: int = 0,
    ) -> None:
        self.stage = str(stage or "unknown")
        self.reason = str(reason)
        self.used = max(0, int(used))
        self.limit = max(0, int(limit))
        self.required = max(1, int(required))
        self.available = max(0, int(available))
        super().__init__(
            "The aggregate model-call budget was exhausted "
            f"for {self.stage} ({self.reason})."
        )


@dataclass
class PipelineBudgetTracker:
    max_model_calls: int = 20
    max_probe_rounds: int = 3
    max_build_minutes: float = 4.0
    enforce_build_time_limit: bool = True

    current_model_calls: int = 0
    current_probe_rounds: int = 0
    elapsed_seconds: float = 0.0
    stage_model_calls: dict[str, int] = field(default_factory=dict)
    stage_planned_model_calls: dict[str, int] = field(default_factory=dict)
    stage_model_call_limits: dict[str, int] = field(default_factory=dict)
    stage_model_call_reservations: dict[str, int] = field(default_factory=dict)
    stage_model_repair_limits: dict[str, int] = field(default_factory=dict)
    stage_model_repair_claims: dict[str, int] = field(default_factory=dict)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    attempt_stage_seconds: list[dict[str, float | int | str]] = field(
        default_factory=list
    )
    _started_at: float = field(default_factory=monotonic, repr=False)

    def record_model_call(self, count: int = 1, *, stage: str | None = None) -> None:
        call_count = max(0, int(count))
        self.current_model_calls += call_count
        if stage:
            stage_key = str(stage)
            self.stage_model_calls[stage_key] = (
                self.stage_model_calls.get(stage_key, 0) + call_count
            )

    def can_make_model_call(self, *, stage: str | None = None) -> bool:
        return self.remaining_model_calls(stage=stage) > 0

    def remaining_model_calls(self, *, stage: str | None = None) -> int:
        if self.enforce_build_time_limit and self.remaining_seconds() <= 0:
            return 0
        global_remaining = max(
            0,
            self.max_model_calls - self.current_model_calls,
        )
        if not stage:
            return global_remaining
        stage_key = str(stage)
        stage_limit = self.stage_model_call_limits.get(stage_key)
        if stage_limit is not None:
            stage_remaining = max(
                0,
                stage_limit - self.stage_model_calls.get(stage_key, 0),
            )
        else:
            stage_remaining = global_remaining
        reserved_for_later_stages = sum(
            reservation
            for reserved_stage, reservation in self.stage_model_call_reservations.items()
            if _is_later_model_stage(reserved_stage, stage_key)
        )
        return min(
            stage_remaining,
            max(0, global_remaining - reserved_for_later_stages),
        )

    def configure_model_call_stage(
        self,
        stage: str,
        *,
        planned_calls: int,
        repair_calls: int = 0,
        downstream_reservations: Mapping[str, int] | None = None,
    ) -> None:
        stage_key = str(stage)
        new_planned_calls = max(0, int(planned_calls))
        planned_total = (
            self.stage_planned_model_calls.get(stage_key, 0) + new_planned_calls
        )
        repair_limit = max(
            max(0, int(repair_calls)),
            self.stage_model_repair_limits.get(stage_key, 0),
        )
        stage_limit = planned_total + repair_limit
        reservations = dict(self.stage_model_call_reservations)
        for reserved_stage, raw_count in (downstream_reservations or {}).items():
            reserved_key = str(reserved_stage)
            count = max(0, int(raw_count))
            reservations[reserved_key] = max(
                count,
                reservations.get(reserved_key, 0),
            )
        unclaimed_repairs = max(
            0,
            repair_limit
            - self.stage_model_repair_claims.get(stage_key, 0),
        )
        required = new_planned_calls + unclaimed_repairs
        global_remaining = max(
            0,
            self.max_model_calls - self.current_model_calls,
        )
        reserved_for_later_stages = sum(
            reservation
            for reserved_stage, reservation in reservations.items()
            if _is_later_model_stage(reserved_stage, stage_key)
        )
        available = min(
            max(
                0,
                stage_limit - self.stage_model_calls.get(stage_key, 0),
            ),
            max(0, global_remaining - reserved_for_later_stages),
        )
        if self.enforce_build_time_limit and self.remaining_seconds() <= 0:
            available = 0
        if required > available:
            raise ModelCallBudgetExceeded(
                stage=stage_key,
                reason="stage_preflight",
                used=self.current_model_calls,
                limit=self.max_model_calls,
                required=required,
                available=available,
            )
        self.stage_planned_model_calls[stage_key] = planned_total
        self.stage_model_repair_limits[stage_key] = repair_limit
        self.stage_model_call_limits[stage_key] = stage_limit
        self.stage_model_call_reservations = reservations

    def claim_model_call_repair(self, stage: str) -> None:
        stage_key = str(stage)
        claimed = self.stage_model_repair_claims.get(stage_key, 0)
        limit = self.stage_model_repair_limits.get(stage_key, 0)
        if claimed >= limit:
            raise ModelCallBudgetExceeded(
                stage=stage_key,
                reason="stage_repair_budget_exhausted",
                used=self.current_model_calls,
                limit=self.max_model_calls,
                available=self.remaining_model_calls(stage=stage_key),
            )
        self.stage_model_repair_claims[stage_key] = claimed + 1

    def can_probe(self) -> bool:
        return (
            self.current_probe_rounds < self.max_probe_rounds
            and self.remaining_seconds() > 0
        )

    def record_probe_rounds(self, count: int = 1) -> None:
        self.current_probe_rounds += max(0, int(count))

    def record_stage(
        self,
        stage: str,
        seconds: float,
        *,
        attempt: int = 1,
        scope: str = "full",
    ) -> None:
        """Record one measured stage once and retain attempt-level evidence."""
        duration = max(0.0, float(seconds))
        self.stage_seconds[stage] = round(
            self.stage_seconds.get(stage, 0.0) + duration,
            3,
        )
        self.attempt_stage_seconds.append(
            {
                "stage": str(stage),
                "attempt": max(1, int(attempt)),
                "scope": str(scope),
                "seconds": round(duration, 3),
            }
        )
        self.refresh_elapsed()

    def refresh_elapsed(self) -> float:
        self.elapsed_seconds = max(0.0, monotonic() - self._started_at)
        return self.elapsed_seconds

    def remaining_seconds(self) -> float:
        elapsed = self.refresh_elapsed()
        return max(0.0, (max(0.01, self.max_build_minutes) * 60.0) - elapsed)

    def exhausted_reason(self) -> str | None:
        if self.enforce_build_time_limit and self.remaining_seconds() <= 0:
            return "time_budget_exhausted"
        if self.current_probe_rounds >= self.max_probe_rounds:
            return "query_budget_exhausted"
        if self.current_model_calls >= self.max_model_calls:
            return "model_budget_exhausted"
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_calls": {
                "used": self.current_model_calls,
                "limit": self.max_model_calls,
                "by_stage": dict(self.stage_model_calls),
                "planned_by_stage": dict(self.stage_planned_model_calls),
                "stage_limits": dict(self.stage_model_call_limits),
                "stage_reservations": dict(
                    self.stage_model_call_reservations
                ),
                "stage_repair_limits": dict(self.stage_model_repair_limits),
                "stage_repair_claims": dict(self.stage_model_repair_claims),
            },
            "query_rounds": {
                "used": self.current_probe_rounds,
                "limit": self.max_probe_rounds,
            },
            "time": {
                "elapsed_seconds": round(self.refresh_elapsed(), 3),
                "limit_seconds": round(self.max_build_minutes * 60.0, 3),
                "remaining_seconds": round(self.remaining_seconds(), 3),
                "enforced": self.enforce_build_time_limit,
                "target_exceeded": self.remaining_seconds() <= 0,
            },
            "stage_seconds": dict(self.stage_seconds),
            "attempt_stage_seconds": list(self.attempt_stage_seconds),
            "exhausted_reason": self.exhausted_reason(),
        }


_MODEL_CALL_BUDGET: ContextVar[PipelineBudgetTracker | None] = ContextVar(
    "morning_dispatch_model_call_budget",
    default=None,
)


@contextmanager
def model_call_budget(max_model_calls: int) -> Iterator[PipelineBudgetTracker]:
    """Scope a hard aggregate model-call limit to one async execution context."""
    tracker = PipelineBudgetTracker(max_model_calls=max(1, int(max_model_calls)))
    token = _MODEL_CALL_BUDGET.set(tracker)
    try:
        yield tracker
    finally:
        _MODEL_CALL_BUDGET.reset(token)


def activate_model_call_budget(
    max_model_calls: int,
    *,
    max_probe_rounds: int = 3,
    max_build_minutes: float = 4.0,
    enforce_build_time_limit: bool = True,
) -> tuple[PipelineBudgetTracker, Token[PipelineBudgetTracker | None]]:
    tracker = PipelineBudgetTracker(
        max_model_calls=max(1, int(max_model_calls)),
        max_probe_rounds=max(1, int(max_probe_rounds)),
        max_build_minutes=max(0.01, float(max_build_minutes)),
        enforce_build_time_limit=bool(enforce_build_time_limit),
    )
    return tracker, _MODEL_CALL_BUDGET.set(tracker)


def reset_model_call_budget(
    token: Token[PipelineBudgetTracker | None],
) -> None:
    _MODEL_CALL_BUDGET.reset(token)


def configure_model_call_stage(
    stage: str,
    *,
    planned_calls: int,
    repair_calls: int = 0,
    downstream_reservations: Mapping[str, int] | None = None,
) -> None:
    tracker = _MODEL_CALL_BUDGET.get()
    if tracker is None:
        return
    tracker.configure_model_call_stage(
        stage,
        planned_calls=planned_calls,
        repair_calls=repair_calls,
        downstream_reservations=downstream_reservations,
    )


def claim_model_call_repair(stage: str) -> None:
    tracker = _MODEL_CALL_BUDGET.get()
    if tracker is None:
        return
    tracker.claim_model_call_repair(stage)


def consume_model_call(*, stage: str | None = None) -> None:
    tracker = _MODEL_CALL_BUDGET.get()
    if tracker is None:
        return
    if not tracker.can_make_model_call(stage=stage):
        reason = (
            "time_budget_exhausted"
            if tracker.enforce_build_time_limit and tracker.remaining_seconds() <= 0
            else "stage_or_reserved_budget_exhausted"
        )
        raise ModelCallBudgetExceeded(
            stage=stage,
            reason=reason,
            used=tracker.current_model_calls,
            limit=tracker.max_model_calls,
            available=tracker.remaining_model_calls(stage=stage),
        )
    tracker.record_model_call(stage=stage)


def active_model_call_budget() -> PipelineBudgetTracker | None:
    return _MODEL_CALL_BUDGET.get()


def _is_later_model_stage(candidate: str, current: str) -> bool:
    candidate_order = _MODEL_STAGE_ORDER.get(candidate)
    current_order = _MODEL_STAGE_ORDER.get(current)
    if candidate_order is None:
        return candidate != current
    if current_order is None:
        return candidate != current
    return candidate_order > current_order
