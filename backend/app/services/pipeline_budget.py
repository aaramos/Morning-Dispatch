"""Pipeline budget tracker for model calls and stage limits."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from time import monotonic
from typing import Iterator


@dataclass
class PipelineBudgetTracker:
    max_model_calls: int = 20
    max_probe_rounds: int = 3
    max_build_minutes: float = 4.0

    current_model_calls: int = 0
    current_probe_rounds: int = 0
    elapsed_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    attempt_stage_seconds: list[dict[str, float | int | str]] = field(
        default_factory=list
    )
    _started_at: float = field(default_factory=monotonic, repr=False)

    def record_model_call(self, count: int = 1) -> None:
        self.current_model_calls += max(0, int(count))

    def can_make_model_call(self) -> bool:
        return (
            self.current_model_calls < self.max_model_calls
            and self.remaining_seconds() > 0
        )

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
        if self.remaining_seconds() <= 0:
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
            },
            "query_rounds": {
                "used": self.current_probe_rounds,
                "limit": self.max_probe_rounds,
            },
            "time": {
                "elapsed_seconds": round(self.refresh_elapsed(), 3),
                "limit_seconds": round(self.max_build_minutes * 60.0, 3),
                "remaining_seconds": round(self.remaining_seconds(), 3),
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
) -> tuple[PipelineBudgetTracker, Token[PipelineBudgetTracker | None]]:
    tracker = PipelineBudgetTracker(
        max_model_calls=max(1, int(max_model_calls)),
        max_probe_rounds=max(1, int(max_probe_rounds)),
        max_build_minutes=max(0.01, float(max_build_minutes)),
    )
    return tracker, _MODEL_CALL_BUDGET.set(tracker)


def reset_model_call_budget(
    token: Token[PipelineBudgetTracker | None],
) -> None:
    _MODEL_CALL_BUDGET.reset(token)


def consume_model_call() -> None:
    tracker = _MODEL_CALL_BUDGET.get()
    if tracker is None:
        return
    if not tracker.can_make_model_call():
        raise RuntimeError("The aggregate model-call budget was exhausted.")
    tracker.record_model_call()


def active_model_call_budget() -> PipelineBudgetTracker | None:
    return _MODEL_CALL_BUDGET.get()
