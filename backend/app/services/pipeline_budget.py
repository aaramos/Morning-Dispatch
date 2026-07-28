"""Pipeline budget tracker for model calls and stage limits."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Iterator


@dataclass
class PipelineBudgetTracker:
    max_model_calls: int = 20
    max_probe_rounds: int = 3
    max_build_minutes: float = 4.0

    current_model_calls: int = 0
    current_probe_rounds: int = 0
    elapsed_seconds: float = 0.0

    def record_model_call(self, count: int = 1) -> None:
        self.current_model_calls += count

    def can_make_model_call(self) -> bool:
        return self.current_model_calls < self.max_model_calls

    def can_probe(self) -> bool:
        return self.current_probe_rounds < self.max_probe_rounds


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
) -> tuple[PipelineBudgetTracker, Token[PipelineBudgetTracker | None]]:
    tracker = PipelineBudgetTracker(max_model_calls=max(1, int(max_model_calls)))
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
        raise RuntimeError("The shadow model-call budget was exhausted.")
    tracker.record_model_call()


def active_model_call_budget() -> PipelineBudgetTracker | None:
    return _MODEL_CALL_BUDGET.get()
