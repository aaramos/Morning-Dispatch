"""Pipeline budget tracker for model calls and stage limits."""

from __future__ import annotations

from dataclasses import dataclass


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
