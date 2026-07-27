"""Unit tests for pipeline artifact reuse and budget limits."""

from __future__ import annotations

from backend.app.services.exploration_executor import execute_exploration_build
from backend.app.services.pipeline_budget import PipelineBudgetTracker


def test_exploration_executor_target_enforcement():
    discovery = {
        "web_search": [{"url": f"http://site{i}.com", "title": f"Title {i}"} for i in range(20)],
    }

    result = execute_exploration_build("exp_1", {"web_search": True}, discovery, target_count=10)

    assert result["total_discovered"] == 20
    assert result["total_clustered"] == 20
    assert result["final_included_count"] == 10
    assert len(result["items"]) == 10


def test_pipeline_budget_tracker():
    budget = PipelineBudgetTracker(max_model_calls=5)
    assert budget.can_make_model_call() is True
    budget.record_model_call(5)
    assert budget.can_make_model_call() is False
