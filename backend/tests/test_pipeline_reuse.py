"""Unit tests for pipeline artifact reuse and budget limits."""

from __future__ import annotations

import asyncio

import pytest

from backend.app.services.exploration_executor import execute_exploration_build
from backend.app.services import model_routing
from backend.app.services.pipeline_budget import (
    PipelineBudgetTracker,
    activate_model_call_budget,
    consume_model_call,
    reset_model_call_budget,
)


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


def test_scoped_model_call_budget_fails_closed_and_resets():
    tracker, token = activate_model_call_budget(2)
    try:
        consume_model_call()
        consume_model_call()
        with pytest.raises(RuntimeError, match="budget was exhausted"):
            consume_model_call()
        assert tracker.current_model_calls == 2
    finally:
        reset_model_call_budget(token)

    # Production execution has no active shadow budget.
    consume_model_call()


def test_model_routing_enforces_active_aggregate_budget(monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_TEST", "1")

    async def exercise() -> None:
        tracker, token = activate_model_call_budget(1)
        try:
            client = model_routing.client_for_agent("refinement").client
            await client.complete_json(system="system", prompt="prompt")
            with pytest.raises(RuntimeError, match="budget was exhausted"):
                await client.complete_json(system="system", prompt="prompt")
            assert tracker.current_model_calls == 1
        finally:
            reset_model_call_budget(token)

    asyncio.run(exercise())
