"""Unit tests for pipeline artifact reuse and budget limits."""

from __future__ import annotations

import asyncio

import pytest

from backend.app.services.exploration_executor import execute_exploration_build
from backend.app.services import model_routing
from backend.app.services.pipeline_budget import (
    ModelCallBudgetExceeded,
    PipelineBudgetTracker,
    activate_model_call_budget,
    claim_model_call_repair,
    configure_model_call_stage,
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
        with pytest.raises(ModelCallBudgetExceeded, match="budget was exhausted"):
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
            with pytest.raises(ModelCallBudgetExceeded, match="budget was exhausted"):
                await client.complete_json(system="system", prompt="prompt")
            assert tracker.current_model_calls == 1
        finally:
            reset_model_call_budget(token)

    asyncio.run(exercise())


def test_source_audit_budget_preserves_required_review_repairs():
    tracker, token = activate_model_call_budget(10)
    try:
        configure_model_call_stage(
            "source_audit",
            planned_calls=5,
            repair_calls=1,
            downstream_reservations={"editorial": 2, "critic": 2},
        )
        for _ in range(5):
            consume_model_call(stage="source_audit")
        claim_model_call_repair("source_audit")
        consume_model_call(stage="source_audit")
        with pytest.raises(ModelCallBudgetExceeded) as error:
            consume_model_call(stage="source_audit")
        assert error.value.stage == "source_audit"

        consume_model_call(stage="editorial")
        consume_model_call(stage="editorial")
        consume_model_call(stage="critic")
        consume_model_call(stage="critic")

        assert tracker.current_model_calls == 10
        assert tracker.stage_model_calls == {
            "source_audit": 6,
            "editorial": 2,
            "critic": 2,
        }
    finally:
        reset_model_call_budget(token)


def test_source_audit_budget_preflight_fails_before_partial_stage():
    tracker, token = activate_model_call_budget(10)
    try:
        consume_model_call(stage="librarian")
        with pytest.raises(ModelCallBudgetExceeded) as error:
            configure_model_call_stage(
                "source_audit",
                planned_calls=5,
                repair_calls=1,
                downstream_reservations={"editorial": 2, "critic": 2},
            )
        assert error.value.reason == "stage_preflight"
        assert error.value.required == 6
        assert error.value.available == 5
        assert tracker.current_model_calls == 1
        assert tracker.stage_model_calls == {"librarian": 1}
        assert tracker.stage_planned_model_calls == {}
        assert tracker.stage_model_call_limits == {}
        assert tracker.stage_model_call_reservations == {}
        assert tracker.stage_model_repair_limits == {}
    finally:
        reset_model_call_budget(token)


def test_repeated_source_audits_share_one_repair_allowance():
    tracker, token = activate_model_call_budget(12)
    try:
        configure_model_call_stage(
            "source_audit",
            planned_calls=2,
            repair_calls=1,
            downstream_reservations={"editorial": 2, "critic": 2},
        )
        consume_model_call(stage="source_audit")
        consume_model_call(stage="source_audit")
        claim_model_call_repair("source_audit")
        consume_model_call(stage="source_audit")

        configure_model_call_stage(
            "source_audit",
            planned_calls=3,
            repair_calls=1,
            downstream_reservations={"editorial": 2, "critic": 2},
        )
        for _ in range(3):
            consume_model_call(stage="source_audit")
        with pytest.raises(ModelCallBudgetExceeded) as error:
            claim_model_call_repair("source_audit")

        assert error.value.reason == "stage_repair_budget_exhausted"
        assert tracker.stage_model_call_limits["source_audit"] == 6
        assert tracker.stage_model_calls["source_audit"] == 6
    finally:
        reset_model_call_budget(token)


def test_model_routing_budget_matches_physical_requests(monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_TEST", "1")

    async def exercise() -> None:
        tracker, token = activate_model_call_budget(4)
        try:
            client = model_routing.client_for_agent("source_audit").client
            await client.complete_json(system="system", prompt="prompt")
            await client.complete_response(system="system", prompt="prompt")
            assert tracker.current_model_calls == 2
            assert tracker.stage_model_calls == {"source_audit": 2}
        finally:
            reset_model_call_budget(token)

    asyncio.run(exercise())
