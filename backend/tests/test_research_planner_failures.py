"""Unit tests for planner failure handling and report_blocker behavior."""

from __future__ import annotations

import json

import pytest
from backend.agents.research.planner import plan_next_action
from backend.agents.research.types import (
    PlannerActionKind,
    ResearchBudgetLimits,
    ResearchExecutionBudget,
)
from backend.app.db.database import init_database


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_planner_failures.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_missing_model_returns_report_blocker(monkeypatch):
    from backend.app.db.research import create_research_session
    session = create_research_session("Test statement", {})

    from backend.app.services.model_routing import RouteResolution
    monkeypatch.setattr(
        "backend.app.services.model_routing.client_for_agent",
        lambda *_args, **_kwargs: RouteResolution(
            client=None,
            route={"provider": "local", "model": None},
            unavailable_reason="not configured",
        ),
    )
    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Test statement",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=None,  # No model available
    )

    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    assert "unavailable" in action.summary.lower()


@pytest.mark.anyio
async def test_model_exception_returns_report_blocker():
    from backend.app.db.research import create_research_session
    session = create_research_session("Test statement", {})

    async def throwing_llm(system: str, user: str) -> str:
        raise RuntimeError("Model connection timeout")

    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Test statement",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=throwing_llm,
    )

    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    assert "model request failed" in action.summary.lower()
    assert "timeout" not in action.summary.lower()


@pytest.mark.anyio
async def test_unrepairable_invalid_json_returns_report_blocker():
    from backend.app.db.research import create_research_session
    session = create_research_session("Test statement", {})

    async def invalid_json_llm(system: str, user: str) -> str:
        return "Sorry, I cannot help with that invalid payload."

    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Test statement",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=invalid_json_llm,
    )

    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    assert "invalid plan" in action.summary.lower()


@pytest.mark.anyio
async def test_model_budget_blocks_repair_before_second_model_call():
    from backend.app.db.research import create_research_session

    session = create_research_session("Test statement", {})
    calls = 0

    async def invalid_json_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        return "not-json"

    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Test statement",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=invalid_json_llm,
        budget=ResearchExecutionBudget(
            ResearchBudgetLimits(max_model_calls=1)
        ),
    )

    assert calls == 1
    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    assert action.metrics["stop_reason"] == "model_calls_budget_exhausted"
    assert action.metrics["budget"]["model_calls"] == 1


@pytest.mark.anyio
async def test_incomplete_local_interview_payload_repairs_with_visible_contract():
    from backend.app.db.research import create_research_session

    statement = "Plan a two-week bus trip through Baja California"
    session = create_research_session(statement, {})
    prompts: list[str] = []

    async def local_model(system: str, user: str) -> str:
        prompts.append(user)
        if len(prompts) == 1:
            return json.dumps(
                {
                    "action": "ask",
                    "summary": "I can help shape the route.",
                    "uncertainty": {
                        "question": (
                            "Where should the Baja bus journey begin and end?"
                        )
                    },
                }
            )
        assert "INTERVIEW JSON CONTRACT" in user
        assert '"kind"' in user
        assert '"expected_information_gain"' in user
        return json.dumps(
            {
                "action": "ask",
                "confidence": 0.94,
                "summary": (
                    "I can map the two-week route around realistic bus legs."
                ),
                "uncertainty": {
                    "kind": "scope_boundary",
                    "target": "route_endpoints",
                    "question": (
                        "Where should the Baja bus journey begin and end?"
                    ),
                    "reason": (
                        "The endpoints determine the feasible route and stops."
                    ),
                    "expected_information_gain": 0.9,
                },
            }
        )

    action = await plan_next_action(
        session_id=session["session_id"],
        statement=statement,
        profile=session["profile"],
        resolved_uncertainty_ids=[],
        llm_call=local_model,
    )

    assert len(prompts) == 2
    assert "INTERVIEW JSON CONTRACT" in prompts[0]
    assert action.action_kind == PlannerActionKind.ASK
    assert action.uncertainty is not None
    assert action.uncertainty.question == (
        "Where should the Baja bus journey begin and end?"
    )
    assert action.metrics["repairs"] == 1
