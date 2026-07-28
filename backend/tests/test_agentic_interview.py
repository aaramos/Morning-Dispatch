"""Unit tests for agentic interview control flow."""

from __future__ import annotations

import json
import pytest
from backend.app.db.database import init_database
from backend.app.db.research import list_agent_actions
from backend.agents.research.types import ResearchBudgetLimits
from backend.app.services.research_session import (
    resume_research_session_service,
    start_research_session_service,
    submit_user_response_service,
)


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_interview.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_opening_turn_requires_one_model_generated_question():
    async def mock_llm(system: str, user: str) -> str:
        return json.dumps({
            "action": "ask",
            "confidence": 0.9,
            "summary": "I’ll shape this around the decisions the brief should support.",
            "profile_patch": {
                "scope": "Recent AI developments",
                "search_queries": ["recent AI developments"],
            },
            "uncertainty": {
                "kind": "goal_or_decision",
                "target": "intended_decision",
                "question": "Which decisions should this AI brief help you make?",
                "reason": "The intended decision changes the sources and ranking criteria.",
                "expected_information_gain": 0.9,
            },
        })

    res = await start_research_session_service(
        statement="Clear request for AI news",
        llm_call=mock_llm,
    )

    action = res["first_action"]
    assert action.action_kind == "ask"
    assert action.uncertainty is not None
    assert action.uncertainty.question == (
        "Which decisions should this AI brief help you make?"
    )
    assert res["session"]["profile"]["search_queries"] == [
        "recent AI developments"
    ]


@pytest.mark.anyio
async def test_user_response_attaches_directly_to_uncertainty_id():
    async def mock_llm_turn1(system: str, user: str) -> str:
        return json.dumps({
            "action": "ask",
            "uncertainty": {
                "id": "unc_recency",
                "kind": "recency_preference",
                "target": "recency",
                "question": "What timeframe?",
                "reason": "Filtering",
                "expected_information_gain": 0.8,
            },
        })

    res1 = await start_research_session_service(
        statement="Tech news",
        llm_call=mock_llm_turn1,
    )
    session_id = res1["session"]["session_id"]
    uncertainty_id = res1["first_action"].uncertainty.id

    async def mock_llm_turn2(system: str, user: str) -> str:
        return json.dumps({
            "action": "start_build",
            "profile_patch": {
                "scope": "AI releases from the past 24 hours",
                "search_queries": ["AI releases past 24 hours"],
            },
            "summary": "User prefers 24h recency",
        })

    res2 = await submit_user_response_service(
        session_id=session_id,
        user_text="Past 24 hours only",
        uncertainty_id=uncertainty_id,
        llm_call=mock_llm_turn2,
    )

    assert res2["action"].action_kind == "start_build"
    assert [item.action_kind for item in res2["actions"]] == [
        "infer",
        "start_build",
    ]
    assert res2["actions"][0].metrics["event_type"] == "question_answered"
    assert res2["session"]["profile"]["search_queries"] == [
        "AI releases past 24 hours"
    ]


@pytest.mark.anyio
async def test_resume_replays_one_open_question_without_replanning():
    async def ask_once(system: str, user: str) -> str:
        return json.dumps(
            {
                "action": "ask",
                "uncertainty": {
                    "kind": "subtopic_focus",
                    "target": "trip_scope",
                    "question": "Are you planning a short border trip or the full peninsula?",
                    "reason": "The route changes the useful budget advice.",
                    "expected_information_gain": 0.8,
                },
                "summary": "I can tailor this around the route you have in mind.",
            }
        )

    started = await start_research_session_service(
        statement="Budget travel through Baja California",
        llm_call=ask_once,
    )
    session_id = started["session"]["session_id"]
    original_action = started["first_action"]

    async def fail_if_called(system: str, user: str) -> str:
        raise AssertionError("resume must not call the model with an open question")

    resumed = await resume_research_session_service(
        session_id,
        llm_call=fail_if_called,
    )

    assert resumed["action"].action_kind == "ask"
    assert resumed["action"].id == original_action.id
    assert resumed["action"].uncertainty.id == original_action.uncertainty.id
    assert resumed["action"].metrics["event_type"] == "question_replayed"
    assert len(list_agent_actions(session_id)) == 1


@pytest.mark.anyio
async def test_inference_continues_without_waiting_for_user():
    calls = 0

    async def mock_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps({
                "action": "infer",
                "profile_patch": {"depth": "practitioner"},
                "summary": "Technical depth inferred from the request.",
            })
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "infer" not in allowed_line
        return json.dumps({
            "action": "start_build",
            "summary": "Plan is ready.",
        })

    result = await start_research_session_service(
        statement="Compare Python agent frameworks at implementation depth",
        llm_call=mock_llm,
        interview_required=False,
    )

    assert result["first_action"].action_kind == "start_build"
    assert [action.action_kind for action in result["actions"]] == ["infer", "start_build"]
    assert result["session"]["profile"]["depth"] == "practitioner"
    assert len(list_agent_actions(result["session"]["session_id"])) == 2


@pytest.mark.anyio
async def test_probe_executes_and_replans_without_user_turn(monkeypatch):
    calls = 0

    async def mock_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps({
                "action": "probe_search",
                "profile_patch": {
                    "probe_source": "web_search",
                    "probe_query": "python agent framework benchmarks",
                },
                "summary": "Checking whether current evidence is sufficient.",
            })
        assert "probe_observations" in user
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "probe_search" not in allowed_line
        assert "infer" not in allowed_line
        return json.dumps({
            "action": "start_build",
            "summary": "The source probe found sufficient evidence.",
        })

    async def fake_probe(session, action):
        profile = dict(session["profile"])
        profile["probe_observations"] = {
            "web_search": {
                "queries": ["python agent framework benchmarks"],
                "result_count": 8,
                "unique_urls": 8,
                "topic_relevance": 0.9,
            }
        }
        return profile

    monkeypatch.setattr(
        "backend.app.services.research_session._execute_probe",
        fake_probe,
    )
    result = await start_research_session_service(
        statement="Compare Python agent framework benchmarks",
        profile_override={
            "source_selection": {"web_search": True},
            "_explicit_user_fields": ["source_selection"],
        },
        llm_call=mock_llm,
        interview_required=False,
    )

    assert result["first_action"].action_kind == "start_build"
    assert [action.action_kind for action in result["actions"]] == [
        "probe_search",
        "start_build",
    ]
    assert result["session"]["profile"]["probe_observations"]["web_search"]["result_count"] == 8


@pytest.mark.anyio
async def test_hard_user_constraints_survive_model_profile_patches():
    calls = 0

    async def mock_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps(
                {
                    "action": "infer",
                    "profile_patch": {
                        "must_have_terms": ["different"],
                        "exclusions": [],
                        "lookback_hours": 720,
                        "depth": "technical",
                    },
                    "summary": "Inferred presentation depth.",
                }
            )
        return json.dumps({"action": "start_build", "summary": "Ready."})

    result = await start_research_session_service(
        statement="Agent news",
        profile_override={
            "must_have_terms": ["agent"],
            "exclusions": ["crypto"],
            "lookback_hours": 24,
        },
        llm_call=mock_llm,
        interview_required=False,
    )

    assert result["session"]["profile"]["must_have_terms"] == ["agent"]
    assert result["session"]["profile"]["exclusions"] == ["crypto"]
    assert result["session"]["profile"]["lookback_hours"] == 24
    assert result["session"]["profile"]["depth"] == "technical"


@pytest.mark.anyio
async def test_final_action_turn_requires_a_terminal_action():
    calls = 0

    async def mock_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "infer" not in allowed_line
        assert "probe_search" not in allowed_line
        assert "revise_strategy" not in allowed_line
        return json.dumps(
            {
                "action": "start_build",
                "summary": "The request is clear enough to begin.",
            }
        )

    result = await start_research_session_service(
        statement="Agent news",
        llm_call=mock_llm,
        interview_required=False,
        budget_limits=ResearchBudgetLimits(
            max_actions=1,
            max_planner_calls=4,
            max_probe_actions=2,
            max_model_calls=4,
        ),
    )

    assert calls == 1
    assert result["first_action"].action_kind == "start_build"
    assert result["session"]["status"] == "ready"


@pytest.mark.anyio
async def test_final_planner_turn_requires_a_terminal_action():
    calls = 0

    async def mock_llm(system: str, user: str) -> str:
        nonlocal calls
        calls += 1
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "infer" not in allowed_line
        assert "probe_search" not in allowed_line
        assert "revise_strategy" not in allowed_line
        return json.dumps(
            {
                "action": "start_build",
                "summary": "The request is clear enough to begin.",
            }
        )

    result = await start_research_session_service(
        statement="Agent news",
        llm_call=mock_llm,
        interview_required=False,
        budget_limits=ResearchBudgetLimits(
            max_actions=4,
            max_planner_calls=1,
            max_probe_actions=2,
            max_model_calls=4,
        ),
    )

    assert calls == 1
    assert result["first_action"].action_kind == "start_build"
    assert result["session"]["status"] == "ready"


@pytest.mark.anyio
async def test_zero_probe_budget_removes_probe_action_instead_of_blocking(monkeypatch):
    async def mock_llm(system: str, user: str) -> str:
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "probe_search" not in allowed_line
        return json.dumps(
            {
                "action": "start_build",
                "summary": "The request is clear enough to begin.",
            }
        )

    async def fail_if_called(session, action):
        raise AssertionError("probe execution must not run after budget exhaustion")

    monkeypatch.setattr(
        "backend.app.services.research_session._execute_probe",
        fail_if_called,
    )
    result = await start_research_session_service(
        statement="Agent news",
        profile_override={"source_selection": {"web_search": True}},
        llm_call=mock_llm,
        interview_required=False,
        budget_limits=ResearchBudgetLimits(
            max_actions=2,
            max_planner_calls=2,
            max_probe_actions=0,
            max_model_calls=2,
        ),
    )

    assert result["first_action"].action_kind == "start_build"
    assert result["session"]["status"] == "ready"


@pytest.mark.anyio
async def test_resume_does_not_reprobe_a_source_with_persisted_observations():
    from backend.app.db.research import create_research_session, update_research_session

    session = create_research_session(
        "Tracking meaningful releases of open weight LLM models",
        {
            "_interview_required": False,
            "source_selection": {"web_search": True},
            "probe_observations": {
                "web_search": {
                    "queries": ["open weight LLM model release 2026"],
                    "result_count": 9,
                    "unique_urls": 9,
                    "topic_relevance": 0.89,
                },
            },
        },
    )
    update_research_session(session["session_id"], status="blocked")

    async def mock_llm(system: str, user: str) -> str:
        allowed_line = next(
            line for line in user.splitlines()
            if line.startswith("Allowed actions for this turn:")
        )
        assert "probe_search" not in allowed_line
        assert 'Sources already probed: ["web_search"]' in user
        return json.dumps(
            {
                "action": "start_build",
                "summary": "I found enough current evidence and can start the brief.",
            }
        )

    result = await resume_research_session_service(
        session["session_id"],
        llm_call=mock_llm,
    )

    assert result["action"].action_kind == "start_build"
    assert result["session"]["status"] == "ready"
