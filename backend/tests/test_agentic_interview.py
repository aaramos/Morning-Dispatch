"""Unit tests for agentic interview control flow."""

from __future__ import annotations

import json
import pytest
from backend.app.db.database import init_database
from backend.app.db.research import list_agent_actions
from backend.app.services.research_session import (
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
async def test_clear_request_start_session_produces_no_questions():
    async def mock_llm(system: str, user: str) -> str:
        return json.dumps({
            "action": "start_build",
            "confidence": 1.0,
            "summary": "Clear prompt",
        })

    res = await start_research_session_service(
        statement="Clear request for AI news",
        llm_call=mock_llm,
    )

    action = res["first_action"]
    assert action.action_kind == "start_build"
    assert action.uncertainty is None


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
            "summary": "User prefers 24h recency",
        })

    res2 = await submit_user_response_service(
        session_id=session_id,
        user_text="Past 24 hours only",
        uncertainty_id=uncertainty_id,
        llm_call=mock_llm_turn2,
    )

    assert res2["action"].action_kind == "start_build"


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
        return json.dumps({
            "action": "start_build",
            "summary": "Plan is ready.",
        })

    result = await start_research_session_service(
        statement="Compare Python agent frameworks at implementation depth",
        llm_call=mock_llm,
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
    )

    assert result["first_action"].action_kind == "start_build"
    assert [action.action_kind for action in result["actions"]] == [
        "probe_search",
        "start_build",
    ]
    assert result["session"]["profile"]["probe_observations"]["web_search"]["result_count"] == 8
