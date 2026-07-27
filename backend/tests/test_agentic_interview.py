"""Unit tests for agentic interview control flow."""

from __future__ import annotations

import json
import pytest
from backend.app.db.database import init_database
from backend.app.services.research_session import start_research_session_service, submit_user_response_service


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
    assert res1["first_action"].uncertainty.id == "unc_recency"

    async def mock_llm_turn2(system: str, user: str) -> str:
        return json.dumps({
            "action": "start_build",
            "summary": "User prefers 24h recency",
        })

    res2 = await submit_user_response_service(
        session_id=session_id,
        user_text="Past 24 hours only",
        uncertainty_id="unc_recency",
        llm_call=mock_llm_turn2,
    )

    assert res2["action"].action_kind == "start_build"
