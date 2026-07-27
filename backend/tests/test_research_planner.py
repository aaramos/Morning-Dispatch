"""Unit tests for research planner orchestration."""

from __future__ import annotations

import json
import pytest
from backend.agents.research.planner import plan_next_action, validate_planner_payload
from backend.agents.research.types import (
    PlannerActionKind,
    UncertaintyKind,
)
from backend.app.db.database import init_database


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_planner.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_clear_request_returns_start_build():
    from backend.app.db.research import create_research_session
    session = create_research_session("Summarize tech news", {})

    async def mock_llm(system: str, user: str) -> str:
        return json.dumps({
            "action": "start_build",
            "confidence": 0.95,
            "summary": "Request clear. Starting build.",
        })

    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Summarize tech news",
        profile={"sources": {"web_search": True}},
        resolved_uncertainty_ids=[],
        llm_call=mock_llm,
    )

    assert action.action_kind == PlannerActionKind.START_BUILD
    assert action.confidence == 0.95


@pytest.mark.anyio
async def test_ambiguous_request_returns_structural_ask():
    from backend.app.db.research import create_research_session
    session = create_research_session("Energy news", {})

    async def mock_llm(system: str, user: str) -> str:
        return json.dumps({
            "action": "ask",
            "uncertainty": {
                "id": "unc_depth_pref",
                "kind": "depth_preference",
                "target": "depth",
                "question": "Do you want a deep dive or high-level summary?",
                "reason": "Affects article filtering threshold",
                "expected_information_gain": 0.85,
            },
            "confidence": 0.8,
            "summary": "Asking depth preference",
        })

    action = await plan_next_action(
        session_id=session["session_id"],
        statement="Energy news",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=mock_llm,
    )

    assert action.action_kind == PlannerActionKind.ASK
    assert action.uncertainty is not None
    assert action.uncertainty.id.startswith("unc_depth_preference_depth_")
    assert action.uncertainty.purpose_key == "depth_preference_depth"
    assert action.uncertainty.kind == UncertaintyKind.DEPTH_PREFERENCE


def test_already_resolved_uncertainty_rejected():
    payload = {
        "action": "ask",
        "uncertainty": {
            "id": "unc_already_done",
            "kind": "depth_preference",
            "target": "depth",
            "question": "Question text",
            "reason": "Reason",
            "expected_information_gain": 0.5,
        },
    }

    action, err = validate_planner_payload(
        payload,
        seen_identities={("depth_preference", "depth", "depth_preference_depth")},
    )
    assert action is None
    assert err.startswith("duplicate_uncertainty:")
