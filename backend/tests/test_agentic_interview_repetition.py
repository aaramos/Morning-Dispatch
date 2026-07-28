"""Unit tests for preventing repetition in agentic interview."""

from __future__ import annotations

import json
import pytest
from backend.app.db.database import init_database
from backend.app.db.research import list_uncertainties
from backend.app.services.research_session import start_research_session_service, submit_user_response_service


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_interview_rep.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_resolved_uncertainty_is_never_reasked():
    async def mock_llm_ask(system: str, user: str) -> str:
        return json.dumps({
            "action": "ask",
            "uncertainty": {
                "id": "unc_depth",
                "kind": "depth_preference",
                "target": "depth",
                "question": "Deep dive?",
                "reason": "Filtering",
                "expected_information_gain": 0.8,
            },
        })

    res = await start_research_session_service("Research AI", llm_call=mock_llm_ask)
    session_id = res["session"]["session_id"]
    uncertainty_id = res["first_action"].uncertainty.id

    # Answer the uncertainty
    await submit_user_response_service(
        session_id=session_id,
        user_text="Yes deep dive",
        uncertainty_id=uncertainty_id,
        llm_call=mock_llm_ask,
    )

    uncs = list_uncertainties(session_id)
    assert len(uncs) == 1
    assert uncs[0].state.value == "answered"


@pytest.mark.anyio
async def test_contradiction_evidence_reopens_uncertainty_exactly_once():
    async def ask_depth(system: str, user: str) -> str:
        return json.dumps(
            {
                "action": "ask",
                "uncertainty": {
                    "kind": "depth_preference",
                    "target": "initial report detail",
                    "purpose_key": "model_key_one",
                    "question": "Would you like a deep technical treatment?",
                    "reason": "The answer changes evidence and output depth.",
                    "expected_information_gain": 0.8,
                },
            }
        )

    first = await start_research_session_service(
        "Research AI agents",
        llm_call=ask_depth,
    )
    session_id = first["session"]["session_id"]
    uncertainty_id = first["first_action"].uncertainty.id

    async def ready(system: str, user: str) -> str:
        return json.dumps(
            {
                "action": "start_build",
                "profile_patch": {
                    "depth": "informed-generalist",
                    "search_queries": ["concise AI agent research"],
                },
                "summary": "Ready.",
            }
        )

    await submit_user_response_service(
        session_id,
        "Keep it concise",
        uncertainty_id,
        llm_call=ready,
    )

    async def reask_after_revision(system: str, user: str) -> str:
        assert "include full implementation detail instead" in user.lower()
        return json.dumps(
                {
                    "action": "ask",
                    "profile_patch": {
                        "depth": "practitioner",
                        "search_queries": [
                            "AI agents implementation architecture details"
                        ],
                    },
                    "uncertainty": {
                    "kind": "depth_preference",
                    "target": "implementation coverage",
                    "purpose_key": "renamed_model_key",
                    "question": "How much implementation detail should the revision include?",
                    "reason": "The explicit revision contradicts the prior depth answer.",
                    "expected_information_gain": 0.9,
                },
            }
        )

    reopened = await submit_user_response_service(
        session_id,
        "Actually, include full implementation detail instead",
        uncertainty_id,
        llm_call=reask_after_revision,
    )

    assert reopened["action"].action_kind == "ask"
    assert reopened["action"].uncertainty.id == uncertainty_id
    evidence = reopened["session"]["profile"]["uncertainty_revisions"][uncertainty_id]
    assert evidence == {
        "reopen_count": 1,
        "prior_answer": "Keep it concise",
        "contradiction_evidence": (
            "Actually, include full implementation detail instead"
        ),
    }

    await submit_user_response_service(
        session_id,
        "Include code and architecture.",
        uncertainty_id,
        llm_call=ready,
    )
    with pytest.raises(ValueError, match="already been reopened once"):
        await submit_user_response_service(
            session_id,
            "Actually make it concise again.",
            uncertainty_id,
            llm_call=ask_depth,
        )
