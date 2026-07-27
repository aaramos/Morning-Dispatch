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
