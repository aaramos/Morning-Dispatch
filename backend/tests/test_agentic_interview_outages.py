"""Unit tests for outage handling during agentic interview."""

from __future__ import annotations

import pytest
from backend.app.db.database import init_database
from backend.app.services.research_session import start_research_session_service


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_interview_outage.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_interview_outage_returns_report_blocker(monkeypatch):
    from backend.app.services.model_routing import RouteResolution

    monkeypatch.setattr(
        "backend.app.services.model_routing.client_for_agent",
        lambda *_args, **_kwargs: RouteResolution(
            client=None,
            route={"provider": "local", "model": None},
            unavailable_reason="not configured",
        ),
    )
    res = await start_research_session_service(
        statement="Research AI models",
        llm_call=None,  # Missing model
    )

    action = res["first_action"]
    assert action.action_kind == "report_blocker"
    assert "unavailable" in action.summary.lower()
