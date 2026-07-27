"""Unit tests for research DB persistence layer."""

from __future__ import annotations

import pytest
from backend.agents.research.types import (
    ResearchUncertainty,
    SearchStrategyVersion,
    UncertaintyKind,
    UncertaintyState,
)
from backend.app.db.database import init_database
from backend.app.db.research import (
    activate_strategy_version,
    create_research_session,
    get_active_strategy_version,
    get_research_session,
    list_uncertainties,
    save_strategy_version,
    save_uncertainty,
)


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_research.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_research_session_crud():
    session = create_research_session(
        statement="Research AI models",
        profile_snapshot={"keywords": ["AI", "LLM"]},
    )
    assert session["session_id"] is not None
    assert session["status"] == "active"

    fetched = get_research_session(session["session_id"])
    assert fetched is not None
    assert fetched["statement"] == "Research AI models"
    assert fetched["profile"]["keywords"] == ["AI", "LLM"]


def test_uncertainty_persistence():
    session = create_research_session(statement="Test session", profile_snapshot={})
    session_id = session["session_id"]

    uncertainty = ResearchUncertainty(
        id="unc_01",
        kind=UncertaintyKind.DEPTH_PREFERENCE,
        target="depth",
        question="How deep?",
        reason="Needs focus",
        expected_information_gain=0.8,
        state=UncertaintyState.OPEN,
    )
    save_uncertainty(session_id, uncertainty)

    uncertainties = list_uncertainties(session_id)
    assert len(uncertainties) == 1
    assert uncertainties[0].id == "unc_01"
    assert uncertainties[0].expected_information_gain == 0.8


def test_strategy_versioning_persistence():
    import uuid
    from backend.app.db.topics import upsert_topic_profile
    tid = f"topic_{uuid.uuid4().hex[:8]}"
    upsert_topic_profile({"topic_id": tid, "statement": "Test Topic"})

    strategy_v1 = SearchStrategyVersion(
        version_id=f"{tid}_v1",
        topic_id=tid,
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={"sources": {"web_search": True}},
        is_active=True,
    )
    save_strategy_version(strategy_v1)

    active = get_active_strategy_version(tid)
    assert active is not None
    assert active.version_id == f"{tid}_v1"

    strategy_v2 = SearchStrategyVersion(
        version_id=f"{tid}_v2",
        topic_id=tid,
        version_number=2,
        created_at="2026-07-27T12:05:00Z",
        profile_snapshot={"sources": {"web_search": True, "google_news": True}},
        is_active=True,
    )
    save_strategy_version(strategy_v2)

    active_v2 = get_active_strategy_version(tid)
    assert active_v2 is not None
    assert active_v2.version_id == f"{tid}_v2"

    # Rollback to v1
    rollback = activate_strategy_version(tid, f"{tid}_v1")
    assert rollback is not None
    assert rollback.version_id == f"{tid}_v1"
