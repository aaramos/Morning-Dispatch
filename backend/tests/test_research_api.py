"""Unit tests for research REST endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.db.database import init_database
from backend.app.db.topics import upsert_topic_profile


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_api.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_parallel_session_creation_endpoint_is_disabled():
    app = create_app()
    client = TestClient(app)

    res = client.post("/api/research/sessions", json={"statement": "Research quantum computing"})
    # With a built frontend, the GET catch-all route matches the path, so an
    # unsupported POST is a 405. Without one, no route matches and it is a 404.
    assert res.status_code in {404, 405}


def test_rollback_strategy_endpoint():
    app = create_app()
    client = TestClient(app)

    topic = upsert_topic_profile({"topic_id": "top_api_1", "statement": "Test topic"})
    tid = topic["topic_id"]

    from backend.agents.research.types import SearchStrategyVersion
    from backend.app.db.research import save_strategy_version
    s1 = SearchStrategyVersion(version_id=f"{tid}_v1", topic_id=tid, version_number=1, created_at="2026-07-27T12:00:00Z", profile_snapshot={}, is_active=False)
    s2 = SearchStrategyVersion(version_id=f"{tid}_v2", topic_id=tid, version_number=2, created_at="2026-07-27T12:05:00Z", profile_snapshot={}, is_active=True)
    save_strategy_version(s1)
    save_strategy_version(s2)

    listed = client.get(f"/api/research/topics/{tid}/strategies")
    assert listed.status_code == 200
    assert [item["version_number"] for item in listed.json()] == [2, 1]

    res = client.post(f"/api/research/topics/{tid}/strategies/{tid}_v1/rollback")
    assert res.status_code == 200
    assert res.json()["version_id"] == f"{tid}_v1"
