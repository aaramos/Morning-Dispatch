"""Unit tests for safe research version routing and configuration validation."""

from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient
from backend.app.core.config import Settings
from backend.app.db.database import init_database
from backend.app.main import create_app


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_version_routing.db"
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path, research_version=1))
    init_database()
    return db_file


def test_invalid_research_version_raises_value_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MORNING_DISPATCH_RESEARCH_VERSION", "3")
    from backend.app.core.config import reset_settings_cache, _build_settings
    reset_settings_cache()
    with pytest.raises(ValueError, match="MORNING_DISPATCH_RESEARCH_VERSION must be 1 or 2"):
        _build_settings()


def test_version_1_selects_legacy_refinement(monkeypatch):
    from backend.app.core.config import reset_settings_cache
    monkeypatch.setenv("MORNING_DISPATCH_RESEARCH_VERSION", "1")
    reset_settings_cache()
    app = create_app()
    client = TestClient(app)

    res = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Test legacy path"},
    )
    assert res.status_code == 201
    data = res.json()
    assert "session_id" in data
    # Legacy session contains question or step metadata, not research_version 2 first_action
    assert "first_action" not in data


def test_version_2_selects_research_session(monkeypatch):
    # Mock model routing to return fake model resolution
    from backend.app.services.model_routing import RouteResolution
    class FakeModelClient:
        async def complete_response(
            self,
            *,
            system: str,
            prompt: str,
            max_tokens: int = 900,
            json_mode: bool = True,
        ):
            class FakeResponse:
                content = json.dumps({"action": "start_build", "summary": "Clear prompt"})
                total_ms = 100
                prompt_tokens = 50
                completion_tokens = 30
                tokens_per_sec = 10.0
            return FakeResponse()

    fake_res = RouteResolution(client=FakeModelClient(), route={"provider": "local", "model": "fake"})
    from backend.app.core.config import reset_settings_cache
    monkeypatch.setenv("MORNING_DISPATCH_RESEARCH_VERSION", "2")
    reset_settings_cache()
    monkeypatch.setattr("backend.app.services.model_routing.client_for_agent", lambda *args, **kwargs: fake_res)

    app = create_app()
    client = TestClient(app)

    res = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Test v2 path"},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["research_version"] == 2
    assert "first_action" in data
    assert data["first_action"]["action_kind"] == "start_build"
