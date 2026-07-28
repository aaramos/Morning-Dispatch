"""Tests for safe per-request research-version routing."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.db import database
from backend.app.db.database import init_database
from backend.app.db.research import create_research_session
from backend.app.main import create_app
from backend.app.services import explore


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_version_routing.db"
    settings = replace(
        get_settings(),
        database_path=db_file,
        data_dir=tmp_path,
        research_version=1,
    )
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.api.routes.get_settings", lambda: settings)
    init_database()
    return db_file


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _v2_start_result(session_id: str = "v2-new") -> dict:
    session = {
        "session_id": session_id,
        "statement": "Preview request",
        "profile": {"statement": "Preview request"},
        "status": "ready",
        "topic_id": None,
        "research_version": 2,
    }
    action = {
        "action_kind": "start_build",
        "summary": "Ready",
        "uncertainty": None,
        "profile_patch": {},
        "metrics": {},
    }
    return {
        "research_version": 2,
        "session": session,
        "first_action": action,
        "actions": [action],
    }


def test_invalid_request_version_is_rejected(client):
    response = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Invalid version", "research_version": 3},
    )

    assert response.status_code == 422


def test_post_request_can_select_v2_while_default_is_v1(client, monkeypatch):
    start_v2 = AsyncMock(return_value=_v2_start_result())
    monkeypatch.setattr(
        "backend.app.api.routes.start_research_session_service",
        start_v2,
    )

    response = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Preview request", "research_version": 2},
    )

    assert response.status_code == 201
    assert response.json()["research_version"] == 2
    assert response.json()["session"]["research_version"] == 2
    start_v2.assert_awaited_once()


def test_post_request_can_select_v1_while_default_is_v2(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "backend.app.api.routes.get_settings",
        lambda: replace(get_settings(), research_version=2),
    )
    def start_v1(payload):
        return {
            "session_id": "v1-new",
            "statement": payload["statement"],
            "status": "active",
        }

    monkeypatch.setattr(
        "backend.app.api.routes.refinement.start_session",
        start_v1,
    )

    response = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Stable request", "research_version": 1},
    )

    assert response.status_code == 201
    assert response.json()["research_version"] == 1
    assert response.json()["session_id"] == "v1-new"


def test_post_does_not_forward_version_into_legacy_payload(client, monkeypatch):
    received: dict = {}

    def start_v1(payload):
        received.update(payload)
        return {"session_id": "v1-new", "status": "active"}

    monkeypatch.setattr(
        "backend.app.api.routes.refinement.start_session",
        start_v1,
    )

    response = client.post(
        "/api/explore/refinement-sessions",
        json={"statement": "Stable request", "research_version": 1},
    )

    assert response.status_code == 201
    assert "research_version" not in received


def test_new_stream_can_select_v2_while_default_is_v1(client, monkeypatch):
    start_v2 = AsyncMock(return_value=_v2_start_result())
    monkeypatch.setattr(
        "backend.app.api.routes.start_research_session_service",
        start_v2,
    )

    async def fake_events(**kwargs) -> AsyncIterator[str]:
        yield (
            'event: session_started\n'
            'data: {"session_id":"v2-new","research_version":2}\n\n'
        )

    monkeypatch.setattr(
        "backend.app.api.routes.stream_research_action_events",
        fake_events,
    )

    response = client.post(
        "/api/explore/refinement-sessions/stream",
        json={"statement": "Preview request", "research_version": 2},
    )

    assert response.status_code == 200
    assert "event: session_started" in response.text
    assert '"research_version":2' in response.text
    start_v2.assert_awaited_once()


def test_existing_v2_stream_ignores_later_v1_request(client, monkeypatch):
    existing = create_research_session(
        statement="Pinned preview",
        profile_snapshot={"statement": "Pinned preview"},
    )
    resumed = {
        "session": existing,
        "action": _v2_start_result(existing["session_id"])["first_action"],
        "actions": [],
    }
    resume_v2 = AsyncMock(return_value=resumed)
    legacy_stream = AsyncMock()
    monkeypatch.setattr(
        "backend.app.api.routes.resume_research_session_service",
        resume_v2,
    )
    monkeypatch.setattr(
        "backend.app.api.routes.refinement.astream_refinement",
        legacy_stream,
    )

    async def fake_events(**kwargs) -> AsyncIterator[str]:
        yield 'event: done\ndata: {"status":"ready"}\n\n'

    monkeypatch.setattr(
        "backend.app.api.routes.stream_research_action_events",
        fake_events,
    )

    response = client.post(
        "/api/explore/refinement-sessions/stream",
        json={
            "session_id": existing["session_id"],
            "research_version": 1,
        },
    )

    assert response.status_code == 200
    assert "event: done" in response.text
    resume_v2.assert_awaited_once_with(existing["session_id"])
    legacy_stream.assert_not_called()


def test_existing_v1_stream_ignores_later_v2_request(client, monkeypatch):
    existing = database.create_refinement_session(
        statement="Pinned stable",
        profile={"statement": "Pinned stable"},
        messages=[],
        pending_field=None,
    )
    start_v2 = AsyncMock()
    monkeypatch.setattr(
        "backend.app.api.routes.start_research_session_service",
        start_v2,
    )

    async def legacy_events(**kwargs) -> AsyncIterator[str]:
        yield {"type": "complete", "session_id": kwargs["session_id"]}

    monkeypatch.setattr(
        "backend.app.api.routes.refinement.astream_refinement",
        legacy_events,
    )

    response = client.post(
        "/api/explore/refinement-sessions/stream",
        json={
            "session_id": existing["session_id"],
            "research_version": 2,
        },
    )

    assert response.status_code == 200
    assert '"type": "complete"' in response.text
    assert existing["session_id"] in response.text
    start_v2.assert_not_awaited()


def test_rebuild_adopts_refinement_session_version(monkeypatch):
    topic = database.upsert_topic_profile({
        "topic_id": "versioned-rebuild-topic",
        "statement": "Versioned rebuild",
        "source_selection": {"web_search": True},
    })
    exploration = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
        research_version=1,
    )
    monkeypatch.setattr("backend.app.services.explore._signal_build_queue", lambda: None)

    rebuilt = explore.start_rebuild(
        exploration["exploration_id"],
        research_version=2,
    )

    assert rebuilt is not None
    assert rebuilt["research_version"] == 2


def test_build_rejects_unknown_refinement_session(client):
    response = client.post(
        "/api/explore/topic-profiles/build",
        json={
            "statement": "Unknown session build",
            "source_selection": {"web_search": True},
            "refinement_session_id": "missing-session",
        },
    )

    assert response.status_code == 400
    assert "missing or expired" in response.json()["detail"]


def test_build_defaults_to_v1_without_version_or_session(client, monkeypatch):
    monkeypatch.setattr("backend.app.services.explore._signal_build_queue", lambda: None)

    response = client.post(
        "/api/explore/topic-profiles/build",
        json={
            "statement": "Default stable build",
            "source_selection": {"web_search": True},
        },
    )

    assert response.status_code == 202
    assert response.json()["exploration"]["research_version"] == 1


def test_v2_refinement_session_pins_build_to_v2(client, monkeypatch):
    session = create_research_session(
        statement="Pinned preview build",
        profile_snapshot={"statement": "Pinned preview build"},
    )
    monkeypatch.setattr("backend.app.services.explore._signal_build_queue", lambda: None)

    response = client.post(
        "/api/explore/topic-profiles/build",
        json={
            "statement": "Pinned preview build",
            "source_selection": {"web_search": True},
            "research_version": 2,
            "refinement_session_id": session["session_id"],
        },
    )

    assert response.status_code == 202
    exploration = response.json()["exploration"]
    assert exploration["research_version"] == 2
    assert database.get_exploration(exploration["exploration_id"])["research_version"] == 2


def test_build_rejects_version_that_mismatches_refinement_session(client):
    session = create_research_session(
        statement="Pinned preview mismatch",
        profile_snapshot={"statement": "Pinned preview mismatch"},
    )

    response = client.post(
        "/api/explore/topic-profiles/build",
        json={
            "statement": "Pinned preview mismatch",
            "source_selection": {"web_search": True},
            "research_version": 1,
            "refinement_session_id": session["session_id"],
        },
    )

    assert response.status_code == 409
    assert "does not match" in response.json()["detail"]


def test_build_rejects_v2_without_refinement_session(client):
    response = client.post(
        "/api/explore/topic-profiles/build",
        json={
            "statement": "Unpinned preview build",
            "source_selection": {"web_search": True},
            "research_version": 2,
        },
    )

    assert response.status_code == 400
    assert "valid V2 refinement session" in response.json()["detail"]


def test_rebuild_preserves_existing_version_and_rejects_mismatch(client, monkeypatch):
    topic = database.upsert_topic_profile({
        "topic_id": "preserved-v2-rebuild-topic",
        "statement": "Preserved V2 rebuild",
        "source_selection": {"web_search": True},
    })
    exploration = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
        research_version=2,
    )
    monkeypatch.setattr("backend.app.services.explore._signal_build_queue", lambda: None)

    rebuilt = client.post(
        f"/api/explore/explorations/{exploration['exploration_id']}/rebuild",
        json={
            "source_selection": {"web_search": True},
        },
    )
    mismatch = client.post(
        f"/api/explore/explorations/{exploration['exploration_id']}/rebuild",
        json={
            "source_selection": {"web_search": True},
            "research_version": 1,
        },
    )

    assert rebuilt.status_code == 202
    assert rebuilt.json()["exploration"]["research_version"] == 2
    assert mismatch.status_code == 409
    assert "must preserve" in mismatch.json()["detail"]


def test_legacy_strategy_endpoint_rejects_v2_session(client):
    session = create_research_session(
        statement="Pinned preview",
        profile_snapshot={"statement": "Pinned preview"},
    )

    response = client.post(
        f"/api/explore/refinement-sessions/{session['session_id']}/strategy",
        json={"instruction": "Change the query"},
    )

    assert response.status_code == 409
    assert "only available for V1" in response.json()["detail"]
