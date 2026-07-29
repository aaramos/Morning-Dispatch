"""Canonical Module 7 API, replay, and payload-bound contracts."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.agents.research.types import (
    BriefEvaluation,
    PlannerAction,
    PlannerActionKind,
    SearchStrategyVersion,
)
from backend.app.core.config import Settings, get_settings, reset_settings_cache
from backend.app.db import database
from backend.app.db.core import connect
from backend.app.db.explorations import append_exploration_event, list_exploration_events
from backend.app.db.research import (
    create_research_session,
    get_active_strategy_version,
    record_agent_action,
    save_brief_evaluation,
    save_strategy_version,
)
from backend.app.main import create_app


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "canonical.sqlite3"),
    )
    reset_settings_cache()
    settings = get_settings()
    database.init_database()
    return settings


def _topic(statement: str = "Agent infrastructure") -> dict:
    return database.upsert_topic_profile(
        {
            "statement": statement,
            "name": statement,
            "source_selection": {"web_search": True},
        }
    )


def _exploration(
    *,
    statement: str = "Agent infrastructure",
    execution_kind: str = "production",
    status: str = "running",
    research_version: int = 1,
) -> dict:
    topic = _topic(statement)
    return database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
        status=status,
        execution_kind=execution_kind,
        research_version=research_version,
    )


def test_latest_brief_prefers_completed_production_exploration(
    setup_db: Settings,
) -> None:
    exploration = _exploration(status="running")
    output_dir = setup_db.data_dir / "digest-output"
    output_dir.mkdir(parents=True, exist_ok=True)
    brief_path = output_dir / "canonical.html"
    brief_path.write_text(
        "<html><body><h1>Canonical production brief</h1></body></html>",
        encoding="utf-8",
    )
    database.update_exploration_status(
        exploration["exploration_id"],
        status="complete",
        brief_ref=str(brief_path),
    )
    # A newer shadow completion must never become the reader-facing brief.
    shadow = _exploration(statement="Shadow only", execution_kind="shadow")
    database.update_exploration_status(
        shadow["exploration_id"],
        status="complete",
        brief_ref=str(brief_path),
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    response = client.get("/brief")

    assert response.status_code == 200
    assert "Canonical production brief" in response.text


def test_reconnectable_session_and_build_events_are_bounded() -> None:
    session = create_research_session("Research agent systems", {})
    for index in range(3):
        record_agent_action(
            session["session_id"],
            PlannerAction(
                id=f"action-{index}",
                session_id=session["session_id"],
                action_kind=PlannerActionKind.INFER,
                profile_patch={"large": "x" * 50_000},
                summary=f"Decision {index} " + ("y" * 5_000),
            ),
        )
    exploration = _exploration()
    database.update_exploration_progress(
        exploration["exploration_id"],
        progress={
            "queue": {"status": "running", "message": "Gathering evidence."},
            "pipeline": {"discovery": "running"},
        },
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    first = client.get(
        f"/api/research/sessions/{session['session_id']}/events?limit=2"
    )
    resumed = client.get(
        f"/api/research/sessions/{session['session_id']}/events",
        params={"after": first.json()["meta"]["next_cursor"]},
    )
    session_stream = client.get(
        f"/api/research/sessions/{session['session_id']}/events/stream",
        headers={"Last-Event-ID": "1"},
    )
    build = client.get(
        f"/api/research/explorations/{exploration['exploration_id']}/events"
    )
    build_stream = client.get(
        f"/api/research/explorations/{exploration['exploration_id']}/events/stream"
    )

    assert first.status_code == 200
    assert len(first.json()["items"]) == 2
    assert [item["cursor"] for item in resumed.json()["items"]] == [3]
    assert max(len(frame.encode()) for frame in session_stream.text.split("\n\n") if frame) < 10_000
    assert [item["event"] for item in build.json()["items"]] == [
        "exploration_created",
        "build_status",
    ]
    assert max(len(frame.encode()) for frame in build_stream.text.split("\n\n") if frame) < 10_000


def test_failed_v2_build_events_replay_safe_versioned_blocker() -> None:
    exploration = _exploration(research_version=2)
    database.update_exploration_progress(
        exploration["exploration_id"],
        progress={
            "pipeline": {"done": "failed"},
            "agentic_inference": {
                "status": "blocked",
                "semantic_fallback_count": 0,
            },
            "agentic_blocker": {
                "status": "blocked",
                "stage": "librarian",
                "code": "invalid_response",
                "model_status": "schema_error token=super-secret-value",
                "attempts": True,
                "safe_to_retry": True,
                "semantic_fallback_used": True,
                "raw_error": "sk-secret-should-never-stream",
            },
            "error": "sk-secret-should-never-stream",
        },
    )
    database.update_exploration_status(
        exploration["exploration_id"],
        status="failed",
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    replay = client.get(
        f"/api/research/explorations/{exploration['exploration_id']}/events"
    )
    stream = client.get(
        f"/api/research/explorations/{exploration['exploration_id']}/events/stream"
    )

    assert replay.status_code == 200
    assert replay.json()["research_version"] == 2
    assert replay.json()["agentic_blocker"]["code"] == "invalid_response"
    assert replay.json()["items"]
    for item in replay.json()["items"]:
        assert item["research_version"] == 2
        assert item["agentic_blocker"] == {
            "status": "blocked",
            "stage": "librarian",
            "code": "invalid_response",
            "model_status": "model_error",
            "attempts": 1,
            "safe_to_retry": True,
            "semantic_fallback_used": False,
        }
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert frames
    assert all(frame["research_version"] == 2 for frame in frames)
    assert all(frame["agentic_blocker"]["stage"] == "librarian" for frame in frames)
    assert "sk-secret-should-never-stream" not in stream.text

    last_cursor = replay.json()["meta"]["next_cursor"]
    reconnected = client.get(
        f"/api/research/explorations/{exploration['exploration_id']}/events/stream",
        headers={"Last-Event-ID": str(last_cursor)},
    )
    reconnect_frames = [
        json.loads(line.removeprefix("data: "))
        for line in reconnected.text.splitlines()
        if line.startswith("data: ")
    ]
    assert reconnect_frames == [
        {
            "cursor": last_cursor,
            "event_id": f"{exploration['exploration_id']}:{last_cursor}:blocker",
            "event": "exploration_failed",
            "summary": "V2 build paused at a required AI step.",
            "status": "failed",
            "research_version": 2,
            "agentic_blocker": replay.json()["agentic_blocker"],
        }
    ]


def test_evaluation_inspection_and_shadow_exclusion() -> None:
    production = _exploration()
    shadow = _exploration(statement="Shadow", execution_kind="shadow")
    save_brief_evaluation(
        BriefEvaluation(
            evaluation_id="eval-1",
            exploration_id=production["exploration_id"],
            objective_coverage=0.9,
            evidence_quality=0.8,
            source_diversity=0.7,
            duplication_score=0.1,
        )
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    evaluation = client.get(
        f"/api/research/explorations/{production['exploration_id']}/evaluation"
    )
    shadow_events = client.get(
        f"/api/research/explorations/{shadow['exploration_id']}/events"
    )
    shadow_detail = client.get(
        f"/api/admin/library/explorations/{shadow['exploration_id']}"
    )

    assert evaluation.status_code == 200
    assert evaluation.json()["evaluation"]["evidence_quality"] == 0.8
    assert shadow_events.status_code == 404
    assert shadow_detail.status_code == 404


def test_strategy_activation_is_explicit_and_conflict_safe() -> None:
    topic = _topic()
    topic_id = topic["topic_id"]
    first = SearchStrategyVersion(
        version_id=f"{topic_id}_v1",
        topic_id=topic_id,
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={},
        is_active=False,
    )
    second = SearchStrategyVersion(
        version_id=f"{topic_id}_v2",
        topic_id=topic_id,
        version_number=2,
        created_at="2026-07-27T12:05:00Z",
        profile_snapshot={},
        is_active=True,
    )
    save_strategy_version(first)
    save_strategy_version(second)

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    stale = client.post(
        f"/api/research/topics/{topic_id}/strategies/{first.version_id}/activate",
        json={
            "expected_active_version_id": "stale-version",
            "reason": "Operator-selected rollback",
        },
    )
    missing = client.post(
        f"/api/research/topics/{topic_id}/strategies/missing/rollback",
        json={
            "expected_active_version_id": second.version_id,
            "reason": "Operator-selected rollback",
        },
    )
    activated = client.post(
        f"/api/research/topics/{topic_id}/strategies/{first.version_id}/activate",
        json={
            "expected_active_version_id": second.version_id,
            "reason": "Operator-selected rollback",
        },
    )

    assert stale.status_code == 409
    assert missing.status_code == 404
    assert activated.status_code == 200
    assert activated.json()["strategy"]["version_id"] == first.version_id
    assert get_active_strategy_version(topic_id).version_id == first.version_id
    with connect() as connection:
        activation_event = connection.execute(
            """
            SELECT reason
            FROM strategy_activation_events
            WHERE topic_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (topic_id,),
        ).fetchone()
    assert activation_event is not None
    assert activation_event["reason"] == "Operator-selected rollback"


def test_admin_library_is_searchable_paginated_and_under_150kb() -> None:
    target_id = ""
    for index in range(55):
        exploration = _exploration(
            statement=f"{'Needle' if index == 17 else 'Topic'} {index}"
        )
        target_id = (
            exploration["exploration_id"] if index == 17 else target_id
        )
        database.update_exploration_progress(
            exploration["exploration_id"],
            progress={
                "queue": {"status": "running", "message": "x" * 5_000},
                "source_filter_notes": [
                    {"source_name": "Web", "reason": "y" * 2_000}
                    for _ in range(50)
                ],
                "_intermediates": {"payload": "z" * 100_000},
            },
        )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    initial = client.get("/api/admin/library?page_size=100")
    searched = client.get("/api/admin/library?search=Needle&page_size=10")
    activity = client.get("/api/admin/library/activity")
    detail = client.get(f"/api/admin/library/explorations/{target_id}")

    assert initial.status_code == 200
    assert len(initial.content) < 150 * 1024
    assert initial.json()["meta"]["totals"]["explorations"] == 55
    assert initial.json()["meta"]["page_size"] == 100
    assert searched.status_code == 200
    assert len(searched.json()["explorations"]) == 1
    assert searched.json()["meta"]["search"] == "Needle"
    assert len(activity.content) < 64 * 1024
    assert activity.json()["meta"]["active_count"] == 55
    assert detail.status_code == 200
    assert len(detail.content) < 128 * 1024
    assert "_intermediates" not in detail.json()["exploration"]["progress"]


def test_admin_payload_metadata_matches_encoded_response() -> None:
    _exploration()
    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    response = client.get("/api/admin/library")

    payload = response.json()
    assert response.status_code == 200
    assert payload["meta"]["payload_bytes"] <= len(response.content)
    assert payload["meta"]["payload_limit_bytes"] == 150 * 1024
    # Ensure every summary can be encoded independently without hidden objects.
    json.dumps(payload["explorations"])


def test_admin_activity_is_fifo_named_and_exposes_live_progress() -> None:
    running = _exploration(statement="Running research", status="running", research_version=2)
    oldest = _exploration(statement="Oldest queued research", status="queued", research_version=2)
    newest = _exploration(statement="Newest queued research", status="queued", research_version=2)
    database.update_exploration_progress(
        running["exploration_id"],
        progress={
            "queue": {"status": "running", "message": "Building now."},
            "pipeline": {"discovery": "done", "rank": "running"},
            "sources": {
                "web_search": {
                    "status": "completed",
                    "candidate_count": 12,
                    "elapsed_ms": 1_500,
                }
            },
        },
    )
    with connect() as connection:
        connection.execute(
            "UPDATE explorations SET started_at = ? WHERE exploration_id = ?",
            ("2026-07-29T03:00:00+00:00", oldest["exploration_id"]),
        )
        connection.execute(
            "UPDATE explorations SET started_at = ? WHERE exploration_id = ?",
            ("2026-07-29T03:01:00+00:00", newest["exploration_id"]),
        )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    response = client.get("/api/admin/library/activity")

    assert response.status_code == 200
    payload = response.json()
    assert payload["meta"]["active_count"] == 3
    assert payload["meta"]["server_time"]
    assert payload["items"][0]["exploration_id"] == running["exploration_id"]
    assert payload["items"][0]["display_name"] == "Running research"
    assert payload["items"][0]["current_stage"] == "rank"
    assert payload["items"][0]["latest_event"]["summary"]
    assert payload["items"][1]["exploration_id"] == oldest["exploration_id"]
    assert payload["items"][1]["queue_position"] == 1
    assert payload["items"][2]["exploration_id"] == newest["exploration_id"]
    assert payload["items"][2]["queue_position"] == 2


def test_admin_library_failed_v2_summary_keeps_safe_blocker() -> None:
    exploration = _exploration(status="running", research_version=2)
    database.update_exploration_progress(
        exploration["exploration_id"],
        progress={
            "pipeline": {"rank": "failed", "done": "failed"},
            "agentic_blocker": {
                "status": "blocked",
                "stage": "librarian",
                "code": "model_timeout",
                "attempts": 1,
                "model_status": "timeout",
                "safe_to_retry": True,
                "semantic_fallback_used": False,
            },
            "error": "Required librarian inference blocked (model_timeout:timeout)",
        },
    )
    database.update_exploration_status(
        exploration["exploration_id"],
        status="failed",
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    response = client.get("/api/admin/library?page_size=10")
    activity = client.get("/api/admin/library/activity")

    assert response.status_code == 200
    item = response.json()["explorations"][0]
    assert item["status"] == "failed"
    assert item["brief_ref"] is None
    assert item["progress"]["agentic_blocker"] == {
        "status": "blocked",
        "stage": "librarian",
        "code": "model_timeout",
        "attempts": 1,
        "model_status": "timeout",
        "safe_to_retry": True,
        "semantic_fallback_used": False,
    }
    assert activity.status_code == 200
    recent = activity.json()["recent_items"]
    assert recent[0]["exploration_id"] == exploration["exploration_id"]
    assert recent[0]["status"] == "failed"
    assert recent[0]["brief_ref"] is None


def test_persisted_decision_event_history_is_bounded() -> None:
    exploration = _exploration()
    for index in range(140):
        assert append_exploration_event(
            exploration["exploration_id"],
            event_type="planner_decision",
            summary=f"Decision {index} " + ("x" * 5_000),
            details={
                "reason": "y" * 10_000,
                "api_key": "sk-never-persist-this",
            },
        )

    events = list_exploration_events(exploration["exploration_id"], limit=100)

    assert len(events) == 100
    assert events[0]["sequence"] == 42
    assert events[-1]["sequence"] == 141
    assert len(events[-1]["summary"]) <= 600
    assert len(events[-1]["details"]["reason"]) <= 2_000
    assert "api_key" not in events[-1]["details"]
