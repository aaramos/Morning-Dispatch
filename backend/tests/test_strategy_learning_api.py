"""API and rendered-feedback contracts for strategy learning."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agents.research.evaluator import evaluate_completed_brief
from backend.app.api.research import router
from backend.app.db import database


def _configure_database(tmp_path, monkeypatch) -> None:
    db_file = tmp_path / "strategy-learning-api.sqlite3"
    from backend.app.core.config import Settings

    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr(
        "backend.app.core.config.get_settings",
        lambda: Settings(database_path=db_file, data_dir=tmp_path),
    )
    database.init_database()


def test_v2_brief_feedback_endpoint_updates_evaluation(
    tmp_path,
    monkeypatch,
) -> None:
    _configure_database(tmp_path, monkeypatch)
    topic = database.upsert_topic_profile(
        {"statement": "Agent feedback", "source_selection": {"web_search": True}}
    )
    exploration = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
        research_version=2,
    )
    evaluate_completed_brief(
        exploration["exploration_id"],
        [{"title": "Useful story", "source_name": "Web", "score": 0.8}],
    )
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            f"/api/research/explorations/{exploration['exploration_id']}/feedback",
            json={
                "rating": 5,
                "reason": "useful_angle",
                "target": "agent reliability",
                "note": "Keep following this angle.",
            },
        )

    assert response.status_code == 201
    body = response.json()
    assert body["feedback"]["rating"] == 5
    assert body["evaluation"]["user_feedback_score"] == 1.0
    assert body["evidence"][-1]["signal_value"] == "agent reliability"


def test_v1_brief_feedback_endpoint_fails_closed(tmp_path, monkeypatch) -> None:
    _configure_database(tmp_path, monkeypatch)
    topic = database.upsert_topic_profile({"statement": "Legacy feedback"})
    exploration = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={},
        research_version=1,
    )
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.post(
            f"/api/research/explorations/{exploration['exploration_id']}/feedback",
            json={"rating": 3},
        )

    assert response.status_code == 409


def test_feedback_controls_render_only_when_v2_enables_them() -> None:
    legacy = database.render_ingested_issue(
        "Legacy",
        "snapshot",
        [],
        [],
        24,
        issue_id="legacy-id",
    )
    agentic = database.render_ingested_issue(
        "Agentic",
        "snapshot",
        [],
        [],
        24,
        issue_id="agentic-id",
        enable_strategy_feedback=True,
    )

    assert '<section class="feedback-controls brief-feedback"' not in legacy
    assert '<section class="feedback-controls brief-feedback"' in agentic
    assert 'value="trusted_source"' in agentic
    assert 'value="low_quality_source"' in agentic
    assert 'value="too_stale"' in agentic
    assert "/api/research/explorations/${issueId}/feedback" in agentic
