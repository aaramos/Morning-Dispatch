from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace

from fastapi.testclient import TestClient

from backend.agents.research.types import PlannerAction, PlannerActionKind
from backend.app.core.config import get_settings
from backend.app.db import database
from backend.app.db.research import create_research_session
from backend.app.main import create_app
from backend.app.services import shadow_research


def configure_runtime(monkeypatch, tmp_path) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_LIBRARIAN_USE_MODEL", "false")
    monkeypatch.setenv(
        "MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH",
        str(runtime / "missing-hermes.env"),
    )


def create_scheduled_topic(*, version: int = 1) -> dict:
    return database.upsert_topic_profile(
        {
            "statement": "Track local agentic AI releases",
            "scope": "Local agent tools",
            "search_queries": ["local agentic AI release"],
            "source_queries": {"web_search": ["local agentic AI release"]},
            "source_selection": {
                "gmail": True,
                "reddit": True,
                "podcasts": True,
                "web_search": True,
            },
            "schedule": "daily",
            "scheduled_research_version": version,
        }
    )


def test_legacy_topic_migration_defaults_to_v1(monkeypatch, tmp_path) -> None:
    configure_runtime(monkeypatch, tmp_path)
    db_path = get_settings().database_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE topic_profiles (
              topic_id TEXT PRIMARY KEY,
              statement TEXT NOT NULL,
              profile_json TEXT NOT NULL,
              schedule TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            ) STRICT
            """
        )
        connection.execute(
            """
            INSERT INTO topic_profiles
              (topic_id, statement, profile_json, schedule, created_at, updated_at)
            VALUES ('legacy-topic', 'Legacy', '{}', 'daily', '2026-01-01', '2026-01-01')
            """
        )

    database.init_database()

    topic = database.get_topic_profile("legacy-topic")
    assert topic is not None
    assert topic["scheduled_research_version"] == 1
    assert topic["profile"]["scheduled_research_version"] == 1


def test_schedule_api_persists_per_topic_version(monkeypatch, tmp_path) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = create_scheduled_topic()
    production = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={},
        status="complete",
    )
    assert production["research_version"] == 1

    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
        response = client.post(
            f"/api/explore/topic-profiles/{topic['topic_id']}/schedule",
            json={
                "schedule": "daily",
                "scheduled_research_version": 2,
            },
        )

    assert response.status_code == 201
    assert response.json()["scheduled_research_version"] == 2
    assert database.get_topic_profile(topic["topic_id"])["scheduled_research_version"] == 2


def test_shadow_run_uses_real_v2_build_contract_without_publication(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = create_scheduled_topic()
    production = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="scheduled",
        source_selection={"web_search": True},
        status="complete",
        research_version=1,
    )
    session = create_research_session(topic["statement"], topic["profile"])
    action = PlannerAction(
        id="action-shadow-build",
        session_id=session["session_id"],
        action_kind=PlannerActionKind.START_BUILD,
        metrics={"model_calls": 1},
        summary="Build the shadow brief.",
    )
    observed: dict[str, object] = {}

    async def fake_plan(**_kwargs):
        return {
            "session": session,
            "first_action": action,
            "actions": [action],
            "research_version": 2,
        }

    async def fake_run_scheduled(topic_id: str, **kwargs):
        observed.update(kwargs)
        exploration = database.create_exploration(
            topic_id=topic_id,
            mode="scheduled",
            source_selection=kwargs["source_selection"],
            research_version=kwargs["research_version"],
            execution_kind=kwargs["execution_kind"],
        )
        database.update_exploration_progress(
            exploration["exploration_id"],
            progress={"candidate_count": 4, "sources": {"web_search": {"status": "done"}}},
        )
        completed = database.update_exploration_status(
            exploration["exploration_id"],
            status="complete",
        )
        return {
            "exploration": completed,
            "discovery": {"candidates": [{}, {}, {}, {}]},
            "brief": {
                "published": False,
                "stats": {
                    "model_call_count": 2,
                    "model_success_count": 2,
                    "model_failure_count": 0,
                },
            },
        }

    monkeypatch.setattr(
        shadow_research,
        "start_research_session_service",
        fake_plan,
    )
    monkeypatch.setattr(shadow_research.explore, "run_scheduled", fake_run_scheduled)
    settings = replace(
        get_settings(),
        v2_shadow_enabled=True,
        v2_shadow_topic_allowlist=(topic["topic_id"],),
        v2_shadow_candidate_limit=17,
        v2_shadow_max_sources=2,
    )

    run = asyncio.run(
        shadow_research.run_v2_shadow(
            topic,
            production_exploration_id=production["exploration_id"],
            settings=settings,
        )
    )

    assert run["status"] == "complete"
    assert observed["research_version"] == 2
    assert observed["execution_kind"] == "shadow"
    assert observed["publish_brief"] is False
    assert observed["candidate_limit"] == 17
    assert sum(observed["source_selection"].values()) == 2
    assert run["model_metrics"]["build_model_call_count"] == 2
    assert run["source_metrics"]["candidate_count"] == 4
    assert run["query_lineage"][0]["mutation_type"] == "planned"
    assert database.get_latest_exploration(
        topic_id=topic["topic_id"],
        mode="scheduled",
    )["exploration_id"] == production["exploration_id"]
    assert database.list_explorations(topic_id=topic["topic_id"]) == [production]
    assert database.get_exploration(run["shadow_exploration_id"])["brief_ref"] is None


def test_shadow_exploration_executes_pipeline_without_render_or_brief_file(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = database.upsert_topic_profile(
        {
            "statement": "No-source shadow pipeline",
            "scope": "No-source shadow pipeline",
            "schedule": "daily",
            "source_selection": {
                "gmail": False,
                "reddit": False,
                "podcasts": False,
                "web_search": False,
                "youtube": False,
                "markets": False,
                "collections": False,
                "foreign_media": False,
                "google_news": False,
                "academic": False,
                "regulatory": False,
                "hacker_news": False,
            },
        }
    )

    def forbidden_publish(*_args, **_kwargs):
        raise AssertionError("shadow build reached publication")

    monkeypatch.setattr(
        shadow_research.explore,
        "_write_exploration_brief",
        forbidden_publish,
    )
    monkeypatch.setattr(
        database,
        "render_ingested_issue",
        forbidden_publish,
    )
    monkeypatch.setattr(
        shadow_research.explore,
        "_promote_explore_sources",
        forbidden_publish,
    )
    monkeypatch.setattr(
        database,
        "record_served_undated_items",
        forbidden_publish,
    )

    result = asyncio.run(
        shadow_research.explore.run_scheduled(
            topic["topic_id"],
            source_selection=topic["profile"]["source_selection"],
            candidate_limit=5,
            research_version=2,
            execution_kind="shadow",
            publish_brief=False,
        )
    )

    assert result is not None
    assert result["exploration"]["status"] == "complete"
    assert result["exploration"]["execution_kind"] == "shadow"
    assert result["exploration"]["brief_ref"] is None
    assert result["brief"]["published"] is False
    assert database.list_explorations(topic_id=topic["topic_id"]) == []


def test_shadow_planner_blocker_never_starts_build(monkeypatch, tmp_path) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = create_scheduled_topic()
    production = database.create_exploration(
        topic_id=topic["topic_id"],
        mode="scheduled",
        source_selection={},
        status="complete",
        research_version=1,
    )
    session = create_research_session(topic["statement"], topic["profile"])
    action = PlannerAction(
        id="action-shadow-blocker",
        session_id=session["session_id"],
        action_kind=PlannerActionKind.REPORT_BLOCKER,
        summary="token=secret-value model unavailable",
    )

    async def fake_plan(**_kwargs):
        return {
            "session": session,
            "first_action": action,
            "actions": [action],
            "research_version": 2,
        }

    async def forbidden_build(*_args, **_kwargs):
        raise AssertionError("blocked shadow must not build")

    monkeypatch.setattr(
        shadow_research,
        "start_research_session_service",
        fake_plan,
    )
    monkeypatch.setattr(shadow_research.explore, "run_scheduled", forbidden_build)
    settings = replace(
        get_settings(),
        v2_shadow_enabled=True,
        v2_shadow_topic_allowlist=(topic["topic_id"],),
    )

    run = asyncio.run(
        shadow_research.run_v2_shadow(
            topic,
            production_exploration_id=production["exploration_id"],
            settings=settings,
        )
    )

    assert run["status"] == "blocked"
    assert "secret-value" not in run["error_detail"]
    assert "[redacted]" in run["error_detail"]


def test_shadow_eligibility_is_fail_closed(monkeypatch, tmp_path) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    v1_topic = create_scheduled_topic(version=1)
    v2_topic = create_scheduled_topic(version=2)
    settings = replace(
        get_settings(),
        v2_shadow_enabled=True,
        v2_shadow_topic_allowlist=(v1_topic["topic_id"], v2_topic["topic_id"]),
    )

    assert shadow_research.topic_is_shadow_eligible(v1_topic, settings) is True
    assert shadow_research.topic_is_shadow_eligible(v2_topic, settings) is False
    assert shadow_research.topic_is_shadow_eligible(
        v1_topic,
        replace(settings, v2_shadow_enabled=False),
    ) is False


def test_admin_shadow_history_is_read_only_and_sanitized_shape(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = create_scheduled_topic()
    run = database.create_shadow_research_run(
        topic_id=topic["topic_id"],
        production_exploration_id=None,
        candidate_limit=12,
        source_limit=2,
        model_call_limit=8,
    )
    database.update_shadow_research_run(
        run["shadow_run_id"],
        status="blocked",
        query_lineage=[
            {
                "source": "web_search",
                "query": "local agentic AI release",
                "mutation_type": "planned",
            }
        ],
        model_metrics={"actual_model_call_count": 1, "model_call_limit": 8},
        error_detail="Model unavailable.",
    )

    with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
        response = client.get(
            "/api/admin/v2-shadow-runs",
            params={"topic_id": topic["topic_id"]},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["counts"]["blocked"] == 1
    assert payload["runs"][0]["topic_id"] == topic["topic_id"]
    assert payload["runs"][0]["query_lineage"][0]["mutation_type"] == "planned"
    assert "profile_json" not in payload["runs"][0]
