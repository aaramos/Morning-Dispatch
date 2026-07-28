"""Unit tests for research_version database schema migrations and data integrity."""

from __future__ import annotations

import sqlite3
import pytest
from backend.app.db.core import init_database
from backend.app.db.metrics import record_inference_metric
from backend.app.db.topics import create_refinement_session as start_legacy_session, get_refinement_session as get_legacy_session
from backend.app.db.research import create_research_session, get_research_session


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_migrations.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_migration_from_prev2_database(tmp_path, monkeypatch):
    # Simulate a pre-v2 database lacking research_version column
    old_db = tmp_path / "old_pre_v2.db"
    with sqlite3.connect(old_db) as conn:
        conn.execute("""
            CREATE TABLE topic_profiles (
                topic_id TEXT PRIMARY KEY, statement TEXT NOT NULL, profile_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE refinement_sessions (
                session_id TEXT PRIMARY KEY, statement TEXT NOT NULL, profile_json TEXT NOT NULL, messages_json TEXT NOT NULL, pending_field TEXT, turn_count INTEGER DEFAULT 0, status TEXT NOT NULL, topic_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO refinement_sessions (session_id, statement, profile_json, messages_json, status, created_at, updated_at)
            VALUES ('legacy_s1', 'Pre-v2 statement', '{}', '[]', 'active', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
        """)
        conn.commit()

    from backend.app.core.config import Settings, reset_settings_cache
    reset_settings_cache()
    test_settings = Settings(home_dir=tmp_path, data_dir=tmp_path, secrets_dir=tmp_path, database_path=old_db, gmail_client_secret_path=tmp_path / "g.json", gmail_credentials_path=tmp_path / "c.json", gmail_oauth_state_path=tmp_path / "o.json", model_settings_path=tmp_path / "m.json", brief_settings_path=tmp_path / "b.json")
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: old_db)
    monkeypatch.setattr("backend.app.db.core.get_settings", lambda: test_settings)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: test_settings)
    init_database()

    with sqlite3.connect(old_db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM refinement_sessions WHERE session_id = 'legacy_s1'").fetchone()
        assert row["research_version"] == 1
        assert row["statement"] == "Pre-v2 statement"


def test_session_version_consistency():
    # Legacy session persists research_version = 1
    legacy_s = start_legacy_session(statement="Legacy test session", profile={}, messages=[], pending_field=None, status="active")
    s_fetched = get_legacy_session(legacy_s["session_id"])
    assert s_fetched is not None
    assert s_fetched.get("research_version", 1) == 1

    # Research session persists research_version = 2
    r_session = create_research_session("Agentic test session", {})
    r_fetched = get_research_session(r_session["session_id"])
    assert r_fetched is not None
    assert r_fetched.get("research_version") == 2


def test_nullable_scheduled_topics_are_migrated_to_explicit_v1(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "nullable-scheduled.db"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE topic_profiles (
              topic_id TEXT PRIMARY KEY,
              statement TEXT NOT NULL,
              profile_json TEXT NOT NULL,
              schedule TEXT,
              scheduled_research_version INTEGER,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            INSERT INTO topic_profiles
              (topic_id, statement, profile_json, schedule,
               scheduled_research_version, created_at, updated_at)
            VALUES
              ('scheduled-1', 'One', '{}', 'daily', NULL, 'now', 'now'),
              ('scheduled-2', 'Two', '{}', 'weekly', NULL, 'now', 'now'),
              ('scheduled-3', 'Three', '{}', 'daily', NULL, 'now', 'now'),
              ('scheduled-4', 'Four', '{}', 'monthly', NULL, 'now', 'now');
            """
        )
    from backend.app.core.config import Settings

    settings = Settings(
        home_dir=tmp_path,
        database_path=database_path,
        data_dir=tmp_path,
        secrets_dir=tmp_path,
        gmail_client_secret_path=tmp_path / "gmail-client.json",
        gmail_credentials_path=tmp_path / "gmail-credentials.json",
        gmail_oauth_state_path=tmp_path / "gmail-oauth.json",
        model_settings_path=tmp_path / "models.json",
        brief_settings_path=tmp_path / "brief-settings.json",
    )
    monkeypatch.setattr(
        "backend.app.db.core.database_path",
        lambda: database_path,
    )
    monkeypatch.setattr("backend.app.db.core.get_settings", lambda: settings)

    init_database()

    with sqlite3.connect(database_path) as connection:
        versions = connection.execute(
            """
            SELECT scheduled_research_version, COUNT(*)
            FROM topic_profiles
            GROUP BY scheduled_research_version
            """
        ).fetchall()
    assert versions == [(1, 4)]


def test_inference_metric_schema_error_status_migrates_existing_database(
    setup_db,
):
    database_path = setup_db
    with sqlite3.connect(database_path) as connection:
        table_sql = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'inference_metrics'
            """
        ).fetchone()[0]
        old_table_sql = table_sql.replace(
            "CREATE TABLE inference_metrics",
            "CREATE TABLE inference_metrics_old_format",
            1,
        ).replace("'schema_error',", "", 1)
        connection.executescript(
            """
            DROP INDEX IF EXISTS idx_inference_metrics_run_id;
            DROP INDEX IF EXISTS idx_inference_metrics_article_id;
            DROP INDEX IF EXISTS idx_inference_metrics_model_ts;
            """
        )
        connection.execute(old_table_sql)
        connection.execute(
            """
            INSERT INTO inference_metrics_old_format
            SELECT * FROM inference_metrics
            """
        )
        connection.execute("DROP TABLE inference_metrics")
        connection.execute(
            """
            ALTER TABLE inference_metrics_old_format
            RENAME TO inference_metrics
            """
        )
        connection.execute(
            """
            INSERT INTO inference_metrics (
              id, run_id, article_id, ts, model, route_name, mode, total_ms,
              schema_valid, fallback_triggered, status
            )
            VALUES (
              'legacy-metric', 'legacy-run', 'legacy-article', '2026-07-27',
              'legacy-model', 'source_audit', 'source_audit', 10, 1, 0,
              'success'
            )
            """
        )

    init_database()

    with sqlite3.connect(database_path) as connection:
        migrated_sql = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'inference_metrics'
            """
        ).fetchone()[0]
        legacy = connection.execute(
            """
            SELECT status, route_name
            FROM inference_metrics
            WHERE id = 'legacy-metric'
            """
        ).fetchone()
        indexes = {
            row[0]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'index' AND tbl_name = 'inference_metrics'
                """
            ).fetchall()
        }
    assert "'schema_error'" in migrated_sql
    assert legacy == ("success", "source_audit")
    assert {
        "idx_inference_metrics_run_id",
        "idx_inference_metrics_article_id",
        "idx_inference_metrics_model_ts",
    }.issubset(indexes)

    record_inference_metric(
        {
            "id": "schema-error-metric",
            "run_id": "schema-run",
            "article_id": "source_audit_batch_0",
            "model": "audit-model",
            "mode": "source_audit",
            "total_ms": 20,
            "status": "schema_error",
        }
    )
    with sqlite3.connect(database_path) as connection:
        status = connection.execute(
            """
            SELECT status
            FROM inference_metrics
            WHERE id = 'schema-error-metric'
            """
        ).fetchone()[0]
    assert status == "schema_error"
