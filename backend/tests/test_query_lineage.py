"""Unit tests for query attempt lineage tracking."""

from __future__ import annotations

import pytest
from backend.agents.research.types import QueryAttempt
from backend.app.db.database import init_database
from backend.app.db.research import record_query_attempt


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_lineage.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_query_attempt_lineage_recording():
    attempt1 = QueryAttempt(
        attempt_id="att_1",
        session_id="s_lineage",
        source="web_search",
        query="rust compiler",
        intent="initial_probe",
        parent_attempt_id=None,
        mutation_type=None,
        measured_count=1,
    )
    record_query_attempt(attempt1)

    attempt2 = QueryAttempt(
        attempt_id="att_2",
        session_id="s_lineage",
        source="web_search",
        query="rust language compiler optimizations",
        intent="broaden_probe",
        parent_attempt_id="att_1",
        mutation_type="broaden",
        measured_count=8,
    )
    record_query_attempt(attempt2)

    # Database records can be checked via query_attempts table
    from backend.app.db.core import connect
    with connect() as conn:
        rows = conn.execute("SELECT * FROM query_attempts WHERE session_id = 's_lineage' ORDER BY created_at ASC").fetchall()

    assert len(rows) == 2
    assert rows[1]["parent_attempt_id"] == "att_1"
    assert rows[1]["mutation_type"] == "broaden"
