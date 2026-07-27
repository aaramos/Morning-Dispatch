"""Unit tests for evidence-backed strategy memory learning."""

from __future__ import annotations

import pytest
from backend.agents.research.strategy_memory import evaluate_memory_evolution, record_strategy_evidence
from backend.agents.research.types import SearchStrategyVersion
from backend.app.db.database import init_database
from backend.app.db.topics import upsert_topic_profile


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_memory.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_single_negative_signal_does_not_mutate_strategy():
    import uuid
    tid = f"top_mem_{uuid.uuid4().hex[:8]}"
    upsert_topic_profile({"topic_id": tid, "statement": "Test topic"})

    strat = SearchStrategyVersion(
        version_id=f"{tid}_v1",
        topic_id=tid,
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={"keywords": ["spam_term"]},
        is_active=True,
    )

    record_strategy_evidence(tid, "too_repetitive", "spam_term")
    new_strat, res = evaluate_memory_evolution(strat, evidence_threshold=3)

    assert len(res.applied_changes) == 0
    assert new_strat.version_number == 1


def test_repeated_evidence_triggers_bounded_mutation():
    import uuid
    tid = f"top_mem_{uuid.uuid4().hex[:8]}"
    upsert_topic_profile({"topic_id": tid, "statement": "Test topic"})

    strat = SearchStrategyVersion(
        version_id=f"{tid}_v1",
        topic_id=tid,
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={"keywords": ["spam_term"]},
        is_active=True,
    )

    for _ in range(3):
        record_strategy_evidence(tid, "too_repetitive", "spam_term")

    new_strat, res = evaluate_memory_evolution(strat, evidence_threshold=3)

    assert len(res.applied_changes) == 1
    assert "spam_term" not in new_strat.profile_snapshot["keywords"]
    assert new_strat.version_number == 2
