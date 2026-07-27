"""Unit tests for strategy champion/challenger experiment promotion."""

from __future__ import annotations

import pytest
from backend.agents.research.experiments import StrategyExperimentManager
from backend.agents.research.types import BriefEvaluation, SearchStrategyVersion
from backend.app.db.database import init_database
from backend.app.db.topics import upsert_topic_profile


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_experiments.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_champion_challenger_requires_three_evaluations_for_promotion():
    upsert_topic_profile({"topic_id": "top_exp", "statement": "Test topic"})

    mgr = StrategyExperimentManager()
    champ = SearchStrategyVersion(
        version_id="top_exp_v1",
        topic_id="top_exp",
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={},
        is_active=True,
    )
    challenger = SearchStrategyVersion(
        version_id="top_exp_v2",
        topic_id="top_exp",
        version_number=2,
        created_at="2026-07-27T12:10:00Z",
        profile_snapshot={},
        is_active=False,
    )

    mgr.register_champion("top_exp", champ)
    mgr.register_challenger("top_exp", challenger)

    # 1 or 2 evaluations -> no promotion yet
    e1 = BriefEvaluation(evaluation_id="e1", exploration_id="exp_1", objective_coverage=0.9, evidence_quality=0.9, source_diversity=0.8, duplication_score=0.95)
    e2 = BriefEvaluation(evaluation_id="e2", exploration_id="exp_2", objective_coverage=0.9, evidence_quality=0.9, source_diversity=0.8, duplication_score=0.95)
    mgr.record_challenger_evaluation("top_exp", e1)
    mgr.record_challenger_evaluation("top_exp", e2)

    promoted, _ = mgr.evaluate_challenger_promotion("top_exp", champion_avg_score=0.70, min_evaluations=3)
    assert promoted is False

    # 3rd high evaluation -> promotion triggered and reversible champion saved
    e3 = BriefEvaluation(evaluation_id="e3", exploration_id="exp_3", objective_coverage=0.9, evidence_quality=0.9, source_diversity=0.8, duplication_score=0.95)
    mgr.record_challenger_evaluation("top_exp", e3)

    promoted, new_champ = mgr.evaluate_challenger_promotion("top_exp", champion_avg_score=0.70, min_evaluations=3)
    assert promoted is True
    assert new_champ.version_id == "top_exp_v2"
    assert mgr.get_champion("top_exp").version_id == "top_exp_v2"
