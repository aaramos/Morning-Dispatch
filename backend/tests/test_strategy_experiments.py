"""Unit tests for strategy champion/challenger experiment promotion."""

from __future__ import annotations

import pytest
from backend.agents.research.experiments import StrategyExperimentManager
from backend.agents.research.types import BriefEvaluation, SearchStrategyVersion
from backend.app.db.database import init_database
from backend.app.db.research import list_strategy_experiment_results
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
    measured = {
        "experiment_evidence_version": 1,
        "experiment_measured_dimensions": {
            "evidence_quality": True,
            "source_diversity": True,
            "uniqueness_score": True,
            "objective_coverage": True,
        },
    }
    e1 = BriefEvaluation(
        evaluation_id="e1",
        exploration_id="exp_1",
        objective_coverage=0.9,
        evidence_quality=0.9,
        source_diversity=0.8,
        duplication_score=0.95,
        composite_score=0.9,
        metrics=measured,
    )
    e2 = BriefEvaluation(
        evaluation_id="e2",
        exploration_id="exp_2",
        objective_coverage=0.9,
        evidence_quality=0.9,
        source_diversity=0.8,
        duplication_score=0.95,
        composite_score=0.9,
        metrics=measured,
    )
    mgr.record_challenger_evaluation("top_exp", e1, champion_score=0.70)
    mgr.record_challenger_evaluation("top_exp", e2, champion_score=0.70)

    promoted, _ = mgr.evaluate_challenger_promotion("top_exp", champion_avg_score=0.70, min_evaluations=3)
    assert promoted is False

    # 3rd high evaluation -> promotion triggered and reversible champion saved
    e3 = BriefEvaluation(
        evaluation_id="e3",
        exploration_id="exp_3",
        objective_coverage=0.9,
        evidence_quality=0.9,
        source_diversity=0.8,
        duplication_score=0.95,
        composite_score=0.9,
        metrics=measured,
    )
    mgr.record_challenger_evaluation("top_exp", e3, champion_score=0.70)

    promoted, new_champ = mgr.evaluate_challenger_promotion("top_exp", champion_avg_score=0.70, min_evaluations=3)
    assert promoted is True
    assert new_champ.version_id == "top_exp_v2"
    assert mgr.get_champion("top_exp").version_id == "top_exp_v2"


def test_compatibility_evaluation_rejects_unmeasured_or_default_champion_scores():
    upsert_topic_profile({"topic_id": "top_guard", "statement": "Guard topic"})
    mgr = StrategyExperimentManager()
    mgr.register_champion(
        "top_guard",
        SearchStrategyVersion(
            version_id="top_guard_v1",
            topic_id="top_guard",
            version_number=1,
            created_at="2026-07-27T12:00:00Z",
            profile_snapshot={},
            is_active=True,
        ),
    )
    mgr.register_challenger(
        "top_guard",
        SearchStrategyVersion(
            version_id="top_guard_v2",
            topic_id="top_guard",
            version_number=2,
            created_at="2026-07-27T12:10:00Z",
            profile_snapshot={},
            is_active=False,
        ),
    )
    unmeasured = BriefEvaluation(
        evaluation_id="unmeasured",
        exploration_id="unmeasured-exploration",
        objective_coverage=1.0,
        evidence_quality=1.0,
        source_diversity=1.0,
        duplication_score=1.0,
        composite_score=1.0,
    )

    with pytest.raises(TypeError):
        mgr.record_challenger_evaluation("top_guard", unmeasured)
    with pytest.raises(ValueError, match="measured experiment evidence"):
        mgr.record_challenger_evaluation(
            "top_guard",
            unmeasured,
            champion_score=0.7,
        )
    assert list_strategy_experiment_results("top_guard_v2") == []
