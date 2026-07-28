"""Unit tests for brief evaluation engine."""

from __future__ import annotations

import pytest
from backend.agents.research.evaluator import evaluate_completed_brief
from backend.app.db.database import init_database


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_evaluator.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


def test_evaluate_completed_brief():
    from backend.app.db.topics import upsert_topic_profile
    from backend.app.db.explorations import create_exploration

    topic = upsert_topic_profile({"topic_id": "top_eval_1", "statement": "Test topic"})
    exp = create_exploration(topic_id=topic["topic_id"], mode="show_now", source_selection={"web_search": True})

    items = [
        {"url": "http://site1.com", "source_name": "Web", "score": 0.9},
        {"url": "http://site2.com", "source_name": "News", "score": 0.8},
        {"url": "http://site3.com", "source_name": "Reddit", "score": 0.7},
    ]

    eval_res = evaluate_completed_brief(exp["exploration_id"], items, user_rating=5, feedback_reason="good_depth")
    assert eval_res.exploration_id == exp["exploration_id"]
    assert eval_res.evidence_quality == 0.8
    assert eval_res.source_diversity == pytest.approx(3 / 4.0)
    assert eval_res.duplication_score == 1.0
    assert eval_res.user_rating == 5


def test_duplication_score_is_measured_from_items():
    from backend.app.db.topics import upsert_topic_profile
    from backend.app.db.explorations import create_exploration

    topic = upsert_topic_profile({"topic_id": "top_eval_2", "statement": "Test duplicates"})
    exp = create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
    )
    items = [
        {"url": "https://example.com/a", "title": "Same story", "score": 0.8},
        {"url": "https://example.com/a", "title": "Same story syndicated", "score": 0.8},
        {"url": "https://example.com/b", "title": "Different story", "score": 0.8},
    ]

    evaluation = evaluate_completed_brief(exp["exploration_id"], items)

    assert evaluation.duplication_score == pytest.approx(0.67)


def test_unmeasured_dimensions_are_not_reported_as_perfect_or_monetary_cost():
    from backend.app.db.topics import upsert_topic_profile
    from backend.app.db.explorations import create_exploration

    topic = upsert_topic_profile(
        {"topic_id": "top_eval_unmeasured", "statement": "Unmeasured dimensions"}
    )
    exp = create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
    )

    evaluation = evaluate_completed_brief(
        exp["exploration_id"],
        [{"url": "https://example.com/a", "title": "Story", "score": 0.8}],
        context={"model_call_count": 7},
    )

    assert evaluation.novelty_score == 0.0
    assert evaluation.unsupported_claim_rate == 0.0
    assert evaluation.model_cost == 0.0
    assert evaluation.metrics["model_call_count"] == 7
    assert evaluation.metrics["measured_dimensions"] == {
        "novelty": False,
        "unsupported_claim_rate": False,
        "model_cost": False,
    }


def test_explicit_quality_dimensions_are_marked_as_measured():
    from backend.app.db.topics import upsert_topic_profile
    from backend.app.db.explorations import create_exploration

    topic = upsert_topic_profile(
        {"topic_id": "top_eval_measured", "statement": "Measured dimensions"}
    )
    exp = create_exploration(
        topic_id=topic["topic_id"],
        mode="show_now",
        source_selection={"web_search": True},
    )

    evaluation = evaluate_completed_brief(
        exp["exploration_id"],
        [
            {
                "url": "https://example.com/a",
                "title": "Story",
                "score": 0.8,
                "novelty_score": 0.75,
                "claim_count": 4,
                "unsupported_claims": 1,
            }
        ],
        context={"model_cost_usd": 0.0125, "model_call_count": 3},
    )

    assert evaluation.novelty_score == 0.75
    assert evaluation.unsupported_claim_rate == 0.25
    assert evaluation.model_cost == 0.0125
    assert evaluation.metrics["measured_dimensions"] == {
        "novelty": True,
        "unsupported_claim_rate": True,
        "model_cost": True,
    }
