"""Production activation tests for Agentic 0.2 strategy learning."""

from __future__ import annotations

from typing import Any

import pytest

from backend.agents.research.evaluator import evaluate_completed_brief
from backend.agents.research.experiments import StrategyExperimentManager
from backend.agents.research.types import SearchStrategyVersion
from backend.app.db.core import connect
from backend.app.db.database import init_database
from backend.app.db.explorations import create_exploration
from backend.app.db.research import (
    get_active_strategy_experiment,
    get_active_strategy_version,
    list_brief_feedback,
    save_strategy_version,
)
from backend.app.db.topics import upsert_topic_profile
from backend.app.services.strategy_learning import (
    apply_active_strategy_overlay,
    create_challenger_from_evidence,
    record_brief_feedback,
    rollback_strategy,
    run_scheduled_strategy_pair,
)


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_strategy_learning.db"
    from backend.app.core.config import Settings

    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr(
        "backend.app.core.config.get_settings",
        lambda: Settings(database_path=db_file, data_dir=tmp_path),
    )
    init_database()
    return db_file


def _version(
    topic_id: str,
    number: int,
    keyword: str,
    *,
    active: bool,
) -> SearchStrategyVersion:
    return SearchStrategyVersion(
        version_id=f"{topic_id}_v{number}",
        topic_id=topic_id,
        version_number=number,
        created_at=f"2026-07-27T12:0{number}:00+00:00",
        profile_snapshot={
            "keywords": [keyword],
            "must_have_terms": ["strategy"],
            "_explicit_user_fields": ["must_have_terms"],
        },
        query_configs={"source_weights": {"web_search": 1.0}},
        is_active=active,
    )


def test_activation_and_exact_rollback_change_the_next_overlay() -> None:
    topic_id = "topic_activation"
    upsert_topic_profile({"topic_id": topic_id, "statement": "Strategy"})
    v1 = _version(topic_id, 1, "champion", active=True)
    v2 = _version(topic_id, 2, "challenger", active=False)
    save_strategy_version(v1)
    save_strategy_version(v2)
    base = {
        "statement": "Strategy",
        "keywords": ["base"],
        "must_have_terms": ["user-required"],
        "_explicit_user_fields": ["must_have_terms"],
    }

    first = apply_active_strategy_overlay(topic_id, base)
    assert first["keywords"] == ["champion"]
    assert first["must_have_terms"] == ["user-required"]

    assert rollback_strategy(topic_id, "missing") is None
    assert get_active_strategy_version(topic_id).version_id == v1.version_id

    activated = rollback_strategy(topic_id, v2.version_id)
    assert activated is not None
    second = apply_active_strategy_overlay(topic_id, base)
    assert second["keywords"] == ["challenger"]
    assert second["_active_strategy_version_id"] == v2.version_id

    rollback_strategy(topic_id, v1.version_id)
    rolled_back = apply_active_strategy_overlay(topic_id, base)
    assert rolled_back["keywords"] == ["champion"]
    assert rolled_back["_active_strategy_version_id"] == v1.version_id


def test_feedback_is_bounded_and_becomes_evidence_for_a_challenger() -> None:
    topic_id = "topic_feedback"
    upsert_topic_profile({"topic_id": topic_id, "statement": "Feedback"})
    champion = _version(topic_id, 1, "repetitive", active=True)
    save_strategy_version(champion)

    for index in range(3):
        exploration = create_exploration(
            topic_id=topic_id,
            mode="show_now",
            source_selection={"web_search": True},
            research_version=2,
        )
        evaluate_completed_brief(
            exploration["exploration_id"],
            [{"title": f"Story {index}", "source_name": "Web", "score": 0.5}],
        )
        result = record_brief_feedback(
            exploration["exploration_id"],
            rating=1,
            reason="too_repetitive",
            target="repetitive",
            note="token=secret-value " + ("x" * 500),
        )
        assert result["evaluation"].user_rating == 1
        saved = list_brief_feedback(exploration["exploration_id"])[0]
        assert "[REDACTED]" in saved["note"]
        assert len(saved["note"]) <= 400

    candidate, applied, rejected = create_challenger_from_evidence(
        topic_id,
        champion.profile_snapshot,
    )
    assert candidate is not None
    assert candidate.is_active is False
    assert "repetitive" not in candidate.profile_snapshot["keywords"]
    assert applied == ["Removed keyword: repetitive"]
    assert rejected == []
    assert get_active_strategy_version(topic_id).version_id == champion.version_id


def test_unmeasured_feedback_cannot_self_activate_an_experiment() -> None:
    topic_id = "topic_unmeasured_feedback"
    profile = {
        "topic_id": topic_id,
        "statement": "Unmeasured feedback",
        "keywords": ["repetitive"],
    }
    upsert_topic_profile(profile)
    save_strategy_version(_version(topic_id, 1, "repetitive", active=True))

    outcomes = []
    for index in range(3):
        exploration = create_exploration(
            topic_id=topic_id,
            mode="show_now",
            source_selection={"web_search": True},
            research_version=2,
        )
        evaluate_completed_brief(
            exploration["exploration_id"],
            [{"title": f"Unmeasured story {index}", "source_name": "Web"}],
        )
        outcomes.append(
            record_brief_feedback(
                exploration["exploration_id"],
                rating=1,
                reason="too_repetitive",
                target="repetitive",
            )["strategy_learning"]
        )

    assert outcomes == [
        {"status": "not_eligible", "reason": "evaluation_not_measured"},
        {"status": "not_eligible", "reason": "evaluation_not_measured"},
        {"status": "not_eligible", "reason": "evaluation_not_measured"},
    ]
    assert get_active_strategy_experiment(topic_id) is None


def test_strategy_versions_are_immutable() -> None:
    topic_id = "topic_immutable"
    upsert_topic_profile({"topic_id": topic_id, "statement": "Immutable"})
    original = _version(topic_id, 1, "original", active=True)
    save_strategy_version(original)
    changed = _version(topic_id, 1, "changed", active=True)

    with pytest.raises(ValueError, match="immutable"):
        save_strategy_version(changed)


@pytest.mark.anyio
async def test_paired_runs_promote_and_affect_the_following_run() -> None:
    topic_id = "topic_pair"
    upsert_topic_profile({"topic_id": topic_id, "statement": "Pair"})
    champion = _version(topic_id, 1, "champion", active=True)
    challenger = _version(topic_id, 2, "challenger", active=False)
    manager = StrategyExperimentManager(min_evaluations=2, min_improvement=0.05)
    manager.register_champion(topic_id, champion)
    manager.register_challenger(topic_id, challenger)
    calls: list[dict[str, Any]] = []

    async def runner(
        received_topic_id: str,
        *,
        profile_override: dict[str, Any],
        execution_kind: str,
        publish_brief: bool,
        **_options: Any,
    ) -> dict[str, Any]:
        calls.append(
            {
                "keywords": list(profile_override["keywords"]),
                "kind": execution_kind,
                "publish": publish_brief,
            }
        )
        exploration = create_exploration(
            topic_id=received_topic_id,
            mode="scheduled",
            source_selection={"web_search": True},
            research_version=2,
            execution_kind=execution_kind,
        )
        score = 0.95 if "challenger" in profile_override["keywords"] else 0.30
        evaluate_completed_brief(
            exploration["exploration_id"],
            [
                {
                    "title": f"{execution_kind} story",
                    "source_name": "Web",
                    "score": score,
                    "novelty_score": score,
                }
            ],
            context={"selected_source_count": 1},
        )
        return {"exploration": exploration}

    for index in range(2):
        result = await run_scheduled_strategy_pair(
            topic_id=topic_id,
            base_profile={"statement": "Pair", "keywords": ["base"]},
            comparison_key=f"scheduled-{index}",
            runner=runner,
            runner_options={"research_version": 2},
        )
        assert result is not None
        assert result["exploration"]["execution_kind"] == "production"

    assert calls[:2] == [
        {"keywords": ["champion"], "kind": "production", "publish": True},
        {"keywords": ["challenger"], "kind": "shadow", "publish": False},
    ]
    assert get_active_strategy_version(topic_id).version_id == challenger.version_id

    calls.clear()
    await run_scheduled_strategy_pair(
        topic_id=topic_id,
        base_profile={"statement": "Pair", "keywords": ["base"]},
        comparison_key="scheduled-after-promotion",
        runner=runner,
        runner_options={"research_version": 2},
    )
    assert calls == [
        {"keywords": ["challenger"], "kind": "production", "publish": True}
    ]

    with connect() as connection:
        pair_count = connection.execute(
            "SELECT COUNT(*) AS count FROM strategy_experiment_pairs"
        ).fetchone()["count"]
    assert pair_count == 2
