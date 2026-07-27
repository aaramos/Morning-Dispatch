"""Unit tests for strategy champion/challenger experiment promotion."""

from __future__ import annotations

from backend.agents.research.experiments import StrategyExperimentManager
from backend.agents.research.types import SearchStrategyVersion


def test_champion_challenger_promotion():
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

    # Low score difference -> no promotion
    promoted, _ = mgr.evaluate_challenger_promotion("top_exp", 0.70, 0.72)
    assert promoted is False

    # High score difference -> promotion
    promoted, new_champ = mgr.evaluate_challenger_promotion("top_exp", 0.70, 0.85)
    assert promoted is True
    assert new_champ.version_id == "top_exp_v2"
    assert mgr.get_champion("top_exp").version_id == "top_exp_v2"
