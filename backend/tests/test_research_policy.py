"""Unit tests for research policy engine."""

from __future__ import annotations

from backend.agents.research.policy import apply_strategy_delta
from backend.agents.research.types import (
    ChangeAuthority,
    SearchStrategyVersion,
    StrategyDelta,
)


def test_agent_cannot_override_hard_user_source_constraint():
    v1 = SearchStrategyVersion(
        version_id="topic1_v1",
        topic_id="topic1",
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={
            "sources": {"web_search": True, "reddit": False},
            "user_hard_sources": {"reddit": False},
        },
        is_active=True,
    )

    delta = StrategyDelta(adjust_sources={"reddit": True})
    new_v, res = apply_strategy_delta(v1, delta, authority=ChangeAuthority.AGENT)

    assert "reddit" in res.rejected_changes[0]
    assert new_v.profile_snapshot["sources"]["reddit"] is False


def test_user_authority_can_override_hard_user_constraint():
    v1 = SearchStrategyVersion(
        version_id="topic1_v1",
        topic_id="topic1",
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={
            "sources": {"web_search": True, "reddit": False},
            "user_hard_sources": {"reddit": False},
        },
        is_active=True,
    )

    delta = StrategyDelta(adjust_sources={"reddit": True})
    new_v, res = apply_strategy_delta(v1, delta, authority=ChangeAuthority.USER)

    assert len(res.rejected_changes) == 0
    assert new_v.profile_snapshot["sources"]["reddit"] is True
    assert new_v.profile_snapshot["user_hard_sources"]["reddit"] is True


def test_agent_can_add_keywords():
    v1 = SearchStrategyVersion(
        version_id="topic1_v1",
        topic_id="topic1",
        version_number=1,
        created_at="2026-07-27T12:00:00Z",
        profile_snapshot={"keywords": ["AI"]},
        is_active=True,
    )

    delta = StrategyDelta(add_keywords=["machine learning"])
    new_v, res = apply_strategy_delta(v1, delta, authority=ChangeAuthority.AGENT)

    assert "machine learning" in new_v.profile_snapshot["keywords"]
    assert new_v.version_number == 2
