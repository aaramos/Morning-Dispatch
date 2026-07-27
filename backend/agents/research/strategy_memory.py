"""Strategy memory engine for evidence-backed strategy evolution."""

from __future__ import annotations

from typing import Tuple

from backend.agents.research.policy import apply_strategy_delta
from backend.agents.research.types import (
    ChangeAuthority,
    SearchStrategyVersion,
    StrategyDelta,
    StrategyMutationResult,
)
from backend.app.db.core import connect, new_id, utc_now


def record_strategy_evidence(topic_id: str, signal_type: str, signal_value: str, weight: float = 1.0) -> None:
    """Record an evidence event for a topic strategy."""
    now = utc_now()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO strategy_memory_evidence (evidence_id, topic_id, signal_type, signal_value, weight, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (new_id(), topic_id, signal_type, signal_value, weight, now),
        )
        conn.commit()


def evaluate_memory_evolution(
    current_strategy: SearchStrategyVersion,
    evidence_threshold: int = 3,
) -> Tuple[SearchStrategyVersion, StrategyMutationResult]:
    """Evaluate accumulated evidence events; if threshold is met, propose a bounded strategy delta."""
    topic_id = current_strategy.topic_id
    with connect() as conn:
        rows = conn.execute(
            "SELECT signal_type, signal_value, COUNT(*) as cnt FROM strategy_memory_evidence WHERE topic_id = ? GROUP BY signal_type, signal_value",
            (topic_id,),
        ).fetchall()

    delta = StrategyDelta()
    for row in rows:
        stype = row["signal_type"]
        sval = row["signal_value"]
        cnt = row["cnt"]

        if cnt >= evidence_threshold:
            if stype == "too_repetitive" and sval not in delta.remove_keywords:
                delta.remove_keywords.append(sval)
            elif stype == "off_topic" and sval not in delta.remove_keywords:
                delta.remove_keywords.append(sval)
            elif stype == "useful_angle" and sval not in delta.add_keywords:
                delta.add_keywords.append(sval)

    if delta.add_keywords or delta.remove_keywords or delta.adjust_sources or delta.weight_adjustments:
        delta.reasoning = "Evidence-backed strategy update based on repeated feedback signals."
        return apply_strategy_delta(current_strategy, delta, authority=ChangeAuthority.AGENT)

    return current_strategy, StrategyMutationResult()
