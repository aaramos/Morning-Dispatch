"""Adaptive per-source search controller."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, List

from backend.agents.research.query_policy import (
    broaden_query,
    diversify_query,
    narrow_query,
    should_continue_probing,
)
from backend.agents.research.search_tools import probe_source_tool
from backend.agents.research.types import QueryAttempt, SourceObservation

logger = logging.getLogger(__name__)


async def run_adaptive_source_search(
    session_id: str,
    source: str,
    initial_query: str,
    adapter_func: Callable[[str, str], Awaitable[List[Dict[str, Any]]]],
    max_rounds: int = 3,
) -> tuple[List[SourceObservation], List[QueryAttempt]]:
    """Execute up to max_rounds probe iterations for a given source lane."""
    observations: List[SourceObservation] = []
    attempts: List[QueryAttempt] = []

    current_query = initial_query
    parent_attempt_id: str | None = None
    mutation_type: str | None = None

    for round_num in range(1, max_rounds + 1):
        obs, attempt = await probe_source_tool(
            session_id=session_id,
            source=source,
            query=current_query,
            intent=f"probe_round_{round_num}",
            adapter_func=adapter_func,
            parent_attempt_id=parent_attempt_id,
            mutation_type=mutation_type,
        )

        observations.append(obs)
        attempts.append(attempt)
        parent_attempt_id = attempt.attempt_id

        if not should_continue_probing(round_num, obs.result_count, obs.topic_relevance, max_rounds):
            break

        # Adapt query based on observation
        if obs.result_count < 3:
            mutation_type = "broaden"
            current_query = broaden_query(current_query, ["niche", "specific"])
        elif obs.duplicate_rate > 0.4:
            mutation_type = "diversify"
            current_query = diversify_query(current_query, "latest developments")
        elif obs.topic_relevance < 0.4:
            mutation_type = "narrow"
            current_query = narrow_query(current_query, ["analysis"])
        else:
            break

    return observations, attempts
