"""Adaptive per-source search driven by observed results and the planner model."""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from backend.agents.research.query_policy import should_continue_probing
from backend.agents.research.search_tools import probe_source_tool
from backend.agents.research.types import QueryAttempt, SourceObservation

logger = logging.getLogger(__name__)

QueryRevisionCall = Callable[
    [str, str, SourceObservation],
    Awaitable[Dict[str, Any]],
]

_QUERY_REVISION_SYSTEM = """You revise one source-specific research query from measured search results.
Return JSON only:
{"query":"revised query","mutation_type":"broaden|narrow|diversify","reason":"short evidence-based reason"}
Do not change explicit entities, exclusions, recency, source permissions, or must-have terms.
Do not return the same query."""


async def _model_query_revision(
    source: str,
    query: str,
    observation: SourceObservation,
) -> Dict[str, Any]:
    from backend.app.services.model_routing import client_for_agent

    resolution = client_for_agent("refinement")
    if resolution.client is None:
        raise RuntimeError("The refinement model is unavailable for query revision.")
    _, parsed = await resolution.client.complete_json_with_metrics(
        system=_QUERY_REVISION_SYSTEM,
        prompt=json.dumps(
            {
                "source": source,
                "current_query": query,
                "observation": {
                    "result_count": observation.result_count,
                    "in_window_count": observation.in_window_count,
                    "unique_urls": observation.unique_urls,
                    "topic_relevance": observation.topic_relevance,
                    "duplicate_rate": observation.duplicate_rate,
                },
            },
            sort_keys=True,
        ),
        max_tokens=300,
    )
    return parsed


def _validated_revision(
    payload: Dict[str, Any],
    *,
    current_query: str,
    required_terms: List[str],
    forbidden_terms: List[str],
) -> tuple[str, str]:
    query = str(payload.get("query") or "").strip()
    mutation_type = str(payload.get("mutation_type") or "").strip().lower()
    if mutation_type not in {"broaden", "narrow", "diversify"}:
        raise ValueError("Query revision returned an invalid mutation_type.")
    if not query or query.casefold() == current_query.casefold():
        raise ValueError("Query revision did not produce a new query.")
    folded_query = query.casefold()
    if any(
        term.strip() and term.strip().casefold() not in folded_query
        for term in required_terms
    ):
        raise ValueError("Query revision removed a required user term.")
    if any(
        term.strip() and term.strip().casefold() in folded_query
        for term in forbidden_terms
    ):
        raise ValueError("Query revision introduced an excluded user term.")
    return query, mutation_type


async def run_adaptive_source_search(
    session_id: str,
    source: str,
    initial_query: str,
    adapter_func: Callable[[str, str], Awaitable[List[Dict[str, Any]]]],
    max_rounds: int = 3,
    query_revision_call: Optional[QueryRevisionCall] = None,
    required_terms: Optional[List[str]] = None,
    forbidden_terms: Optional[List[str]] = None,
) -> tuple[List[SourceObservation], List[QueryAttempt]]:
    """Probe a source and ask the planner for bounded, evidence-driven revisions."""
    observations: List[SourceObservation] = []
    attempts: List[QueryAttempt] = []
    current_query = initial_query.strip()
    parent_attempt_id: str | None = None
    mutation_type: str | None = None
    revision_call = query_revision_call or _model_query_revision

    for round_num in range(1, max(1, max_rounds) + 1):
        observation, attempt = await probe_source_tool(
            session_id=session_id,
            source=source,
            query=current_query,
            intent=f"probe_round_{round_num}",
            adapter_func=adapter_func,
            parent_attempt_id=parent_attempt_id,
            mutation_type=mutation_type,
        )
        observations.append(observation)
        attempts.append(attempt)
        parent_attempt_id = attempt.attempt_id

        if not should_continue_probing(
            round_num,
            observation.result_count,
            observation.topic_relevance,
            max_rounds,
        ):
            break
        try:
            revision = await revision_call(source, current_query, observation)
            current_query, mutation_type = _validated_revision(
                revision,
                current_query=current_query,
                required_terms=list(required_terms or []),
                forbidden_terms=list(forbidden_terms or []),
            )
        except Exception:
            logger.exception("Could not produce a safe adaptive query revision for %s", source)
            attempt.stop_reason = "query_revision_blocked"
            break

    return observations, attempts
