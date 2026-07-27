"""Tool interface for adaptive per-source search controller."""

from __future__ import annotations

import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from backend.agents.research.observations import observe_source_results
from backend.agents.research.types import QueryAttempt, SourceObservation
from backend.app.db.research import record_query_attempt


async def probe_source_tool(
    session_id: str,
    source: str,
    query: str,
    intent: str,
    adapter_func: Callable[[str, str], Awaitable[List[Dict[str, Any]]]],
    parent_attempt_id: Optional[str] = None,
    mutation_type: Optional[str] = None,
) -> tuple[SourceObservation, QueryAttempt]:
    """Execute a single query probe against a source adapter and log query attempt lineage."""
    start_t = time.perf_counter()
    candidates = await adapter_func(source, query)
    elapsed_ms = int((time.perf_counter() - start_t) * 1000)

    obs = observe_source_results(source, candidates, elapsed_ms)

    from backend.app.db.core import new_id
    att_id = new_id()
    attempt = QueryAttempt(
        attempt_id=att_id,
        session_id=session_id,
        source=source,
        query=query,
        intent=intent,
        parent_attempt_id=parent_attempt_id if parent_attempt_id else None,
        mutation_type=mutation_type,
        expected_gain=0.5,
        measured_count=obs.result_count,
        stop_reason=None if obs.result_count >= 3 else "sparse_results",
        included_count=0,
    )
    record_query_attempt(attempt)

    return obs, attempt
