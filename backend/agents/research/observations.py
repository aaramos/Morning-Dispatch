"""Observation module for inspecting per-source probe results."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from backend.agents.research.types import SourceObservation


def observe_source_results(
    source: str,
    candidates: List[Dict[str, Any]],
    elapsed_time_ms: int,
) -> SourceObservation:
    """Analyze raw source probe candidates and return structured metrics."""
    result_count = len(candidates)
    if result_count == 0:
        return SourceObservation(
            source=source,
            result_count=0,
            in_window_count=0,
            unique_urls=0,
            topic_relevance=0.0,
            duplicate_rate=0.0,
            elapsed_time_ms=elapsed_time_ms,
        )

    urls: Set[str] = set()
    scores: List[float] = []
    duplicate_count = 0

    for cand in candidates:
        url = cand.get("url") or cand.get("link") or ""
        if url:
            if url in urls:
                duplicate_count += 1
            else:
                urls.add(url)
        score = float(cand.get("score") or cand.get("relevance_score") or 0.5)
        scores.append(score)

    avg_relevance = sum(scores) / len(scores) if scores else 0.0
    duplicate_rate = duplicate_count / result_count if result_count > 0 else 0.0

    return SourceObservation(
        source=source,
        result_count=result_count,
        in_window_count=result_count,
        unique_urls=len(urls),
        topic_relevance=avg_relevance,
        duplicate_rate=duplicate_rate,
        elapsed_time_ms=elapsed_time_ms,
    )
