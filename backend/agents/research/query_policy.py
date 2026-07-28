"""Query policy and mutation rules for adaptive per-source search."""

from __future__ import annotations

from typing import List

from backend.agents.research.observations import ProductionSourceObservation


def narrow_query(original_query: str, add_terms: List[str]) -> str:
    """Narrow a search query by appending specific filter terms."""
    if not add_terms:
        return original_query
    append_str = " " + " ".join(add_terms)
    return (original_query + append_str).strip()


def broaden_query(original_query: str, remove_terms: List[str]) -> str:
    """Broaden a search query by removing specified restrictive terms."""
    words = original_query.split()
    filtered = [w for w in words if w.lower() not in [t.lower() for t in remove_terms]]
    return " ".join(filtered) if filtered else original_query


def diversify_query(original_query: str, angle: str) -> str:
    """Diversify query by appending a distinct thematic angle."""
    if not angle:
        return original_query
    return f"{original_query} {angle}".strip()


def should_continue_probing(round_number: int, result_count: int, relevance: float, max_rounds: int = 3) -> bool:
    """Determine if another probe round should be executed."""
    if round_number >= max_rounds:
        return False
    # If high quality and sufficient count, stop probing
    if result_count >= 5 and relevance >= 0.7:
        return False
    return True


def production_stop_reason(
    observation: ProductionSourceObservation,
    *,
    round_number: int,
    max_rounds: int,
    model_calls_used: int,
    max_model_calls: int,
    elapsed_ms: int,
    max_elapsed_ms: int,
) -> str | None:
    """Return an explicit terminal reason or None when evidence supports revision."""
    if observation.timed_out:
        return "source_timeout"
    if observation.error:
        return "source_error"
    if elapsed_ms >= max_elapsed_ms:
        return "time_budget_exhausted"
    sufficient_yield = (
        observation.result_count >= 5
        and observation.unique_urls >= 4
        and observation.cluster_count >= 3
    )
    sufficient_quality = observation.topic_relevance >= 0.65
    sufficient_coverage = (
        float(observation.entity_coverage.get("ratio", 1.0)) >= 0.5
        and float(observation.facet_coverage.get("ratio", 1.0)) >= 0.34
        and float(observation.regional_fit.get("ratio", 1.0)) >= 0.5
    )
    if sufficient_yield and sufficient_quality and sufficient_coverage:
        return "sufficient_evidence"
    if round_number >= max_rounds:
        return "query_budget_exhausted"
    if model_calls_used >= max_model_calls:
        return "model_budget_exhausted"
    return None
