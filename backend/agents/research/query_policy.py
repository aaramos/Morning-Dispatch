"""Query policy and mutation rules for adaptive per-source search."""

from __future__ import annotations

from typing import List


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
