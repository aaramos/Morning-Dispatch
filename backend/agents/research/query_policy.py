"""Query policy and mutation rules for adaptive per-source search."""

from __future__ import annotations

import re
from typing import List

from backend.agents.research.observations import ProductionSourceObservation

_MARKET_TICKER_RE = re.compile(r"^(?:[A-Z]{1,5}|[0-9]{3,6}[A-Z]?)(?:\.[A-Z]{1,4})?$")
HACKER_NEWS_MIN_QUERY_TERMS = 2
HACKER_NEWS_MAX_QUERY_TERMS = 6
_HACKER_NEWS_QUERY_TERM_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.IGNORECASE)


def hacker_news_query_terms(value: str) -> List[str]:
    return _HACKER_NEWS_QUERY_TERM_RE.findall(str(value or "").strip())


def hacker_news_query_is_valid(value: str) -> bool:
    term_count = len(hacker_news_query_terms(value))
    return HACKER_NEWS_MIN_QUERY_TERMS <= term_count <= HACKER_NEWS_MAX_QUERY_TERMS


def market_tickers_from_query(
    value: str,
    *,
    allowed_tickers: List[str] | None = None,
) -> List[str]:
    """Parse a ticker-only query without resolving prose into new symbols."""
    allowed = (
        {
            str(ticker).strip().lstrip("$").upper()
            for ticker in allowed_tickers
            if str(ticker).strip()
        }
        if allowed_tickers is not None
        else None
    )
    tickers: List[str] = []
    seen: set[str] = set()
    for raw_token in re.split(r"[\s,|]+", str(value or "").strip()):
        if not raw_token or raw_token.upper() == "OR":
            continue
        ticker = raw_token.lstrip("$").upper()
        if (
            not _MARKET_TICKER_RE.fullmatch(ticker)
            or ticker.isdigit()
            or (allowed is not None and ticker not in allowed)
        ):
            raise ValueError(
                "Markets query revisions must contain approved tickers only."
            )
        if ticker not in seen:
            tickers.append(ticker)
            seen.add(ticker)
    if not tickers:
        raise ValueError(
            "Markets query revisions must retain at least one approved ticker."
        )
    return tickers


def canonical_market_ticker_query(
    value: str,
    *,
    allowed_tickers: List[str] | None = None,
) -> str:
    """Return the canonical persisted form of a validated ticker-only query."""
    return ", ".join(market_tickers_from_query(value, allowed_tickers=allowed_tickers))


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


def should_continue_probing(
    round_number: int, result_count: int, relevance: float, max_rounds: int = 3
) -> bool:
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
