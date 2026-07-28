"""Adaptive per-source search driven by observed results and the planner model."""

from __future__ import annotations

import json
import logging
import asyncio
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Awaitable, Callable, Dict, Generic, List, Optional, TypeVar

from backend.agents.research.observations import (
    ProductionSourceObservation,
    observe_production_source_results,
)
from backend.agents.research.query_policy import (
    canonical_market_ticker_query,
    hacker_news_query_is_valid,
    hacker_news_query_terms,
    market_tickers_from_query,
    production_stop_reason,
    should_continue_probing,
)
from backend.agents.research.search_tools import probe_source_tool
from backend.agents.research.types import QueryAttempt, SourceObservation
from backend.app.db.core import new_id
from backend.app.db.research import (
    list_query_attempt_records,
    mark_query_attempt_adopted,
    record_query_attempt,
)

logger = logging.getLogger(__name__)

QueryRevisionCall = Callable[
    [str, str, SourceObservation],
    Awaitable[Dict[str, Any]],
]
CandidateT = TypeVar("CandidateT")


@dataclass
class ProductionQueryExecution(Generic[CandidateT]):
    candidates: list[CandidateT] = field(default_factory=list)
    observation_records: list[dict[str, Any]] = field(default_factory=list)
    elapsed_time_ms: int = 0
    error: str | None = None
    timed_out: bool = False


@dataclass
class ProductionAdaptiveSearchResult(Generic[CandidateT]):
    candidates: list[CandidateT]
    candidate_attempt_ids: list[str]
    observations: list[ProductionSourceObservation]
    attempts: list[QueryAttempt]
    final_query: str
    final_attempt_id: str | None
    stop_reason: str
    model_calls_used: int
    elapsed_time_ms: int


ProductionQueryCall = Callable[
    [str],
    Awaitable[ProductionQueryExecution[CandidateT]],
]

_QUERY_REVISION_SYSTEM = """You revise one source-specific research query from measured search results.
Return JSON only:
{"query":"revised query","mutation_type":"broaden|narrow|diversify","reason":"short evidence-based reason"}
Do not change explicit entities, exclusions, recency, source permissions, or must-have terms.
Do not return the same query.
For Hacker News, the source is Algolia keyword search over story titles and text.
Use 2-6 salient search terms. When zero stories are returned, broaden by removing
specificity; never append explanatory prose or meta words."""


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


async def _model_production_query_revision(
    source: str,
    query: str,
    observation: ProductionSourceObservation,
    *,
    required_terms: list[str],
    forbidden_terms: list[str],
    allowed_market_tickers: list[str] | None = None,
) -> Dict[str, Any]:
    from backend.app.services.model_routing import client_for_agent

    resolution = client_for_agent("refinement")
    if resolution.client is None:
        raise RuntimeError("model_unavailable")
    _, parsed = await resolution.client.complete_json_with_metrics(
        system=_QUERY_REVISION_SYSTEM,
        prompt=json.dumps(
            {
                "source": source,
                "current_query": query,
                "observation": observation.to_dict(),
                "immutable_constraints": {
                    "required_terms": required_terms,
                    "forbidden_terms": forbidden_terms,
                    "allowed_market_tickers": allowed_market_tickers or [],
                },
                "market_query_contract": (
                    "Return a comma-separated non-empty subset of "
                    "allowed_market_tickers only. Never return company names, prose, "
                    "or an unlisted ticker."
                    if source == "markets"
                    else None
                ),
                "source_query_contract": (
                    "Hacker News Algolia keyword search: return 2-6 salient terms. "
                    "For zero results, mutation_type must be broaden and the revised "
                    "query must contain fewer terms."
                    if source == "hacker_news"
                    else None
                ),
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
    minimum_year: int | None = None,
    source: str | None = None,
    allowed_market_tickers: List[str] | None = None,
    observed_result_count: int | None = None,
) -> tuple[str, str]:
    query = str(payload.get("query") or "").strip()
    mutation_type = str(payload.get("mutation_type") or "").strip().lower()
    if mutation_type not in {"broaden", "narrow", "diversify"}:
        raise ValueError("Query revision returned an invalid mutation_type.")
    if source == "markets":
        current_tickers = market_tickers_from_query(
            current_query,
            allowed_tickers=allowed_market_tickers,
        )
        revised_tickers = market_tickers_from_query(
            query,
            allowed_tickers=allowed_market_tickers,
        )
        current_set = set(current_tickers)
        revised_set = set(revised_tickers)
        if revised_set == current_set:
            raise ValueError("Markets query revision did not change the ticker set.")
        if mutation_type == "narrow" and not revised_set < current_set:
            raise ValueError(
                "Markets narrow revision must remove only approved tickers."
            )
        if mutation_type == "broaden" and not current_set < revised_set:
            raise ValueError("Markets broaden revision must add only approved tickers.")
        if mutation_type == "diversify" and (
            revised_set < current_set or current_set < revised_set
        ):
            raise ValueError(
                "Markets diversify revision must exchange approved tickers."
            )
        return (
            canonical_market_ticker_query(
                query,
                allowed_tickers=allowed_market_tickers,
            ),
            mutation_type,
        )
    if source == "hacker_news":
        if not hacker_news_query_is_valid(query):
            raise ValueError("Hacker News queries must contain 2-6 salient terms.")
        if observed_result_count == 0:
            if mutation_type != "broaden":
                raise ValueError("A zero-result Hacker News query must be broadened.")
            if len(hacker_news_query_terms(query)) >= len(
                hacker_news_query_terms(current_query)
            ):
                raise ValueError(
                    "A zero-result Hacker News query must materially reduce "
                    "specificity."
                )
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
    if len(query) > 500:
        raise ValueError("Query revision exceeded the query length limit.")
    if minimum_year is not None:
        import re

        years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", query)]
        if any(year < minimum_year for year in years):
            raise ValueError("Query revision violated the active recency window.")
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
                observed_result_count=observation.result_count,
            )
        except Exception:
            logger.exception(
                "Could not produce a safe adaptive query revision for %s", source
            )
            attempt.stop_reason = "query_revision_blocked"
            break

    return observations, attempts


def _production_observation_from_attempt(
    source: str,
    attempt: Dict[str, Any],
) -> ProductionSourceObservation | None:
    raw = attempt.get("observation")
    if not isinstance(raw, dict):
        return None
    return ProductionSourceObservation(
        source=source,
        result_count=max(0, int(raw.get("result_count") or 0)),
        in_window_count=max(0, int(raw.get("in_window_count") or 0)),
        unique_urls=max(0, int(raw.get("unique_urls") or 0)),
        cluster_count=max(0, int(raw.get("cluster_count") or 0)),
        topic_relevance=max(0.0, float(raw.get("topic_relevance") or 0.0)),
        duplicate_rate=max(0.0, float(raw.get("duplicate_rate") or 0.0)),
        authority_mix=dict(raw.get("authority_mix") or {}),
        entity_coverage=dict(raw.get("entity_coverage") or {}),
        facet_coverage=dict(raw.get("facet_coverage") or {}),
        regional_fit=dict(raw.get("regional_fit") or {}),
        elapsed_time_ms=max(0, int(raw.get("elapsed_time_ms") or 0)),
        error=(str(raw["error"]) if raw.get("error") else None),
        timed_out=bool(raw.get("timed_out")),
        budget_consumption={
            str(key): max(0, int(value))
            for key, value in dict(raw.get("budget_consumption") or {}).items()
        },
    )


async def _request_production_query_revision(
    *,
    source: str,
    current_query: str,
    observation: ProductionSourceObservation,
    required_terms: list[str],
    forbidden_terms: list[str],
    minimum_year: int | None,
    allowed_market_tickers: list[str] | None,
    query_revision_call: QueryRevisionCall | None,
    timeout_seconds: float,
) -> tuple[str, str]:
    if query_revision_call is None:
        revision_call = _model_production_query_revision(
            source,
            current_query,
            observation,
            required_terms=required_terms,
            forbidden_terms=forbidden_terms,
            allowed_market_tickers=allowed_market_tickers,
        )
    else:
        revision_call = query_revision_call(
            source,
            current_query,
            observation,  # type: ignore[arg-type]
        )
    revision = await asyncio.wait_for(
        revision_call,
        timeout=max(0.001, timeout_seconds),
    )
    return _validated_revision(
        revision,
        current_query=current_query,
        required_terms=required_terms,
        forbidden_terms=forbidden_terms,
        minimum_year=minimum_year,
        source=source,
        allowed_market_tickers=allowed_market_tickers,
        observed_result_count=observation.result_count,
    )


async def run_production_adaptive_source_search(
    *,
    session_id: str,
    source: str,
    initial_query: str,
    execute_query: ProductionQueryCall[CandidateT],
    required_terms: list[str] | None = None,
    forbidden_terms: list[str] | None = None,
    expected_entities: list[str] | None = None,
    expected_facets: list[str] | None = None,
    expected_regions: list[str] | None = None,
    max_rounds: int = 3,
    max_model_calls: int = 2,
    max_elapsed_ms: int = 30_000,
    minimum_year: int | None = None,
    query_revision_call: QueryRevisionCall | None = None,
    allowed_market_tickers: list[str] | None = None,
) -> ProductionAdaptiveSearchResult[CandidateT]:
    """Run bounded adaptive probes against one real production source adapter."""
    required_terms = _clean_constraints(required_terms)
    forbidden_terms = _clean_constraints(forbidden_terms)
    max_rounds = max(1, min(int(max_rounds), 5))
    max_model_calls = max(0, min(int(max_model_calls), max_rounds - 1))
    max_elapsed_ms = max(100, int(max_elapsed_ms))
    current_query = initial_query.strip()[:500]
    if source == "markets":
        allowed_market_tickers = _clean_constraints(allowed_market_tickers)
        current_query = canonical_market_ticker_query(
            current_query,
            allowed_tickers=allowed_market_tickers,
        )
    if not current_query:
        raise ValueError("An initial production source query is required.")

    started_at = perf_counter()
    observations: list[ProductionSourceObservation] = []
    attempts: list[QueryAttempt] = []
    all_candidates: list[CandidateT] = []
    candidate_attempt_ids: list[str] = []
    parent_attempt_id: str | None = None
    final_attempt_id: str | None = None
    final_query = current_query
    mutation_type: str | None = None
    model_calls_used = 0
    terminal_reason = "query_budget_exhausted"
    seen_query_keys = {current_query.casefold()}
    prior_attempts = [
        attempt
        for attempt in list_query_attempt_records(session_id)
        if attempt.get("source") == source
        and isinstance(attempt.get("query"), str)
        and str(attempt.get("query")).strip()
    ]
    if prior_attempts:
        last_attempt = prior_attempts[-1]
        prior_observation = _production_observation_from_attempt(
            source,
            last_attempt,
        )
        prior_queries = {
            str(attempt["query"]).strip().casefold() for attempt in prior_attempts
        }
        seen_query_keys.update(prior_queries)
        parent_attempt_id = str(last_attempt.get("attempt_id") or "") or None
        current_query = str(last_attempt["query"]).strip()
        final_query = current_query
        resume_failure: str | None = None
        if prior_observation is None:
            resume_failure = "query_revision_blocked"
        elif prior_observation.timed_out:
            resume_failure = "source_timeout"
        elif prior_observation.error:
            resume_failure = "source_error"
        elif max_model_calls < 1:
            resume_failure = "model_budget_exhausted"
        else:
            model_calls_used += 1
            try:
                elapsed_ms = round((perf_counter() - started_at) * 1000)
                current_query, mutation_type = await _request_production_query_revision(
                    source=source,
                    current_query=current_query,
                    observation=prior_observation,
                    required_terms=required_terms,
                    forbidden_terms=forbidden_terms,
                    minimum_year=minimum_year,
                    allowed_market_tickers=allowed_market_tickers,
                    query_revision_call=query_revision_call,
                    timeout_seconds=(max_elapsed_ms - elapsed_ms) / 1000,
                )
                if current_query.casefold() in prior_queries:
                    raise ValueError("Source recovery repeated an earlier query.")
                seen_query_keys.add(current_query.casefold())
            except TimeoutError:
                resume_failure = "time_budget_exhausted"
            except RuntimeError as exc:
                resume_failure = (
                    "model_unavailable"
                    if "unavailable" in str(exc).casefold()
                    else "query_revision_blocked"
                )
            except Exception:
                logger.exception(
                    "Could not produce a new recovery query for %s",
                    source,
                )
                resume_failure = "constraint_preservation_blocked"
        if resume_failure is not None:
            return ProductionAdaptiveSearchResult(
                candidates=[],
                candidate_attempt_ids=[],
                observations=[],
                attempts=[],
                final_query=final_query,
                final_attempt_id=None,
                stop_reason=resume_failure,
                model_calls_used=model_calls_used,
                elapsed_time_ms=round((perf_counter() - started_at) * 1000),
            )

    for round_number in range(1, max_rounds + 1):
        elapsed_ms = round((perf_counter() - started_at) * 1000)
        remaining_seconds = max(0.001, (max_elapsed_ms - elapsed_ms) / 1000)
        attempt_id = new_id()
        try:
            execution = await asyncio.wait_for(
                execute_query(current_query),
                timeout=remaining_seconds,
            )
        except TimeoutError:
            execution = ProductionQueryExecution[CandidateT](
                timed_out=True,
                elapsed_time_ms=max(0, max_elapsed_ms - elapsed_ms),
                error="Source query timed out.",
            )
        except Exception as exc:
            execution = ProductionQueryExecution[CandidateT](
                error=_safe_error(exc),
                elapsed_time_ms=round((perf_counter() - started_at) * 1000)
                - elapsed_ms,
            )

        total_elapsed_ms = round((perf_counter() - started_at) * 1000)
        observation = observe_production_source_results(
            source,
            execution.observation_records,
            execution.elapsed_time_ms,
            expected_entities=expected_entities,
            expected_facets=expected_facets,
            expected_regions=expected_regions,
            error=execution.error,
            timed_out=execution.timed_out,
            budget_consumption={
                "query_rounds_used": round_number,
                "query_rounds_limit": max_rounds,
                "model_calls_used": model_calls_used,
                "model_calls_limit": max_model_calls,
                "elapsed_ms": total_elapsed_ms,
                "elapsed_limit_ms": max_elapsed_ms,
            },
        )
        observations.append(observation)
        attempt = QueryAttempt(
            attempt_id=attempt_id,
            session_id=session_id,
            source=source,
            query=current_query,
            intent=f"production_probe_round_{round_number}",
            parent_attempt_id=parent_attempt_id,
            mutation_type=mutation_type,
            expected_gain=max(0.0, 1.0 - observation.topic_relevance),
            measured_count=observation.result_count,
            stop_reason=None,
            included_count=0,
        )
        attempts.append(attempt)
        for candidate in execution.candidates:
            all_candidates.append(candidate)
            candidate_attempt_ids.append(attempt_id)
        if not execution.error and not execution.timed_out:
            final_attempt_id = attempt_id
            final_query = current_query

        reason = production_stop_reason(
            observation,
            round_number=round_number,
            max_rounds=max_rounds,
            model_calls_used=model_calls_used,
            max_model_calls=max_model_calls,
            elapsed_ms=total_elapsed_ms,
            max_elapsed_ms=max_elapsed_ms,
        )
        revised_query: str | None = None
        next_mutation: str | None = None
        if reason is None:
            try:
                model_calls_used += 1
                remaining_revision_seconds = max(
                    0.001,
                    (max_elapsed_ms - total_elapsed_ms) / 1000,
                )
                revised_query, next_mutation = await _request_production_query_revision(
                    source=source,
                    current_query=current_query,
                    observation=observation,
                    required_terms=required_terms,
                    forbidden_terms=forbidden_terms,
                    minimum_year=minimum_year,
                    allowed_market_tickers=allowed_market_tickers,
                    query_revision_call=query_revision_call,
                    timeout_seconds=remaining_revision_seconds,
                )
                if revised_query.casefold() in seen_query_keys:
                    raise ValueError("Adaptive search repeated an earlier query.")
                seen_query_keys.add(revised_query.casefold())
                reason = "revision_requested"
            except TimeoutError:
                reason = "time_budget_exhausted"
            except RuntimeError as exc:
                reason = (
                    "model_unavailable"
                    if "unavailable" in str(exc).casefold()
                    else "query_revision_blocked"
                )
            except Exception:
                logger.exception(
                    "Could not produce a safe production query revision for %s",
                    source,
                )
                reason = "constraint_preservation_blocked"

        attempt.stop_reason = reason
        persisted_budget = {
            **observation.budget_consumption,
            "model_calls_used": model_calls_used,
        }
        record_query_attempt(
            attempt,
            observation=observation.to_dict(),
            budget=persisted_budget,
            error_detail=observation.error,
        )
        parent_attempt_id = attempt_id
        if revised_query is None:
            terminal_reason = reason or "query_budget_exhausted"
            break
        current_query = revised_query
        mutation_type = next_mutation

    if final_attempt_id is not None:
        mark_query_attempt_adopted(final_attempt_id)
    return ProductionAdaptiveSearchResult(
        candidates=all_candidates,
        candidate_attempt_ids=candidate_attempt_ids,
        observations=observations,
        attempts=attempts,
        final_query=final_query,
        final_attempt_id=final_attempt_id,
        stop_reason=terminal_reason,
        model_calls_used=model_calls_used,
        elapsed_time_ms=round((perf_counter() - started_at) * 1000),
    )


def _clean_constraints(values: list[str] | None) -> list[str]:
    return list(
        dict.fromkeys(
            str(value).strip() for value in (values or []) if str(value).strip()
        )
    )


def _safe_error(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    for marker in ("api_key=", "apikey=", "token=", "access_token="):
        start = text.casefold().find(marker)
        if start >= 0:
            end = text.find(" ", start)
            end = len(text) if end < 0 else end
            text = text[: start + len(marker)] + "[redacted]" + text[end:]
    return text[:240]
