"""Adaptive per-source search driven by observed results and the planner model."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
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
    update_query_attempt_budget,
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
    revision_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProductionQueryRevision:
    query: str
    mutation_type: str
    model_calls_used: int
    evidence: dict[str, Any]


class ProductionQueryRevisionFailure(RuntimeError):
    def __init__(
        self,
        terminal_status: str,
        *,
        model_calls_used: int,
        evidence: dict[str, Any],
    ) -> None:
        super().__init__(terminal_status)
        self.terminal_status = terminal_status
        self.model_calls_used = model_calls_used
        self.evidence = evidence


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
specificity. At the two-term floor, use a different two-term semantic substitution
that overlaps the immutable intent terms. Never append explanatory prose or meta
words."""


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
    intent_terms: list[str],
    allowed_market_tickers: list[str] | None = None,
    semantic_repair: dict[str, Any] | None = None,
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
                    "intent_terms": intent_terms,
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
                    "query must contain fewer terms. At the two-term floor, use a "
                    "different two-term semantic substitution that still overlaps "
                    "the immutable intent terms."
                    if source == "hacker_news"
                    else None
                ),
                "semantic_repair": semantic_repair,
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
    intent_terms: List[str] | None = None,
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
        revised_term_keys = {
            _intent_term_key(term) for term in hacker_news_query_terms(query)
        }
        immutable_intent_keys = {
            _intent_term_key(term) for term in (intent_terms or []) if str(term).strip()
        }
        if immutable_intent_keys and not revised_term_keys.intersection(
            immutable_intent_keys
        ):
            raise ValueError(
                "Hacker News query must overlap the immutable research intent."
            )
        if observed_result_count == 0:
            if mutation_type != "broaden":
                raise ValueError("A zero-result Hacker News query must be broadened.")
            current_term_count = len(hacker_news_query_terms(current_query))
            revised_term_count = len(hacker_news_query_terms(query))
            at_term_floor = current_term_count <= 2
            if (at_term_floor and revised_term_count != 2) or (
                not at_term_floor and revised_term_count >= current_term_count
            ):
                raise ValueError(
                    "A zero-result Hacker News query must materially reduce "
                    "specificity or substitute terms at the two-term floor."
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
    intent_terms: list[str],
    minimum_year: int | None,
    allowed_market_tickers: list[str] | None,
    query_revision_call: QueryRevisionCall | None,
    timeout_seconds: float,
    prior_query_hashes: set[str],
    remaining_model_calls: int,
) -> ProductionQueryRevision:
    started_at = perf_counter()
    timeout_seconds = max(0.001, timeout_seconds)

    async def call_model(
        semantic_repair: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        remaining_seconds = max(
            0.001,
            timeout_seconds - (perf_counter() - started_at),
        )
        if query_revision_call is None:
            revision_call = _model_production_query_revision(
                source,
                current_query,
                observation,
                required_terms=required_terms,
                forbidden_terms=forbidden_terms,
                intent_terms=intent_terms,
                allowed_market_tickers=allowed_market_tickers,
                semantic_repair=semantic_repair,
            )
        else:
            revision_call = query_revision_call(
                source,
                current_query,
                observation,  # type: ignore[arg-type]
            )
        return await asyncio.wait_for(
            revision_call,
            timeout=remaining_seconds,
        )

    def validate(revision: dict[str, Any]) -> tuple[str, str]:
        query, mutation_type = _validated_revision(
            revision,
            current_query=current_query,
            required_terms=required_terms,
            forbidden_terms=forbidden_terms,
            minimum_year=minimum_year,
            source=source,
            allowed_market_tickers=allowed_market_tickers,
            observed_result_count=observation.result_count,
            intent_terms=intent_terms,
        )
        if _query_hash(query) in prior_query_hashes:
            raise ValueError("Query revision repeated an earlier query hash.")
        return query, mutation_type

    try:
        revision = await call_model()
    except TimeoutError as exc:
        raise ProductionQueryRevisionFailure(
            "time_budget_exhausted",
            model_calls_used=1,
            evidence=_revision_evidence(
                repair_count=0,
                repair_status="not_requested",
                validation_status="model_timeout",
            ),
        ) from exc
    except RuntimeError as exc:
        status = (
            "model_unavailable"
            if "unavailable" in str(exc).casefold()
            else "query_revision_blocked"
        )
        raise ProductionQueryRevisionFailure(
            status,
            model_calls_used=1,
            evidence=_revision_evidence(
                repair_count=0,
                repair_status="not_requested",
                validation_status="model_error",
            ),
        ) from exc
    except Exception as exc:
        raise ProductionQueryRevisionFailure(
            "query_revision_blocked",
            model_calls_used=1,
            evidence=_revision_evidence(
                repair_count=0,
                repair_status="not_requested",
                validation_status="invalid_model_output",
            ),
        ) from exc

    try:
        query, mutation_type = validate(revision)
    except ValueError as validation_error:
        if remaining_model_calls < 2:
            raise ProductionQueryRevisionFailure(
                "model_budget_exhausted",
                model_calls_used=1,
                evidence=_revision_evidence(
                    repair_count=0,
                    repair_status="not_attempted_model_budget",
                    validation_status="invalid_initial",
                    validation_error=str(validation_error),
                ),
            ) from validation_error
        repair_context = {
            "validation_error": str(validation_error),
            "current_query_sha256": _query_hash(current_query),
            "prior_query_sha256": sorted(prior_query_hashes),
            "observation": observation.to_dict(),
            "instruction": (
                "Return a different Hacker News query with 2-6 salient terms, "
                "mutation_type broaden, and materially fewer terms than the "
                "current query; if the current query already has two terms, "
                "return a different two-term semantic substitution. The revision "
                "must overlap immutable intent terms."
                if source == "hacker_news"
                else "Return a different query that satisfies every source contract."
            ),
        }
        try:
            repaired_revision = await call_model(repair_context)
        except TimeoutError as exc:
            raise ProductionQueryRevisionFailure(
                "time_budget_exhausted",
                model_calls_used=2,
                evidence=_revision_evidence(
                    repair_count=1,
                    repair_status="failed",
                    validation_status="repair_timeout",
                    validation_error=str(validation_error),
                ),
            ) from exc
        except RuntimeError as exc:
            status = (
                "model_unavailable"
                if "unavailable" in str(exc).casefold()
                else "query_revision_blocked"
            )
            raise ProductionQueryRevisionFailure(
                status,
                model_calls_used=2,
                evidence=_revision_evidence(
                    repair_count=1,
                    repair_status="failed",
                    validation_status="repair_model_error",
                    validation_error=str(validation_error),
                ),
            ) from exc
        except Exception as exc:
            raise ProductionQueryRevisionFailure(
                "query_revision_blocked",
                model_calls_used=2,
                evidence=_revision_evidence(
                    repair_count=1,
                    repair_status="failed",
                    validation_status="invalid_repair_output",
                    validation_error=str(validation_error),
                ),
            ) from exc
        try:
            query, mutation_type = validate(repaired_revision)
        except ValueError as repair_error:
            raise ProductionQueryRevisionFailure(
                _validation_failure_status(repair_error),
                model_calls_used=2,
                evidence=_revision_evidence(
                    repair_count=1,
                    repair_status="failed",
                    validation_status="invalid_after_repair",
                    validation_error=str(repair_error),
                ),
            ) from repair_error
        return ProductionQueryRevision(
            query=query,
            mutation_type=mutation_type,
            model_calls_used=2,
            evidence=_revision_evidence(
                repair_count=1,
                repair_status="succeeded",
                validation_status="valid_after_repair",
                validation_error=str(validation_error),
            ),
        )

    return ProductionQueryRevision(
        query=query,
        mutation_type=mutation_type,
        model_calls_used=1,
        evidence=_revision_evidence(
            repair_count=0,
            repair_status="not_required",
            validation_status="valid_initial",
        ),
    )


async def run_production_adaptive_source_search(
    *,
    session_id: str,
    source: str,
    initial_query: str,
    execute_query: ProductionQueryCall[CandidateT],
    required_terms: list[str] | None = None,
    forbidden_terms: list[str] | None = None,
    intent_terms: list[str] | None = None,
    expected_entities: list[str] | None = None,
    expected_facets: list[str] | None = None,
    expected_regions: list[str] | None = None,
    max_rounds: int = 3,
    max_model_calls: int = 2,
    max_elapsed_ms: int = 30_000,
    minimum_year: int | None = None,
    query_revision_call: QueryRevisionCall | None = None,
    allowed_market_tickers: list[str] | None = None,
    fresh_search: bool = False,
) -> ProductionAdaptiveSearchResult[CandidateT]:
    """Run bounded adaptive probes against one real production source adapter.

    When ``fresh_search`` is True the function ignores any prior query-attempt
    records for this session and starts from ``initial_query`` as a brand-new
    search. This is used by source-only retries: those must re-query the starved
    source from scratch rather than resume a prior (possibly capped/starved)
    attempt that would otherwise short-circuit to empty.
    """
    required_terms = _clean_constraints(required_terms)
    forbidden_terms = _clean_constraints(forbidden_terms)
    intent_terms = _clean_constraints(intent_terms)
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
    prior_attempts = (
        []
        if fresh_search
        else [
            attempt
            for attempt in list_query_attempt_records(session_id)
            if attempt.get("source") == source
            and isinstance(attempt.get("query"), str)
            and str(attempt.get("query")).strip()
        ]
    )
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
            try:
                elapsed_ms = round((perf_counter() - started_at) * 1000)
                revision = await _request_production_query_revision(
                    source=source,
                    current_query=current_query,
                    observation=prior_observation,
                    required_terms=required_terms,
                    forbidden_terms=forbidden_terms,
                    intent_terms=intent_terms,
                    minimum_year=minimum_year,
                    allowed_market_tickers=allowed_market_tickers,
                    query_revision_call=query_revision_call,
                    timeout_seconds=(max_elapsed_ms - elapsed_ms) / 1000,
                    prior_query_hashes={
                        _query_hash(str(attempt["query"])) for attempt in prior_attempts
                    },
                    remaining_model_calls=max_model_calls - model_calls_used,
                )
                model_calls_used += revision.model_calls_used
                current_query = revision.query
                mutation_type = revision.mutation_type
                seen_query_keys.add(current_query.casefold())
                update_query_attempt_budget(
                    str(last_attempt["attempt_id"]),
                    revision.evidence,
                )
            except ProductionQueryRevisionFailure as exc:
                model_calls_used += exc.model_calls_used
                resume_failure = exc.terminal_status
                update_query_attempt_budget(
                    str(last_attempt["attempt_id"]),
                    exc.evidence,
                )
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
        revision_evidence = _revision_evidence(
            repair_count=0,
            repair_status="not_requested",
            validation_status="not_requested",
        )
        if reason is None:
            try:
                remaining_revision_seconds = max(
                    0.001,
                    (max_elapsed_ms - total_elapsed_ms) / 1000,
                )
                revision = await _request_production_query_revision(
                    source=source,
                    current_query=current_query,
                    observation=observation,
                    required_terms=required_terms,
                    forbidden_terms=forbidden_terms,
                    intent_terms=intent_terms,
                    minimum_year=minimum_year,
                    allowed_market_tickers=allowed_market_tickers,
                    query_revision_call=query_revision_call,
                    timeout_seconds=remaining_revision_seconds,
                    prior_query_hashes={
                        _query_hash(query_key) for query_key in seen_query_keys
                    },
                    remaining_model_calls=max_model_calls - model_calls_used,
                )
                model_calls_used += revision.model_calls_used
                revised_query = revision.query
                next_mutation = revision.mutation_type
                revision_evidence = revision.evidence
                seen_query_keys.add(revised_query.casefold())
                reason = "revision_requested"
            except ProductionQueryRevisionFailure as exc:
                model_calls_used += exc.model_calls_used
                revision_evidence = exc.evidence
                reason = exc.terminal_status

        attempt.stop_reason = reason
        persisted_budget = {
            **observation.budget_consumption,
            "model_calls_used": model_calls_used,
            **revision_evidence,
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
        revision_evidence=revision_evidence,
    )


def _clean_constraints(values: list[str] | None) -> list[str]:
    return list(
        dict.fromkeys(
            str(value).strip() for value in (values or []) if str(value).strip()
        )
    )


def _query_hash(query: str) -> str:
    normalized = " ".join(str(query).split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _intent_term_key(value: str) -> str:
    term = str(value).strip().casefold()
    if len(term) > 4 and term.endswith("ies"):
        return f"{term[:-3]}y"
    if len(term) > 3 and term.endswith("s"):
        return term[:-1]
    return term


def _validation_failure_status(error: ValueError) -> str:
    message = str(error).casefold()
    constraint_markers = (
        "approved tickers",
        "required user term",
        "excluded user term",
        "recency window",
        "immutable research intent",
    )
    if any(marker in message for marker in constraint_markers):
        return "constraint_preservation_blocked"
    return "query_revision_blocked"


def _revision_evidence(
    *,
    repair_count: int,
    repair_status: str,
    validation_status: str,
    validation_error: str | None = None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "query_revision_repair_count": max(0, int(repair_count)),
        "query_revision_repair_status": str(repair_status),
        "query_revision_validation_status": str(validation_status),
    }
    if validation_error:
        evidence["query_revision_validation_error"] = str(validation_error)[:240]
    return evidence


def _safe_error(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    for marker in ("api_key=", "apikey=", "token=", "access_token="):
        start = text.casefold().find(marker)
        if start >= 0:
            end = text.find(" ", start)
            end = len(text) if end < 0 else end
            text = text[: start + len(marker)] + "[redacted]" + text[end:]
    return text[:240]
