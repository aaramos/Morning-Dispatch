from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import replace
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from time import perf_counter
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from backend.agents.discovery.must_have import (
    candidate_must_have_evaluation,
    must_have_alias_sets,
    must_have_reason,
)
from backend.agents.librarian.text_utils import keyword_set, porter_stem
from backend.agents.discovery import foreign_media
from backend.agents.discovery.registry import SourceRegistry
from backend.agents.discovery.types import (
    AdapterStatus,
    AdapterUnavailable,
    Candidate,
    DiscoveryResult,
    SourceAdapter,
    SourceAdapterContext,
    TopicProfile,
)
from backend.app.services import brief_settings
from backend.agents.librarian.date_text import parse_iso_datetime
from backend.agents.research.search_controller import (
    ProductionQueryExecution,
    run_production_adaptive_source_search,
)
from backend.agents.research.query_policy import (
    canonical_market_ticker_query,
    market_tickers_from_query,
)

logger = logging.getLogger(__name__)

_SECRET_QUERY_RE = re.compile(r"(?i)([?&](?:key|api_key|apikey|token|access_token|client_secret)=)([^&\s'\"<>]+)")
_ADAPTIVE_SOURCE_FAMILIES = {
    "academic",
    "collections",
    "foreign_media",
    "gmail",
    "google_news",
    "hacker_news",
    "markets",
    "podcasts",
    "reddit",
    "regulatory",
    "web_search",
    "youtube",
}


def _redact_status_message(value: object, *, limit: int = 240) -> str:
    text = str(value or "")
    text = _SECRET_QUERY_RE.sub(r"\1REDACTED", text)
    return text[:limit]


_GOOD_FOR_SIGNAL_MAP: dict[str, tuple[str, ...]] = {
    "breaking_news": (
        "breaking",
        "latest",
        "today",
        "current",
        "just in",
        "new",
        "headline",
        "fresh",
        "rapid",
        "now",
    ),
    "broad_discovery": (
        "broad",
        "wide",
        "sweep",
        "overview",
        "across",
        "all",
        "general",
        "surface",
        "summary",
    ),
    "fresh_sources": (
        "fresh",
        "new",
        "recent",
        "latest",
        "this week",
        "this month",
    ),
    "community_signal": (
        "community",
        "forum",
        "discussion",
        "social",
        "group",
        "pulse",
    ),
    "sentiment": (
        "sentiment",
        "tone",
        "mood",
        "reaction",
        "concern",
        "hype",
    ),
    "emerging_workflows": (
        "workflow",
        "adopt",
        "adoption",
        "how teams",
        "pattern",
        "playbook",
        "implementation",
        "deploy",
        "launch",
    ),
    "deep_context": (
        "deep",
        "detailed",
        "in-depth",
        "analysis",
        "technical",
        "architecture",
        "engineering",
        "expert",
        "framework",
    ),
    "interviews": (
        "interview",
        "guest",
        "conversation",
        "hosted",
        "speaker",
        "podcast",
        "episode",
    ),
    "expert_discussion": (
        "expert",
        "deep",
        "technical",
        "researcher",
        "practitioner",
        "founder",
        "cto",
        "engineer",
    ),
    "newsletters": (
        "newsletter",
        "newsletters",
        "daily",
        "digest",
        "roundup",
    ),
    "primary_sources": (
        "source",
        "primary",
        "original",
        "first-hand",
        "announcement",
        "release",
        "changelog",
    ),
    "curated_links": (
        "curated",
        "link",
        "resources",
        "collection",
        "list",
    ),
    "community_discussion": (
        "community",
        "forum",
        "discussion",
        "social",
        "reddit",
        "thread",
        "comments",
    ),
    "emerging_topics": (
        "emerging",
        "trend",
        "latest",
        "new",
        "hype",
        "upcoming",
        "rising",
        "future",
    ),
    "expert_opinion": (
        "expert",
        "opinion",
        "commentary",
        "analysis",
        "review",
        "critique",
        "thought",
    ),
}


class DiscoveryRunner:
    def __init__(self, registry: SourceRegistry):
        self.registry = registry

    async def run(
        self,
        profile: TopicProfile,
        *,
        source_selection: dict[str, bool] | None = None,
        context: SourceAdapterContext,
        on_adapter_status: Callable[[AdapterStatus], None] | None = None,
        low_yield: bool = False,
        adaptive_search: bool = False,
        fresh_search: bool = False,
    ) -> DiscoveryResult:
        selection = source_selection or profile.source_selection
        profile = _sanitize_bounded_recency_queries(profile, context.lookback_hours)
        adapters = self.registry.selected(selection)
        all_names = set(self.registry.names())
        callback = on_adapter_status
        if adaptive_search:
            adaptive_results = await asyncio.gather(
                *[
                    self._run_adapter_adaptive(
                        adapter,
                        profile,
                        context,
                        callback=callback,
                        fresh_search=fresh_search,
                    )
                    if adapter.name in _ADAPTIVE_SOURCE_FAMILIES
                    else self._run_adapter_without_adaptation(
                        adapter,
                        profile,
                        context,
                        callback=callback,
                    )
                    for adapter in adapters
                ],
            )
            statuses = [status for _candidates, status, _query in adaptive_results]
            all_raw_candidates = [
                candidate
                for adapter_candidates, _status, _query in adaptive_results
                for candidate in adapter_candidates
            ]
            profile = _adopt_adaptive_source_queries(
                profile,
                {
                    adapter.name: final_query
                    for adapter, (_candidates, _status, final_query) in zip(
                        adapters,
                        adaptive_results,
                        strict=True,
                    )
                    if final_query
                },
            )
        else:
            # V1 retains its legacy one-shot blanket expansion. Agentic V2 uses
            # measured per-source revisions above and never calls this path.
            profile = await _expand_profile_queries(
                profile,
                selection,
                context,
                low_yield=low_yield,
            )
            results = await asyncio.gather(
                *[
                    self._run_adapter(adapter, profile, context, callback=callback)
                    for adapter in adapters
                ],
            )
            statuses = [status for _candidates, status in results]
            all_raw_candidates = [
                candidate
                for adapter_candidates, _status in results
                for candidate in adapter_candidates
            ]
        candidates, exclusions = _apply_exclusions(profile, all_raw_candidates)

        # Count non-exempt candidates that enter the must-have gate
        non_exempt_count = sum(1 for c in candidates if not _candidate_exempt_from_must_have(c, profile))

        candidates, must_have_exclusions = _apply_must_have(profile, candidates)

        rejected_count = len(must_have_exclusions)
        notes = []
        if non_exempt_count > 0 and rejected_count >= 20 and (rejected_count / non_exempt_count) > 0.60:
            from collections import Counter
            miss_counter = Counter()
            for exc in must_have_exclusions:
                for term in exc.get("missed_terms", []):
                    miss_counter[term] += 1
            
            msg = f"Warning: Must-have gate rejected {rejected_count} of {non_exempt_count} non-exempt candidates ({ (rejected_count / non_exempt_count) * 100:.1f}%). Misses: {', '.join(f'{k}: {v}' for k, v in sorted(miss_counter.items()))}"
            logger.warning(
                "Aggressive must-have gate: rejected %d of %d non-exempt candidates (%.1f%%). Miss counts: %s",
                rejected_count,
                non_exempt_count,
                (rejected_count / non_exempt_count) * 100,
                dict(miss_counter),
            )
            notes.append({
                "source_name": "Must-Have Gate",
                "item": "Diagnostics Note",
                "reason": msg,
            })

        candidates, relevance_exclusions = _apply_topic_relevance(profile, candidates, low_yield=low_yield)

        from backend.agents.discovery.query_refiner import screen_candidates
        screening_exclusions = []
        candidates = await screen_candidates(profile, candidates, exclusions=screening_exclusions, low_yield=low_yield)
        pre_limit_candidates = list(candidates)

        # Boost scores of candidates from requested/promoted sources by 0.4 (capped at 1.0)
        boosted_candidates = []
        for candidate in candidates:
            if _is_candidate_from_requested_source(candidate, profile):
                new_score = min(1.0, candidate.score + 0.4)
                boosted_candidates.append(replace(candidate, score=new_score))
            else:
                boosted_candidates.append(candidate)
        candidates = boosted_candidates

        # Dedicated source lanes (item 2): EVERY selected source is judged within
        # its own lane and reserved its own slots, so no source is crowded out of
        def sort_key(c):
            return (c.score, c.payload.published_at or c.payload.fetched_at or "")

        lane_sources = sorted({candidate.adapter for candidate in candidates})
        lane_candidates: list[Candidate] = []
        for source in lane_sources:
            if selection.get(source) is False:
                continue
            source_limit = _lane_limit(profile, source, default=250, system_max=250)
            raw_candidates = [candidate for candidate in candidates if candidate.adapter == source]

            if source == "markets":
                # Explicitly requested tickers are never trimmed by the lane limit.
                explicit_candidates = [c for c in raw_candidates if (c.payload.metadata or {}).get("explicit_ticker") is True]
                regular_candidates = [c for c in raw_candidates if (c.payload.metadata or {}).get("explicit_ticker") is not True]
                lane_candidates.extend(
                    _dedupe_candidates(sorted(explicit_candidates, key=sort_key, reverse=True), limit=len(explicit_candidates))
                )
                lane_candidates.extend(
                    _dedupe_candidates(sorted(regular_candidates, key=sort_key, reverse=True), limit=source_limit)
                )
            else:
                lane_candidates.extend(
                    _dedupe_candidates(sorted(raw_candidates, key=sort_key, reverse=True), limit=source_limit)
                )

        # Combine every reserved lane into one ranked stream. Ordering by score is
        # purely cosmetic for downstream stages; the slots themselves are reserved.
        candidates = sorted(lane_candidates, key=sort_key, reverse=True)

        # Capture deduplication / lane limits drops
        final_ids = {c.payload.id for c in candidates}
        limit_exclusions = []
        for c in pre_limit_candidates:
            if c.payload.id not in final_ids:
                limit_exclusions.append({
                    "adapter": c.adapter,
                    "candidate_id": str(c.payload.id),
                    "original_url": c.payload.original_url,
                    "source_type": c.payload.source_type,
                    "source_name": c.payload.source_name,
                    "title": _candidate_title(c),
                    "subject": c.payload.metadata.get("subject") or c.payload.metadata.get("parent_subject"),
                    "link_text": c.payload.metadata.get("link_text"),
                    "metadata": dict(c.payload.metadata or {}),
                    "excluded_by": ["discovery_limits"],
                    "reason": "Duplicate content or exceeded discovery lane/capacity limits.",
                })

        excluded_statuses = [
            AdapterStatus(name=name, status="skipped", message="Source was turned off for this exploration.")
            for name, enabled in selection.items()
            if enabled is False and name in all_names
        ]
        return DiscoveryResult(
            profile=profile,
            candidates=tuple(candidates),
            statuses=tuple([*statuses, *excluded_statuses]),
            exclusions=tuple([*exclusions, *must_have_exclusions, *relevance_exclusions, *screening_exclusions, *limit_exclusions]),
            notes=tuple(notes),
        )

    async def _run_adapter_without_adaptation(
        self,
        adapter: SourceAdapter,
        profile: TopicProfile,
        context: SourceAdapterContext,
        callback: Callable[[AdapterStatus], None] | None = None,
    ) -> tuple[list[Candidate], AdapterStatus, str | None]:
        candidates, status = await self._run_adapter(
            adapter,
            profile,
            context,
            callback=callback,
        )
        return candidates, status, None

    async def _run_adapter_adaptive(
        self,
        adapter: SourceAdapter,
        profile: TopicProfile,
        context: SourceAdapterContext,
        callback: Callable[[AdapterStatus], None] | None = None,
        fresh_search: bool = False,
    ) -> tuple[list[Candidate], AdapterStatus, str | None]:
        market_tickers = (
            _market_ticker_allowlist(profile)
            if adapter.name == "markets"
            else None
        )
        if adapter.name == "markets" and not market_tickers:
            resolved_tickers = _resolved_market_tickers(profile)
            constraints_removed_tickers = bool(resolved_tickers)
            status = AdapterStatus(
                name=adapter.name,
                status="skipped",
                candidate_count=0,
                elapsed_ms=0,
                timeout_seconds=adapter.cost_profile.timeout_seconds,
                message=(
                    "Markets search stopped because no approved ticker remained "
                    "after applying user constraints."
                    if constraints_removed_tickers
                    else "Markets search requires a user-named company or ticker; "
                    "no canned ticker basket was substituted."
                ),
                reason_code=(
                    "constraint_preservation_blocked"
                    if constraints_removed_tickers
                    else "query_unavailable"
                ),
            )
            if callback is not None:
                callback(status)
            return [], status, None
        initial_query = _initial_source_query(
            profile,
            adapter.name,
            market_tickers=market_tickers,
        )
        if not initial_query:
            return await self._run_adapter_without_adaptation(
                adapter,
                profile,
                context,
                callback=callback,
            )
        adapter_timeout_ms = max(100, round(adapter.cost_profile.timeout_seconds * 1000))

        async def execute_query(query: str) -> ProductionQueryExecution[Candidate]:
            started_at = perf_counter()
            query_profile = _profile_for_adaptive_query(
                profile,
                adapter.name,
                query,
                market_tickers=market_tickers,
            )
            try:
                candidates = await asyncio.wait_for(
                    adapter.query(query_profile, context),
                    timeout=adapter.cost_profile.timeout_seconds,
                )
                candidates = _weight_candidates_by_adapter_fit(
                    profile=query_profile,
                    adapter=adapter,
                    candidates=candidates,
                )
                if adapter.name == "markets":
                    candidates = _market_candidates_for_query(
                        candidates,
                        query,
                        allowed_tickers=market_tickers or [],
                    )
                return ProductionQueryExecution(
                    candidates=candidates,
                    observation_records=[
                        _candidate_observation_record(
                            candidate,
                            context.lookback_hours,
                        )
                        for candidate in candidates
                    ],
                    elapsed_time_ms=_elapsed_ms(started_at),
                )
            except TimeoutError:
                return ProductionQueryExecution(
                    elapsed_time_ms=_elapsed_ms(started_at),
                    error="Source query timed out.",
                    timed_out=True,
                )
            except AdapterUnavailable as exc:
                return ProductionQueryExecution(
                    elapsed_time_ms=_elapsed_ms(started_at),
                    error=_redact_status_message(exc),
                )
            except Exception as exc:
                return ProductionQueryExecution(
                    elapsed_time_ms=_elapsed_ms(started_at),
                    error=_redact_status_message(exc),
                )

        result = await run_production_adaptive_source_search(
            session_id=context.exploration_id,
            source=adapter.name,
            initial_query=initial_query,
            execute_query=execute_query,
            required_terms=(
                []
                if adapter.name == "markets"
                else list(profile.must_have_terms)
            ),
            forbidden_terms=[
                *profile.exclusions,
                *profile.negative_constraints,
            ],
            intent_terms=sorted(
                keyword_set(f"{profile.statement} {profile.scope}")
            ),
            expected_entities=[
                *profile.must_have_terms,
                *profile.priority_terms,
            ],
            expected_facets=list(profile.subtopics),
            expected_regions=list(profile.foreign_regions),
            max_rounds=3,
            max_model_calls=2,
            # The complete adaptive sequence stays inside the adapter's original
            # time envelope instead of multiplying that timeout per probe.
            max_elapsed_ms=adapter_timeout_ms,
            minimum_year=(
                datetime.now(UTC).year
                if context.lookback_hours is not None
                and context.lookback_hours <= 24 * 90
                else None
            ),
            allowed_market_tickers=market_tickers,
            fresh_search=fresh_search,
        )
        candidate_pairs = list(zip(
            result.candidates,
            result.candidate_attempt_ids,
            strict=True,
        ))
        if adapter.name == "markets":
            final_tickers = set(
                market_tickers_from_query(
                    result.final_query,
                    allowed_tickers=market_tickers,
                )
            )
            candidate_pairs = [
                (candidate, attempt_id)
                for candidate, attempt_id in candidate_pairs
                if (
                    not str(
                        (candidate.payload.metadata or {}).get("ticker") or ""
                    ).strip()
                    or str(
                        (candidate.payload.metadata or {}).get("ticker") or ""
                    ).strip().upper()
                    in final_tickers
                )
            ]
        candidates: list[Candidate] = []
        for candidate, attempt_id in candidate_pairs:
            candidate.payload.metadata = {
                **dict(candidate.payload.metadata or {}),
                "adaptive_query_attempt_id": attempt_id,
            }
            candidates.append(candidate)
        candidates = _dedupe_candidates(candidates, limit=max(1, context.candidate_limit))
        reason = result.stop_reason
        if reason == "source_timeout" and not candidates:
            status_value = "timed_out"
        elif reason in {"source_error", "model_unavailable"} and not candidates:
            status_value = "failed" if reason == "source_error" else "partial"
        else:
            status_value = "partial" if reason not in {"sufficient_evidence"} else "completed"
        status = AdapterStatus(
            name=adapter.name,
            status=status_value,
            candidate_count=len(candidates),
            elapsed_ms=result.elapsed_time_ms,
            timeout_seconds=adapter.cost_profile.timeout_seconds,
            message=_adaptive_status_message(reason),
            reason_code=reason,
        )
        # Surface the query-revision failure detail (validation_status / error) that
        # would otherwise only live in query_attempts.budget_json, so the evidence is
        # diagnosable at the requested_source_issues surface too.
        status = _enrich_revision_evidence_message(status, reason, result)
        if callback is not None:
            callback(status)
        return candidates, status, result.final_query

    async def _run_adapter(
        self,
        adapter: SourceAdapter,
        profile: TopicProfile,
        context: SourceAdapterContext,
        callback: Callable[[AdapterStatus], None] | None = None,
    ) -> tuple[list[Candidate], AdapterStatus]:
        started_at = perf_counter()
        timeout = adapter.cost_profile.timeout_seconds
        candidates: list[Candidate] = []
        try:
            candidates = await asyncio.wait_for(adapter.query(profile, context), timeout=timeout)
            candidates = _weight_candidates_by_adapter_fit(profile=profile, adapter=adapter, candidates=candidates)
        except TimeoutError:
            status = AdapterStatus(
                name=adapter.name,
                status="timed_out",
                elapsed_ms=_elapsed_ms(started_at),
                timeout_seconds=timeout,
                message="Source timed out and was skipped.",
            )
        except AdapterUnavailable as exc:
            status = AdapterStatus(
                name=adapter.name,
                status="skipped",
                elapsed_ms=_elapsed_ms(started_at),
                timeout_seconds=timeout,
                message=_redact_status_message(exc),
            )
        except Exception as exc:
            status = AdapterStatus(
                name=adapter.name,
                status="failed",
                elapsed_ms=_elapsed_ms(started_at),
                timeout_seconds=timeout,
                message=_redact_status_message(exc),
            )
        else:
            adapter_reason = _candidate_adapter_reason(candidates)
            status = AdapterStatus(
                name=adapter.name,
                status="partial" if adapter_reason else "completed",
                candidate_count=len(candidates),
                elapsed_ms=_elapsed_ms(started_at),
                timeout_seconds=timeout,
                message=_partial_status_message(adapter_reason),
                reason_code=adapter_reason,
            )

        if callback is not None:
            callback(status)
        return candidates, status


def _initial_source_query(
    profile: TopicProfile,
    source: str,
    *,
    market_tickers: list[str] | None = None,
) -> str:
    if source == "markets" and market_tickers:
        return canonical_market_ticker_query(
            ", ".join(market_tickers),
            allowed_tickers=market_tickers,
        )
    configured = [
        str(query).strip()
        for query in profile.source_queries.get(source, ())
        if str(query).strip()
    ]
    if configured:
        return configured[0]
    global_queries = [
        str(query).strip()
        for query in profile.search_queries
        if str(query).strip()
    ]
    if global_queries:
        return global_queries[0]
    return profile.discovery_text().strip()


def _profile_for_adaptive_query(
    profile: TopicProfile,
    source: str,
    query: str,
    *,
    market_tickers: list[str] | None = None,
) -> TopicProfile:
    source_queries = {
        key: tuple(values)
        for key, values in profile.source_queries.items()
    }
    source_queries[source] = (
        tuple(
            market_tickers_from_query(
                query,
                allowed_tickers=market_tickers,
            )
        )
        if source == "markets"
        else (query,)
    )
    return replace(profile, source_queries=source_queries)


def _adopt_adaptive_source_queries(
    profile: TopicProfile,
    final_queries: dict[str, str],
) -> TopicProfile:
    source_queries = {
        key: tuple(values)
        for key, values in profile.source_queries.items()
    }
    adopted: list[str] = []
    for source, raw_query in final_queries.items():
        query = str(raw_query or "").strip()
        if not query:
            continue
        if source == "markets":
            source_queries[source] = tuple(market_tickers_from_query(query))
            continue
        existing = list(source_queries.get(source, ()))
        seen = {value.strip().casefold() for value in existing}
        if query.casefold() not in seen:
            existing.append(query)
            adopted.append(query)
        source_queries[source] = tuple(existing)
    if not adopted and source_queries == profile.source_queries:
        return profile
    return replace(
        profile,
        source_queries=source_queries,
        adjacent_terms=derive_adjacent_terms(profile, adopted),
    )


def _market_ticker_allowlist(profile: TopicProfile) -> list[str]:
    """Resolve user-named tickers without admitting canned market baskets."""
    forbidden: set[str] = set()
    for value in (*profile.exclusions, *profile.negative_constraints):
        try:
            forbidden.update(market_tickers_from_query(str(value)))
        except ValueError:
            continue
    return [
        ticker
        for ticker in _resolved_market_tickers(profile)
        if ticker not in forbidden
    ]


def _resolved_market_tickers(profile: TopicProfile) -> list[str]:
    from backend.agents.discovery.markets import _explicit_tickers

    return _explicit_tickers(profile)


def _market_candidates_for_query(
    candidates: list[Candidate],
    query: str,
    *,
    allowed_tickers: list[str],
) -> list[Candidate]:
    selected = set(
        market_tickers_from_query(
            query,
            allowed_tickers=allowed_tickers,
        )
    )
    return [
        candidate
        for candidate in candidates
        if (
            not str(
                (candidate.payload.metadata or {}).get("ticker") or ""
            ).strip()
            or str(
                (candidate.payload.metadata or {}).get("ticker") or ""
            ).strip().upper()
            in selected
        )
    ]


def _candidate_observation_record(
    candidate: Candidate,
    lookback_hours: int | None,
) -> dict[str, Any]:
    metadata = dict(candidate.payload.metadata or {})
    return {
        "url": candidate.payload.original_url,
        "canonical_url": metadata.get("canonical_url"),
        "title": _candidate_title(candidate),
        "summary": candidate.payload.raw_text[:800],
        "source_name": candidate.payload.source_name,
        "source_type": candidate.payload.source_type,
        "score": candidate.score,
        "cluster_id": (
            metadata.get("story_cluster_id")
            or metadata.get("cluster_id")
            or metadata.get("canonical_url")
        ),
        "authority": (
            metadata.get("authority_tier")
            or metadata.get("source_authority")
            or candidate.payload.source_type
        ),
        "entities": (
            metadata.get("entities")
            or metadata.get("companies")
            or metadata.get("tickers")
        ),
        "facets": metadata.get("facets") or metadata.get("tags"),
        "regions": (
            metadata.get("regions")
            or metadata.get("region")
            or metadata.get("country")
        ),
        "in_window": _candidate_is_in_window(candidate, lookback_hours),
    }


def _candidate_is_in_window(
    candidate: Candidate,
    lookback_hours: int | None,
) -> bool:
    if lookback_hours is None or not candidate.payload.published_at:
        return True
    published = parse_iso_datetime(str(candidate.payload.published_at))
    if published is None:
        return True
    return published >= datetime.now(UTC) - timedelta(hours=max(1, lookback_hours))


def _adaptive_status_message(reason: str) -> str:
    messages = {
        "sufficient_evidence": "Adaptive source search reached sufficient evidence.",
        "query_budget_exhausted": "Adaptive source search used its bounded query budget.",
        "model_budget_exhausted": "Adaptive source search used its model-call budget.",
        "time_budget_exhausted": "Adaptive source search stopped at its time budget.",
        "source_timeout": "Source timed out during adaptive search.",
        "source_error": "Source failed during adaptive search.",
        "model_unavailable": "The query-revision model was unavailable; no canned revision was substituted.",
        "query_revision_blocked": "The query revision could not be completed safely.",
        "constraint_preservation_blocked": "A proposed query revision violated protected constraints.",
    }
    return messages.get(reason, "Adaptive source search completed.")


def _enrich_revision_evidence_message(
    status: AdapterStatus,
    reason: str,
    result: Any,
) -> AdapterStatus:
    """Append query-revision validation detail to a status message.

    The adaptive query-revision evidence (validation_status / validation_error) is
    normally only persisted in query_attempts.budget_json, which is not surfaced at
    the requested_source_issues layer. For terminal query-revision failures, fold that
    detail into the human-facing message so failures are diagnosable in the DB.
    """
    evidence = getattr(result, "revision_evidence", None) or {}
    if reason not in {"query_revision_blocked", "constraint_preservation_blocked", "model_error"}:
        return status
    validation = str(evidence.get("query_revision_validation_status") or "").strip()
    if not validation:
        return status
    detail = str(evidence.get("query_revision_validation_error") or "").strip()
    suffix = f" (validation: {validation}"
    if detail:
        suffix += f"; {detail}"
    suffix += ")"
    return AdapterStatus(
        name=status.name,
        status=status.status,
        candidate_count=status.candidate_count,
        elapsed_ms=status.elapsed_ms,
        timeout_seconds=status.timeout_seconds,
        message=f"{status.message}{suffix}",
        reason_code=status.reason_code,
    )


def _candidate_adapter_reason(candidates: list[Candidate]) -> str | None:
    for candidate in candidates:
        metadata = candidate.payload.metadata or {}
        reason = metadata.get("adapter_reason_code") or candidate.metadata.get("adapter_reason_code")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
    return None


def _partial_status_message(reason: str | None) -> str | None:
    if reason == "time_budget":
        return "Returned partial results before the source time budget expired."
    if reason:
        return "Returned partial results with degraded source coverage."
    return None


async def _expand_profile_queries(
    profile: TopicProfile,
    selection: dict[str, bool] | None,
    context: SourceAdapterContext,
    *,
    low_yield: bool,
) -> TopicProfile:
    """Return a profile whose per-source queries include AI-suggested affiliated
    angles for every selected source (item 1). Fails open to the original profile.
    """
    selected = {name for name, enabled in (selection or {}).items() if enabled}
    if not selected:
        return profile
    from backend.agents.discovery.query_refiner import expand_search_strategy

    expansions = await expand_search_strategy(profile, lookback_hours=context.lookback_hours)
    if not expansions:
        # Even with nothing to add, scrub stale-year markers so a stored strategy's
        # "...2024"/"...2025" queries can't pull out-of-window content that recency
        # then discards. (Previously this early-return skipped sanitization entirely.)
        return _sanitize_bounded_recency_queries(profile, context.lookback_hours)

    source_queries = {key: tuple(value) for key, value in profile.source_queries.items()}
    for source in selected:
        existing = list(source_queries.get(source, ()))
        seen = {q.strip().lower() for q in existing}
        for query in expansions:
            key = query.strip().lower()
            if key and key not in seen:
                existing.append(query)
                seen.add(key)
        source_queries[source] = tuple(existing)
    # Record the tangential vocabulary these expansion queries introduce so the
    # low-yield relevance gate can widen its topic target to the SAME terms.
    adjacent_terms = derive_adjacent_terms(profile, expansions)
    return _sanitize_bounded_recency_queries(
        replace(profile, source_queries=source_queries, adjacent_terms=adjacent_terms),
        context.lookback_hours,
    )


_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|2100)\b")


def _sanitize_bounded_recency_queries(profile: TopicProfile, lookback_hours: int | None) -> TopicProfile:
    if lookback_hours is None or int(lookback_hours or 0) > 24 * 90:
        return profile
    current_year = datetime_now_year()

    def clean_text(value: str) -> str:
        def replace_year(match: re.Match[str]) -> str:
            year = int(match.group(1))
            return str(current_year) if year < current_year else match.group(1)

        return " ".join(_YEAR_RE.sub(replace_year, str(value or "")).split()).strip()

    def clean_tuple(values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            query = clean_text(value)
            key = query.casefold()
            if query and key not in seen:
                cleaned.append(query)
                seen.add(key)
        return tuple(cleaned)

    source_queries = {
        source: clean_tuple(tuple(values))
        for source, values in profile.source_queries.items()
    }
    cleaned_search = clean_tuple(profile.search_queries)
    cleaned_direct = clean_tuple(profile.direct_episode_queries)
    cleaned_related = clean_tuple(profile.related_episode_queries)
    cleaned_priority = clean_tuple(profile.priority_terms)
    # Nothing stale to rewrite -> return the original object unchanged (keeps the
    # fail-open "no-op" contract for clean profiles).
    if (
        cleaned_search == profile.search_queries
        and source_queries == {k: tuple(v) for k, v in profile.source_queries.items()}
        and cleaned_direct == profile.direct_episode_queries
        and cleaned_related == profile.related_episode_queries
        and cleaned_priority == profile.priority_terms
    ):
        return profile
    return replace(
        profile,
        search_queries=cleaned_search,
        source_queries=source_queries,
        direct_episode_queries=cleaned_direct,
        related_episode_queries=cleaned_related,
        priority_terms=cleaned_priority,
    )


def datetime_now_year() -> int:
    from datetime import UTC, datetime

    return datetime.now(UTC).year


def _dedupe_candidates(candidates: list[Candidate], *, limit: int) -> list[Candidate]:
    if limit <= 0:
        return []
    ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    seen: set[str] = set()
    deduped: list[Candidate] = []
    for candidate in ranked:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
        if len(deduped) >= limit:
            break
    return deduped


def _lane_limit(profile: TopicProfile, adapter_name: str, *, default: int, system_max: int) -> int:
    cap = brief_settings.source_lane_cap(adapter_name)
    if adapter_name == "foreign_media":
        # Region-focus boost: widen the foreign discovery lane by 50% (clamped to
        # the global lane ceiling) when the brief explicitly selected regions.
        cap = foreign_media.boost_foreign_cap(cap, profile, ceiling=brief_settings.GLOBAL_LANE_CEILING)
    return cap


def _source_limit(value: Any) -> int | None:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return None
    if limit < 1:
        return None
    return min(limit * 10, 250)


def _apply_exclusions(profile: TopicProfile, candidates: list[Candidate]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    exclusions = {str(item).strip().lower() for item in profile.exclusions if str(item).strip()}
    if not exclusions:
        return candidates, []

    kept: list[Candidate] = []
    exclusion_reasons: list[dict[str, Any]] = []
    for candidate in candidates:
        excluded_terms = _matched_exclusion_terms(candidate, exclusions)
        if excluded_terms:
            exclusion_reasons.append(
                {
                    "adapter": candidate.adapter,
                    "candidate_id": str(candidate.payload.id),
                    "original_url": candidate.payload.original_url,
                    "source_type": candidate.payload.source_type,
                    "source_name": candidate.payload.source_name,
                    "title": candidate.reason,
                    "excluded_by": list(excluded_terms),
                    "reason": f"Filtered by exclusions: {', '.join(sorted(excluded_terms))}",
                },
            )
            continue
        kept.append(candidate)
    return kept, exclusion_reasons


def _matched_exclusion_terms(candidate: Candidate, exclusions: set[str]) -> set[str]:
    if not exclusions:
        return set()
    fields = [
        candidate.payload.id,
        candidate.payload.source_name or "",
        candidate.payload.source_type or "",
        candidate.payload.raw_text or "",
        candidate.payload.original_url or "",
        str(candidate.payload.metadata.get("source", "")),
        str(candidate.payload.metadata.get("sender_email", "")),
        str(candidate.payload.metadata.get("podcast_title", "")),
    ]
    for key, value in candidate.payload.metadata.items():
        if str(key).lower() == "search_query":
            continue
        fields.extend(_flatten_metadata_value(key))
        fields.extend(_flatten_metadata_value(value))

    haystack = " ".join(value.lower() for value in fields if value)
    return {term for term in exclusions if term in haystack}


def _matches_exclusion(candidate: Candidate, exclusions: set[str]) -> bool:
    if not exclusions:
        return False
    return bool(_matched_exclusion_terms(candidate, exclusions))


def _apply_must_have(profile: TopicProfile, candidates: list[Candidate]) -> tuple[list[Candidate], list[dict[str, Any]]]:
    if not must_have_alias_sets(profile):
        return candidates, []

    kept: list[Candidate] = []
    dropped: list[dict[str, Any]] = []
    for candidate in candidates:
        if _candidate_exempt_from_must_have(candidate, profile):
            kept.append(candidate)
            continue
        evaluation = candidate_must_have_evaluation(profile, candidate)
        if evaluation.passed:
            kept.append(candidate)
            continue
        missed = list(evaluation.missed_terms)
        dropped.append(
            {
                "adapter": candidate.adapter,
                "candidate_id": str(candidate.payload.id),
                "original_url": candidate.payload.original_url,
                "source_type": candidate.payload.source_type,
                "source_name": candidate.payload.source_name,
                "title": _candidate_title(candidate),
                "subject": candidate.payload.metadata.get("subject") or candidate.payload.metadata.get("parent_subject"),
                "link_text": candidate.payload.metadata.get("link_text"),
                "metadata": dict(candidate.payload.metadata or {}),
                "excluded_by": ["must_have"],
                "missed_terms": missed,
                "reason": must_have_reason(evaluation),
            }
        )

    return kept, dropped


def _candidate_exempt_from_must_have(candidate: Candidate, profile: TopicProfile) -> bool:
    # If the adapter produced no meaningful text yet, leave the item for later
    # fetch/final stages rather than guessing from an empty shell.
    return not _candidate_has_judgeable_topic_text(candidate)


def _flatten_metadata_value(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, bool):
        return [str(value)]
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, (list, tuple, set)):
        values: list[str] = []
        for item in value:
            values.extend(_flatten_metadata_value(item))
        return values
    if isinstance(value, dict):
        values: list[str] = []
        for key, nested in value.items():
            values.extend(_flatten_metadata_value(key))
            values.extend(_flatten_metadata_value(nested))
        return values
    return [str(value)]


def _is_candidate_from_requested_source(candidate: Candidate, profile: TopicProfile) -> bool:
    explicit_sources = list(getattr(profile, "requested_sources", None) or [])
    explicit_sources.extend(getattr(profile, "promoted_sources", None) or [])
    for source in explicit_sources:
        if not isinstance(source, dict):
            continue
        adapter = str(source.get("adapter") or "").strip().lower()
        if adapter != candidate.adapter.lower():
            continue
        ref = str(source.get("ref") or source.get("source_name") or "").strip().lower()
        if not ref:
            continue

        cand_name = str(candidate.payload.source_name or "").strip().lower()
        cand_email = str(candidate.payload.metadata.get("sender_email") or "").strip().lower()
        cand_podcast = str(candidate.payload.metadata.get("podcast_title") or "").strip().lower()

        if ref in (cand_name, cand_email, cand_podcast):
            return True

        cand_url = str(candidate.payload.original_url or "").strip().lower()
        if ref in cand_url:
            return True

    return False


def _apply_topic_relevance(profile: TopicProfile, candidates: list[Candidate], low_yield: bool = False) -> tuple[list[Candidate], list[dict[str, Any]]]:
    topic_tokens = _topic_tokens(profile)
    if len(topic_tokens) < 2:
        return candidates, []
    if not any(_candidate_has_judgeable_topic_text(candidate) for candidate in candidates):
        return candidates, []

    adjacent_tokens = _adjacent_tokens(profile)

    kept: list[Candidate] = []
    dropped: list[dict[str, Any]] = []
    for candidate in candidates:
        # Foreign-media results are native-language; the English keyword gate cannot
        # judge them fairly and would silently drop on-topic coverage. Exempt them
        # (now and post-fetch) and let the model-based audit judge them on translated
        # text instead. Requested/promoted sources are likewise exempt by design.
        exempt_from_topic_gate = (
            candidate.adapter == "foreign_media"
            or candidate.payload.source_type == "foreign_web"
            or _is_candidate_from_requested_source(candidate, profile)
        )
        if not _candidate_has_judgeable_topic_text(candidate):
            # Thin shell (typically a Google News / Web title + URL with no body text
            # yet): the keyword gate cannot judge it now. Keep it provisionally, but
            # flag non-exempt shells so the post-fetch re-check judges them on their
            # fetched full text instead of letting them slip through unchecked.
            if not exempt_from_topic_gate:
                _mark_topic_relevance_deferred(candidate)
            kept.append(candidate)
            continue
        if exempt_from_topic_gate:
            kept.append(candidate)
            continue
        matched, adjacency_only = _candidate_matches_topic(
            candidate, topic_tokens, adjacent_tokens, low_yield=low_yield
        )
        if matched:
            if adjacency_only:
                _flag_topic_adjacency(candidate)
            kept.append(candidate)
        else:
            dropped.append(
                {
                    "adapter": candidate.adapter,
                    "candidate_id": str(candidate.payload.id),
                    "original_url": candidate.payload.original_url,
                    "source_type": candidate.payload.source_type,
                    "source_name": candidate.payload.source_name,
                    "title": _candidate_title(candidate),
                    "subject": candidate.payload.metadata.get("subject") or candidate.payload.metadata.get("parent_subject"),
                    "link_text": candidate.payload.metadata.get("link_text"),
                    "metadata": dict(candidate.payload.metadata or {}),
                    "excluded_by": ["low_topic_overlap"],
                    "reason": "Filtered because the item did not overlap the confirmed topic.",
                }
            )

    if kept:
        return kept, dropped
    if _topic_gate_is_specific(topic_tokens):
        return [], dropped
    return candidates, []


_GENERIC_TOPIC_TOKENS = {
    "advice",
    "advise",
    "area",
    "august",
    "brief",
    "city",
    "curate",
    "general",
    "good",
    "interest",
    "know",
    "like",
    "long",
    "male",
    "might",
    "need",
    "old",
    "provide",
    "see",
    "things",
    "traveler",
    "traveling",
    "well",
    "year",
}


def filter_topic_tokens(tokens: set[str]) -> set[str]:
    return {token for token in tokens if token not in _GENERIC_TOPIC_TOKENS and len(token) > 2}


def _topic_tokens(profile: TopicProfile) -> set[str]:
    """Core topic vocabulary drawn from the confirmed interest."""
    return filter_topic_tokens(keyword_set(profile.discovery_text()))


def _adjacent_tokens(profile: TopicProfile) -> set[str]:
    """Agent-generated tangential vocabulary, excluding anything already core."""
    if not profile.adjacent_terms:
        return set()
    tokens = filter_topic_tokens(keyword_set(" ".join(profile.adjacent_terms)))
    return tokens - _topic_tokens(profile)


def derive_adjacent_terms(profile: TopicProfile, queries: list[str]) -> tuple[str, ...]:
    """Fold tangential vocabulary from agent-broadened queries into the profile's
    adjacent-term set. The relevance gate and the new search queries draw from the
    SAME expanded vocabulary, so low-yield recovery widens the topic target instead
    of lowering the overlap bar. Returns the merged, deduped adjacent terms."""
    core = _topic_tokens(profile)
    adjacent: set[str] = set(profile.adjacent_terms)
    for query in queries:
        for token in filter_topic_tokens(keyword_set(str(query or ""))):
            if token not in core:
                adjacent.add(token)
    return tuple(sorted(adjacent))


def _flag_topic_adjacency(candidate: Candidate) -> None:
    """Tag a candidate kept only via the adjacent (tangential) vocabulary so the
    ranker keeps it below core-topic matches and out of the lead slot."""
    candidate.payload.metadata = {
        **dict(candidate.payload.metadata or {}),
        "topic_adjacency": True,
    }


# Metadata flag set on thin-shell candidates that bypassed the discovery-time
# topic-relevance gate purely because they had no judgeable text yet. The fetch
# stage carries this flag through onto the ArticleFetchResult's payload so the
# post-fetch re-check (explore._apply_post_fetch_topic_relevance) knows which
# items to re-judge once their full article text is available.
TOPIC_RELEVANCE_DEFERRED_KEY = "topic_relevance_deferred"


def _mark_topic_relevance_deferred(candidate: Candidate) -> None:
    candidate.payload.metadata = {
        **dict(candidate.payload.metadata or {}),
        TOPIC_RELEVANCE_DEFERRED_KEY: True,
    }


def evaluate_post_fetch_topic_relevance(
    profile: TopicProfile,
    text: str,
    *,
    low_yield: bool = False,
) -> tuple[str, bool]:
    """Re-judge a deferred thin shell on its now-fetched full text.

    Mirrors the discovery-time gate (`_apply_topic_relevance` /
    `_candidate_matches_topic`) so a candidate is judged against the SAME core +
    adjacent token set — never stricter or looser. Returns (verdict, adjacency_only):

      - ("skip", False): the gate is inactive for this profile, or the fetched text
        is still not judgeable; keep the item unchanged.
      - ("keep", adjacency_only): the text overlaps the topic. adjacency_only is True
        when it matched only via the expanded (adjacent) vocabulary.
      - ("drop", False): the fetched text is judgeable but does not overlap the topic.
    """
    topic_tokens = _topic_tokens(profile)
    if len(topic_tokens) < 2:
        return "skip", False
    if not _text_has_judgeable_topic_text(text):
        return "skip", False
    candidate_tokens = keyword_set(text)
    matched, adjacency_only = _tokens_match_topic(
        candidate_tokens,
        topic_tokens,
        _adjacent_tokens(profile),
        low_yield=low_yield,
    )
    if matched:
        return "keep", adjacency_only
    return "drop", False


def _overlap_passes(overlap: set[str], topic_tokens: set[str]) -> bool:
    if len(overlap) >= 2:
        return True
    return len(overlap) == 1 and len(topic_tokens) <= 4


def _candidate_matches_topic(
    candidate: Candidate,
    topic_tokens: set[str],
    adjacent_tokens: set[str] | None = None,
    low_yield: bool = False,
) -> tuple[bool, bool]:
    """Return (matched, adjacency_only).

    Core matches always pass the normal (strict) overlap bar. In low-yield mode we
    do NOT lower that bar; instead we evaluate a SECOND, equally-strict overlap
    against the EXPANDED token set (core + agent-generated adjacent vocabulary).
    A candidate kept only because of the expanded set is flagged adjacency_only so
    it ranks below core matches.
    """
    return _tokens_match_topic(
        keyword_set(_candidate_relevance_text(candidate)),
        topic_tokens,
        adjacent_tokens,
        low_yield=low_yield,
    )


def _tokens_match_topic(
    candidate_tokens: set[str],
    topic_tokens: set[str],
    adjacent_tokens: set[str] | None = None,
    low_yield: bool = False,
) -> tuple[bool, bool]:
    """Token-level core of the topic-overlap decision shared by discovery-time
    (`_candidate_matches_topic`) and post-fetch (`evaluate_post_fetch_topic_relevance`)
    judging, so both stages apply the identical core/adjacent overlap bar.

    Porter stemming is applied to BOTH sides of the overlap so morphologically-
    related word forms (e.g. "optimized"/"optimization") count as overlap and
    on-topic articles are not silently dropped. The ORIGINAL unstemmed
    ``topic_tokens`` is passed to ``_overlap_passes`` for its ``len()`` threshold
    checks so stemming can never shrink the set and weaken the gate (t_2c301858).
    """
    if not candidate_tokens:
        return False, False
    stemmed_candidate = {porter_stem(t) for t in candidate_tokens}
    stemmed_topic = {porter_stem(t) for t in topic_tokens}
    core_overlap = stemmed_candidate & stemmed_topic
    if _overlap_passes(core_overlap, topic_tokens):
        return True, False
    if low_yield and adjacent_tokens:
        stemmed_adjacent = {porter_stem(t) for t in adjacent_tokens}
        expanded = stemmed_topic | stemmed_adjacent
        if _overlap_passes(stemmed_candidate & expanded, topic_tokens | adjacent_tokens):
            return True, True
    return False, False


def _topic_gate_is_specific(topic_tokens: set[str]) -> bool:
    return len(topic_tokens) >= 5


def _candidate_relevance_text(candidate: Candidate) -> str:
    metadata = {
        key: value
        for key, value in candidate.payload.metadata.items()
        if str(key).lower() not in {"search_query"}
    }
    fields = [
        candidate.payload.source_name,
        candidate.payload.source_type,
        candidate.payload.raw_text,
        candidate.payload.original_url,
        candidate.reason,
    ]
    for key, value in metadata.items():
        fields.extend(_flatten_metadata_value(key))
        fields.extend(_flatten_metadata_value(value))
    return " ".join(str(value) for value in fields if value)


def _candidate_has_judgeable_topic_text(candidate: Candidate) -> bool:
    fields = [
        candidate.payload.source_name,
        candidate.payload.raw_text,
        candidate.reason,
    ]
    metadata = {
        key: value
        for key, value in candidate.payload.metadata.items()
        if str(key).lower() not in {"search_query"}
    }
    for key, value in metadata.items():
        fields.extend(_flatten_metadata_value(key))
        fields.extend(_flatten_metadata_value(value))
    return _text_has_judgeable_topic_text(" ".join(str(value) for value in fields if value))


def _text_has_judgeable_topic_text(text: str) -> bool:
    """Whether `text` carries enough non-generic vocabulary for the keyword gate to
    judge it. Shared by discovery-time and post-fetch judging so a shell that was
    "not judgeable" at discovery uses the identical bar once its full text arrives."""
    tokens = keyword_set(text)
    generic = {"candidate", "gmail", "item", "newsletter", "signal", "source", "web"}
    return len({token for token in tokens if token not in generic}) >= 3


def _candidate_key(candidate: Candidate) -> str:
    payload = candidate.payload
    if payload.original_url:
        if "mail.google.com" in payload.original_url:
            return "url:" + payload.original_url.strip().lower()
        return "url:" + _canonical_url(payload.original_url)
    native_id = (
        payload.metadata.get("gmail_message_id")
        or payload.metadata.get("podcast_episode_id")
        or payload.id
    )
    return f"{payload.source_type}:{native_id}"


def _canonical_url(url: str) -> str:
    parsed = urlparse(url.strip())
    query_items = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=False):
        if not key.lower().startswith("utm_"):
            query_items.append((key, value))
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", urlencode(query_items), ""))


def _elapsed_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def _weight_candidates_by_adapter_fit(
    *,
    profile: TopicProfile,
    adapter: SourceAdapter,
    candidates: list[Candidate],
) -> list[Candidate]:
    profile_signals = _derive_topic_signals(profile)
    if not candidates or not profile_signals:
        return candidates
    bonus = _adapter_signal_bonus(profile_signals=profile_signals, adapter_good_for=adapter.good_for)
    if bonus <= 0:
        return candidates
    weighted = []
    for candidate in candidates:
        weighted.append(replace(candidate, score=min(1.0, max(0.0, candidate.score + bonus)))
        )
    return weighted


def _derive_topic_signals(profile: TopicProfile) -> set[str]:
    profile_text = " ".join(
        [
            str(profile.statement or ""),
            str(profile.scope or ""),
            " ".join(profile.keywords),
            " ".join(profile.subtopics),
        ]
    ).lower()
    signals: set[str] = set()
    for signal, terms in _GOOD_FOR_SIGNAL_MAP.items():
        if any(term in profile_text for term in terms):
            signals.add(signal)

    if profile.depth == "practitioner":
        signals.update({"deep_context", "primary_sources"})
    if profile.recency_weighting == "breaking":
        signals.update({"breaking_news", "fresh_sources"})
    elif profile.recency_weighting in {"last_year", "all_available"}:
        signals.add("broad_discovery")
    return signals


def _adapter_signal_bonus(profile_signals: set[str], adapter_good_for: tuple[str, ...]) -> float:
    if not profile_signals:
        return 0.0
    matching = len(set(adapter_good_for).intersection(profile_signals))
    if matching <= 0:
        return 0.0
    return min(0.18, matching * 0.045)


def _candidate_title(c: Candidate) -> str:
    metadata = c.payload.metadata or {}
    title = (
        metadata.get("title")
        or metadata.get("link_text")
        or metadata.get("youtube_title")
        or metadata.get("podcast_title")
        or metadata.get("subject")
        or metadata.get("parent_subject")
    )
    if title:
        title_str = str(title).strip()
        if title_str.lower() not in {"", "approved gmail newsletter item.", "approved gmail newsletter item", "candidate item", "excluded candidate"}:
            return title_str
    if c.payload.source_name:
        return c.payload.source_name
    if c.payload.original_url:
        from urllib.parse import urlparse
        try:
            parsed = urlparse(c.payload.original_url)
            host = parsed.netloc.removeprefix("www.").strip()
            if host:
                return host
        except Exception:
            pass
    return c.reason or "Source item"
