"""Exploration build executor with source-only retry and batching."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from backend.agents.discovery.types import DiscoveryResult, TopicProfile
from backend.agents.librarian.articles import (
    ArticleFetchResult,
    canonicalize_url,
)
from backend.app.services import brief_settings
from backend.app.services.pipeline_budget import PipelineBudgetTracker
from backend.app.services.source_retry import (
    SourceArtifactCache,
    plan_source_only_retry,
)
from backend.app.services.story_clustering import cluster_story_candidates

logger = logging.getLogger(__name__)

RetryDiscovery = Callable[
    [tuple[str, ...]],
    Awaitable[DiscoveryResult],
]


@dataclass(frozen=True)
class V2DiscoveryExecution:
    discovery: DiscoveryResult
    evidence: dict[str, Any]


def execute_exploration_build(
    exploration_id: str,
    selected_sources: Dict[str, bool],
    discovery_results: Dict[str, List[Dict[str, Any]]],
    target_count: int = 15,
    budget_tracker: Optional[PipelineBudgetTracker] = None,
) -> Dict[str, Any]:
    """Execute exploration candidate compilation with pre-ranking story clustering and target enforcement."""
    tracker = budget_tracker or PipelineBudgetTracker()
    cache = SourceArtifactCache()

    for source, candidates in discovery_results.items():
        cache.store_source_results(source, candidates, status="success" if candidates else "empty")

    all_raw: List[Dict[str, Any]] = []
    for cand_list in discovery_results.values():
        all_raw.extend(cand_list)

    # 1. Pre-ranking duplicate story clustering
    clustered = cluster_story_candidates(all_raw)

    # 2. Enforce global target count
    final_candidates = clustered[:target_count]

    return {
        "exploration_id": exploration_id,
        "total_discovered": len(all_raw),
        "total_clustered": len(clustered),
        "final_included_count": len(final_candidates),
        "items": final_candidates,
        "model_calls_made": tracker.current_model_calls,
    }


async def execute_v2_source_retry(
    *,
    profile: TopicProfile,
    source_selection: Dict[str, bool],
    initial: DiscoveryResult,
    retry_discovery: RetryDiscovery,
    budget_tracker: PipelineBudgetTracker,
    starved_sources: tuple[str, ...] | None = None,
    total_target_met: bool = False,
) -> V2DiscoveryExecution:
    """Retry only starved required/preferred lanes and preserve other artifacts."""
    priorities = classify_source_lanes(profile, source_selection)
    limits = (
        profile.content_limits
        if isinstance(profile.content_limits, dict)
        else {}
    )
    floors = {
        source: brief_settings.source_min_items(source, limits)
        for source, enabled in source_selection.items()
        if enabled
    }
    statuses = {
        status.name: (status.status, int(status.candidate_count))
        for status in initial.statuses
    }
    if starved_sources is not None:
        forced = set(starved_sources)
        statuses = {
            source: (
                ("starved", 0)
                if source in forced
                else status
            )
            for source, status in statuses.items()
        }
    budget_stop = budget_tracker.exhausted_reason()
    plan = plan_source_only_retry(
        lane_priorities=priorities,
        source_statuses=statuses,
        source_floors=floors,
        budget_stop_reason=budget_stop,
        total_target_met=total_target_met,
    )
    cache = SourceArtifactCache()
    for source in priorities:
        source_candidates = [
            candidate.to_dict()
            for candidate in initial.candidates
            if candidate.adapter == source
        ]
        status, _count = statuses.get(source, ("missing", 0))
        cache.store_source_results(
            source,
            source_candidates,
            status=(
                "success"
                if source_candidates
                else status
            ),
        )

    remaining_rounds = max(
        0,
        budget_tracker.max_probe_rounds
        - budget_tracker.current_probe_rounds,
    )
    retry_sources = plan.retry_sources[:remaining_rounds]
    deferred_for_budget = plan.retry_sources[remaining_rounds:]
    base_evidence: dict[str, Any] = {
        "lane_classification": {
            lane.source: lane.priority
            for lane in plan.lanes
        },
        "source_floors": floors,
        "retry_scope": "none",
        "full_pipeline_retries": 0,
        "retried_sources": [],
        "reused_sources": sorted(
            source
            for source, (_status, count) in statuses.items()
            if count > 0
        ),
        "skipped_optional_sources": list(plan.skipped_optional_sources),
        "retry_eligibility": [
            dict(item)
            for item in plan.retry_eligibility
        ],
        "deferred_for_budget": list(deferred_for_budget),
        "artifact_fingerprints": cache.reuse_evidence(priorities),
        "initial_candidate_count": len(initial.candidates),
        "retry_candidate_count": 0,
        "measured_gain": 0,
        "stop_reason": plan.stop_reason,
        "reuse_not_applicable": True,
        "artifact_reuse": {
            "discovery": "successful source artifacts retained",
            "fetch": "executed once after source retry",
            "translation": "executed once after early rank",
            "enrichment": "executed once in batches",
            "audit": "executed once after global merge",
        },
    }
    if not retry_sources:
        if deferred_for_budget:
            base_evidence["stop_reason"] = (
                budget_tracker.exhausted_reason()
                or "query_budget_exhausted"
            )
        return V2DiscoveryExecution(initial, base_evidence)

    retry_started = budget_tracker.refresh_elapsed()
    retried = await retry_discovery(tuple(retry_sources))
    retry_seconds = max(
        0.0,
        budget_tracker.refresh_elapsed() - retry_started,
    )
    budget_tracker.record_probe_rounds(len(retry_sources))
    budget_tracker.record_stage(
        "discovery_retry",
        retry_seconds,
        attempt=2,
        scope="source_only",
    )
    merged = merge_discovery_results(
        initial,
        retried,
        retry_sources=retry_sources,
    )
    before_identities = {
        identity
        for candidate in initial.candidates
        if candidate.adapter in retry_sources
        if (identity := _candidate_identity(candidate)) is not None
    }
    after_identities = {
        identity
        for candidate in retried.candidates
        if candidate.adapter in retry_sources
        if (identity := _candidate_identity(candidate)) is not None
    }
    after = len(after_identities)
    gain = len(after_identities - before_identities)
    preserved_retry_sources = sorted(
        source
        for source in retry_sources
        if any(
            candidate.adapter == source
            for candidate in initial.candidates
        )
        and not any(
            candidate.adapter == source
            for candidate in retried.candidates
        )
    )
    reused_sources = sorted(
        source
        for source in priorities
        if source not in retry_sources
        and statuses.get(source, ("missing", 0))[1] > 0
    )
    discovery_reuse = [
        cache.verify_reuse(
            source,
            [
                candidate.to_dict()
                for candidate in merged.candidates
                if candidate.adapter == source
            ],
        )
        for source in reused_sources
    ]
    preserved_retry_artifacts = [
        cache.verify_reuse(
            source,
            [
                candidate.to_dict()
                for candidate in merged.candidates
                if candidate.adapter == source
            ],
        )
        for source in preserved_retry_sources
    ]
    source_artifact_reuse_observed = (
        bool(discovery_reuse)
        and all(
            record["byte_for_byte"] is True
            for record in discovery_reuse
        )
    )
    verified_discovery_count = (
        sum(int(record["artifact_count"]) for record in discovery_reuse)
        if source_artifact_reuse_observed
        else 0
    )
    base_evidence.update(
        {
            "retry_scope": "source_only",
            "full_pipeline_retries": 0,
            "retried_sources": list(retry_sources),
            "reused_sources": reused_sources,
            "attempt_two_source_scope": {
                "enabled_sources": list(retry_sources),
                "excluded_reused_sources": reused_sources,
                "disjoint_from_reused_sources": set(retry_sources).isdisjoint(
                    reused_sources
                ),
            },
            "reused_artifacts": {
                "discovery": discovery_reuse,
            },
            "preserved_retry_sources": preserved_retry_sources,
            "preserved_retry_artifacts": preserved_retry_artifacts,
            "reused_artifact_counts": {
                "discovery": verified_discovery_count,
            },
            "source_artifact_reuse_observed": source_artifact_reuse_observed,
            "reuse_not_applicable": not reused_sources,
            "retry_candidate_count": after,
            "merged_candidate_count": len(merged.candidates),
            "measured_gain": gain,
            "stop_reason": (
                "retry_completed"
                if gain > 0
                else "no_measured_gain"
            ),
        }
    )
    return V2DiscoveryExecution(merged, base_evidence)


def classify_source_lanes(
    profile: TopicProfile,
    source_selection: Dict[str, bool],
) -> Dict[str, str]:
    """Resolve required/preferred/optional without mutating source selection."""
    selected = {
        source
        for source, enabled in source_selection.items()
        if enabled
    }
    requested = {
        str(item.get("adapter") or "").strip()
        for item in profile.requested_sources
        if str(item.get("adapter") or "").strip()
    }
    limits = profile.content_limits if isinstance(profile.content_limits, dict) else {}
    explicit_floors = limits.get("min_items")
    explicit_floors = (
        explicit_floors
        if isinstance(explicit_floors, dict)
        else {}
    )
    execution = (
        profile.pipeline_limits
        if isinstance(profile.pipeline_limits, dict)
        else {}
    )
    required = requested | _source_names(execution.get("required_sources"))
    optional = _source_names(execution.get("optional_sources"))
    preferred = _source_names(execution.get("preferred_sources"))
    for source, raw_floor in explicit_floors.items():
        try:
            floor = int(raw_floor)
        except (TypeError, ValueError):
            continue
        if floor > 0:
            required.add(str(source))
        elif floor == 0:
            optional.add(str(source))
    priorities: dict[str, str] = {}
    for source in sorted(selected):
        if source in required:
            priorities[source] = "required"
        elif source in optional:
            priorities[source] = "optional"
        elif not preferred or source in preferred:
            priorities[source] = "preferred"
        else:
            priorities[source] = "optional"
    return priorities


def merge_discovery_results(
    initial: DiscoveryResult,
    retried: DiscoveryResult,
    *,
    retry_sources: tuple[str, ...],
) -> DiscoveryResult:
    """Replace productive retry lanes while preserving prior real artifacts."""
    retry_set = set(retry_sources)
    productive_retry_sources = {
        candidate.adapter for candidate in retried.candidates
    }
    replaced_sources = retry_set & productive_retry_sources
    candidates = (
        *(
            candidate
            for candidate in initial.candidates
            if candidate.adapter not in replaced_sources
        ),
        *(
            candidate
            for candidate in retried.candidates
            if candidate.adapter in retry_set
        ),
    )
    retry_statuses = {
        status.name: status
        for status in retried.statuses
        if status.name in replaced_sources
    }
    statuses = tuple(
        retry_statuses.get(status.name, status)
        for status in initial.statuses
    )
    missing_statuses = tuple(
        status
        for source, status in retry_statuses.items()
        if source not in {item.name for item in statuses}
    )
    return DiscoveryResult(
        profile=retried.profile,
        candidates=tuple(candidates),
        statuses=(*statuses, *missing_statuses),
        exclusions=(*initial.exclusions, *retried.exclusions),
        notes=(*initial.notes, *retried.notes),
    )


def select_early_rank_candidates(
    results: List[ArticleFetchResult],
    *,
    profile: TopicProfile,
    max_candidates: int,
    adapter_for_result: Callable[[ArticleFetchResult], str],
) -> tuple[List[ArticleFetchResult], dict[str, Any]]:
    """Bound model work while preserving the configured global and source floors."""
    limits = profile.content_limits if isinstance(profile.content_limits, dict) else {}
    raw_target = limits.get("target_items") or limits.get("total_items") or 15
    try:
        target = max(1, int(raw_target))
    except (TypeError, ValueError):
        target = 15
    selected_sources = [
        source
        for source, enabled in profile.source_selection.items()
        if enabled
    ]
    floors = {
        source: brief_settings.source_min_items(source, limits)
        for source in selected_sources
    }
    floor_total = sum(floors.values())
    # Two candidates per target slot leaves room for downstream audit/editorial
    # attrition without sending the entire discovery pool to models.
    budget = min(
        max(1, int(max_candidates)),
        max(target * 2, floor_total),
    )
    selected_indexes: set[int] = set()
    floor_selected: dict[str, int] = {}
    for source in selected_sources:
        needed = floors[source]
        for index, result in enumerate(results):
            if needed <= 0:
                break
            if index in selected_indexes:
                continue
            if adapter_for_result(result) != source:
                continue
            if result.tier == "dropped":
                continue
            selected_indexes.add(index)
            floor_selected[source] = floor_selected.get(source, 0) + 1
            needed -= 1
    for index, result in enumerate(results):
        if len(selected_indexes) >= budget:
            break
        if index in selected_indexes or result.tier == "dropped":
            continue
        selected_indexes.add(index)
    selected = [
        result
        for index, result in enumerate(results)
        if index in selected_indexes
    ]
    return selected, {
        "input_count": len(results),
        "selected_count": len(selected),
        "global_target": target,
        "model_candidate_budget": budget,
        "source_floors": floors,
        "floor_selected": floor_selected,
    }


def enforce_global_target_with_floors(
    results: List[ArticleFetchResult],
    *,
    profile: TopicProfile,
    adapter_for_result: Callable[[ArticleFetchResult], str],
) -> List[ArticleFetchResult]:
    """Cap final included stories while never displacing a configured source floor."""
    limits = profile.content_limits if isinstance(profile.content_limits, dict) else {}
    raw_target = limits.get("target_items") or limits.get("total_items")
    if raw_target is None:
        return results
    try:
        target = max(1, int(raw_target))
    except (TypeError, ValueError):
        return results
    active_indexes = [
        index
        for index, result in enumerate(results)
        if result.tier != "dropped"
    ]
    if len(active_indexes) <= target:
        return results
    floors = {
        source: brief_settings.source_min_items(source, limits)
        for source, enabled in profile.source_selection.items()
        if enabled
    }
    protected: set[int] = set()
    for source, floor in floors.items():
        candidates = [
            index
            for index in active_indexes
            if adapter_for_result(results[index]) == source
        ]
        protected.update(candidates[:floor])
    effective_target = max(target, len(protected))
    kept = set(protected)
    for index in active_indexes:
        if len(kept) >= effective_target:
            break
        kept.add(index)
    return [
        (
            result
            if result.tier == "dropped" or index in kept
            else _drop_for_global_target(result)
        )
        for index, result in enumerate(results)
    ]


def _source_names(value: Any) -> set[str]:
    if not isinstance(value, (list, tuple, set)):
        return set()
    return {
        str(item).strip()
        for item in value
        if str(item).strip()
    }


def _candidate_identity(candidate: Any) -> str | None:
    payload = getattr(candidate, "payload", None)
    metadata = getattr(payload, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    adapter = str(getattr(candidate, "adapter", "") or "").strip()
    source_type = str(
        getattr(payload, "source_type", "") or ""
    ).strip()
    hacker_news_object_id = str(
        metadata.get("hn_object_id") or ""
    ).strip()
    if adapter == "hacker_news" and hacker_news_object_id:
        return (
            f"adapter:{adapter}|source_type:{source_type}"
            f"|hn_object_id:{hacker_news_object_id}"
        )
    url = str(
        metadata.get("canonical_url")
        or getattr(payload, "original_url", None)
        or ""
    ).strip()
    if url:
        return (
            f"adapter:{adapter}|source_type:{source_type}"
            f"|url:{canonicalize_url(url)}"
        )
    return None


def _drop_for_global_target(
    result: ArticleFetchResult,
) -> ArticleFetchResult:
    from dataclasses import replace

    return replace(
        result,
        tier="dropped",
        metadata={
            **dict(result.metadata or {}),
            "agentic_drop_reason": "global_target",
        },
    )
