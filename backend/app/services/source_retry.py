"""Source-only retry execution and artifact cache manager."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List

from backend.app.services.story_clustering import cluster_story_candidates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceLane:
    source: str
    priority: str
    minimum_items: int = 0


@dataclass(frozen=True)
class SourceRetryPlan:
    lanes: tuple[SourceLane, ...]
    retry_sources: tuple[str, ...]
    skipped_optional_sources: tuple[str, ...]
    stop_reason: str | None = None


class SourceArtifactCache:
    """Stores source-local discovery, fetch, and enrichment artifacts for byte-for-byte reuse."""

    def __init__(self) -> None:
        self._source_candidates: Dict[str, List[Dict[str, Any]]] = {}
        self._source_status: Dict[str, str] = {}
        self._fingerprints: Dict[str, str] = {}

    def store_source_results(self, source: str, candidates: List[Dict[str, Any]], status: str = "success") -> None:
        self._source_candidates[source] = copy.deepcopy(candidates)
        self._source_status[source] = status
        self._fingerprints[source] = _artifact_fingerprint(candidates)

    def get_source_results(self, source: str) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._source_candidates.get(source, []))

    def is_source_successful(self, source: str) -> bool:
        return self._source_status.get(source) == "success"

    def fingerprint(self, source: str) -> str | None:
        return self._fingerprints.get(source)

    def reuse_evidence(self, sources: Iterable[str]) -> dict[str, str]:
        return {
            source: fingerprint
            for source in sources
            if (fingerprint := self.fingerprint(source)) is not None
        }

    def verify_reuse(
        self,
        source: str,
        observed_candidates: List[Dict[str, Any]],
    ) -> dict[str, Any]:
        """Return persisted-safe proof that a source artifact was unchanged."""
        cached_candidates = self.get_source_results(source)
        before = self.fingerprint(source)
        after = _artifact_fingerprint(observed_candidates)
        return {
            "source": source,
            "artifact_count": len(cached_candidates),
            "before_sha256": before,
            "after_sha256": after,
            "byte_for_byte": before is not None and before == after,
        }

    def execute_source_retry(
        self,
        failed_sources: List[str],
        retry_func: Callable[[str], List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Retry only failed source lanes, preserving successful lanes byte-for-byte, and recomputing global story clustering."""
        for src in failed_sources:
            logger.info("Executing source-only retry for lane: %s", src)
            try:
                new_cand = retry_func(src)
                self.store_source_results(src, new_cand, status="success" if new_cand else "empty")
            except Exception as exc:
                logger.error("Source retry failed for lane %s: %s", src, exc)
                self._source_status[src] = "failed"

        # Recompute global merge, story clustering, and ranking
        all_candidates: List[Dict[str, Any]] = []
        for cand_list in self._source_candidates.values():
            all_candidates.extend(cand_list)

        return cluster_story_candidates(all_candidates)


def plan_source_only_retry(
    *,
    lane_priorities: Dict[str, str],
    source_statuses: Dict[str, tuple[str, int]],
    source_floors: Dict[str, int] | None = None,
    budget_stop_reason: str | None = None,
) -> SourceRetryPlan:
    """Classify retryable lanes without turning optional starvation into work."""
    floors = source_floors or {}
    lanes = tuple(
        SourceLane(
            source=source,
            priority=priority,
            minimum_items=max(0, int(floors.get(source, 0))),
        )
        for source, priority in sorted(lane_priorities.items())
    )
    optional: list[str] = []
    retryable: list[str] = []
    for lane in lanes:
        status, measured_count = source_statuses.get(
            lane.source,
            ("missing", 0),
        )
        starved = status in {"missing", "failed", "timed_out", "skipped"} or (
            measured_count < lane.minimum_items
        )
        if not starved:
            continue
        if lane.priority == "optional":
            optional.append(lane.source)
        else:
            retryable.append(lane.source)
    if budget_stop_reason:
        return SourceRetryPlan(
            lanes=lanes,
            retry_sources=(),
            skipped_optional_sources=tuple(optional),
            stop_reason=budget_stop_reason,
        )
    if not retryable:
        reason = (
            "optional_source_starvation"
            if optional
            else "no_retry_required"
        )
        return SourceRetryPlan(
            lanes=lanes,
            retry_sources=(),
            skipped_optional_sources=tuple(optional),
            stop_reason=reason,
        )
    return SourceRetryPlan(
        lanes=lanes,
        retry_sources=tuple(retryable),
        skipped_optional_sources=tuple(optional),
    )


def _artifact_fingerprint(candidates: List[Dict[str, Any]]) -> str:
    payload = json.dumps(
        candidates,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
