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
    retry_eligibility: tuple[dict[str, Any], ...]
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
        self._fingerprints[source] = artifact_fingerprint(candidates)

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
        after = artifact_fingerprint(observed_candidates)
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
    total_target_met: bool = False,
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
    retry_eligibility: list[dict[str, Any]] = []
    for lane in lanes:
        status, measured_count = source_statuses.get(
            lane.source,
            ("missing", 0),
        )
        status_starved = status in {
            "missing",
            "failed",
            "timed_out",
            "skipped",
            "starved",
        }
        floor_unsatisfied = measured_count < lane.minimum_items
        starved = status_starved or floor_unsatisfied
        if not starved:
            continue
        required = lane.priority == "required" or lane.minimum_items > 0
        eligible = required or not total_target_met
        if floor_unsatisfied and lane.minimum_items > 0:
            trigger = "required_floor_unsatisfied"
            reason_code = "required_floor_unsatisfied"
        elif required:
            trigger = "required_lane_starved"
            reason_code = "required_lane_unsatisfied"
        elif not total_target_met:
            trigger = "total_target_unmet"
            reason_code = "total_target_unmet"
        else:
            trigger = "source_starvation"
            reason_code = "target_met_non_required_lane"
        retry_eligibility.append(
            {
                "source": lane.source,
                "lane_priority": lane.priority,
                "required_floor": lane.minimum_items,
                "measured_count": measured_count,
                "status": status,
                "trigger": trigger,
                "eligible": eligible,
                "reason_code": reason_code,
            }
        )
        if not eligible:
            if lane.priority == "optional":
                optional.append(lane.source)
            continue
        retryable.append(lane.source)
    if budget_stop_reason:
        retry_eligibility = [
            {
                **item,
                "eligible": False,
                "reason_code": "retry_budget_exhausted",
            }
            for item in retry_eligibility
        ]
        return SourceRetryPlan(
            lanes=lanes,
            retry_sources=(),
            skipped_optional_sources=tuple(optional),
            retry_eligibility=tuple(retry_eligibility),
            stop_reason=budget_stop_reason,
        )
    if not retryable:
        reason = (
            "target_met_non_required_lane"
            if retry_eligibility
            else "no_retry_required"
        )
        return SourceRetryPlan(
            lanes=lanes,
            retry_sources=(),
            skipped_optional_sources=tuple(optional),
            retry_eligibility=tuple(retry_eligibility),
            stop_reason=reason,
        )
    return SourceRetryPlan(
        lanes=lanes,
        retry_sources=tuple(retryable),
        skipped_optional_sources=tuple(optional),
        retry_eligibility=tuple(retry_eligibility),
    )


def artifact_fingerprint(artifacts: List[Dict[str, Any]]) -> str:
    payload = json.dumps(
        artifacts,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def artifact_reuse_record(
    source: str,
    before: List[Dict[str, Any]],
    after: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build canonical before/after proof for one source-local stage."""
    before_sha256 = artifact_fingerprint(before)
    after_sha256 = artifact_fingerprint(after)
    return {
        "source": source,
        "artifact_count": len(before),
        "before_sha256": before_sha256,
        "after_sha256": after_sha256,
        "byte_for_byte": before_sha256 == after_sha256,
    }
