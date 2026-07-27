"""Source-only retry execution and artifact cache manager."""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Dict, List

from backend.app.services.story_clustering import cluster_story_candidates

logger = logging.getLogger(__name__)


class SourceArtifactCache:
    """Stores source-local discovery, fetch, and enrichment artifacts for byte-for-byte reuse."""

    def __init__(self) -> None:
        self._source_candidates: Dict[str, List[Dict[str, Any]]] = {}
        self._source_status: Dict[str, str] = {}

    def store_source_results(self, source: str, candidates: List[Dict[str, Any]], status: str = "success") -> None:
        self._source_candidates[source] = copy.deepcopy(candidates)
        self._source_status[source] = status

    def get_source_results(self, source: str) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._source_candidates.get(source, []))

    def is_source_successful(self, source: str) -> bool:
        return self._source_status.get(source) == "success"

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
