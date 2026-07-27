"""Exploration build executor with source-only retry and batching."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from backend.app.services.pipeline_budget import PipelineBudgetTracker
from backend.app.services.source_retry import SourceArtifactCache
from backend.app.services.story_clustering import cluster_story_candidates

logger = logging.getLogger(__name__)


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
