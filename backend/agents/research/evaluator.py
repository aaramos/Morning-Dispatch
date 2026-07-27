"""Brief evaluation engine for measuring objective coverage and evidence quality."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from backend.agents.research.types import BriefEvaluation
from backend.app.db.research import save_brief_evaluation
from backend.app.services.story_clustering import cluster_story_candidates


def evaluate_completed_brief(
    exploration_id: str,
    included_items: List[Dict[str, Any]],
    user_rating: Optional[int] = None,
    feedback_reason: Optional[str] = None,
) -> BriefEvaluation:
    """Evaluate a completed brief across coverage, quality, diversity, and duplication."""
    if not included_items:
        evaluation = BriefEvaluation(
            evaluation_id=str(uuid.uuid4()),
            exploration_id=exploration_id,
            objective_coverage=0.0,
            evidence_quality=0.0,
            source_diversity=0.0,
            duplication_score=0.0,
            user_rating=user_rating,
            feedback_reason=feedback_reason,
        )
        save_brief_evaluation(evaluation)
        return evaluation

    sources = {item.get("source_name") or item.get("adapter") for item in included_items if item.get("source_name") or item.get("adapter")}
    diversity_score = min(1.0, len(sources) / 4.0)

    scores = [float(item.get("score") or 0.5) for item in included_items]
    quality_score = sum(scores) / len(scores) if scores else 0.5

    # Estimate objective coverage based on article count and quality
    coverage_score = min(1.0, (len(included_items) / 10.0) * quality_score)
    # A score of 1.0 means every included item is structurally unique.
    duplication_score = len(cluster_story_candidates(included_items)) / len(included_items)

    evaluation = BriefEvaluation(
        evaluation_id=str(uuid.uuid4()),
        exploration_id=exploration_id,
        objective_coverage=round(coverage_score, 2),
        evidence_quality=round(quality_score, 2),
        source_diversity=round(diversity_score, 2),
        duplication_score=round(duplication_score, 2),
        user_rating=user_rating,
        feedback_reason=feedback_reason,
    )
    save_brief_evaluation(evaluation)
    return evaluation
