"""Evidence-backed brief evaluation across quality, cost, and user outcomes."""

from __future__ import annotations

import math
import uuid
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional

from backend.agents.research.types import BriefEvaluation
from backend.app.db.research import save_brief_evaluation
from backend.app.services.story_clustering import cluster_story_candidates

_MAX_FEEDBACK_REASON_CHARS = 160
_DEFAULT_SOURCE_TARGET = 4
_EXPERIMENT_CORE_DIMENSIONS = {
    "evidence_quality",
    "source_diversity",
    "uniqueness_score",
}
_EXPERIMENT_SUPPORTING_DIMENSIONS = {
    "objective_coverage",
    "novelty_score",
    "query_efficiency",
    "reading_target_adherence",
    "user_feedback_score",
}


def _score(value: Any, fallback: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(numeric):
        return fallback
    return round(max(0.0, min(1.0, numeric)), 4)


def _nonnegative(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, numeric), 6) if math.isfinite(numeric) else 0.0


def _bounded_reason(reason: Optional[str]) -> Optional[str]:
    clean = " ".join(str(reason or "").split())
    return clean[:_MAX_FEEDBACK_REASON_CHARS] or None


def _average(values: Iterable[float], fallback: float) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return round(mean(clean), 4) if clean else fallback


def _objective_coverage(
    items: List[Dict[str, Any]],
    context: Mapping[str, Any],
    quality: float,
) -> float:
    raw_objectives = context.get("objectives", [])
    if isinstance(raw_objectives, str):
        raw_objectives = [raw_objectives]
    objectives = [
        str(value).strip().casefold()
        for value in raw_objectives
        if str(value).strip()
    ]
    if not objectives:
        return _score((len(items) / 10.0) * quality)
    corpus = " ".join(
        " ".join(
            str(item.get(key) or "")
            for key in ("title", "summary", "excerpt", "text")
        ).casefold()
        for item in items
    )
    return _score(sum(objective in corpus for objective in objectives) / len(objectives))


def _unsupported_claim_rate(
    items: List[Dict[str, Any]],
) -> tuple[float, bool]:
    unsupported = 0.0
    total = 0.0
    for item in items:
        item_total = _nonnegative(item.get("claim_count") or item.get("total_claims"))
        item_unsupported = _nonnegative(item.get("unsupported_claims"))
        if item_total:
            total += item_total
            unsupported += min(item_total, item_unsupported)
        elif item.get("supported") is False:
            total += 1
            unsupported += 1
        elif item.get("supported") is True:
            total += 1
    return (_score(unsupported / total), True) if total else (0.0, False)


def _query_efficiency(items: List[Dict[str, Any]], context: Mapping[str, Any]) -> float:
    attempts = int(_nonnegative(context.get("query_attempt_count")))
    useful = int(_nonnegative(context.get("productive_query_count")))
    if attempts:
        return _score(useful / attempts)
    attributed = {
        str(item.get("adaptive_query_attempt_id") or "").strip()
        for item in items
        if str(item.get("adaptive_query_attempt_id") or "").strip()
    }
    return 1.0 if items and attributed else 0.5 if items else 0.0


def _source_failure_rate(context: Mapping[str, Any]) -> float:
    selected = int(_nonnegative(context.get("selected_source_count")))
    failed = int(_nonnegative(context.get("failed_source_count")))
    return _score(failed / selected) if selected else 0.0


def _reading_target_adherence(
    items: List[Dict[str, Any]],
    context: Mapping[str, Any],
) -> float:
    explicit = [
        _score(item["reading_target_match"])
        for item in items
        if item.get("reading_target_match") is not None
    ]
    if explicit:
        return _average(explicit, 0.0)
    word_counts = [
        int(_nonnegative(item.get("word_count")))
        for item in items
        if _nonnegative(item.get("word_count")) > 0
    ]
    if not word_counts:
        return 0.5 if items else 0.0
    target = str(context.get("reading_target") or "informed-generalist")
    if target == "practitioner":
        return _average([min(1.0, count / 700.0) for count in word_counts], 0.0)
    return _average(
        [1.0 if 200 <= count <= 1_200 else 0.5 if count < 1_800 else 0.0 for count in word_counts],
        0.0,
    )


def _composite_score(evaluation: BriefEvaluation) -> float:
    positive = (
        0.20 * evaluation.objective_coverage
        + 0.18 * evaluation.evidence_quality
        + 0.10 * evaluation.source_diversity
        + 0.10 * evaluation.uniqueness_score
        + 0.10 * evaluation.novelty_score
        + 0.08 * evaluation.query_efficiency
        + 0.08 * evaluation.reading_target_adherence
        + 0.10 * (
            evaluation.user_feedback_score
            if evaluation.user_feedback_score is not None
            else 0.5
        )
    )
    risk_penalty = (
        0.04 * evaluation.unsupported_claim_rate
        + 0.02 * evaluation.source_failure_rate
    )
    return _score(positive - risk_penalty)


def evaluate_completed_brief(
    exploration_id: str,
    included_items: List[Dict[str, Any]],
    user_rating: Optional[int] = None,
    feedback_reason: Optional[str] = None,
    *,
    context: Optional[Mapping[str, Any]] = None,
) -> BriefEvaluation:
    """Evaluate one completed brief using bounded, reproducible measurements.

    Cost fields are retained as raw non-negative measurements. They are exposed
    beside quality dimensions rather than silently folded into a subjective
    score, so experiment policy can set its own operational guardrails.
    """
    if user_rating is not None and not 1 <= int(user_rating) <= 5:
        raise ValueError("user_rating must be between 1 and 5")
    context = dict(context or {})
    items = [dict(item) for item in included_items if isinstance(item, dict)]
    sources = {
        str(item.get("source_name") or item.get("adapter")).strip()
        for item in items
        if str(item.get("source_name") or item.get("adapter") or "").strip()
    }
    source_target = max(
        1,
        int(_nonnegative(context.get("selected_source_count"))) or _DEFAULT_SOURCE_TARGET,
    )
    source_diversity = _score(len(sources) / source_target)
    quality = _average(
        [_score(item.get("evidence_score", item.get("score", 0.5)), 0.5) for item in items],
        0.0,
    )
    uniqueness = (
        round(len(cluster_story_candidates(items)) / len(items), 2)
        if items
        else 0.0
    )
    novelty_measurements = [
        _score(
            item.get("novelty_score")
            if item.get("novelty_score") is not None
            else 0.0
        )
        for item in items
        if item.get("novelty_score") is not None
        or item.get("previously_seen") is True
    ]
    novelty = _average(novelty_measurements, 0.0)
    unsupported_claim_rate, claims_measured = _unsupported_claim_rate(items)
    raw_model_cost = (
        context.get("model_cost")
        if context.get("model_cost") is not None
        else context.get("model_cost_usd")
    )
    feedback_score = (
        _score((int(user_rating) - 1) / 4.0)
        if user_rating is not None
        else None
    )
    evaluation = BriefEvaluation(
        evaluation_id=str(uuid.uuid4()),
        exploration_id=exploration_id,
        objective_coverage=_objective_coverage(items, context, quality),
        evidence_quality=quality,
        source_diversity=source_diversity,
        duplication_score=uniqueness,
        uniqueness_score=uniqueness,
        novelty_score=novelty,
        unsupported_claim_rate=unsupported_claim_rate,
        query_efficiency=_query_efficiency(items, context),
        source_failure_rate=_source_failure_rate(context),
        reading_target_adherence=_reading_target_adherence(items, context),
        user_feedback_score=feedback_score,
        model_cost=_nonnegative(raw_model_cost),
        time_cost_seconds=_nonnegative(
            context.get("time_cost_seconds")
            or context.get("duration_seconds")
        ),
        composite_score=0.0,
        metrics={
            "included_item_count": len(items),
            "unique_source_count": len(sources),
            "selected_source_count": int(
                _nonnegative(context.get("selected_source_count"))
            ),
            "failed_source_count": int(
                _nonnegative(context.get("failed_source_count"))
            ),
            "query_attempt_count": int(
                _nonnegative(context.get("query_attempt_count"))
            ),
            "productive_query_count": int(
                _nonnegative(context.get("productive_query_count"))
            ),
            "model_call_count": int(
                _nonnegative(context.get("model_call_count"))
            ),
            "measured_dimensions": {
                "novelty": bool(novelty_measurements),
                "unsupported_claim_rate": claims_measured,
                "model_cost": raw_model_cost is not None,
            },
            "experiment_measured_dimensions": {
                "objective_coverage": bool(context.get("objectives")),
                "evidence_quality": any(
                    item.get("evidence_score") is not None
                    or item.get("score") is not None
                    for item in items
                ),
                "source_diversity": bool(sources)
                and int(_nonnegative(context.get("selected_source_count"))) > 0,
                "uniqueness_score": bool(items),
                "novelty_score": bool(novelty_measurements),
                "query_efficiency": int(
                    _nonnegative(context.get("query_attempt_count"))
                )
                > 0
                or any(
                    str(item.get("adaptive_query_attempt_id") or "").strip()
                    for item in items
                ),
                "reading_target_adherence": any(
                    item.get("reading_target_match") is not None
                    or _nonnegative(item.get("word_count")) > 0
                    for item in items
                ),
                "user_feedback_score": user_rating is not None,
            },
            "experiment_evidence_version": 1,
        },
        user_rating=int(user_rating) if user_rating is not None else None,
        feedback_reason=_bounded_reason(feedback_reason),
    )
    evaluation.composite_score = _composite_score(evaluation)
    save_brief_evaluation(evaluation)
    return evaluation


def evaluation_score(evaluation: BriefEvaluation) -> float:
    """Return the comparable quality score used by strategy experiments."""
    if not evaluation.composite_score and not evaluation.metrics:
        # Compatibility for evaluations created before the expanded scorecard.
        return _score(evaluation.evidence_quality)
    return evaluation.composite_score or _composite_score(evaluation)


def evaluation_has_experiment_evidence(evaluation: BriefEvaluation) -> bool:
    """Return whether a scorecard contains enough measured data for learning."""
    measured = evaluation.metrics.get("experiment_measured_dimensions")
    if not isinstance(measured, dict):
        return False
    dimensions = {
        str(key)
        for key, value in measured.items()
        if bool(value)
    }
    return (
        int(evaluation.metrics.get("experiment_evidence_version") or 0) == 1
        and _EXPERIMENT_CORE_DIMENSIONS.issubset(dimensions)
        and bool(_EXPERIMENT_SUPPORTING_DIMENSIONS & dimensions)
    )
