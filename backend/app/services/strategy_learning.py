"""Production-facing strategy learning, activation, and experiment orchestration."""

from __future__ import annotations

import re
from inspect import Parameter, signature
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Mapping

from backend.agents.research.experiments import StrategyExperimentManager
from backend.agents.research.strategy_memory import (
    evaluate_memory_evolution,
    record_strategy_evidence,
)
from backend.agents.research.types import SearchStrategyVersion
from backend.app.db.explorations import get_exploration
from backend.app.db.research import (
    activate_strategy_version,
    create_strategy_experiment_pair,
    get_active_strategy_experiment,
    get_active_strategy_version,
    get_brief_evaluation,
    get_strategy_version,
    list_strategy_versions,
    save_brief_feedback,
    save_strategy_version,
    update_brief_evaluation_feedback,
    update_strategy_experiment_pair,
    update_strategy_experiment_status,
)

ScheduledRunner = Callable[..., Awaitable[dict[str, Any] | None]]

_MAX_NOTE_CHARS = 400
_MAX_TARGET_CHARS = 160
_SECRET_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+\S+|"
    r"(?:api[_-]?key|token|client_secret|password)\s*[=:]\s*\S+)"
)
_FEEDBACK_REASONS = {
    "too_repetitive",
    "off_topic",
    "useful_angle",
    "weak_source",
    "strong_source",
    "too_shallow",
    "too_long",
    "good_depth",
    "other",
}
_TARGETED_MEMORY_REASONS = {
    "too_repetitive",
    "off_topic",
    "useful_angle",
    "weak_source",
    "strong_source",
}
_ALWAYS_PROTECTED_PROFILE_KEYS = {
    "must_have_terms",
    "must_have_aliases",
    "priority_terms",
    "exclusions",
    "negative_constraints",
    "forbidden_entities",
    "user_hard_keywords",
    "user_hard_sources",
    "requested_sources",
    "gmail_rules",
    "schedule",
    "schedule_config",
    "delivery_config",
    "content_limits",
    "pipeline_limits",
    "lookback_hours",
}
_LEARNABLE_PROFILE_KEYS = {
    "keywords",
    "search_queries",
    "source_queries",
    "source_selection",
    "sources",
}


def _bounded_text(value: object, limit: int) -> str:
    clean = " ".join(str(value or "").split())
    return _SECRET_RE.sub("[REDACTED]", clean)[:limit]


def _safe_failure(stage: str, exc: Exception) -> str:
    return f"{stage} failed ({type(exc).__name__})"


def ensure_active_strategy(
    topic_id: str,
    base_profile: Mapping[str, Any],
) -> SearchStrategyVersion:
    """Return an active immutable strategy, creating a baseline if necessary."""
    active = get_active_strategy_version(topic_id)
    if active is not None:
        return active
    versions = list_strategy_versions(topic_id)
    if versions:
        restored = activate_strategy_version(
            topic_id,
            versions[0].version_id,
            reason="restore_latest",
        )
        if restored is not None:
            return restored
    baseline = SearchStrategyVersion(
        version_id=f"{topic_id}_v1_baseline",
        topic_id=topic_id,
        version_number=1,
        created_at=datetime.now(UTC).isoformat(),
        profile_snapshot=dict(base_profile),
        query_configs={},
        is_active=True,
    )
    save_strategy_version(baseline)
    return baseline


def strategy_profile_for_version(
    base_profile: Mapping[str, Any],
    strategy: SearchStrategyVersion,
) -> dict[str, Any]:
    """Overlay learned fields while retaining current explicit user constraints."""
    base = dict(base_profile)
    snapshot = dict(strategy.profile_snapshot)
    explicit_fields = {
        str(field)
        for field in base.get("_explicit_user_fields", [])
        if isinstance(field, str)
    }
    protected = _ALWAYS_PROTECTED_PROFILE_KEYS | explicit_fields
    merged = dict(base)
    for key in _LEARNABLE_PROFILE_KEYS:
        if key in snapshot and key not in protected:
            merged[key] = snapshot[key]
    for key in protected:
        if key in base:
            merged[key] = base[key]
        elif key in snapshot:
            merged[key] = snapshot[key]
    source_weights = strategy.query_configs.get("source_weights")
    if isinstance(source_weights, dict):
        merged["source_weights"] = dict(source_weights)
    merged["_active_strategy_version_id"] = strategy.version_id
    merged["_active_strategy_version_number"] = strategy.version_number
    return merged


def apply_active_strategy_overlay(
    topic_id: str,
    base_profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve the exact active strategy that must affect the next execution."""
    strategy = ensure_active_strategy(topic_id, base_profile)
    return strategy_profile_for_version(base_profile, strategy)


def activate_strategy(
    topic_id: str,
    version_id: str,
    *,
    reason: str = "manual",
) -> SearchStrategyVersion | None:
    """Activate an existing immutable version without disturbing state on miss."""
    return activate_strategy_version(
        topic_id,
        version_id,
        reason=_bounded_text(reason, 80) or "manual",
    )


def rollback_strategy(
    topic_id: str,
    version_id: str,
) -> SearchStrategyVersion | None:
    """Roll back to an exact stored version; the next overlay uses that snapshot."""
    return activate_strategy(topic_id, version_id, reason="rollback")


def record_brief_feedback(
    exploration_id: str,
    *,
    rating: int,
    reason: str | None = None,
    note: str | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Persist bounded brief feedback and convert it to auditable evidence."""
    exploration = get_exploration(exploration_id)
    if exploration is None:
        raise ValueError("Exploration does not exist")
    normalized_reason = _bounded_text(reason, 64).casefold() or None
    if normalized_reason is not None and normalized_reason not in _FEEDBACK_REASONS:
        raise ValueError("Unsupported feedback reason")
    normalized_note = _bounded_text(note, _MAX_NOTE_CHARS) or None
    normalized_target = _bounded_text(target, _MAX_TARGET_CHARS) or None
    if normalized_reason in _TARGETED_MEMORY_REASONS and not normalized_target:
        raise ValueError("This feedback reason requires a bounded target")
    topic_id = str(exploration["topic_id"])
    feedback = save_brief_feedback(
        exploration_id=exploration_id,
        topic_id=topic_id,
        rating=int(rating),
        reason=normalized_reason,
        note=normalized_note,
    )
    evaluation = update_brief_evaluation_feedback(
        exploration_id,
        user_rating=int(rating),
        feedback_reason=normalized_reason,
    )
    evidence = [
        record_strategy_evidence(
            topic_id,
            "rating",
            str(int(rating)),
            weight=abs(int(rating) - 3) / 2,
            source_exploration_id=exploration_id,
            metadata={"reason": normalized_reason},
        )
    ]
    if normalized_reason:
        evidence.append(
            record_strategy_evidence(
                topic_id,
                "feedback_reason",
                normalized_reason,
                weight=abs(int(rating) - 3) / 2,
                source_exploration_id=exploration_id,
            )
        )
    if normalized_reason in _TARGETED_MEMORY_REASONS and normalized_target:
        evidence.append(
            record_strategy_evidence(
                topic_id,
                normalized_reason,
                normalized_target,
                weight=1.0,
                source_exploration_id=exploration_id,
                metadata={"rating": int(rating)},
            )
        )
    return {
        "feedback": feedback,
        "evaluation": evaluation,
        "evidence": evidence,
    }


def create_challenger_from_evidence(
    topic_id: str,
    base_profile: Mapping[str, Any],
    *,
    evidence_threshold: float = 3.0,
    half_life_days: float = 30.0,
    max_age_days: float = 180.0,
    min_evaluations: int = 3,
    min_improvement: float = 0.05,
) -> tuple[SearchStrategyVersion | None, list[str], list[str]]:
    """Create one inactive challenger only when bounded evidence supports it."""
    champion = ensure_active_strategy(topic_id, base_profile)
    candidate, mutation = evaluate_memory_evolution(
        champion,
        evidence_threshold=evidence_threshold,
        half_life_days=half_life_days,
        max_age_days=max_age_days,
    )
    if candidate.version_id == champion.version_id:
        return None, mutation.applied_changes, mutation.rejected_changes
    manager = StrategyExperimentManager(
        min_evaluations=min_evaluations,
        min_improvement=min_improvement,
    )
    manager.register_challenger(topic_id, candidate)
    return candidate, mutation.applied_changes, mutation.rejected_changes


def _exploration_id(result: Mapping[str, Any] | None) -> str | None:
    if not result:
        return None
    exploration = result.get("exploration")
    if isinstance(exploration, Mapping):
        value = exploration.get("exploration_id")
    else:
        value = result.get("exploration_id")
    return str(value) if value else None


async def _call_runner(
    runner: ScheduledRunner,
    topic_id: str,
    options: Mapping[str, Any],
) -> dict[str, Any] | None:
    parameters = signature(runner).parameters
    accepts_arbitrary = any(
        parameter.kind == Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    supported = (
        dict(options)
        if accepts_arbitrary
        else {key: value for key, value in options.items() if key in parameters}
    )
    return await runner(topic_id, **supported)


async def run_scheduled_strategy_pair(
    *,
    topic_id: str,
    base_profile: Mapping[str, Any],
    comparison_key: str,
    runner: ScheduledRunner,
    runner_options: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Run production champion and a non-publishing challenger on equal inputs."""
    options = dict(runner_options or {})
    for reserved in ("execution_kind", "publish_brief", "profile_override"):
        options.pop(reserved, None)
    active = ensure_active_strategy(topic_id, base_profile)
    experiment = get_active_strategy_experiment(topic_id)
    if (
        experiment is None
        or str(experiment["champion_version_id"]) != active.version_id
    ):
        if experiment is not None:
            update_strategy_experiment_status(
                str(experiment["experiment_id"]),
                "cancelled",
            )
        return await _call_runner(
            runner,
            topic_id,
            {
                **options,
                "execution_kind": "production",
                "publish_brief": True,
                "profile_override": strategy_profile_for_version(
                    base_profile,
                    active,
                ),
            },
        )

    challenger = get_strategy_version(
        topic_id,
        str(experiment["challenger_version_id"]),
    )
    if challenger is None:
        update_strategy_experiment_status(
            str(experiment["experiment_id"]),
            "rejected",
        )
        return await _call_runner(
            runner,
            topic_id,
            {
                **options,
                "execution_kind": "production",
                "publish_brief": True,
                "profile_override": strategy_profile_for_version(
                    base_profile,
                    active,
                ),
            },
        )

    pair = create_strategy_experiment_pair(
        experiment_id=str(experiment["experiment_id"]),
        comparison_key=comparison_key,
    )
    pair_id = str(pair["pair_id"])
    champion_result: dict[str, Any] | None = None
    champion_id: str | None = None
    challenger_id: str | None = None
    try:
        update_strategy_experiment_pair(pair_id, status="running")
        champion_result = await _call_runner(
            runner,
            topic_id,
            {
                **options,
                "execution_kind": "production",
                "publish_brief": True,
                "profile_override": strategy_profile_for_version(
                    base_profile,
                    active,
                ),
            },
        )
        champion_id = _exploration_id(champion_result)
        if not champion_id:
            raise RuntimeError("Champion execution did not produce an exploration")
        update_strategy_experiment_pair(
            pair_id,
            status="running",
            champion_exploration_id=champion_id,
        )
        try:
            challenger_result = await _call_runner(
                runner,
                topic_id,
                {
                    **options,
                    "execution_kind": "shadow",
                    "publish_brief": False,
                    "profile_override": strategy_profile_for_version(
                        base_profile,
                        challenger,
                    ),
                },
            )
            challenger_id = _exploration_id(challenger_result)
            if not challenger_id:
                raise RuntimeError(
                    "Challenger execution did not produce an exploration"
                )
            champion_evaluation = get_brief_evaluation(champion_id)
            challenger_evaluation = get_brief_evaluation(challenger_id)
            if champion_evaluation is None or challenger_evaluation is None:
                raise RuntimeError("Paired executions require completed evaluations")
            manager = StrategyExperimentManager(
                min_evaluations=int(experiment["min_evaluations"]),
                min_improvement=float(experiment["min_improvement"]),
            )
            manager.record_paired_evaluations(
                topic_id,
                comparison_key=comparison_key,
                champion_evaluation=champion_evaluation,
                challenger_evaluation=challenger_evaluation,
            )
            update_strategy_experiment_pair(
                pair_id,
                status="complete",
                champion_exploration_id=champion_id,
                challenger_exploration_id=challenger_id,
            )
            manager.evaluate_challenger_promotion(topic_id)
        except Exception as exc:
            # A challenger must never change the production delivery outcome.
            update_strategy_experiment_pair(
                pair_id,
                status="failed",
                champion_exploration_id=champion_id,
                challenger_exploration_id=challenger_id,
                error_detail=_safe_failure("Challenger execution", exc),
            )
        return champion_result
    except Exception as exc:
        update_strategy_experiment_pair(
            pair_id,
            status="failed",
            champion_exploration_id=champion_id,
            challenger_exploration_id=challenger_id,
            error_detail=_safe_failure("Champion execution", exc),
        )
        raise
