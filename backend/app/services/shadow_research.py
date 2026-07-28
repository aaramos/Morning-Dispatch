"""Bounded, non-publishing V2 qualification for scheduled topic profiles."""

from __future__ import annotations

import hashlib
import re
from time import monotonic
from typing import Any

from backend.agents.research.types import PlannerActionKind
from backend.app.core.config import Settings
from backend.app.db import database
from backend.app.db.research import (
    get_brief_evaluation,
    list_agent_actions,
    list_query_attempts,
)
from backend.app.services import explore
from backend.app.services.pipeline_budget import (
    PipelineBudgetTracker,
    activate_model_call_budget,
    reset_model_call_budget,
)
from backend.app.services.research_session import start_research_session_service

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|authorization)\s*[:=]\s*\S+"
)
_BEARER = re.compile(r"(?i)\bbearer\s+\S+")
_TOKENISH = re.compile(r"\b(?:sk|ghp|AIza)[-_A-Za-z0-9]{12,}\b")
_MAX_TEXT = 500


def topic_is_shadow_eligible(topic: dict[str, Any], settings: Settings) -> bool:
    """Only V1 production topics in the explicit allowlist may shadow."""
    if not settings.v2_shadow_enabled or settings.v2_shadow_max_runs_per_tick <= 0:
        return False
    topic_id = str(topic.get("topic_id") or "")
    allowlist = set(settings.v2_shadow_topic_allowlist)
    return bool(
        topic_id
        and topic_id in allowlist
        and int(topic.get("scheduled_research_version") or 1) == 1
    )


async def run_v2_shadow(
    topic: dict[str, Any],
    *,
    production_exploration_id: str,
    settings: Settings,
) -> dict[str, Any]:
    """Run the real V2 planner and build path without rendering or publishing."""
    topic_id = str(topic["topic_id"])
    started_at = monotonic()
    shadow = database.create_shadow_research_run(
        topic_id=topic_id,
        production_exploration_id=production_exploration_id,
        candidate_limit=settings.v2_shadow_candidate_limit,
        source_limit=settings.v2_shadow_max_sources,
        model_call_limit=settings.v2_shadow_max_model_calls,
    )
    shadow_run_id = str(shadow["shadow_run_id"])
    session_id: str | None = None
    budget, budget_token = activate_model_call_budget(
        settings.v2_shadow_max_model_calls
    )
    try:
        profile = {
            **dict(topic.get("profile") or {}),
            "topic_id": topic_id,
            "statement": str(topic.get("statement") or ""),
            "_explicit_user_fields": _explicit_constraint_fields(topic.get("profile")),
        }
        planned = await start_research_session_service(
            statement=str(topic.get("statement") or ""),
            profile_override=profile,
            # Intentionally unlinked: shadow strategy revisions and source probes
            # must not activate or mutate the production topic's strategy.
            topic_id=None,
        )
        session = dict(planned["session"])
        session_id = str(session["session_id"])
        action = planned["first_action"]
        model_metrics = _model_metrics(session_id, budget)
        lineage = _query_lineage(session_id, session.get("profile"))
        if action.action_kind != PlannerActionKind.START_BUILD:
            return database.update_shadow_research_run(
                shadow_run_id,
                status="blocked",
                research_session_id=session_id,
                query_lineage=lineage,
                model_metrics=model_metrics,
                duration_seconds=round(monotonic() - started_at, 3),
                error_detail=_sanitize_text(
                    getattr(action, "summary", None)
                    or "V2 planner did not authorize an unattended build."
                ),
            ) or shadow

        source_selection = _bounded_source_selection(
            dict(session.get("profile", {}).get("source_selection") or {}),
            settings.v2_shadow_max_sources,
        )
        database.update_shadow_research_run(
            shadow_run_id,
            status="running",
            research_session_id=session_id,
            query_lineage=lineage,
            model_metrics=model_metrics,
        )
        result = await explore.run_scheduled(
            topic_id,
            source_selection=source_selection,
            candidate_limit=settings.v2_shadow_candidate_limit,
            research_version=2,
            execution_kind="shadow",
            publish_brief=False,
            profile_override=dict(session.get("profile") or profile),
        )
        if result is None:
            raise RuntimeError("The shadow topic profile was not available.")
        exploration = dict(result["exploration"])
        exploration_id = str(exploration["exploration_id"])
        evaluation = get_brief_evaluation(exploration_id)
        progress = dict(exploration.get("progress") or {})
        brief_stats = dict((result.get("brief") or {}).get("stats") or {})
        model_metrics = {
            **_model_metrics(session_id, budget),
            "build_model_call_count": int(brief_stats.get("model_call_count") or 0),
            "build_model_success_count": int(brief_stats.get("model_success_count") or 0),
            "build_model_failure_count": int(brief_stats.get("model_failure_count") or 0),
        }
        return database.update_shadow_research_run(
            shadow_run_id,
            status="complete",
            shadow_exploration_id=exploration_id,
            research_session_id=session_id,
            query_lineage=_query_lineage(session_id, session.get("profile")),
            evaluation=_evaluation_payload(evaluation),
            model_metrics=model_metrics,
            source_metrics=_source_metrics(progress, result.get("discovery")),
            duration_seconds=round(monotonic() - started_at, 3),
        ) or shadow
    except Exception as exc:
        return database.update_shadow_research_run(
            shadow_run_id,
            status="failed",
            research_session_id=session_id,
            query_lineage=_query_lineage(session_id, None) if session_id else [],
            model_metrics=_model_metrics(session_id, budget) if session_id else {
                "model_call_limit": budget.max_model_calls,
                "actual_model_call_count": budget.current_model_calls,
            },
            duration_seconds=round(monotonic() - started_at, 3),
            error_detail=_sanitize_text(str(exc) or type(exc).__name__),
        ) or shadow
    finally:
        reset_model_call_budget(budget_token)


def _bounded_source_selection(
    selection: dict[str, Any],
    max_sources: int,
) -> dict[str, bool]:
    enabled = sorted(
        key
        for key, value in selection.items()
        if value
    )
    allowed = set(enabled[: max(1, int(max_sources))])
    return {key: bool(value) and key in allowed for key, value in selection.items()}


def _explicit_constraint_fields(profile: Any) -> list[str]:
    profile = profile if isinstance(profile, dict) else {}
    protected = (
        "must_have_terms",
        "must_have_aliases",
        "exclusions",
        "negative_constraints",
        "source_selection",
        "requested_sources",
        "gmail_rules",
        "schedule",
        "schedule_config",
        "delivery_config",
        "content_limits",
        "pipeline_limits",
        "lookback_hours",
    )
    return sorted(key for key in protected if key in profile)


def _query_lineage(
    session_id: str,
    profile: Any,
) -> list[dict[str, Any]]:
    attempts = list_query_attempts(session_id)
    lineage = [
        {
            "attempt_id": attempt.attempt_id,
            "parent_attempt_id": attempt.parent_attempt_id,
            "source": _sanitize_text(attempt.source),
            "query": _sanitize_text(attempt.query),
            "mutation_type": _sanitize_text(attempt.mutation_type),
            "measured_count": int(attempt.measured_count),
            "included_count": int(attempt.included_count),
            "stop_reason": _sanitize_text(attempt.stop_reason),
        }
        for attempt in attempts
    ]
    if lineage or not isinstance(profile, dict):
        return lineage
    # A planner can correctly proceed straight to build without probing. Keep
    # the planned source-query lineage so the qualification record is auditable.
    source_queries = profile.get("source_queries")
    if isinstance(source_queries, dict):
        for source, values in source_queries.items():
            if not isinstance(values, list):
                continue
            for query in values:
                lineage.append(
                    {
                        "attempt_id": _stable_query_id(str(source), str(query)),
                        "parent_attempt_id": None,
                        "source": _sanitize_text(source),
                        "query": _sanitize_text(query),
                        "mutation_type": "planned",
                        "measured_count": 0,
                        "included_count": 0,
                        "stop_reason": None,
                    }
                )
    if not lineage:
        for query in profile.get("search_queries") or []:
            lineage.append(
                {
                    "attempt_id": _stable_query_id("all", str(query)),
                    "parent_attempt_id": None,
                    "source": "all",
                    "query": _sanitize_text(query),
                    "mutation_type": "planned",
                    "measured_count": 0,
                    "included_count": 0,
                    "stop_reason": None,
                }
            )
    return lineage[:100]


def _model_metrics(
    session_id: str,
    budget: PipelineBudgetTracker | None = None,
) -> dict[str, int]:
    actions = list_agent_actions(session_id)
    metrics = [item.get("metrics") for item in actions if isinstance(item.get("metrics"), dict)]
    result = {
        "planner_action_count": len(actions),
        "planner_model_call_count": sum(int(item.get("model_calls") or 0) for item in metrics),
        "planner_repair_count": sum(int(item.get("repairs") or 0) for item in metrics),
        "planner_duplicate_replan_count": sum(
            int(item.get("duplicate_replans") or 0)
            for item in metrics
        ),
    }
    if budget is not None:
        result["model_call_limit"] = budget.max_model_calls
        result["actual_model_call_count"] = budget.current_model_calls
    return result


def _evaluation_payload(evaluation: Any) -> dict[str, float]:
    if evaluation is None:
        return {}
    return {
        "objective_coverage": float(evaluation.objective_coverage),
        "evidence_quality": float(evaluation.evidence_quality),
        "source_diversity": float(evaluation.source_diversity),
        "duplication_score": float(evaluation.duplication_score),
    }


def _source_metrics(progress: dict[str, Any], discovery: Any) -> dict[str, Any]:
    sources = progress.get("sources")
    sanitized_sources = _sanitize_value(sources) if isinstance(sources, dict) else {}
    discovery = discovery if isinstance(discovery, dict) else {}
    candidates = discovery.get("candidates")
    return {
        "candidate_count": int(progress.get("candidate_count") or 0),
        "discovered_candidate_count": len(candidates) if isinstance(candidates, list) else 0,
        "sources": sanitized_sources,
        "requested_source_issue_count": len(progress.get("requested_source_issues") or []),
    }


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            _sanitize_text(key): _sanitize_value(item)
            for key, item in list(value.items())[:50]
            if str(key).lower() not in {"api_key", "token", "secret", "password", "authorization"}
        }
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value[:100]]
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    return _sanitize_text(str(value))


def _sanitize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = _BEARER.sub("Bearer [redacted]", str(value))
    text = _SECRET_ASSIGNMENT.sub(r"\1=[redacted]", text)
    text = _TOKENISH.sub("[redacted]", text)
    return text[:_MAX_TEXT]


def _stable_query_id(source: str, query: str) -> str:
    digest = hashlib.sha256(f"{source}\0{query}".encode()).hexdigest()[:16]
    return f"planned-{digest}"
