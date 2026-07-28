"""Bounded inspection and safe strategy operations for Agentic 0.2.

Session creation and interaction intentionally remain behind the canonical
``/api/explore/refinement-sessions`` facade. These endpoints replay persisted,
user-safe state so clients can reconnect without restarting planner work.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.db.explorations import (
    get_exploration,
    list_exploration_events,
)
from backend.app.db.research import (
    activate_strategy_version,
    get_active_strategy_version,
    get_brief_evaluation,
    get_research_session,
    list_agent_actions,
    list_strategy_versions,
)
from backend.app.services.strategy_learning import record_brief_feedback

router = APIRouter(prefix="/api/research", tags=["research"])

_MAX_EVENT_SUMMARY = 1_000
_MAX_REPLAY_ITEMS = 100
_ALLOWED_BLOCKER_STAGES = {
    "librarian",
    "source_audit",
    "editorial",
    "critic",
}
_ALLOWED_BLOCKER_CODES = {
    "model_unavailable",
    "model_timeout",
    "invalid_response",
    "model_failure",
    "budget_exhausted",
}
_ALLOWED_MODEL_STATUSES = {
    "unavailable",
    "not_configured",
    "timeout",
    "deadline",
    "parse_error",
    "schema_error",
    "invalid_response",
    "model_error",
    "empty_output",
    "model_call_budget",
    "http_error",
}
_SECRET_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]+|"
    r"(?:api[_-]?key|token|client_secret)\s*[=:]\s*\S+)"
)


class StrategyActivationPayload(BaseModel):
    expected_active_version_id: str = Field(min_length=1, max_length=240)
    reason: str = Field(min_length=1, max_length=500)


class StrategyRollbackPayload(BaseModel):
    expected_active_version_id: str | None = Field(default=None, max_length=240)
    reason: str = Field(default="Operator rollback", min_length=1, max_length=500)


class BriefFeedbackPayload(BaseModel):
    rating: int = Field(ge=1, le=5)
    reason: str | None = Field(default=None, max_length=64)
    target: str | None = Field(default=None, max_length=160)
    note: str | None = Field(default=None, max_length=400)


def _text(value: object, limit: int = _MAX_EVENT_SUMMARY) -> str:
    text = _SECRET_RE.sub("[REDACTED]", str(value or "").strip())
    return text if len(text) <= limit else f"{text[: limit - 13]}… [truncated]"


def _safe_agentic_blocker(value: object) -> dict[str, Any] | None:
    """Project only bounded, non-prose fields from a persisted V2 blocker."""
    if not isinstance(value, dict) or value.get("status") != "blocked":
        return None
    stage = str(value.get("stage") or "").strip().casefold()
    code = str(value.get("code") or "").strip().casefold()
    raw_model_status = re.sub(
        r"[^a-z0-9_.-]+",
        "_",
        str(value.get("model_status") or "model_error").strip().casefold(),
    ).strip("_")[:64] or "model_error"
    model_status = (
        raw_model_status
        if raw_model_status in _ALLOWED_MODEL_STATUSES
        else "model_error"
    )
    raw_attempts = value.get("attempts")
    try:
        if isinstance(raw_attempts, bool):
            raise TypeError
        attempts = max(1, min(int(raw_attempts or 1), 2))
    except (TypeError, ValueError):
        attempts = 1
    return {
        "status": "blocked",
        "stage": stage if stage in _ALLOWED_BLOCKER_STAGES else "unknown",
        "code": code if code in _ALLOWED_BLOCKER_CODES else "model_failure",
        "model_status": model_status,
        "attempts": attempts,
        "safe_to_retry": bool(value.get("safe_to_retry", True)),
        "semantic_fallback_used": False,
    }


def _production_exploration(exploration_id: str) -> dict[str, Any]:
    exploration = get_exploration(exploration_id)
    if (
        exploration is None
        or exploration.get("deleted_at")
        or str(exploration.get("execution_kind") or "production") != "production"
    ):
        raise HTTPException(status_code=404, detail="Exploration not found")
    return exploration


def _event_page(
    items: list[dict[str, Any]],
    *,
    after: int,
    limit: int,
) -> dict[str, Any]:
    safe_limit = max(1, min(int(limit), _MAX_REPLAY_ITEMS))
    page = items[:safe_limit]
    next_cursor = after + len(page)
    return {
        "items": page,
        "meta": {
            "after": after,
            "limit": safe_limit,
            "returned": len(page),
            "next_cursor": next_cursor,
            "has_more": len(items) > len(page),
        },
    }


def _session_events(
    session_id: str,
    *,
    after: int,
    limit: int,
) -> dict[str, Any]:
    session = get_research_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    all_actions = list_agent_actions(session_id)
    projected = [
        {
            "cursor": index,
            "event_id": str(action.get("id") or ""),
            "timestamp": action.get("timestamp"),
            "action_kind": action.get("action_kind"),
            "uncertainty_id": action.get("uncertainty_id"),
            "summary": _text(action.get("summary")),
            "stop_reason": (
                action.get("metrics", {}).get("stop_reason")
                if isinstance(action.get("metrics"), dict)
                else None
            ),
        }
        for index, action in enumerate(all_actions, start=1)
        if index > max(0, after)
    ]
    page = _event_page(projected, after=max(0, after), limit=limit)
    page["session_id"] = session_id
    page["status"] = session.get("status")
    page["research_version"] = int(session.get("research_version") or 2)
    return page


def _build_events(
    exploration_id: str,
    *,
    after: int,
    limit: int,
) -> dict[str, Any]:
    exploration = _production_exploration(exploration_id)
    research_version = int(exploration.get("research_version") or 1)
    progress = (
        exploration.get("progress")
        if isinstance(exploration.get("progress"), dict)
        else {}
    )
    agentic_blocker = (
        _safe_agentic_blocker(progress.get("agentic_blocker"))
        if research_version == 2 and exploration.get("status") == "failed"
        else None
    )
    events = list_exploration_events(
        exploration_id,
        after=max(0, after),
        limit=min(_MAX_REPLAY_ITEMS + 1, max(1, limit) + 1),
    )
    projected = [
        {
            "cursor": int(event.get("sequence") or 0),
            "event_id": f"{exploration_id}:{int(event.get('sequence') or 0)}",
            "timestamp": event.get("timestamp"),
            "event": _text(event.get("event"), 80),
            "summary": _text(event.get("summary")),
            "status": _text(event.get("status"), 40) or exploration.get("status"),
            "research_version": research_version,
            **(
                {"agentic_blocker": agentic_blocker}
                if agentic_blocker is not None
                else {}
            ),
            "details": event.get("details") if isinstance(event.get("details"), dict) else {},
        }
        for event in events
    ]
    safe_limit = max(1, min(int(limit), _MAX_REPLAY_ITEMS))
    page_items = projected[:safe_limit]
    next_cursor = (
        int(page_items[-1]["cursor"]) if page_items else max(0, after)
    )
    page = {
        "exploration_id": exploration_id,
        "status": exploration.get("status"),
        "research_version": research_version,
        "items": page_items,
        "meta": {
            "after": max(0, after),
            "limit": safe_limit,
            "returned": len(page_items),
            "next_cursor": next_cursor,
            "has_more": len(projected) > len(page_items),
        },
    }
    if agentic_blocker is not None:
        page["agentic_blocker"] = agentic_blocker
    return page


def _sse_frame(item: dict[str, Any]) -> str:
    event_id = int(item.get("cursor") or 0)
    event_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        _text(item.get("event") or item.get("action_kind") or "activity", 80),
    ).strip("_") or "activity"
    bounded = {
        key: value
        for key, value in item.items()
        if key in {
            "cursor",
            "event_id",
            "timestamp",
            "event",
            "action_kind",
            "uncertainty_id",
            "summary",
            "status",
            "stop_reason",
            "research_version",
            "agentic_blocker",
            "details",
        }
    }
    raw = json.dumps(bounded, ensure_ascii=False, separators=(",", ":"))
    if len(raw.encode("utf-8")) > 9_000:
        bounded.pop("details", None)
        bounded["summary"] = _text(bounded.get("summary"), 1_000)
        bounded["truncated"] = True
        raw = json.dumps(bounded, ensure_ascii=False, separators=(",", ":"))
    return f"id: {event_id}\nevent: {event_name}\ndata: {raw}\n\n"


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    session = get_research_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    return session


@router.get("/sessions/{session_id}/events")
async def get_session_events(
    session_id: str,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=_MAX_REPLAY_ITEMS),
) -> dict[str, Any]:
    return _session_events(session_id, after=after, limit=limit)


@router.get("/sessions/{session_id}/events/stream")
async def stream_session_events(
    session_id: str,
    after: int = Query(default=0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    cursor = max(after, int(last_event_id or 0) if str(last_event_id or "").isdigit() else 0)
    page = _session_events(session_id, after=cursor, limit=_MAX_REPLAY_ITEMS)

    async def replay():
        for item in page["items"]:
            yield _sse_frame(item)

    return StreamingResponse(replay(), media_type="text/event-stream")


@router.get("/explorations/{exploration_id}/events")
async def get_build_events(
    exploration_id: str,
    after: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=_MAX_REPLAY_ITEMS),
) -> dict[str, Any]:
    return _build_events(exploration_id, after=after, limit=limit)


@router.get("/explorations/{exploration_id}/events/stream")
async def stream_build_events(
    exploration_id: str,
    after: int = Query(default=0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    cursor = max(after, int(last_event_id or 0) if str(last_event_id or "").isdigit() else 0)
    page = _build_events(exploration_id, after=cursor, limit=_MAX_REPLAY_ITEMS)

    async def replay():
        for item in page["items"]:
            yield _sse_frame(item)
        if not page["items"] and page.get("agentic_blocker") is not None:
            yield _sse_frame(
                {
                    "cursor": cursor,
                    "event_id": f"{exploration_id}:{cursor}:blocker",
                    "event": "exploration_failed",
                    "summary": "V2 build paused at a required AI step.",
                    "status": "failed",
                    "research_version": page["research_version"],
                    "agentic_blocker": page["agentic_blocker"],
                }
            )

    return StreamingResponse(replay(), media_type="text/event-stream")


@router.get("/explorations/{exploration_id}/evaluation")
async def get_evaluation(exploration_id: str) -> dict[str, Any]:
    _production_exploration(exploration_id)
    evaluation = get_brief_evaluation(exploration_id)
    if evaluation is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return {
        "exploration_id": exploration_id,
        "evaluation": asdict(evaluation),
    }


@router.post("/explorations/{exploration_id}/feedback", status_code=201)
async def create_brief_feedback(
    exploration_id: str,
    payload: BriefFeedbackPayload,
) -> dict[str, Any]:
    exploration = _production_exploration(exploration_id)
    if int(exploration.get("research_version") or 1) != 2:
        raise HTTPException(
            status_code=409,
            detail="Strategy learning feedback is only available for V2 briefs.",
        )
    try:
        result = record_brief_feedback(
            exploration_id,
            rating=payload.rating,
            reason=payload.reason,
            target=payload.target,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_text(exc, 240)) from exc
    evaluation = result.get("evaluation")
    return {
        **result,
        "evaluation": asdict(evaluation) if evaluation is not None else None,
    }


@router.get("/topics/{topic_id}/strategies/active")
async def get_active_strategy(topic_id: str):
    strategy = get_active_strategy_version(topic_id)
    if not strategy:
        raise HTTPException(status_code=404, detail="Active strategy not found")
    return strategy


@router.get("/topics/{topic_id}/strategies")
async def get_strategies(topic_id: str):
    return list_strategy_versions(topic_id)


def _activate_strategy(
    topic_id: str,
    version_id: str,
    *,
    expected_active_version_id: str | None,
    reason: str,
    operation: str,
) -> dict[str, Any]:
    versions = list_strategy_versions(topic_id)
    target = next(
        (strategy for strategy in versions if strategy.version_id == version_id),
        None,
    )
    if target is None:
        raise HTTPException(status_code=404, detail="Target strategy version not found")
    active = get_active_strategy_version(topic_id)
    active_id = active.version_id if active else None
    if expected_active_version_id is not None and active_id != expected_active_version_id:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Active strategy changed; refresh before retrying.",
                "expected_active_version_id": expected_active_version_id,
                "actual_active_version_id": active_id,
            },
        )
    if active_id == version_id:
        return {
            "operation": operation,
            "changed": False,
            "reason": reason,
            "previous_version_id": active_id,
            "strategy": asdict(target),
        }
    activated = activate_strategy_version(topic_id, version_id, reason=reason)
    if activated is None or activated.version_id != version_id:
        raise HTTPException(status_code=409, detail="Strategy activation did not complete")
    return {
        "operation": operation,
        "changed": True,
        "reason": reason,
        "previous_version_id": active_id,
        "strategy": asdict(activated),
    }


@router.post("/topics/{topic_id}/strategies/{version_id}/activate")
async def activate_strategy(
    topic_id: str,
    version_id: str,
    payload: StrategyActivationPayload,
) -> dict[str, Any]:
    return _activate_strategy(
        topic_id,
        version_id,
        expected_active_version_id=payload.expected_active_version_id,
        reason=payload.reason,
        operation="activate",
    )


@router.post("/topics/{topic_id}/strategies/{version_id}/rollback")
async def rollback_strategy(
    topic_id: str,
    version_id: str,
    payload: StrategyRollbackPayload | None = None,
) -> dict[str, Any]:
    request = payload or StrategyRollbackPayload()
    result = _activate_strategy(
        topic_id,
        version_id,
        expected_active_version_id=request.expected_active_version_id,
        reason=request.reason,
        operation="rollback",
    )
    # Preserve the established rollback response contract while applying the
    # same target verification and optional optimistic-concurrency check.
    return result["strategy"]
