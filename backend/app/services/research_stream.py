"""Event streaming service for Agentic 0.2 research sessions."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, Optional

from backend.agents.research.planner import plan_next_action
from backend.agents.research.types import PlannerActionKind

logger = logging.getLogger(__name__)


async def stream_research_session_events(
    session_id: str,
    statement: str,
    profile: Dict[str, Any],
    llm_call: Optional[Callable[[str, str], Awaitable[str]]] = None,
) -> AsyncGenerator[str, None]:
    """Stream user-safe research session events.
    
    Tokens/text are NEVER streamed until structured validation and deduplication finish completely.
    """
    yield f"data: {json.dumps({'event': 'session_started', 'session_id': session_id, 'statement': statement})}\n\n"

    action = await plan_next_action(
        session_id=session_id,
        statement=statement,
        profile=profile,
        resolved_uncertainty_ids=[],
        llm_call=llm_call,
    )

    if action.action_kind == PlannerActionKind.REPORT_BLOCKER:
        yield f"data: {json.dumps({'event': 'blocker', 'session_id': session_id, 'summary': action.summary})}\n\n"
        yield f"data: {json.dumps({'event': 'done', 'session_id': session_id})}\n\n"
        return

    if action.action_kind == PlannerActionKind.ASK and action.uncertainty:
        yield f"data: {json.dumps({'event': 'uncertainty_opened', 'session_id': session_id, 'uncertainty_id': action.uncertainty.id, 'kind': action.uncertainty.kind.value})}\n\n"
        yield f"data: {json.dumps({'event': 'question_asked', 'session_id': session_id, 'uncertainty_id': action.uncertainty.id, 'question': action.uncertainty.question, 'reason': action.uncertainty.reason})}\n\n"
    elif action.action_kind == PlannerActionKind.START_BUILD:
        yield f"data: {json.dumps({'event': 'build_started', 'session_id': session_id, 'summary': action.summary})}\n\n"

    yield f"data: {json.dumps({'event': 'done', 'session_id': session_id})}\n\n"
