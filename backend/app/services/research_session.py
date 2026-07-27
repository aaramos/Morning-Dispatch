"""Service for orchestrating Agentic 0.2 research session state and user interaction."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from backend.agents.research.planner import plan_next_action
from backend.agents.research.types import (
    SearchStrategyVersion,
    UncertaintyState,
)
from backend.app.db.research import (
    create_research_session,
    get_active_strategy_version,
    get_research_session,
    list_uncertainties,
    save_strategy_version,
    save_uncertainty,
)
from backend.app.db.topics import get_topic_profile

logger = logging.getLogger(__name__)


async def start_research_session_service(
    statement: str,
    profile_override: Optional[Dict[str, Any]] = None,
    topic_id: Optional[str] = None,
    llm_call: Optional[Callable[[str, str], Awaitable[str]]] = None,
) -> Dict[str, Any]:
    """Initialize a research session and evaluate the first planner action."""
    profile = profile_override or {}
    if topic_id:
        topic = get_topic_profile(topic_id)
        if topic and isinstance(topic.get("profile"), dict):
            profile = {**topic["profile"], **profile}

    session = create_research_session(statement, profile, topic_id)
    session_id = session["session_id"]

    if topic_id:
        active_strat = get_active_strategy_version(topic_id)
        if not active_strat:
            active_strat = SearchStrategyVersion(
                version_id=f"{topic_id}_v1",
                topic_id=topic_id,
                version_number=1,
                created_at=session["created_at"],
                profile_snapshot=profile,
                is_active=True,
            )
            save_strategy_version(active_strat)

    action = await plan_next_action(
        session_id=session_id,
        statement=statement,
        profile=profile,
        resolved_uncertainty_ids=[],
        llm_call=llm_call,
    )

    return {
        "session": session,
        "first_action": action,
    }


async def submit_user_response_service(
    session_id: str,
    user_text: str,
    uncertainty_id: Optional[str] = None,
    llm_call: Optional[Callable[[str, str], Awaitable[str]]] = None,
) -> Dict[str, Any]:
    """Process a user response, update structural uncertainty state, and plan next action."""
    session = get_research_session(session_id)
    if not session:
        raise ValueError(f"Research session '{session_id}' not found.")

    uncertainties = list_uncertainties(session_id)
    resolved_ids = [u.id for u in uncertainties if u.state in (UncertaintyState.ANSWERED, UncertaintyState.RESOLVED)]

    if uncertainty_id:
        target_unc = next((u for u in uncertainties if u.id == uncertainty_id), None)
        if target_unc:
            target_unc.answer = user_text
            target_unc.state = UncertaintyState.ANSWERED
            save_uncertainty(session_id, target_unc)
            if target_unc.id not in resolved_ids:
                resolved_ids.append(target_unc.id)

    # Re-plan next action
    action = await plan_next_action(
        session_id=session_id,
        statement=session["statement"],
        profile=session["profile"],
        resolved_uncertainty_ids=resolved_ids,
        llm_call=llm_call,
    )

    return {
        "session_id": session_id,
        "action": action,
    }
