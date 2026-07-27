"""Read-only session inspection and strategy versioning for Agentic 0.2.

Session creation, interaction, and streaming intentionally live only behind the
canonical ``/api/explore/refinement-sessions`` facade.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.db.research import (
    activate_strategy_version,
    get_active_strategy_version,
    get_research_session,
    list_strategy_versions,
)

router = APIRouter(prefix="/api/research", tags=["research"])


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    session = get_research_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    return session


@router.get("/topics/{topic_id}/strategies/active")
async def get_active_strategy(topic_id: str):
    strat = get_active_strategy_version(topic_id)
    if not strat:
        raise HTTPException(status_code=404, detail="Active strategy not found")
    return strat


@router.get("/topics/{topic_id}/strategies")
async def get_strategies(topic_id: str):
    return list_strategy_versions(topic_id)


@router.post("/topics/{topic_id}/strategies/{version_id}/rollback")
async def rollback_strategy(topic_id: str, version_id: str):
    strat = activate_strategy_version(topic_id, version_id)
    if not strat:
        raise HTTPException(status_code=404, detail="Target strategy version not found")
    return strat
