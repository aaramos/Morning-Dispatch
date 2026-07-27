"""FastAPI router for Agentic 0.2 research sessions and strategy versioning."""

from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.app.db.research import (
    activate_strategy_version,
    get_active_strategy_version,
    get_research_session,
)
from backend.app.services.research_session import (
    start_research_session_service,
    submit_user_response_service,
)
from backend.app.services.research_stream import stream_research_session_events

router = APIRouter(prefix="/api/research", tags=["research"])


class CreateSessionRequest(BaseModel):
    statement: str
    profile_override: Optional[Dict[str, Any]] = None
    topic_id: Optional[str] = None


class UserMessageRequest(BaseModel):
    user_text: str
    uncertainty_id: Optional[str] = None


@router.post("/sessions")
async def create_session(req: CreateSessionRequest):
    res = await start_research_session_service(
        statement=req.statement,
        profile_override=req.profile_override,
        topic_id=req.topic_id,
    )
    return res


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    session = get_research_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    return session


@router.post("/sessions/{session_id}/messages")
async def submit_message(session_id: str, req: UserMessageRequest):
    res = await submit_user_response_service(
        session_id=session_id,
        user_text=req.user_text,
        uncertainty_id=req.uncertainty_id,
    )
    return res


@router.get("/sessions/{session_id}/events")
async def stream_events(session_id: str):
    session = get_research_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return StreamingResponse(
        stream_research_session_events(
            session_id=session_id,
            statement=session["statement"],
            profile=session["profile"],
        ),
        media_type="text/event-stream",
    )


@router.get("/topics/{topic_id}/strategies/active")
async def get_active_strategy(topic_id: str):
    strat = get_active_strategy_version(topic_id)
    if not strat:
        raise HTTPException(status_code=404, detail="Active strategy not found")
    return strat


@router.post("/topics/{topic_id}/strategies/{version_id}/rollback")
async def rollback_strategy(topic_id: str, version_id: str):
    strat = activate_strategy_version(topic_id, version_id)
    if not strat:
        raise HTTPException(status_code=404, detail="Target strategy version not found")
    return strat
