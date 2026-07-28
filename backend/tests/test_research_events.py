"""Unit tests for research event sanitization and SSE formatting."""

from __future__ import annotations

import json

import pytest

from backend.agents.research.types import (
    PlannerAction,
    PlannerActionKind,
    ResearchUncertainty,
    UncertaintyKind,
    UncertaintyState,
)
from backend.app.services.research_events import format_sse_message, sanitize_research_event
from backend.app.services.research_stream import stream_research_action_events


def test_sanitize_research_event():
    data = {
        "timestamp": "2026-07-27T12:00:00Z",
        "summary": "Asking depth preference",
        "uncertainty_id": "unc_01",
        "question": "Deep dive?",
        "private_token": "secret_12345",
    }

    sanitized = sanitize_research_event("question_asked", "session_1", data)
    assert sanitized["event"] == "question_asked"
    assert sanitized["session_id"] == "session_1"
    assert sanitized["question"] == "Deep dive?"
    assert "private_token" not in sanitized


def test_format_sse_message():
    data = {"summary": "Build started"}
    sse_text = format_sse_message("build_started", "session_1", data)
    assert sse_text.startswith("data: ")
    assert "build_started" in sse_text
    assert sse_text.endswith("\n\n")


def test_profile_secrets_are_removed_recursively():
    sanitized = sanitize_research_event(
        "done",
        "session_1",
        {
            "profile": {
                "scope": "Safe",
                "api_key": "sk-verysecret123",
                "nested": {
                    "authorization": "Bearer hidden-token",
                    "note": "token=also-hidden",
                },
            }
        },
    )

    encoded = str(sanitized)
    assert "verysecret" not in encoded
    assert "hidden-token" not in encoded
    assert "also-hidden" not in encoded
    assert sanitized["profile"]["scope"] == "Safe"


@pytest.mark.anyio
async def test_autonomous_action_sequence_is_streamed_in_order():
    actions = [
        PlannerAction(
            id="infer-1",
            session_id="session_1",
            action_kind=PlannerActionKind.INFER,
            summary="Inferred technical depth.",
        ),
        PlannerAction(
            id="build-1",
            session_id="session_1",
            action_kind=PlannerActionKind.START_BUILD,
            summary="Plan ready.",
        ),
    ]
    frames = [
        frame
        async for frame in stream_research_action_events(
            session={
                "session_id": "session_1",
                "statement": "Test",
                "status": "ready",
                "profile": {"depth": "practitioner"},
            },
            action=actions[-1],
            actions=actions,
            include_session_started=True,
        )
    ]
    events = [
        json.loads(frame.removeprefix("data: ").strip())["event"]
        for frame in frames
    ]

    assert events == [
        "session_started",
        "assumption_inferred",
        "assistant_message",
        "build_started",
        "done",
    ]


@pytest.mark.anyio
async def test_question_is_streamed_as_a_natural_assistant_turn():
    uncertainty = ResearchUncertainty(
        id="unc_depth",
        kind=UncertaintyKind.DEPTH_PREFERENCE,
        target="research_depth",
        purpose_key="depth_preference",
        question="Should I optimize this for engineering leaders or hands-on builders?",
        reason="The audience changes source selection and technical depth.",
        expected_information_gain=0.9,
        state=UncertaintyState.OPEN,
    )
    action = PlannerAction(
        id="ask-1",
        session_id="session_1",
        action_kind=PlannerActionKind.ASK,
        uncertainty=uncertainty,
        summary="I’ll focus the brief around decisions the intended audience can act on.",
    )

    frames = [
        frame
        async for frame in stream_research_action_events(
            session={"session_id": "session_1", "status": "active", "profile": {}},
            action=action,
        )
    ]
    payloads = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in frames
    ]

    assert [payload["event"] for payload in payloads] == [
        "assistant_message",
        "uncertainty_opened",
        "question_asked",
        "done",
    ]
    assert payloads[0]["content"] == (
        "I’ll focus the brief around decisions the intended audience can act on.\n\n"
        "Should I optimize this for engineering leaders or hands-on builders?"
    )


@pytest.mark.anyio
async def test_question_projection_removes_paraphrased_question_from_summary():
    uncertainty = ResearchUncertainty(
        id="unc_scope",
        kind=UncertaintyKind.SUBTOPIC_FOCUS,
        target="topic_scope",
        purpose_key="subtopic_focus",
        question="What specific items or topics would you like me to compare?",
        reason="The comparison targets are missing.",
        expected_information_gain=1.0,
        state=UncertaintyState.OPEN,
    )
    action = PlannerAction(
        id="ask-2",
        session_id="session_1",
        action_kind=PlannerActionKind.ASK,
        uncertainty=uncertainty,
        summary=(
            "I’d be happy to help with a comparison. "
            "Could you tell me what specific items you want compared?"
        ),
    )

    frames = [
        frame
        async for frame in stream_research_action_events(
            session={"session_id": "session_1", "status": "active", "profile": {}},
            action=action,
        )
    ]
    payload = json.loads(frames[0].removeprefix("data: ").strip())

    assert payload["event"] == "assistant_message"
    assert payload["content"] == (
        "I’d be happy to help with a comparison.\n\n"
        "What specific items or topics would you like me to compare?"
    )


@pytest.mark.anyio
async def test_answer_and_blocked_duplicate_events_are_projected():
    uncertainty = ResearchUncertainty(
        id="unc_depth",
        kind=UncertaintyKind.DEPTH_PREFERENCE,
        target="research depth",
        purpose_key="depth_preference",
        question="How deep should the report go?",
        reason="The answer changes output depth.",
        expected_information_gain=0.8,
        state=UncertaintyState.ANSWERED,
        answer="Technical",
    )
    actions = [
        PlannerAction(
            id="answer-1",
            session_id="session_1",
            action_kind=PlannerActionKind.INFER,
            uncertainty=uncertainty,
            metrics={"event_type": "question_answered"},
            summary="Answer attached.",
        ),
        PlannerAction(
            id="duplicate-1",
            session_id="session_1",
            action_kind=PlannerActionKind.REPORT_BLOCKER,
            metrics={
                "event_type": "question_blocked_duplicate",
                "stop_reason": "duplicate_uncertainty",
                "blocked_identity": (
                    "depth_preference:research_depth:depth_preference"
                ),
            },
            summary="Duplicate blocked.",
        ),
    ]

    frames = [
        frame
        async for frame in stream_research_action_events(
            session={
                "session_id": "session_1",
                "status": "blocked",
                "profile": {},
            },
            action=actions[-1],
            actions=actions,
        )
    ]
    payloads = [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in frames
    ]

    assert [payload["event"] for payload in payloads] == [
        "question_answered",
        "question_blocked_duplicate",
        "done",
    ]
    assert payloads[0]["uncertainty_id"] == "unc_depth"
    assert payloads[1]["purpose_key"] == "depth_preference"
