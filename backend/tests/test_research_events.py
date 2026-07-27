"""Unit tests for research event sanitization and SSE formatting."""

from __future__ import annotations

from backend.app.services.research_events import format_sse_message, sanitize_research_event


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
