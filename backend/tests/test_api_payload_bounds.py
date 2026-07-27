"""Unit tests for payload bounds enforcement (<150KB admin, <10KB events)."""

from __future__ import annotations

from backend.app.services.research_events import format_sse_message


def test_sse_event_payload_under_10kb():
    data = {
        "summary": "Testing a narrower Web query because initial results were mostly vendor marketing.",
        "uncertainty_id": "unc_depth_pref",
        "question": "Which evidence should carry the most weight?",
        "reason": "The answer changes source ranking.",
    }
    msg = format_sse_message("question_asked", "session_test_bound", data)
    byte_size = len(msg.encode("utf-8"))
    assert byte_size < 10 * 1024  # Under 10 KB


def test_worst_case_sse_event_payload_truncated_under_10kb():
    huge_summary = "A" * 20000
    huge_question = "B" * 20000
    data = {
        "summary": huge_summary,
        "uncertainty_id": "unc_huge",
        "question": huge_question,
        "reason": "Testing size bounds",
    }
    msg = format_sse_message("question_asked", "session_huge_bound", data)
    byte_size = len(msg.encode("utf-8"))
    assert byte_size < 10 * 1024  # Under 10 KB
