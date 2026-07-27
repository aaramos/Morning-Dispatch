"""Event formatting and privacy sanitization for research SSE streams."""

from __future__ import annotations

import json
from typing import Any, Dict


def sanitize_research_event(event_type: str, session_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize research event payload removing raw credentials, private text, or hidden reasoning."""
    sanitized = {
        "event": event_type,
        "session_id": session_id,
        "timestamp": data.get("timestamp"),
        "summary": data.get("summary", ""),
    }

    if "uncertainty_id" in data:
        sanitized["uncertainty_id"] = data["uncertainty_id"]
    if "question" in data:
        sanitized["question"] = data["question"]
    if "reason" in data:
        sanitized["reason"] = data["reason"]

    return sanitized


def format_sse_message(event_type: str, session_id: str, data: Dict[str, Any]) -> str:
    """Format sanitized research event into SSE data wire payload with <10KB size limit enforcement."""
    payload = sanitize_research_event(event_type, session_id, data)
    raw = json.dumps(payload)
    if len(raw.encode("utf-8")) > 9500:
        # Truncate summary and text fields to remain under 10KB limit
        if "summary" in payload and isinstance(payload["summary"], str):
            payload["summary"] = payload["summary"][:1000] + "... [truncated]"
        if "question" in payload and isinstance(payload["question"], str):
            payload["question"] = payload["question"][:500] + "... [truncated]"
        raw = json.dumps(payload)
    return f"data: {raw}\n\n"
