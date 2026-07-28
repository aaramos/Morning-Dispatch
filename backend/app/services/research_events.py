"""Bounded, user-safe Agentic 0.2 SSE events."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

MAX_SSE_EVENT_BYTES = 10 * 1024
_TARGET_BYTES = 9_500
_SECRET_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]+|"
    r"(?:api[_-]?key|token|client_secret)\s*[=:]\s*\S+)"
)
_SECRET_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|password|credential|authorization)"
)
_ALLOWED_FIELDS = {
    "research_version",
    "timestamp",
    "summary",
    "content",
    "message_id",
    "statement",
    "status",
    "action_kind",
    "uncertainty_id",
    "kind",
    "target",
    "purpose_key",
    "question",
    "reason",
    "expected_information_gain",
    "profile",
}


def _safe_text(value: object) -> str:
    return _SECRET_RE.sub("[REDACTED]", str(value or ""))


def _safe_profile_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 6:
        return "[truncated]"
    if isinstance(value, dict):
        return {
            str(key): _safe_profile_value(item, depth=depth + 1)
            for key, item in value.items()
            if not _SECRET_KEY_RE.search(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [
            _safe_profile_value(item, depth=depth + 1)
            for item in value[:100]
        ]
    if isinstance(value, str):
        return _safe_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _safe_text(value)


def sanitize_research_event(
    event_type: str,
    session_id: str,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """Whitelist event fields; hidden reasoning and credentials never cross SSE."""
    sanitized: Dict[str, Any] = {
        "event": event_type,
        "session_id": session_id,
        "research_version": 2,
    }
    for key in _ALLOWED_FIELDS:
        if key not in data or data[key] is None:
            continue
        value = data[key]
        if key in {
            "summary",
            "content",
            "message_id",
            "statement",
            "question",
            "reason",
            "target",
            "purpose_key",
        }:
            sanitized[key] = _safe_text(value)
        elif key == "profile":
            sanitized[key] = _safe_profile_value(value) if isinstance(value, dict) else {}
        else:
            sanitized[key] = value
    return sanitized


def _encoded_size(payload: Dict[str, Any]) -> int:
    return len(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _truncate_to_bytes(value: str, byte_limit: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= byte_limit:
        return value
    suffix = "… [truncated]"
    allowed = max(0, byte_limit - len(suffix.encode("utf-8")))
    return encoded[:allowed].decode("utf-8", errors="ignore") + suffix


def _bound_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if _encoded_size(payload) <= _TARGET_BYTES:
        return payload
    bounded = dict(payload)
    for field, limit in (
        ("profile", 1_500),
        ("summary", 1_500),
        ("reason", 1_000),
        ("question", 1_500),
        ("statement", 1_000),
    ):
        if _encoded_size(bounded) <= _TARGET_BYTES:
            break
        if field == "profile" and field in bounded:
            bounded[field] = {"truncated": True}
        elif isinstance(bounded.get(field), str):
            bounded[field] = _truncate_to_bytes(str(bounded[field]), limit)
    if _encoded_size(bounded) > _TARGET_BYTES:
        for field in ("profile", "reason", "statement", "summary", "question"):
            bounded.pop(field, None)
            if _encoded_size(bounded) <= _TARGET_BYTES:
                break
        bounded["truncated"] = True
    return bounded


def format_sse_message(
    event_type: str,
    session_id: str,
    data: Dict[str, Any],
) -> str:
    payload = _bound_payload(sanitize_research_event(event_type, session_id, data))
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    message = f"data: {raw}\n\n"
    if len(message.encode("utf-8")) >= MAX_SSE_EVENT_BYTES:
        raise ValueError("Research event could not be bounded below 10 KB")
    return message
