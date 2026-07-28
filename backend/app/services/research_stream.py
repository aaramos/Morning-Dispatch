"""SSE projection for already-validated Agentic 0.2 actions."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any, AsyncGenerator, Dict

from backend.agents.research.types import PlannerAction, PlannerActionKind
from backend.app.services.research_events import format_sse_message


def _question_free_summary(summary: str) -> str:
    """Keep acknowledgement prose while preventing a paraphrased double-question."""
    sentences = re.split(r"(?<=[.!?])\s+", summary.strip())
    return " ".join(sentence for sentence in sentences if "?" not in sentence).strip()


async def stream_research_action_events(
    *,
    session: Dict[str, Any],
    action: PlannerAction | Dict[str, Any],
    actions: list[PlannerAction | Dict[str, Any]] | None = None,
    include_session_started: bool = False,
) -> AsyncGenerator[str, None]:
    session_id = str(session["session_id"])
    if include_session_started:
        yield format_sse_message(
            "session_started",
            session_id,
            {
                "statement": session.get("statement"),
                "status": session.get("status"),
                "profile": session.get("profile"),
            },
        )

    projected_actions = actions or [action]
    final_payload: Dict[str, Any] = {}
    final_kind = ""
    for projected_action in projected_actions:
        action_payload = (
            asdict(projected_action)
            if isinstance(projected_action, PlannerAction)
            else dict(projected_action)
        )
        raw_kind = action_payload.get("action_kind")
        action_kind = raw_kind.value if isinstance(raw_kind, PlannerActionKind) else str(raw_kind)
        uncertainty = action_payload.get("uncertainty")
        if isinstance(uncertainty, dict):
            raw_uncertainty_kind = uncertainty.get("kind")
            raw_state = uncertainty.get("state")
            uncertainty["kind"] = getattr(raw_uncertainty_kind, "value", raw_uncertainty_kind)
            uncertainty["state"] = getattr(raw_state, "value", raw_state)

        common = {
            "action_kind": action_kind,
            "summary": action_payload.get("summary"),
            "status": session.get("status"),
        }
        metrics = action_payload.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        event_type = str(metrics.get("event_type") or "")
        if event_type == "question_answered" and isinstance(uncertainty, dict):
            yield format_sse_message(
                "question_answered",
                session_id,
                {
                    **common,
                    "uncertainty_id": uncertainty.get("id"),
                    "kind": uncertainty.get("kind"),
                    "target": uncertainty.get("target"),
                    "purpose_key": uncertainty.get("purpose_key"),
                },
            )
        elif event_type == "question_blocked_duplicate":
            blocked_identity = str(metrics.get("blocked_identity") or "")
            identity_parts = blocked_identity.split(":", 2)
            yield format_sse_message(
                "question_blocked_duplicate",
                session_id,
                {
                    **common,
                    "kind": identity_parts[0] if len(identity_parts) > 0 else None,
                    "target": identity_parts[1] if len(identity_parts) > 1 else None,
                    "purpose_key": identity_parts[2] if len(identity_parts) > 2 else None,
                    "reason": "A purpose-equivalent question was already handled.",
                },
            )
        elif action_kind == PlannerActionKind.REPORT_BLOCKER.value:
            yield format_sse_message(
                "assistant_message",
                session_id,
                {
                    **common,
                    "message_id": action_payload.get("id"),
                    "content": action_payload.get("summary"),
                },
            )
            yield format_sse_message("blocker", session_id, common)
        elif action_kind == PlannerActionKind.ASK.value and isinstance(uncertainty, dict):
            summary = _question_free_summary(str(action_payload.get("summary") or ""))
            question = str(uncertainty.get("question") or "").strip()
            conversational_reply = (
                question
                if not summary or question.lower() in summary.lower()
                else f"{summary}\n\n{question}"
            )
            question_data = {
                **common,
                "uncertainty_id": uncertainty.get("id"),
                "kind": uncertainty.get("kind"),
                "target": uncertainty.get("target"),
                "purpose_key": uncertainty.get("purpose_key"),
                "question": uncertainty.get("question"),
                "reason": uncertainty.get("reason"),
                "expected_information_gain": uncertainty.get("expected_information_gain"),
            }
            yield format_sse_message(
                "assistant_message",
                session_id,
                {
                    **common,
                    "message_id": action_payload.get("id"),
                    "content": conversational_reply,
                },
            )
            yield format_sse_message("uncertainty_opened", session_id, question_data)
            yield format_sse_message("question_asked", session_id, question_data)
        elif action_kind == PlannerActionKind.START_BUILD.value:
            yield format_sse_message(
                "assistant_message",
                session_id,
                {
                    **common,
                    "message_id": action_payload.get("id"),
                    "content": action_payload.get("summary"),
                },
            )
            yield format_sse_message("build_started", session_id, common)
        elif action_kind == PlannerActionKind.PROBE_SEARCH.value:
            yield format_sse_message("probe_started", session_id, common)
        elif action_kind == PlannerActionKind.REVISE_STRATEGY.value:
            yield format_sse_message("strategy_revised", session_id, common)
        elif action_kind == PlannerActionKind.INFER.value:
            yield format_sse_message("assumption_inferred", session_id, common)
        final_payload = common
        final_kind = action_kind

    yield format_sse_message(
        "done",
        session_id,
        {
            **final_payload,
            "action_kind": final_kind,
            "profile": session.get("profile"),
        },
    )
