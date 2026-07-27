"""Bounded LLM planner for research orchestration."""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from backend.agents.research.prompts import PLANNER_SYSTEM_PROMPT
from backend.agents.research.repair import attempt_structured_repair
from backend.agents.research.types import (
    PlannerAction,
    PlannerActionKind,
    ResearchUncertainty,
    StrategyDelta,
    UncertaintyKind,
    UncertaintyState,
)
from backend.app.db.research import record_agent_action, save_uncertainty

logger = logging.getLogger(__name__)


def validate_planner_payload(payload: Dict[str, Any], resolved_ids: set[str]) -> Tuple[PlannerAction, Optional[str]]:
    """Validate structured payload from LLM planner."""
    action_str = payload.get("action")
    if not action_str:
        return None, "Missing 'action' field in payload"

    try:
        action_kind = PlannerActionKind(action_str)
    except ValueError:
        return None, f"Invalid action_kind: {action_str}"

    uncertainty: Optional[ResearchUncertainty] = None
    if action_kind == PlannerActionKind.ASK:
        unc_dict = payload.get("uncertainty")
        if not isinstance(unc_dict, dict):
            return None, "Action 'ask' requires an 'uncertainty' object"

        unc_id = unc_dict.get("id")
        kind_str = unc_dict.get("kind")
        try:
            unc_kind = UncertaintyKind(kind_str)
        except ValueError:
            return None, f"Invalid uncertainty kind: {kind_str}"

        target = unc_dict.get("target", "")
        purpose_key = unc_dict.get("purpose_key") or f"{unc_kind.value}:{target}".lower()
        canonical_id = unc_id or f"unc_{unc_kind.value}_{purpose_key}"

        if canonical_id in resolved_ids or purpose_key in resolved_ids:
            return None, f"Uncertainty purpose '{purpose_key}' (id: {canonical_id}) has already been resolved or asked"

        uncertainty = ResearchUncertainty(
            id=canonical_id,
            kind=unc_kind,
            target=target,
            purpose_key=purpose_key,
            question=unc_dict.get("question", ""),
            reason=unc_dict.get("reason", ""),
            expected_information_gain=float(unc_dict.get("expected_information_gain", 0.5)),
            state=UncertaintyState.OPEN,
        )

    delta: Optional[StrategyDelta] = None
    if payload.get("strategy_delta"):
        d = payload["strategy_delta"]
        delta = StrategyDelta(
            add_keywords=d.get("add_keywords", []),
            remove_keywords=d.get("remove_keywords", []),
            adjust_sources=d.get("adjust_sources", {}),
            weight_adjustments=d.get("weight_adjustments", {}),
            reasoning=d.get("reasoning", ""),
        )

    action = PlannerAction(
        id=new_id(),
        session_id=payload.get("session_id", ""),
        action_kind=action_kind,
        uncertainty=uncertainty,
        strategy_delta=delta,
        confidence=float(payload.get("confidence", 1.0)),
        summary=payload.get("summary", "Planner action evaluated"),
    )

    return action, None


def new_id() -> str:
    return str(uuid.uuid4())


async def plan_next_action(
    session_id: str,
    statement: str,
    profile: Dict[str, Any],
    resolved_uncertainty_ids: List[str],
    llm_call: Optional[Callable[[str, str], Awaitable[str]]] = None,
) -> PlannerAction:
    """Plan the next research action using the LLM model.
    
    If model call is unavailable or output validation & repair fail,
    persist and return `report_blocker`.
    """
    resolved_set = set(resolved_uncertainty_ids)

    if not llm_call:
        from backend.app.services.model_routing import client_for_agent
        resolution = client_for_agent("refinement")
        if not resolution.client:
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                summary=f"Refinement model unavailable: {resolution.unavailable_reason or 'Model not configured'}",
            )
            record_agent_action(session_id, action)
            return action

        async def _routed_llm_call(system_prompt: str, user_prompt: str) -> str:
            if hasattr(resolution.client, "complete_json_with_metrics"):
                resp, _ = await resolution.client.complete_json_with_metrics(system=system_prompt, prompt=user_prompt)
                return resp.content
            elif hasattr(resolution.client, "complete_response"):
                resp = await resolution.client.complete_response(system=system_prompt, prompt=user_prompt)
                return resp.content
            else:
                return await resolution.client.complete(system=system_prompt, prompt=user_prompt)

        llm_call = _routed_llm_call

    user_prompt = (
        f"Research Statement: {statement}\n"
        f"Current Profile: {json.dumps(profile)}\n"
        f"Resolved/Asked Uncertainty IDs: {list(resolved_set)}\n\n"
        f"Determine the next action."
    )

    action: Optional[PlannerAction] = None
    err: Optional[str] = None

    for attempt_count in range(1, 3):
        try:
            raw_response = await llm_call(PLANNER_SYSTEM_PROMPT, user_prompt)
            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                cleaned = "\n".join(lines).strip()

            payload = json.loads(cleaned)
            payload["session_id"] = session_id
            action, err = validate_planner_payload(payload, resolved_set)

            if err and "already been resolved or asked" not in err:
                logger.warning("Planner response validation error (attempt %d): %s. Attempting repair.", attempt_count, err)
                repaired_payload = await attempt_structured_repair(raw_response, err, llm_call)
                if repaired_payload:
                    repaired_payload["session_id"] = session_id
                    action, err = validate_planner_payload(repaired_payload, resolved_set)

            if action and not err:
                break

            if err and "already been resolved or asked" in err:
                # Deduplication rejected question -> re-prompt with explicit instruction on next attempt
                user_prompt += f"\n\nNOTE: The previous question was rejected: {err}. Do NOT ask this topic again. Transition to probe_search, revise_strategy, or start_build."

        except Exception as exc:
            logger.error("LLM model call failed (attempt %d): %s", attempt_count, exc)
            err = str(exc)

    if not action or err:
        if err and "already been resolved or asked" in err:
            logger.info("Deduplication rejected question after bounded replanning. Defaulting to start_build.")
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.START_BUILD,
                summary="Deduplicated question rejected; proceeding to build.",
            )
        else:
            logger.error("Planner repair failed or returned invalid action: %s", err)
            sanitized_err = re.sub(r"(?:sk-[a-zA-Z0-9]+|bearer\s+[a-zA-Z0-9_\-\.]+|xyz\d+)", "[REDACTED]", str(err or ""), flags=re.IGNORECASE)
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                summary=f"Planner output validation or model execution failed: {sanitized_err}",
            )

    if action.uncertainty:
        save_uncertainty(session_id, action.uncertainty)

    record_agent_action(session_id, action)
    return action
