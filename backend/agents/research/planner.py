"""Bounded LLM planner for research orchestration."""

from __future__ import annotations

import json
import logging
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
        if not unc_id:
            return None, "Uncertainty missing 'id'"
        if unc_id in resolved_ids:
            return None, f"Uncertainty '{unc_id}' has already been resolved or asked"

        kind_str = unc_dict.get("kind")
        try:
            unc_kind = UncertaintyKind(kind_str)
        except ValueError:
            return None, f"Invalid uncertainty kind: {kind_str}"

        uncertainty = ResearchUncertainty(
            id=unc_id,
            kind=unc_kind,
            target=unc_dict.get("target", ""),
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
        # Model unavailable -> terminal report_blocker
        action = PlannerAction(
            id=new_id(),
            session_id=session_id,
            action_kind=PlannerActionKind.REPORT_BLOCKER,
            summary="Required AI model is unavailable.",
        )
        record_agent_action(session_id, action)
        return action

    user_prompt = (
        f"Research Statement: {statement}\n"
        f"Current Profile: {json.dumps(profile)}\n"
        f"Resolved/Asked Uncertainty IDs: {list(resolved_set)}\n\n"
        f"Determine the next action."
    )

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

        if err:
            logger.warning("Planner response validation error: %s. Attempting repair.", err)
            repaired_payload = await attempt_structured_repair(raw_response, err, llm_call)
            if repaired_payload:
                repaired_payload["session_id"] = session_id
                action, err = validate_planner_payload(repaired_payload, resolved_set)

        if not action or err:
            # Repair failed -> persist and return report_blocker
            logger.error("Planner repair failed or returned invalid action: %s", err)
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                summary=f"Planner output validation failed: {err}",
            )

    except Exception as exc:
        logger.error("LLM model call failed: %s", exc)
        action = PlannerAction(
            id=new_id(),
            session_id=session_id,
            action_kind=PlannerActionKind.REPORT_BLOCKER,
            summary=f"Model call failed: {exc}",
        )

    if action.uncertainty:
        save_uncertainty(session_id, action.uncertainty)

    record_agent_action(session_id, action)
    return action
