"""Bounded, model-driven research planner with structural question identity."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from dataclasses import asdict
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple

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
from backend.app.db.research import (
    list_uncertainties,
    record_agent_action,
    save_uncertainty,
)

logger = logging.getLogger(__name__)

LLMCall = Callable[[str, str], Awaitable[str]]
StructuralIdentity = tuple[str, str, str]
_SAFE_COMPONENT_RE = re.compile(r"[^a-z0-9]+")


def new_id() -> str:
    return str(uuid.uuid4())


def _component(value: object, *, fallback: str) -> str:
    normalized = _SAFE_COMPONENT_RE.sub("_", str(value or "").strip().lower()).strip("_")
    if not normalized:
        normalized = fallback
    if len(normalized) <= 48:
        return normalized
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    return f"{normalized[:36]}_{digest}"


def canonical_uncertainty_identity(
    kind: UncertaintyKind | str,
    target: object,
    purpose_key: object,
) -> tuple[str, StructuralIdentity]:
    kind_value = kind.value if isinstance(kind, UncertaintyKind) else str(kind)
    normalized_kind = _component(kind_value, fallback="uncertainty")
    normalized_target = _component(target, fallback="general")
    normalized_purpose = _component(
        purpose_key or f"{normalized_kind}:{normalized_target}",
        fallback=f"{normalized_kind}_{normalized_target}",
    )
    identity = (normalized_kind, normalized_target, normalized_purpose)
    return f"unc_{normalized_kind}_{normalized_target}_{normalized_purpose}", identity


def _seen_identities(uncertainties: Iterable[ResearchUncertainty]) -> set[StructuralIdentity]:
    identities: set[StructuralIdentity] = set()
    for uncertainty in uncertainties:
        _, identity = canonical_uncertainty_identity(
            uncertainty.kind,
            uncertainty.target,
            uncertainty.purpose_key,
        )
        identities.add(identity)
    return identities


def validate_planner_payload(
    payload: Dict[str, Any],
    resolved_ids: set[str] | None = None,
    seen_identities: set[StructuralIdentity] | None = None,
) -> Tuple[Optional[PlannerAction], Optional[str]]:
    """Validate a complete planner payload before any user-visible text is emitted."""
    action_str = payload.get("action")
    if not isinstance(action_str, str) or not action_str:
        return None, "Missing 'action' field in payload"

    try:
        action_kind = PlannerActionKind(action_str)
    except ValueError:
        return None, f"Invalid action_kind: {action_str}"

    profile_patch = payload.get("profile_patch") or {}
    if not isinstance(profile_patch, dict):
        return None, "profile_patch must be an object"

    uncertainty: Optional[ResearchUncertainty] = None
    if action_kind == PlannerActionKind.ASK:
        unc_dict = payload.get("uncertainty")
        if not isinstance(unc_dict, dict):
            return None, "Action 'ask' requires an 'uncertainty' object"

        try:
            unc_kind = UncertaintyKind(str(unc_dict.get("kind") or ""))
        except ValueError:
            return None, f"Invalid uncertainty kind: {unc_dict.get('kind')}"

        target = str(unc_dict.get("target") or "").strip()
        purpose_key = str(
            unc_dict.get("purpose_key") or f"{unc_kind.value}:{target}"
        ).strip()
        question = str(unc_dict.get("question") or "").strip()
        reason = str(unc_dict.get("reason") or "").strip()
        if not target or not question or not reason:
            return None, "Question uncertainty requires target, question, and reason"

        canonical_id, identity = canonical_uncertainty_identity(
            unc_kind,
            target,
            purpose_key,
        )
        if canonical_id in (resolved_ids or set()) or identity in (seen_identities or set()):
            return None, (
                "duplicate_uncertainty:"
                f"{identity[0]}:{identity[1]}:{identity[2]}"
            )

        try:
            information_gain = float(unc_dict.get("expected_information_gain"))
        except (TypeError, ValueError):
            return None, "expected_information_gain must be numeric"
        if not 0.0 <= information_gain <= 1.0:
            return None, "expected_information_gain must be between 0 and 1"

        uncertainty = ResearchUncertainty(
            id=canonical_id,
            kind=unc_kind,
            target=target,
            purpose_key=identity[2],
            question=question,
            reason=reason,
            expected_information_gain=information_gain,
            state=UncertaintyState.OPEN,
        )

    delta: Optional[StrategyDelta] = None
    if payload.get("strategy_delta") is not None:
        raw_delta = payload["strategy_delta"]
        if not isinstance(raw_delta, dict):
            return None, "strategy_delta must be an object"
        delta = StrategyDelta(
            add_keywords=list(raw_delta.get("add_keywords") or []),
            remove_keywords=list(raw_delta.get("remove_keywords") or []),
            adjust_sources=dict(raw_delta.get("adjust_sources") or {}),
            weight_adjustments=dict(raw_delta.get("weight_adjustments") or {}),
            reasoning=str(raw_delta.get("reasoning") or ""),
        )

    try:
        confidence = float(payload.get("confidence", 1.0))
    except (TypeError, ValueError):
        return None, "confidence must be numeric"
    if not 0.0 <= confidence <= 1.0:
        return None, "confidence must be between 0 and 1"

    return PlannerAction(
        id=new_id(),
        session_id=str(payload.get("session_id") or ""),
        action_kind=action_kind,
        uncertainty=uncertainty,
        strategy_delta=delta,
        profile_patch=profile_patch,
        confidence=confidence,
        summary=str(payload.get("summary") or "Planner action evaluated"),
    ), None


def planner_action_payload(action: PlannerAction) -> Dict[str, Any]:
    payload = asdict(action)
    payload["action_kind"] = action.action_kind.value
    if action.uncertainty:
        payload["uncertainty"]["kind"] = action.uncertainty.kind.value
        payload["uncertainty"]["state"] = action.uncertainty.state.value
    return payload


def _safe_blocker_summary(kind: str) -> str:
    messages = {
        "unavailable": "The configured refinement model is unavailable. Check the model route and resume this session.",
        "model_error": "The refinement model request failed. Check model health and resume this session.",
        "invalid_output": "The refinement model returned an invalid plan twice. Resume after checking the model configuration.",
    }
    return messages[kind]


async def _production_llm_call(
    metrics: Dict[str, Any],
) -> tuple[Optional[LLMCall], Optional[str]]:
    from backend.app.services.model_routing import client_for_agent

    resolution = client_for_agent("refinement")
    if resolution.client is None:
        logger.error(
            "Refinement model unavailable: %s",
            resolution.unavailable_reason or "not configured",
        )
        return None, _safe_blocker_summary("unavailable")

    async def call(system_prompt: str, user_prompt: str) -> str:
        # Preserve malformed output for the planner's one bounded repair turn.
        # complete_json_with_metrics() raises before returning that raw text.
        response = await resolution.client.complete_response(
            system=system_prompt,
            prompt=user_prompt,
            max_tokens=1200,
            json_mode=True,
        )
        metrics.update(
            {
                "prompt_tokens": int(getattr(response, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(response, "completion_tokens", 0) or 0),
                "total_ms": int(getattr(response, "total_ms", 0) or 0),
            }
        )
        return response.content

    return call, None


def _planner_prompt(
    statement: str,
    profile: Dict[str, Any],
    seen: set[StructuralIdentity],
) -> str:
    seen_payload = [
        {"kind": kind, "target": target, "purpose_key": purpose}
        for kind, target, purpose in sorted(seen)
    ]
    return (
        f"Research Statement: {statement}\n"
        f"Current Profile: {json.dumps(profile, sort_keys=True)}\n"
        f"Already asked or resolved structural uncertainties: {json.dumps(seen_payload)}\n\n"
        "Determine the next action. Do not repeat any listed structural uncertainty."
    )


async def _parse_with_one_repair(
    raw_response: str,
    *,
    session_id: str,
    llm_call: LLMCall,
    resolved_ids: set[str],
    seen: set[StructuralIdentity],
    metrics: Dict[str, Any],
) -> tuple[Optional[PlannerAction], Optional[str]]:
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        payload = None
        error = f"Invalid JSON: {exc.msg}"
    else:
        if not isinstance(payload, dict):
            payload = None
            error = "Planner output must be a JSON object"
        else:
            payload["session_id"] = session_id
            action, error = validate_planner_payload(payload, resolved_ids, seen)
            if action or (error and error.startswith("duplicate_uncertainty:")):
                return action, error

    logger.warning("Planner payload invalid; performing one structured repair: %s", error)
    metrics["repairs"] = int(metrics.get("repairs", 0)) + 1
    metrics["model_calls"] = int(metrics.get("model_calls", 0)) + 1
    repaired = await attempt_structured_repair(raw_response, error, llm_call)
    if not repaired:
        return None, error
    repaired["session_id"] = session_id
    return validate_planner_payload(repaired, resolved_ids, seen)


async def plan_next_action(
    session_id: str,
    statement: str,
    profile: Dict[str, Any],
    resolved_uncertainty_ids: List[str],
    llm_call: Optional[LLMCall] = None,
) -> PlannerAction:
    """Plan one action with one repair and at most two duplicate replans."""
    persisted = list_uncertainties(session_id)
    seen = _seen_identities(persisted)
    resolved_ids = {
        *resolved_uncertainty_ids,
        *(uncertainty.id for uncertainty in persisted),
    }
    metrics: Dict[str, Any] = {"model_calls": 0, "repairs": 0, "duplicate_replans": 0}

    if llm_call is None:
        llm_call, unavailable_summary = await _production_llm_call(metrics)
        if llm_call is None:
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                metrics=metrics,
                summary=unavailable_summary or _safe_blocker_summary("unavailable"),
            )
            record_agent_action(session_id, action)
            return action

    prompt = _planner_prompt(statement, profile, seen)
    action: Optional[PlannerAction] = None
    error: Optional[str] = None

    for duplicate_attempt in range(3):
        try:
            metrics["model_calls"] = int(metrics.get("model_calls", 0)) + 1
            raw_response = await llm_call(PLANNER_SYSTEM_PROMPT, prompt)
            action, error = await _parse_with_one_repair(
                raw_response,
                session_id=session_id,
                llm_call=llm_call,
                resolved_ids=resolved_ids,
                seen=seen,
                metrics=metrics,
            )
        except Exception:
            logger.exception("Refinement model request failed")
            action = None
            error = "model_error"

        if action is not None:
            break
        if not (error or "").startswith("duplicate_uncertainty:"):
            break
        if duplicate_attempt >= 2:
            break
        metrics["duplicate_replans"] = int(metrics["duplicate_replans"]) + 1
        prompt += (
            "\n\nThe previous proposed question duplicated an uncertainty already handled "
            f"({error}). Choose a different high-value action or proceed to probe_search/start_build."
        )

    if action is None:
        if (error or "").startswith("duplicate_uncertainty:"):
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.START_BUILD,
                summary="No new material uncertainty remains; proceeding to build.",
            )
        else:
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                summary=_safe_blocker_summary(
                    "model_error" if error == "model_error" else "invalid_output"
                ),
            )

    action.metrics = {**metrics, **action.metrics}
    if action.uncertainty is not None:
        save_uncertainty(session_id, action.uncertainty)
    record_agent_action(session_id, action)
    return action
