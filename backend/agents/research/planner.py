"""Bounded, model-driven research planner with structural question identity."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple

from backend.agents.research.prompts import PLANNER_SYSTEM_PROMPT
from backend.agents.research.repair import attempt_structured_repair
from backend.agents.research.types import (
    PlannerAction,
    PlannerActionKind,
    ResearchExecutionBudget,
    ResearchUncertainty,
    StrategyDelta,
    UncertaintyKind,
    UncertaintyState,
)
from backend.app.db.research import (
    list_agent_actions,
    list_uncertainties,
    record_agent_action,
    save_uncertainty,
)

logger = logging.getLogger(__name__)

LLMCall = Callable[[str, str], Awaitable[str]]
StructuralIdentity = tuple[str, str, str]
_SAFE_COMPONENT_RE = re.compile(r"[^a-z0-9]+")
_CANONICAL_UNCERTAINTY_PURPOSES: dict[UncertaintyKind, tuple[str, str]] = {
    UncertaintyKind.GOAL_OR_DECISION: ("research_goal", "goal_or_decision"),
    UncertaintyKind.AUDIENCE_OR_USE: ("intended_use", "audience_or_use"),
    UncertaintyKind.SCOPE_BOUNDARY: ("scope_boundary", "scope_boundary"),
    UncertaintyKind.RESOURCE_CONSTRAINT: (
        "resource_constraints",
        "resource_constraint",
    ),
    UncertaintyKind.OUTPUT_PREFERENCE: (
        "output_preferences",
        "output_preference",
    ),
    UncertaintyKind.EVIDENCE_PREFERENCE: (
        "evidence_preferences",
        "evidence_preference",
    ),
    UncertaintyKind.SOURCE_QUALITY_PREFERENCE: (
        "evidence_sources",
        "source_quality_preference",
    ),
    UncertaintyKind.DEPTH_PREFERENCE: ("research_depth", "depth_preference"),
    UncertaintyKind.SUBTOPIC_FOCUS: ("topic_scope", "subtopic_focus"),
    UncertaintyKind.RECENCY_PREFERENCE: ("time_window", "recency_preference"),
    UncertaintyKind.ENTITY_EXCLUSION: ("excluded_entities", "entity_exclusion"),
}
_MAX_INTERVIEW_QUESTIONS = 4
_MIN_QUESTION_INFORMATION_GAIN = 0.5
_PLANNER_TEXT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "maxLength": 240,
}
_PLANNER_STRING_LIST_SCHEMA: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "maxItems": 20,
    "items": _PLANNER_TEXT_ITEM_SCHEMA,
}


def planner_response_schema(
    allowed_actions: Iterable[PlannerActionKind] | None = None,
    *,
    require_interview_profile_patch: bool = False,
) -> Dict[str, Any]:
    """Provider-enforced discriminated planner contract.

    The previous prompt described every possible action field in one object,
    which encouraged models to emit mutually exclusive payloads together. The
    server rejected those responses and the UI never received an AI turn.
    """

    summary = {
        "type": "string",
        "minLength": 1,
        "maxLength": 600,
        "description": (
            "A natural first-person reply to the user. Do not describe JSON, "
            "validation, planner state, or internal action names."
        ),
    }
    confidence = {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
    }
    common_required = ["action", "confidence", "summary"]

    def action_schema(
        action: PlannerActionKind,
        *,
        properties: Dict[str, Any] | None = None,
        required: list[str] | None = None,
        summary_schema: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "const": action.value},
                "confidence": confidence,
                "summary": summary_schema or summary,
                **(properties or {}),
            },
            "required": [*common_required, *(required or [])],
            "additionalProperties": False,
        }

    infer_profile = {
        "type": "object",
        "minProperties": 1,
        "properties": {
            "scope": {"type": "string", "minLength": 1, "maxLength": 1_000},
            "depth": {
                "type": "string",
                "enum": ["informed-generalist", "practitioner"],
            },
            "keywords": _PLANNER_STRING_LIST_SCHEMA,
            "subtopics": _PLANNER_STRING_LIST_SCHEMA,
            "priority_terms": _PLANNER_STRING_LIST_SCHEMA,
            "search_queries": _PLANNER_STRING_LIST_SCHEMA,
            "recency_weighting": {
                "type": "string",
                "enum": ["breaking", "recent", "last_year", "all_available"],
            },
            "lookback_hours": {
                "anyOf": [
                    {"type": "integer", "minimum": 1, "maximum": 17_520},
                    {"type": "null"},
                ]
            },
        },
        "additionalProperties": False,
    }
    interview_profile = {
        **infer_profile,
        "required": ["search_queries"],
    }
    probe_profile = {
        "type": "object",
        "properties": {
            "probe_source": {
                "type": "string",
                "minLength": 1,
                "maxLength": 80,
            },
            "probe_query": {
                "type": "string",
                "minLength": 1,
                "maxLength": 300,
            },
        },
        "required": ["probe_source", "probe_query"],
        "additionalProperties": False,
    }
    uncertainty = {
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": [kind.value for kind in UncertaintyKind],
            },
            "target": {"type": "string", "minLength": 1, "maxLength": 160},
            "question": {"type": "string", "minLength": 1, "maxLength": 500},
            "reason": {"type": "string", "minLength": 1, "maxLength": 500},
            "expected_information_gain": {
                "type": "number",
                "minimum": _MIN_QUESTION_INFORMATION_GAIN,
                "maximum": 1,
            },
        },
        "required": [
            "kind",
            "target",
            "question",
            "reason",
            "expected_information_gain",
        ],
        "additionalProperties": False,
    }
    strategy_delta = {
        "type": "object",
        "properties": {
            "add_keywords": _PLANNER_STRING_LIST_SCHEMA,
            "remove_keywords": _PLANNER_STRING_LIST_SCHEMA,
            "adjust_sources": {
                "type": "object",
                "additionalProperties": {"type": "boolean"},
            },
            "weight_adjustments": {
                "type": "object",
                "additionalProperties": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
            },
            "reasoning": {
                "type": "string",
                "minLength": 1,
                "maxLength": 600,
            },
        },
        "required": [
            "add_keywords",
            "remove_keywords",
            "adjust_sources",
            "weight_adjustments",
            "reasoning",
        ],
        "additionalProperties": False,
    }
    allowed = set(allowed_actions or PlannerActionKind)
    branches = [
        (
            PlannerActionKind.INFER,
            action_schema(
                PlannerActionKind.INFER,
                properties={"profile_patch": infer_profile},
                required=["profile_patch"],
            ),
        ),
        (
            PlannerActionKind.ASK,
            action_schema(
                PlannerActionKind.ASK,
                properties={
                    "uncertainty": uncertainty,
                    "profile_patch": (
                        interview_profile
                        if require_interview_profile_patch
                        else infer_profile
                    ),
                },
                required=[
                    "uncertainty",
                    *(["profile_patch"] if require_interview_profile_patch else []),
                ],
                summary_schema={
                    **summary,
                    "description": (
                        "A brief acknowledgement or useful context for the user. "
                        "Do not ask a question here; the single user-visible question "
                        "must appear only in uncertainty.question."
                    ),
                },
            ),
        ),
        (
            PlannerActionKind.PROBE_SEARCH,
            action_schema(
                PlannerActionKind.PROBE_SEARCH,
                properties={"profile_patch": probe_profile},
                required=["profile_patch"],
            ),
        ),
        (
            PlannerActionKind.REVISE_STRATEGY,
            action_schema(
                PlannerActionKind.REVISE_STRATEGY,
                properties={"strategy_delta": strategy_delta},
                required=["strategy_delta"],
            ),
        ),
        (
            PlannerActionKind.START_BUILD,
            action_schema(
                PlannerActionKind.START_BUILD,
                properties={
                    "profile_patch": (
                        interview_profile
                        if require_interview_profile_patch
                        else infer_profile
                    )
                },
                required=(
                    ["profile_patch"]
                    if require_interview_profile_patch
                    else None
                ),
            ),
        ),
        (
            PlannerActionKind.REPORT_BLOCKER,
            action_schema(PlannerActionKind.REPORT_BLOCKER),
        ),
    ]
    return {"oneOf": [branch for kind, branch in branches if kind in allowed]}


def _allowed_planner_actions(
    profile: Dict[str, Any],
    budget: ResearchExecutionBudget,
    prior_actions: Iterable[Dict[str, Any]] = (),
) -> set[PlannerActionKind]:
    """Return actions that can actually execute during this planner turn."""
    allowed = set(PlannerActionKind)
    if profile.get("_interview_required", True) is True:
        answers = profile.get("uncertainty_answers")
        answered_count = len(answers) if isinstance(answers, dict) else 0
        if answered_count == 0:
            return {
                PlannerActionKind.ASK,
                PlannerActionKind.REPORT_BLOCKER,
            }
        if answered_count >= _MAX_INTERVIEW_QUESTIONS:
            return {
                PlannerActionKind.START_BUILD,
                PlannerActionKind.REPORT_BLOCKER,
            }
        return {
            PlannerActionKind.ASK,
            PlannerActionKind.START_BUILD,
            PlannerActionKind.REPORT_BLOCKER,
        }
    prior_action_kinds = {
        str(action.get("action_kind") or "")
        for action in prior_actions
        if isinstance(action, dict)
    }
    if prior_action_kinds:
        # One initial inference can populate every supported profile field.
        # Repeating infer after another action produced no-op loops in live use.
        allowed.discard(PlannerActionKind.INFER)

    final_action_turn = (
        budget.actions >= budget.limits.max_actions
        or budget.planner_calls >= budget.limits.max_planner_calls
    )
    if final_action_turn:
        return {
            PlannerActionKind.ASK,
            PlannerActionKind.START_BUILD,
            PlannerActionKind.REPORT_BLOCKER,
        }

    selection = profile.get("source_selection")
    enabled_sources = {
        str(source)
        for source, enabled in (selection.items() if isinstance(selection, dict) else [])
        if enabled is True
    }
    observations = profile.get("probe_observations")
    probed_sources = (
        {str(source) for source in observations}
        if isinstance(observations, dict)
        else set()
    )
    probes_remaining = (
        budget.probe_actions < budget.limits.max_probe_actions
        and bool(enabled_sources - probed_sources)
    )
    if not probes_remaining:
        allowed.discard(PlannerActionKind.PROBE_SEARCH)
    return allowed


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
    purpose_key: object = "",
) -> tuple[str, StructuralIdentity]:
    """Return a server-owned semantic identity.

    ``target`` and ``purpose_key`` remain accepted for API compatibility, but
    neither model-controlled value is trusted as the identity. Each supported
    uncertainty kind maps to one canonical information need. This prevents a
    model from re-asking a paraphrase by merely changing its target or key.
    """
    del target, purpose_key
    parsed_kind = kind if isinstance(kind, UncertaintyKind) else UncertaintyKind(str(kind))
    normalized_kind = parsed_kind.value
    normalized_target, normalized_purpose = _CANONICAL_UNCERTAINTY_PURPOSES[parsed_kind]
    identity = (normalized_kind, normalized_target, normalized_purpose)
    return f"unc_{normalized_kind}_{normalized_target}_{normalized_purpose}", identity


def _seen_identities(uncertainties: Iterable[ResearchUncertainty]) -> set[StructuralIdentity]:
    identities: set[StructuralIdentity] = set()
    for uncertainty in uncertainties:
        if uncertainty.state == UncertaintyState.REOPENED:
            continue
        _, identity = canonical_uncertainty_identity(
            uncertainty.kind,
            uncertainty.target,
            uncertainty.purpose_key,
        )
        identities.add(identity)
    return identities


def _has_value(payload: Dict[str, Any], key: str) -> bool:
    return key in payload and payload[key] not in (None, {}, [])


def _validate_action_shape(
    action_kind: PlannerActionKind,
    payload: Dict[str, Any],
    profile_patch: Dict[str, Any],
) -> Optional[str]:
    """Enforce the discriminated planner union before constructing an action."""
    has_uncertainty = _has_value(payload, "uncertainty")
    has_delta = _has_value(payload, "strategy_delta")
    probe_source = str(profile_patch.get("probe_source") or "").strip()
    probe_query = str(profile_patch.get("probe_query") or "").strip()
    has_probe_fields = "probe_source" in profile_patch or "probe_query" in profile_patch

    if action_kind == PlannerActionKind.ASK:
        if not has_uncertainty:
            return "Action 'ask' requires an 'uncertainty' object"
        if has_delta or has_probe_fields:
            return "Action 'ask' cannot include strategy_delta or probe fields"
    elif action_kind == PlannerActionKind.PROBE_SEARCH:
        if has_uncertainty or has_delta:
            return "Action 'probe_search' cannot include uncertainty or strategy_delta"
        if not probe_source or not probe_query:
            return "Action 'probe_search' requires probe_source and probe_query"
    elif action_kind == PlannerActionKind.REVISE_STRATEGY:
        if has_uncertainty or not has_delta or has_probe_fields:
            return "Action 'revise_strategy' requires only a strategy_delta"
    elif action_kind == PlannerActionKind.INFER:
        if has_uncertainty or has_delta or has_probe_fields:
            return "Action 'infer' cannot include uncertainty, strategy_delta, or probe fields"
        if not profile_patch:
            return "Action 'infer' requires a non-empty profile_patch"
    elif action_kind in {
        PlannerActionKind.REPORT_BLOCKER,
    }:
        if has_uncertainty or has_delta or profile_patch:
            return f"Action '{action_kind.value}' cannot include action-specific payloads"
    elif action_kind == PlannerActionKind.START_BUILD:
        if has_uncertainty or has_delta or has_probe_fields:
            return "Action 'start_build' cannot include uncertainty, strategy_delta, or probe fields"
    return None


def _validate_strategy_delta(raw_delta: Dict[str, Any]) -> Optional[str]:
    list_fields = ("add_keywords", "remove_keywords")
    for field_name in list_fields:
        value = raw_delta.get(field_name, [])
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            return f"strategy_delta.{field_name} must be a list of non-empty strings"
    adjustments = raw_delta.get("adjust_sources", {})
    if not isinstance(adjustments, dict) or any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, bool)
        for key, value in adjustments.items()
    ):
        return "strategy_delta.adjust_sources must map source names to booleans"
    weights = raw_delta.get("weight_adjustments", {})
    if not isinstance(weights, dict):
        return "strategy_delta.weight_adjustments must be an object"
    for key, value in weights.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            return "strategy_delta weights must be finite numbers between 0 and 1"
    reasoning = raw_delta.get("reasoning", "")
    if reasoning is not None and not isinstance(reasoning, str):
        return "strategy_delta.reasoning must be a string"
    return None


def validate_planner_payload(
    payload: Dict[str, Any],
    resolved_ids: set[str] | None = None,
    seen_identities: set[StructuralIdentity] | None = None,
    allowed_actions: set[PlannerActionKind] | None = None,
    require_interview_profile_patch: bool = False,
) -> Tuple[Optional[PlannerAction], Optional[str]]:
    """Validate a complete planner payload before any user-visible text is emitted."""
    action_str = payload.get("action")
    if not isinstance(action_str, str) or not action_str:
        return None, "Missing 'action' field in payload"

    try:
        action_kind = PlannerActionKind(action_str)
    except ValueError:
        return None, f"Invalid action_kind: {action_str}"
    if allowed_actions is not None and action_kind not in allowed_actions:
        return None, f"Action '{action_kind.value}' is unavailable for this turn"

    profile_patch = payload.get("profile_patch") or {}
    if not isinstance(profile_patch, dict):
        return None, "profile_patch must be an object"
    shape_error = _validate_action_shape(action_kind, payload, profile_patch)
    if shape_error:
        return None, shape_error

    uncertainty: Optional[ResearchUncertainty] = None
    if action_kind == PlannerActionKind.ASK:
        unc_dict = payload.get("uncertainty")
        if not isinstance(unc_dict, dict):  # guarded by the union validator
            return None, "Action 'ask' requires an 'uncertainty' object"

        try:
            unc_kind = UncertaintyKind(str(unc_dict.get("kind") or ""))
        except ValueError:
            return None, f"Invalid uncertainty kind: {unc_dict.get('kind')}"

        target = str(unc_dict.get("target") or "").strip()
        question = str(unc_dict.get("question") or "").strip()
        reason = str(unc_dict.get("reason") or "").strip()
        if not target or not question or not reason:
            return None, "Question uncertainty requires target, question, and reason"

        canonical_id, identity = canonical_uncertainty_identity(
            unc_kind,
            target,
            unc_dict.get("purpose_key"),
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
        if not _MIN_QUESTION_INFORMATION_GAIN <= information_gain <= 1.0:
            return None, (
                "expected_information_gain must be between "
                f"{_MIN_QUESTION_INFORMATION_GAIN:g} and 1"
            )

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

    if (
        require_interview_profile_patch
        and action_kind in {PlannerActionKind.ASK, PlannerActionKind.START_BUILD}
        and (
            not isinstance(profile_patch.get("search_queries"), list)
            or not any(
                isinstance(query, str) and query.strip()
                for query in profile_patch["search_queries"]
            )
        )
    ):
        return None, (
            f"Action '{action_kind.value}' must update search_queries "
            "after an interview answer"
        )

    delta: Optional[StrategyDelta] = None
    if _has_value(payload, "strategy_delta"):
        raw_delta = payload["strategy_delta"]
        if not isinstance(raw_delta, dict):
            return None, "strategy_delta must be an object"
        delta_error = _validate_strategy_delta(raw_delta)
        if delta_error:
            return None, delta_error
        delta = StrategyDelta(
            add_keywords=[item.strip() for item in raw_delta.get("add_keywords") or []],
            remove_keywords=[item.strip() for item in raw_delta.get("remove_keywords") or []],
            adjust_sources=dict(raw_delta.get("adjust_sources") or {}),
            weight_adjustments={
                key: float(value)
                for key, value in (raw_delta.get("weight_adjustments") or {}).items()
            },
            reasoning=str(raw_delta.get("reasoning") or ""),
        )

    try:
        confidence = float(payload.get("confidence", 1.0))
    except (TypeError, ValueError):
        return None, "confidence must be numeric"
    if not 0.0 <= confidence <= 1.0:
        return None, "confidence must be between 0 and 1"
    summary = str(payload.get("summary") or "").strip()
    if not summary and uncertainty is not None:
        summary = uncertainty.question
    if not summary:
        return None, "Planner action requires a user-facing summary"
    if len(summary) > 600:
        return None, "Planner action summary must be at most 600 characters"

    return PlannerAction(
        id=new_id(),
        session_id=str(payload.get("session_id") or ""),
        action_kind=action_kind,
        uncertainty=uncertainty,
        strategy_delta=delta,
        profile_patch=profile_patch,
        confidence=confidence,
        summary=summary,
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


def _budget_blocker(
    *,
    session_id: str,
    budget: ResearchExecutionBudget,
    counter: str,
    metrics: Dict[str, Any],
) -> PlannerAction:
    action = PlannerAction(
        id=new_id(),
        session_id=session_id,
        action_kind=PlannerActionKind.REPORT_BLOCKER,
        metrics={
            **metrics,
            "stop_reason": f"{counter}_budget_exhausted",
            "budget": budget.snapshot(),
        },
        summary=(
            "I couldn't complete this planning step in one attempt. "
            "Try again without changing your request."
        ),
    )
    record_agent_action(session_id, action)
    return action


async def _production_llm_call(
    metrics: Dict[str, Any],
    allowed_actions: set[PlannerActionKind],
    *,
    require_interview_profile_patch: bool,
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
            response_schema=planner_response_schema(
                allowed_actions,
                require_interview_profile_patch=require_interview_profile_patch,
            ),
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
    allowed_actions: set[PlannerActionKind],
    budget: ResearchExecutionBudget,
    *,
    require_interview_profile_patch: bool = False,
) -> str:
    seen_payload = [
        {"kind": kind, "target": target, "purpose_key": purpose}
        for kind, target, purpose in sorted(seen)
    ]
    allowed_payload = sorted(action.value for action in allowed_actions)
    observations = profile.get("probe_observations")
    probed_sources = (
        sorted(str(source) for source in observations)
        if isinstance(observations, dict)
        else []
    )
    probes_remaining = max(
        0,
        budget.limits.max_probe_actions - budget.probe_actions,
    )
    prompt = (
        f"Current UTC date: {datetime.now(UTC).date().isoformat()}\n"
        f"Research Statement: {statement}\n"
        f"Current Profile: {json.dumps(profile, sort_keys=True)}\n"
        f"Already asked or resolved structural uncertainties: {json.dumps(seen_payload)}\n\n"
        f"Allowed actions for this turn: {json.dumps(allowed_payload)}\n"
        f"Search probes remaining in this cycle: {probes_remaining}\n"
        f"Sources already probed: {json.dumps(probed_sources)}\n\n"
        "Determine the next action using only the allowed actions. Do not repeat any "
        "listed structural uncertainty. Never probe a source listed as already probed; "
        "each source probe already performs bounded adaptive query mutation internally."
    )
    if profile.get("_interview_required", True) is True:
        prompt += _interview_output_contract(
            allowed_actions,
            require_profile_patch=require_interview_profile_patch,
        )
    return prompt


def _interview_output_contract(
    allowed_actions: set[PlannerActionKind],
    *,
    require_profile_patch: bool,
) -> str:
    """Make the interview union visible to models that ignore response_format.

    oMLX receives the strict JSON Schema out-of-band, but some local chat
    templates only honor the JSON-object constraint and never expose nested
    required fields to the model. This prompt-side contract contains structure,
    not question content, so every user-facing question remains model-generated.
    """

    shapes: list[str] = []
    if PlannerActionKind.ASK in allowed_actions:
        ask_shape: Dict[str, Any] = {
            "action": "ask",
            "confidence": "<number from 0 to 1>",
            "summary": (
                "<brief topic-specific acknowledgement; no question here>"
            ),
            "uncertainty": {
                "kind": (
                    "<choose exactly one of: "
                    + ", ".join(kind.value for kind in UncertaintyKind)
                    + ">"
                ),
                "target": "<topic-specific missing requirement>",
                "question": "<one natural topic-specific question>",
                "reason": "<how the answer changes the search strategy>",
                "expected_information_gain": "<number from 0.5 to 1>",
            },
        }
        if require_profile_patch:
            ask_shape["profile_patch"] = {
                "search_queries": [
                    "<query rebuilt from the request and interview answers>"
                ]
            }
        shapes.append(json.dumps(ask_shape, ensure_ascii=False))

    if PlannerActionKind.START_BUILD in allowed_actions:
        start_shape: Dict[str, Any] = {
            "action": "start_build",
            "confidence": "<number from 0 to 1>",
            "summary": "<natural acknowledgement that research can begin>",
        }
        if require_profile_patch:
            start_shape["profile_patch"] = {
                "search_queries": [
                    "<query rebuilt from the request and interview answers>"
                ]
            }
        shapes.append(json.dumps(start_shape, ensure_ascii=False))

    if PlannerActionKind.REPORT_BLOCKER in allowed_actions:
        shapes.append(
            json.dumps(
                {
                    "action": "report_blocker",
                    "confidence": "<number from 0 to 1>",
                    "summary": "<specific capability or model blocker>",
                },
                ensure_ascii=False,
            )
        )

    return (
        "\n\nINTERVIEW JSON CONTRACT\n"
        "Return exactly one JSON object using one allowed shape below. Include every "
        "field shown for that shape. Replace every angle-bracketed description with "
        "content derived from this user's request; never copy placeholder text. Do "
        "not add fields from another shape.\n"
        + "\n".join(shapes)
    )


async def _parse_with_one_repair(
    raw_response: str,
    *,
    session_id: str,
    llm_call: LLMCall,
    resolved_ids: set[str],
    seen: set[StructuralIdentity],
    allowed_actions: set[PlannerActionKind],
    require_interview_profile_patch: bool,
    metrics: Dict[str, Any],
    budget: ResearchExecutionBudget,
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
            action, error = validate_planner_payload(
                payload,
                resolved_ids,
                seen,
                allowed_actions,
                require_interview_profile_patch,
            )
            if action or (error and error.startswith("duplicate_uncertainty:")):
                return action, error

    logger.warning("Planner payload invalid; performing one structured repair: %s", error)
    if not budget.consume("model_calls"):
        return None, "model_calls_budget_exhausted"
    metrics["repairs"] = int(metrics.get("repairs", 0)) + 1
    metrics["model_calls"] = int(metrics.get("model_calls", 0)) + 1
    interview_actions = {
        PlannerActionKind.ASK,
        PlannerActionKind.START_BUILD,
        PlannerActionKind.REPORT_BLOCKER,
    }
    repair_contract = (
        _interview_output_contract(
            allowed_actions,
            require_profile_patch=require_interview_profile_patch,
        )
        if allowed_actions <= interview_actions
        else ""
    )
    repaired = await attempt_structured_repair(
        raw_response,
        error,
        llm_call,
        contract=repair_contract,
    )
    if not repaired:
        return None, error
    repaired["session_id"] = session_id
    return validate_planner_payload(
        repaired,
        resolved_ids,
        seen,
        allowed_actions,
        require_interview_profile_patch,
    )


async def plan_next_action(
    session_id: str,
    statement: str,
    profile: Dict[str, Any],
    resolved_uncertainty_ids: List[str],
    llm_call: Optional[LLMCall] = None,
    budget: Optional[ResearchExecutionBudget] = None,
) -> PlannerAction:
    """Plan one action with one repair and one bounded duplicate replan."""
    budget = budget or ResearchExecutionBudget()
    metrics: Dict[str, Any] = {"model_calls": 0, "repairs": 0, "duplicate_replans": 0}
    if not budget.consume("planner_calls"):
        return _budget_blocker(
            session_id=session_id,
            budget=budget,
            counter="planner_calls",
            metrics=metrics,
        )

    persisted = list_uncertainties(session_id)
    prior_actions = list_agent_actions(session_id)
    seen = _seen_identities(persisted)
    resolved_ids = {
        *resolved_uncertainty_ids,
        *(
            uncertainty.id
            for uncertainty in persisted
            if uncertainty.state != UncertaintyState.REOPENED
        ),
    }
    allowed_actions = _allowed_planner_actions(
        profile,
        budget,
        prior_actions,
    )
    answers = profile.get("uncertainty_answers")
    require_interview_profile_patch = (
        profile.get("_interview_required", True) is True
        and isinstance(answers, dict)
        and bool(answers)
    )

    if llm_call is None:
        llm_call, unavailable_summary = await _production_llm_call(
            metrics,
            allowed_actions,
            require_interview_profile_patch=require_interview_profile_patch,
        )
        if llm_call is None:
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                metrics={**metrics, "budget": budget.snapshot()},
                summary=unavailable_summary or _safe_blocker_summary("unavailable"),
            )
            record_agent_action(session_id, action)
            return action

    prompt = _planner_prompt(
        statement,
        profile,
        seen,
        allowed_actions,
        budget,
        require_interview_profile_patch=require_interview_profile_patch,
    )
    action: Optional[PlannerAction] = None
    error: Optional[str] = None

    for duplicate_attempt in range(2):
        try:
            if not budget.consume("model_calls"):
                action = _budget_blocker(
                    session_id=session_id,
                    budget=budget,
                    counter="model_calls",
                    metrics=metrics,
                )
                return action
            metrics["model_calls"] = int(metrics.get("model_calls", 0)) + 1
            raw_response = await llm_call(PLANNER_SYSTEM_PROMPT, prompt)
            action, error = await _parse_with_one_repair(
                raw_response,
                session_id=session_id,
                llm_call=llm_call,
                resolved_ids=resolved_ids,
                seen=seen,
                allowed_actions=allowed_actions,
                require_interview_profile_patch=require_interview_profile_patch,
                metrics=metrics,
                budget=budget,
            )
        except Exception:
            logger.exception("Refinement model request failed")
            action = None
            error = "model_error"

        if action is not None:
            break
        if not (error or "").startswith("duplicate_uncertainty:"):
            break
        if duplicate_attempt >= 1:
            break
        metrics["duplicate_replans"] = int(metrics["duplicate_replans"]) + 1
        prompt += (
            "\n\nThe previous proposed question duplicated an uncertainty already handled "
            f"({error}). Replan once with a genuinely different action. Do not rename or "
            "paraphrase the same uncertainty."
        )

    if action is None:
        if (error or "").startswith("duplicate_uncertainty:"):
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                metrics={
                    "stop_reason": "duplicate_uncertainty",
                    "blocked_identity": error.removeprefix("duplicate_uncertainty:"),
                    "event_type": "question_blocked_duplicate",
                },
                summary=(
                    "The planner repeated an uncertainty that was already handled. "
                    "The duplicate question was blocked; resume to replan."
                ),
            )
        elif error == "model_calls_budget_exhausted":
            action = _budget_blocker(
                session_id=session_id,
                budget=budget,
                counter="model_calls",
                metrics=metrics,
            )
            return action
        else:
            action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.REPORT_BLOCKER,
                summary=_safe_blocker_summary(
                    "model_error" if error == "model_error" else "invalid_output"
                ),
            )

    action.metrics = {
        **metrics,
        **action.metrics,
        "budget": budget.snapshot(),
    }
    if action.uncertainty is not None:
        save_uncertainty(session_id, action.uncertainty)
    record_agent_action(session_id, action)
    return action
