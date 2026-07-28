"""Canonical Agentic 0.2 session lifecycle."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Dict, Optional

from backend.agents.discovery.registry import default_source_registry
from backend.agents.discovery.types import SourceAdapterContext, TopicProfile
from backend.agents.research.planner import (
    new_id,
    plan_next_action,
)
from backend.agents.research.policy import apply_strategy_delta
from backend.agents.research.search_controller import run_adaptive_source_search
from backend.agents.research.types import (
    ChangeAuthority,
    PlannerAction,
    PlannerActionKind,
    ResearchBudgetLimits,
    ResearchExecutionBudget,
    SearchStrategyVersion,
    UncertaintyState,
)
from backend.app.db.research import (
    create_research_session,
    get_active_strategy_version,
    get_research_session,
    list_agent_actions,
    list_uncertainties,
    record_agent_action,
    save_strategy_version,
    save_uncertainty,
    update_research_session,
)
from backend.app.db.topics import get_topic_profile
from backend.app.services.strategy_learning import apply_active_strategy_overlay

logger = logging.getLogger(__name__)

LLMCall = Callable[[str, str], Awaitable[str]]
_PROTECTED_PROFILE_KEYS = {
    "must_have_terms",
    "must_have_aliases",
    "exclusions",
    "negative_constraints",
    "source_selection",
    "requested_sources",
    "gmail_rules",
    "schedule",
    "schedule_config",
    "delivery_config",
    "content_limits",
    "pipeline_limits",
    "lookback_hours",
}


def _merge_profile_patch(
    profile: Dict[str, Any],
    patch: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge model inferences without overwriting explicit user constraints."""
    merged = dict(profile)
    explicit_fields = {
        str(field)
        for field in profile.get("_explicit_user_fields", [])
        if isinstance(field, str)
    }
    for key, value in patch.items():
        if key in _PROTECTED_PROFILE_KEYS and key in explicit_fields:
            continue
        merged[key] = value
    return merged


def _status_for_action(action: PlannerAction) -> str:
    if action.action_kind == PlannerActionKind.REPORT_BLOCKER:
        return "blocked"
    if action.action_kind == PlannerActionKind.START_BUILD:
        return "ready"
    return "active"


def _response(
    session: Dict[str, Any],
    action: PlannerAction,
    *,
    first: bool,
    actions: list[PlannerAction],
) -> Dict[str, Any]:
    return {
        "research_version": 2,
        "session": session,
        "first_action" if first else "action": action,
        "actions": actions,
    }


def _runtime_blocker(
    session_id: str,
    summary: str,
    *,
    stop_reason: str = "runtime_error",
    budget: Optional[ResearchExecutionBudget] = None,
) -> PlannerAction:
    action = PlannerAction(
        id=new_id(),
        session_id=session_id,
        action_kind=PlannerActionKind.REPORT_BLOCKER,
        metrics={
            "stop_reason": stop_reason,
            **({"budget": budget.snapshot()} if budget else {}),
        },
        summary=summary,
    )
    record_agent_action(session_id, action)
    return action


def _apply_strategy_action(
    session: Dict[str, Any],
    action: PlannerAction,
) -> Dict[str, Any]:
    if action.strategy_delta is None:
        raise ValueError("Strategy revision did not include a strategy_delta.")
    topic_id = str(session.get("topic_id") or session["session_id"])
    active = get_active_strategy_version(topic_id) if session.get("topic_id") else None
    current = active or SearchStrategyVersion(
        version_id=f"{topic_id}_runtime",
        topic_id=topic_id,
        version_number=0,
        created_at=datetime.now(UTC).isoformat(),
        profile_snapshot=session["profile"],
        query_configs={},
        is_active=bool(session.get("topic_id")),
    )
    revised, result = apply_strategy_delta(
        current,
        action.strategy_delta,
        authority=ChangeAuthority.AGENT,
    )
    profile = _merge_profile_patch(session["profile"], revised.profile_snapshot)
    if revised.query_configs.get("source_weights"):
        profile["source_weights"] = revised.query_configs["source_weights"]
    profile["last_strategy_mutation"] = {
        "applied_changes": result.applied_changes,
        "rejected_changes": result.rejected_changes,
        "reasoning": action.strategy_delta.reasoning,
    }
    if session.get("topic_id"):
        revised.profile_snapshot = profile
        save_strategy_version(revised)
    return profile


async def _execute_probe(
    session: Dict[str, Any],
    action: PlannerAction,
) -> Dict[str, Any]:
    source = str(action.profile_patch.get("probe_source") or "").strip()
    query = str(action.profile_patch.get("probe_query") or "").strip()
    selection = dict(session["profile"].get("source_selection") or {})
    if not source or not query:
        raise ValueError("Search probe did not include a source and query.")
    if not selection.get(source):
        raise ValueError("Search probe requested a source the user did not enable.")

    registry = default_source_registry()
    adapter = next((item for item in registry.adapters() if item.name == source), None)
    if adapter is None:
        raise ValueError("Search probe requested an unknown source.")

    profile_payload = {
        **session["profile"],
        "statement": session["statement"],
        "search_queries": [query],
        "source_queries": {source: [query]},
    }
    topic_profile = TopicProfile.from_dict(profile_payload)
    context = SourceAdapterContext(
        exploration_id=f"probe-{session['session_id']}",
        lookback_hours=topic_profile.lookback_hours,
        candidate_limit=10,
    )

    async def call_adapter(_source: str, revised_query: str) -> list[Dict[str, Any]]:
        revised_profile = TopicProfile.from_dict(
            {
                **topic_profile.to_dict(),
                "search_queries": [revised_query],
                "source_queries": {source: [revised_query]},
            }
        )
        candidates = await adapter.query(revised_profile, context)
        return [
            {
                "title": candidate.payload.metadata.get("title")
                or candidate.payload.raw_text[:160],
                "url": candidate.payload.original_url,
                "score": candidate.score,
            }
            for candidate in candidates
        ]

    observations, attempts = await run_adaptive_source_search(
        session_id=session["session_id"],
        source=source,
        initial_query=query,
        adapter_func=call_adapter,
        max_rounds=2,
        required_terms=[
            *session["profile"].get("must_have_terms", []),
            *session["profile"].get("priority_terms", []),
        ],
        forbidden_terms=[
            *session["profile"].get("exclusions", []),
            *session["profile"].get("negative_constraints", []),
        ],
    )
    profile = dict(session["profile"])
    probe_observations = dict(profile.get("probe_observations") or {})
    probe_observations[source] = {
        "queries": [attempt.query for attempt in attempts],
        "result_count": observations[-1].result_count if observations else 0,
        "unique_urls": observations[-1].unique_urls if observations else 0,
        "topic_relevance": observations[-1].topic_relevance if observations else 0.0,
    }
    profile["probe_observations"] = probe_observations
    profile.pop("probe_source", None)
    profile.pop("probe_query", None)
    return profile


async def _run_autonomous_cycle(
    *,
    session: Dict[str, Any],
    llm_call: Optional[LLMCall],
    budget: ResearchExecutionBudget,
) -> tuple[Dict[str, Any], PlannerAction, list[PlannerAction]]:
    actions: list[PlannerAction] = []
    while budget.consume("actions"):
        action = await plan_next_action(
            session_id=session["session_id"],
            statement=session["statement"],
            profile=session["profile"],
            resolved_uncertainty_ids=[],
            llm_call=llm_call,
            budget=budget,
        )
        actions.append(action)
        profile = _merge_profile_patch(session["profile"], action.profile_patch)
        try:
            if action.action_kind == PlannerActionKind.REVISE_STRATEGY:
                profile = _apply_strategy_action({**session, "profile": profile}, action)
            elif action.action_kind == PlannerActionKind.PROBE_SEARCH:
                if not budget.consume("probe_actions"):
                    profile.pop("probe_source", None)
                    profile.pop("probe_query", None)
                    action = _runtime_blocker(
                        session["session_id"],
                        (
                            "I couldn't complete this planning step in one attempt. "
                            "Try again without changing your request."
                        ),
                        stop_reason="probe_actions_budget_exhausted",
                        budget=budget,
                    )
                    actions.append(action)
                else:
                    profile = await _execute_probe({**session, "profile": profile}, action)
        except Exception:
            logger.exception("Agentic research action could not be executed")
            action = _runtime_blocker(
                session["session_id"],
                "The research agent could not execute its planned action. Check source and model health, then resume.",
                stop_reason="action_execution_failed",
                budget=budget,
            )
            actions.append(action)

        session = update_research_session(
            session["session_id"],
            profile=profile,
            status=_status_for_action(action),
        ) or {**session, "profile": profile}
        if action.action_kind in {
            PlannerActionKind.ASK,
            PlannerActionKind.START_BUILD,
            PlannerActionKind.REPORT_BLOCKER,
        }:
            return session, action, actions

    action = _runtime_blocker(
        session["session_id"],
        "I couldn't settle on a research plan in this attempt. Try again without changing your request.",
        stop_reason="actions_budget_exhausted",
        budget=budget,
    )
    actions.append(action)
    session = update_research_session(session["session_id"], status="blocked") or session
    return session, action, actions


async def start_research_session_service(
    statement: str,
    profile_override: Optional[Dict[str, Any]] = None,
    topic_id: Optional[str] = None,
    llm_call: Optional[LLMCall] = None,
    budget_limits: Optional[ResearchBudgetLimits] = None,
    interview_required: bool = True,
) -> Dict[str, Any]:
    """Create a version-pinned session and evaluate exactly one first action."""
    profile = dict(profile_override or {})
    profile.setdefault("statement", statement)
    profile["_interview_required"] = interview_required
    explicit_fields = {
        str(field)
        for field in profile.get("_explicit_user_fields", [])
        if isinstance(field, str)
    }
    explicit_fields.update(
        key for key in _PROTECTED_PROFILE_KEYS if key in profile
    )
    profile["_explicit_user_fields"] = sorted(explicit_fields)
    if topic_id:
        topic = get_topic_profile(topic_id)
        if topic and isinstance(topic.get("profile"), dict):
            profile = {**topic["profile"], **profile}
            explicit_fields = {
                *profile.get("_explicit_user_fields", []),
                *(
                    key
                    for key in _PROTECTED_PROFILE_KEYS
                    if key in topic["profile"]
                ),
            }
            profile["_explicit_user_fields"] = sorted(explicit_fields)
        profile = apply_active_strategy_overlay(topic_id, profile)

    session = create_research_session(statement, profile, topic_id)

    session, action, actions = await _run_autonomous_cycle(
        session=session,
        llm_call=llm_call,
        budget=ResearchExecutionBudget(budget_limits or ResearchBudgetLimits()),
    )
    return _response(session, action, first=True, actions=actions)


async def submit_user_response_service(
    session_id: str,
    user_text: str,
    uncertainty_id: Optional[str] = None,
    llm_call: Optional[LLMCall] = None,
    budget_limits: Optional[ResearchBudgetLimits] = None,
) -> Dict[str, Any]:
    """Attach an answer to one structural uncertainty, then plan one next action."""
    session = get_research_session(session_id)
    if not session:
        raise ValueError("Research session not found.")
    if int(session.get("research_version") or 0) != 2:
        raise ValueError("Session is not an Agentic 0.2 session.")

    uncertainties = list_uncertainties(session_id)
    open_uncertainties = [
        uncertainty
        for uncertainty in uncertainties
        if uncertainty.state == UncertaintyState.OPEN
    ]
    if uncertainty_id is None and len(open_uncertainties) == 1:
        uncertainty_id = open_uncertainties[0].id

    answer_action: Optional[PlannerAction] = None
    if uncertainty_id:
        target = next(
            (uncertainty for uncertainty in uncertainties if uncertainty.id == uncertainty_id),
            None,
        )
        if target is None:
            raise ValueError("The referenced uncertainty does not exist.")
        if target.state in {UncertaintyState.ANSWERED, UncertaintyState.RESOLVED}:
            evidence = user_text.strip()
            if not evidence or evidence.casefold() == str(target.answer or "").strip().casefold():
                raise ValueError(
                    "Reopening a resolved uncertainty requires contradictory revision evidence."
                )
            profile = dict(session["profile"])
            revisions = dict(profile.get("uncertainty_revisions") or {})
            prior_revision = dict(revisions.get(target.id) or {})
            if int(prior_revision.get("reopen_count") or 0) >= 1:
                raise ValueError("The uncertainty has already been reopened once.")
            revisions[target.id] = {
                "reopen_count": 1,
                "prior_answer": target.answer,
                "contradiction_evidence": evidence,
            }
            profile["uncertainty_revisions"] = revisions
            target.state = UncertaintyState.REOPENED
            save_uncertainty(session_id, target)
            session = (
                update_research_session(
                    session_id,
                    profile=profile,
                    status="active",
                )
                or session
            )
        elif target.state in {UncertaintyState.OPEN, UncertaintyState.REOPENED}:
            target.answer = user_text.strip()
            target.state = UncertaintyState.ANSWERED
            save_uncertainty(session_id, target)
            profile = dict(session["profile"])
            answers = dict(profile.get("uncertainty_answers") or {})
            answers[target.purpose_key] = target.answer
            profile["uncertainty_answers"] = answers
            session = update_research_session(session_id, profile=profile, status="active") or session
            answer_action = PlannerAction(
                id=new_id(),
                session_id=session_id,
                action_kind=PlannerActionKind.INFER,
                uncertainty=target,
                metrics={"event_type": "question_answered"},
                summary="The answer was attached to its research uncertainty.",
            )
            record_agent_action(session_id, answer_action)
        else:
            raise ValueError("The referenced uncertainty cannot be answered.")
    elif user_text.strip():
        profile = dict(session["profile"])
        notes = list(profile.get("user_notes") or [])
        notes.append(user_text.strip())
        profile["user_notes"] = notes[-20:]
        session = update_research_session(session_id, profile=profile, status="active") or session

    session, action, actions = await _run_autonomous_cycle(
        session=session,
        llm_call=llm_call,
        budget=ResearchExecutionBudget(budget_limits or ResearchBudgetLimits()),
    )
    if answer_action is not None:
        actions.insert(0, answer_action)
    return _response(session, action, first=False, actions=actions)


async def resume_research_session_service(
    session_id: str,
    *,
    llm_call: Optional[LLMCall] = None,
    budget_limits: Optional[ResearchBudgetLimits] = None,
) -> Dict[str, Any]:
    session = get_research_session(session_id)
    if not session:
        raise ValueError("Research session not found.")
    session = update_research_session(session_id, status="active") or session
    open_uncertainty = next(
        (
            uncertainty
            for uncertainty in list_uncertainties(session_id)
            if uncertainty.state in {
                UncertaintyState.OPEN,
                UncertaintyState.REOPENED,
            }
        ),
        None,
    )
    if open_uncertainty is not None:
        prior_ask = next(
            (
                action
                for action in reversed(list_agent_actions(session_id))
                if action.get("action_kind") == PlannerActionKind.ASK.value
                and action.get("uncertainty_id") == open_uncertainty.id
            ),
            None,
        )
        action = PlannerAction(
            id=str((prior_ask or {}).get("id") or new_id()),
            session_id=session_id,
            action_kind=PlannerActionKind.ASK,
            uncertainty=open_uncertainty,
            metrics={"event_type": "question_replayed"},
            confidence=float((prior_ask or {}).get("confidence") or 1.0),
            summary=str(
                (prior_ask or {}).get("summary")
                or "I still need your answer to the question below before I continue."
            ),
        )
        return _response(session, action, first=False, actions=[action])
    session, action, actions = await _run_autonomous_cycle(
        session=session,
        llm_call=llm_call,
        budget=ResearchExecutionBudget(budget_limits or ResearchBudgetLimits()),
    )
    return _response(session, action, first=False, actions=actions)


def start_build_research_session_service(session_id: str) -> Dict[str, Any]:
    session = get_research_session(session_id)
    if not session:
        raise ValueError("Research session not found.")
    action = PlannerAction(
        id=new_id(),
        session_id=session_id,
        action_kind=PlannerActionKind.START_BUILD,
        summary="User confirmed the current research plan; starting the brief build.",
    )
    record_agent_action(session_id, action)
    session = update_research_session(session_id, status="ready") or session
    return _response(session, action, first=False, actions=[action])
