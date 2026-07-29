"""Unit tests for ModelClient contract integration, keyword-only calls, and sanitized report_blockers."""

from __future__ import annotations

import json
import pytest
from backend.agents.research.planner import plan_next_action, planner_response_schema
from backend.agents.research.types import PlannerActionKind
from backend.app.db.database import init_database
from backend.app.db.research import create_research_session


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_model_contract.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_planner_model_routing_uses_keyword_contract(monkeypatch):
    session = create_research_session("AI research topic", {})
    sid = session["session_id"]

    calls: list[dict] = []

    class FakeKeywordClient:
        async def complete_response(
            self,
            *,
            system: str,
            prompt: str,
            max_tokens: int = 900,
            json_mode: bool = True,
            response_schema: dict | None = None,
        ):
            calls.append(
                {
                    "system": system,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "json_mode": json_mode,
                    "response_schema": response_schema,
                }
            )
            class FakeResp:
                content = json.dumps({
                    "action": "start_build",
                    "confidence": 0.95,
                    "summary": "I have what I need, so I’m starting the research now.",
                })
                total_ms = 120
                prompt_tokens = 45
                completion_tokens = 25
                tokens_per_sec = 15.0
            return FakeResp()

    from backend.app.services.model_routing import RouteResolution
    fake_res = RouteResolution(client=FakeKeywordClient(), route={"provider": "local", "model": "test-v2"})

    monkeypatch.setattr("backend.app.services.model_routing.client_for_agent", lambda *a, **kw: fake_res)

    action = await plan_next_action(
        session_id=sid,
        statement="AI research topic",
        profile={
            "source_selection": {"web_search": True},
            "_interview_required": False,
        },
        resolved_uncertainty_ids=[],
    )

    assert len(calls) == 1
    assert calls[0]["system"] != ""
    assert "Research Statement: AI research topic" in calls[0]["prompt"]
    assert calls[0]["json_mode"] is True
    assert calls[0]["response_schema"] == planner_response_schema()
    assert len(calls[0]["response_schema"]["oneOf"]) == len(PlannerActionKind)
    assert action.action_kind == PlannerActionKind.START_BUILD


@pytest.mark.anyio
async def test_production_schema_excludes_already_probed_search_action(monkeypatch):
    session = create_research_session("Open weight model releases", {})
    calls: list[dict] = []

    class FakeKeywordClient:
        async def complete_response(
            self,
            *,
            system: str,
            prompt: str,
            max_tokens: int,
            json_mode: bool,
            response_schema: dict | None = None,
        ):
            calls.append({"prompt": prompt, "response_schema": response_schema})

            class FakeResp:
                content = json.dumps(
                    {
                        "action": "start_build",
                        "confidence": 0.95,
                        "summary": "I found enough evidence to begin.",
                    }
                )
                total_ms = 10
                prompt_tokens = 5
                completion_tokens = 5

            return FakeResp()

    from backend.app.services.model_routing import RouteResolution

    monkeypatch.setattr(
        "backend.app.services.model_routing.client_for_agent",
        lambda *_args, **_kwargs: RouteResolution(
            client=FakeKeywordClient(),
            route={"provider": "local", "model": "test-v2"},
        ),
    )

    action = await plan_next_action(
        session_id=session["session_id"],
        statement=session["statement"],
        profile={
            "source_selection": {"web_search": True},
            "_interview_required": False,
            "probe_observations": {
                "web_search": {
                    "result_count": 9,
                    "unique_urls": 9,
                    "topic_relevance": 0.89,
                },
            },
        },
        resolved_uncertainty_ids=[],
    )

    branch_actions = {
        branch["properties"]["action"]["const"]
        for branch in calls[0]["response_schema"]["oneOf"]
    }
    assert "probe_search" not in branch_actions
    assert action.action_kind == PlannerActionKind.START_BUILD


@pytest.mark.anyio
async def test_planner_model_failure_returns_sanitized_report_blocker():
    session = create_research_session("Failing topic", {})
    sid = session["session_id"]

    async def failing_llm(system: str, prompt: str) -> str:
        raise RuntimeError("Secret API token xyz123 failed HTTP 500 connection refused")

    action = await plan_next_action(
        session_id=sid,
        statement="Failing topic",
        profile={},
        resolved_uncertainty_ids=[],
        llm_call=failing_llm,
    )

    assert action.action_kind == PlannerActionKind.REPORT_BLOCKER
    # Confirm credentials or raw traceback details are not leaked in summary
    assert "xyz123" not in action.summary
    assert "failed" in action.summary.lower()


@pytest.mark.anyio
async def test_production_client_malformed_json_gets_one_repair(monkeypatch):
    session = create_research_session("Repair test", {})
    calls = 0

    class FakeRawClient:
        async def complete_response(
            self,
            *,
            system: str,
            prompt: str,
            max_tokens: int,
            json_mode: bool,
            response_schema: dict | None = None,
        ):
            nonlocal calls
            calls += 1

            class FakeResp:
                content = (
                    "not valid JSON"
                    if calls == 1
                    else json.dumps({
                        "action": "start_build",
                        "confidence": 0.9,
                        "summary": "I repaired the plan and can begin the research.",
                    })
                )
                total_ms = 10
                prompt_tokens = 5
                completion_tokens = 5

            return FakeResp()

    from backend.app.services.model_routing import RouteResolution

    monkeypatch.setattr(
        "backend.app.services.model_routing.client_for_agent",
        lambda *_args, **_kwargs: RouteResolution(
            client=FakeRawClient(),
            route={"provider": "local", "model": "repair-test"},
        ),
    )

    action = await plan_next_action(
        session_id=session["session_id"],
        statement=session["statement"],
        profile={
            **session["profile"],
            "_interview_required": False,
        },
        resolved_uncertainty_ids=[],
    )

    assert action.action_kind == PlannerActionKind.START_BUILD
    assert calls == 2
    assert action.metrics["repairs"] == 1


@pytest.mark.anyio
async def test_opening_interview_schema_only_allows_question_or_honest_blocker(
    monkeypatch,
):
    session = create_research_session("Budget travel through Baja California", {})
    calls: list[dict] = []

    class FakeInterviewClient:
        async def complete_response(
            self,
            *,
            system: str,
            prompt: str,
            max_tokens: int,
            json_mode: bool,
            response_schema: dict | None = None,
        ):
            calls.append(
                {
                    "system": system,
                    "prompt": prompt,
                    "schema": response_schema,
                }
            )

            class FakeResp:
                content = json.dumps(
                    {
                        "action": "ask",
                        "confidence": 0.95,
                        "summary": (
                            "I can shape this around the kind of Baja trip "
                            "you actually want to take."
                        ),
                        "uncertainty": {
                            "kind": "scope_boundary",
                            "target": "baja_route",
                            "question": (
                                "Are you imagining a short northern Baja trip "
                                "or traveling farther down the peninsula?"
                            ),
                            "reason": (
                                "The route changes transport, lodging, and "
                                "border-crossing searches."
                            ),
                            "expected_information_gain": 0.9,
                        },
                    }
                )
                total_ms = 10
                prompt_tokens = 5
                completion_tokens = 5

            return FakeResp()

    from backend.app.services.model_routing import RouteResolution

    monkeypatch.setattr(
        "backend.app.services.model_routing.client_for_agent",
        lambda *_args, **_kwargs: RouteResolution(
            client=FakeInterviewClient(),
            route={"provider": "local", "model": "interview-test"},
        ),
    )

    action = await plan_next_action(
        session_id=session["session_id"],
        statement=session["statement"],
        profile=session["profile"],
        resolved_uncertainty_ids=[],
    )

    allowed = {
        branch["properties"]["action"]["const"]
        for branch in calls[0]["schema"]["oneOf"]
    }
    assert allowed == {"ask", "report_blocker"}
    assert "INTERVIEW JSON CONTRACT" in calls[0]["prompt"]
    assert '"expected_information_gain"' in calls[0]["prompt"]
    assert "<one natural topic-specific question>" in calls[0]["prompt"]
    assert "Which decisions should" not in calls[0]["prompt"]
    assert action.action_kind == PlannerActionKind.ASK


def test_planner_schema_prevents_cross_action_payloads():
    branches = {
        branch["properties"]["action"]["const"]: branch
        for branch in planner_response_schema()["oneOf"]
    }

    assert branches["start_build"]["additionalProperties"] is False
    assert set(branches["start_build"]["properties"]) == {
        "action",
        "confidence",
        "summary",
        "profile_patch",
    }
    assert "profile_patch" in branches["infer"]["required"]
    assert "uncertainty" in branches["ask"]["required"]

    interview_branches = {
        branch["properties"]["action"]["const"]: branch
        for branch in planner_response_schema(
            require_interview_profile_patch=True
        )["oneOf"]
    }
    assert "profile_patch" in interview_branches["ask"]["required"]
    assert "profile_patch" in interview_branches["start_build"]["required"]
    assert interview_branches["ask"]["properties"]["profile_patch"]["required"] == [
        "search_queries"
    ]
    assert (
        interview_branches["start_build"]["properties"]["profile_patch"]["required"]
        == ["search_queries"]
    )
