"""Unit tests for ModelClient contract integration, keyword-only calls, and sanitized report_blockers."""

from __future__ import annotations

import json
import pytest
from backend.agents.research.planner import plan_next_action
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
        async def complete_json_with_metrics(self, *, system: str, prompt: str, max_tokens: int = 900):
            calls.append({"system": system, "prompt": prompt, "max_tokens": max_tokens})
            class FakeResp:
                content = json.dumps({"action": "start_build", "summary": "Proceeding to build"})
                total_ms = 120
                prompt_tokens = 45
                completion_tokens = 25
                tokens_per_sec = 15.0
            return FakeResp(), {"action": "start_build", "summary": "Proceeding to build"}

    from backend.app.services.model_routing import RouteResolution
    fake_res = RouteResolution(client=FakeKeywordClient(), route={"provider": "local", "model": "test-v2"})

    monkeypatch.setattr("backend.app.services.model_routing.client_for_agent", lambda *a, **kw: fake_res)

    action = await plan_next_action(
        session_id=sid,
        statement="AI research topic",
        profile={},
        resolved_uncertainty_ids=[],
    )

    assert len(calls) == 1
    assert calls[0]["system"] != ""
    assert "Research Statement: AI research topic" in calls[0]["prompt"]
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
