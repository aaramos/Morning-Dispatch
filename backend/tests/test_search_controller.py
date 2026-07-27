"""Unit tests for adaptive search controller."""

from __future__ import annotations

import pytest
from backend.agents.research.search_controller import run_adaptive_source_search
from backend.app.db.database import init_database
from backend.app.db.research import create_research_session


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_controller.db"
    from backend.app.core.config import Settings
    monkeypatch.setattr("backend.app.db.core.database_path", lambda: db_file)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: Settings(database_path=db_file, data_dir=tmp_path))
    init_database()
    return db_file


@pytest.mark.anyio
async def test_sparse_results_trigger_query_revision():
    session = create_research_session("Sparse test", {})

    calls = 0

    async def mock_adapter(source: str, query: str):
        nonlocal calls
        calls += 1
        if calls == 1:
            return [{"url": "http://e1.com", "score": 0.5}]  # 1 result -> sparse
        return [
            {"url": "http://e1.com", "score": 0.8},
            {"url": "http://e2.com", "score": 0.9},
            {"url": "http://e3.com", "score": 0.7},
            {"url": "http://e4.com", "score": 0.8},
            {"url": "http://e5.com", "score": 0.85},
        ]

    async def revise(source, query, observation):
        assert source == "web_search"
        assert observation.result_count == 1
        return {
            "query": "topic query",
            "mutation_type": "broaden",
            "reason": "The initial query produced only one result.",
        }

    obs, atts = await run_adaptive_source_search(
        session_id=session["session_id"],
        source="web_search",
        initial_query="niche topic query",
        adapter_func=mock_adapter,
        max_rounds=3,
        query_revision_call=revise,
    )

    assert len(obs) == 2
    assert obs[0].result_count == 1
    assert obs[1].result_count == 5
    assert atts[1].mutation_type == "broaden"


@pytest.mark.anyio
async def test_query_revision_cannot_remove_required_term():
    session = create_research_session("Protected query", {})
    calls = 0

    async def adapter(source: str, query: str):
        nonlocal calls
        calls += 1
        return []

    async def unsafe_revision(source: str, query: str, observation):
        return {
            "query": "framework benchmarks",
            "mutation_type": "broaden",
            "reason": "Broader search",
        }

    _, attempts = await run_adaptive_source_search(
        session_id=session["session_id"],
        source="web_search",
        initial_query="LangGraph framework benchmarks",
        adapter_func=adapter,
        query_revision_call=unsafe_revision,
        required_terms=["LangGraph"],
    )

    assert calls == 1
    assert len(attempts) == 1
    assert attempts[0].stop_reason == "query_revision_blocked"
