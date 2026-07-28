from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import sqlite3

from backend.agents.digestor.base import NormalizedPayload
from backend.agents.discovery.registry import SourceRegistry
from backend.agents.discovery.runner import DiscoveryRunner
from backend.agents.discovery.types import (
    Candidate,
    CostProfile,
    SourceAdapterContext,
    TopicProfile,
)
from backend.agents.librarian.articles import ArticleFetchResult
from backend.agents.research.observations import (
    observe_production_source_results,
)
from backend.agents.research.search_controller import (
    ProductionQueryExecution,
    run_production_adaptive_source_search,
)
from backend.app.db import database
from backend.app.db.research import (
    list_query_attempt_records,
    record_query_attempt,
)
from backend.agents.research.types import QueryAttempt
from backend.app.services import explore


def configure_runtime(monkeypatch, tmp_path) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_LIBRARIAN_USE_MODEL", "false")
    monkeypatch.setenv(
        "MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH",
        str(runtime / "missing.env"),
    )


class AdaptiveFakeAdapter:
    name = "web_search"
    cost_profile = CostProfile(label="test", timeout_seconds=2.0)
    good_for = ("broad_discovery",)

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def query(
        self,
        profile: TopicProfile,
        _context: SourceAdapterContext,
    ) -> list[Candidate]:
        query = profile.source_queries["web_search"][0]
        self.queries.append(query)
        count = 5 if "regulatory" in query.casefold() else 1
        return [
            _candidate(
                index,
                score=0.9 if count == 5 else 0.2,
                query=query,
            )
            for index in range(count)
        ]

    async def fetch(self, candidate: Candidate) -> NormalizedPayload:
        return candidate.payload


def _candidate(index: int, *, score: float, query: str) -> Candidate:
    payload = NormalizedPayload(
        id=f"candidate-{query}-{index}",
        source_type="web_search",
        source_name="Primary source",
        original_url=f"https://authority{index}.example/item/{index}",
        published_at=datetime.now(UTC).isoformat(),
        raw_text=(
            f"Acme safety regulatory update {index} with detailed primary evidence."
        ),
        metadata={
            "title": f"Acme safety regulatory update {index}",
            "story_cluster_id": f"cluster-{index}",
            "authority_tier": "primary" if index < 3 else "secondary",
            "entities": ["Acme"],
            "facets": ["regulatory"],
            "region": "US",
            "search_query": query,
        },
    )
    return Candidate(
        adapter="web_search",
        payload=payload,
        score=score,
        reason="Matches Acme safety regulation.",
    )


def test_production_observation_captures_coverage_authority_and_budget() -> None:
    observation = observe_production_source_results(
        "web_search",
        [
            {
                "url": "https://one.example/a",
                "cluster_id": "cluster-a",
                "score": 0.9,
                "authority": "primary",
                "title": "Acme regulatory filing in Europe",
                "entities": ["Acme"],
                "facets": ["filing"],
                "regions": ["Europe"],
                "in_window": True,
            },
            {
                "url": "https://two.example/b",
                "cluster_id": "cluster-b",
                "score": 0.7,
                "authority": "secondary",
                "title": "Acme analysis",
                "in_window": False,
            },
        ],
        120,
        expected_entities=["Acme", "Beta"],
        expected_facets=["filing", "earnings"],
        expected_regions=["Europe"],
        budget_consumption={"query_rounds_used": 1, "query_rounds_limit": 3},
    )

    assert observation.result_count == 2
    assert observation.unique_urls == 2
    assert observation.cluster_count == 2
    assert observation.in_window_count == 1
    assert observation.authority_mix == {"primary": 1, "secondary": 1}
    assert observation.entity_coverage["matched"] == ["acme"]
    assert observation.facet_coverage["missing"] == ["earnings"]
    assert observation.regional_fit["ratio"] == 1.0
    assert observation.budget_consumption["query_rounds_limit"] == 3

    failed = observe_production_source_results(
        "web_search",
        [],
        500,
        error="request failed token=super-secret-value",
        timed_out=True,
        budget_consumption={"elapsed_ms": 500, "elapsed_limit_ms": 500},
    )
    assert failed.timed_out is True
    assert failed.result_count == 0
    assert "super-secret-value" not in str(failed.error)
    assert failed.budget_consumption["elapsed_limit_ms"] == 500


def test_query_attempt_evidence_migration_preserves_legacy_rows(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    db_path = database.database_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE query_attempts (
              attempt_id TEXT PRIMARY KEY,
              session_id TEXT NOT NULL,
              source TEXT NOT NULL,
              query TEXT NOT NULL,
              intent TEXT NOT NULL,
              parent_attempt_id TEXT REFERENCES query_attempts(attempt_id),
              mutation_type TEXT,
              expected_gain REAL NOT NULL DEFAULT 0.0,
              measured_count INTEGER NOT NULL DEFAULT 0,
              stop_reason TEXT,
              included_count INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO query_attempts (
              attempt_id, session_id, source, query, intent, created_at
            )
            VALUES ('legacy-attempt', 'legacy-session', 'web_search',
                    'legacy query', 'probe', '2026-01-01')
            """
        )

    database.init_database()

    records = list_query_attempt_records("legacy-session")
    assert records[0]["query"] == "legacy query"
    assert records[0]["observation"] == {}
    assert records[0]["budget"] == {}
    assert records[0]["included_story_ids"] == []
    assert records[0]["adopted"] is False


def test_production_controller_enforces_model_and_query_budgets(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        return ProductionQueryExecution(
            candidates=[{"query": query}],
            observation_records=[
                {
                    "url": f"https://example.com/{len(query)}",
                    "cluster_id": "single-cluster",
                    "score": 0.2,
                    "title": f"Acme sparse result for {query}",
                }
            ],
            elapsed_time_ms=5,
        )

    async def revise(_source, query, _observation):
        return {
            "query": f"{query} detail",
            "mutation_type": "narrow",
            "reason": "Still sparse.",
        }

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="budgeted-exploration",
            source="web_search",
            initial_query="Acme",
            execute_query=execute,
            required_terms=["Acme"],
            max_rounds=5,
            max_model_calls=1,
            max_elapsed_ms=1_000,
            query_revision_call=revise,
        )
    )

    assert result.model_calls_used == 1
    assert len(result.attempts) == 2
    assert result.stop_reason == "model_budget_exhausted"
    persisted = list_query_attempt_records("budgeted-exploration")
    assert persisted[-1]["stop_reason"] == "model_budget_exhausted"
    assert persisted[-1]["budget"]["model_calls_used"] == 1
    assert persisted[-1]["budget"]["query_rounds_limit"] == 5


def test_discovery_runner_adopts_real_adaptive_query_and_persists_lineage(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFakeAdapter()
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-adaptive",
            "statement": "Track Acme safety regulation",
            "scope": "Acme safety regulation",
            "subtopics": ["regulatory"],
            "source_queries": {"web_search": ["Acme safety"]},
            "source_selection": {"web_search": True},
            "must_have_terms": ["Acme"],
            "exclusions": ["rumor"],
            "foreign_regions": ["US"],
        }
    )

    async def revise(_source, current_query, observation, **_kwargs):
        assert current_query == "Acme safety"
        assert observation.cluster_count == 1
        return {
            "query": "Acme safety regulatory",
            "mutation_type": "narrow",
            "reason": "Sparse initial evidence.",
        }

    async def keep_candidates(_profile, candidates, **_kwargs):
        return candidates

    async def forbidden_blanket_expansion(*_args, **_kwargs):
        raise AssertionError("V2 used blanket generic query expansion")

    monkeypatch.setattr(
        "backend.agents.research.search_controller._model_production_query_revision",
        revise,
    )
    monkeypatch.setattr(
        "backend.agents.discovery.query_refiner.screen_candidates",
        keep_candidates,
    )
    monkeypatch.setattr(
        "backend.agents.discovery.runner._expand_profile_queries",
        forbidden_blanket_expansion,
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([adapter])).run(
            profile,
            source_selection={"web_search": True},
            context=SourceAdapterContext(
                exploration_id="exploration-adaptive",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert adapter.queries == ["Acme safety", "Acme safety regulatory"]
    assert result.profile.source_queries["web_search"] == (
        "Acme safety",
        "Acme safety regulatory",
    )
    assert len(result.candidates) == 5
    assert all(
        candidate.payload.metadata.get("adaptive_query_attempt_id")
        for candidate in result.candidates
    )
    attempts = list_query_attempt_records("exploration-adaptive")
    assert len(attempts) == 2
    assert attempts[1]["parent_attempt_id"] == attempts[0]["attempt_id"]
    assert attempts[0]["stop_reason"] == "revision_requested"
    assert attempts[1]["stop_reason"] == "sufficient_evidence"
    assert attempts[1]["adopted"] is True
    assert attempts[1]["observation"]["cluster_count"] == 5
    assert attempts[1]["budget"]["query_rounds_limit"] == 3


def test_unsafe_revision_is_rejected_without_mutating_constraints(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFakeAdapter()
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-protected",
            "statement": "Track Acme safety regulation",
            "scope": "Acme safety regulation",
            "source_queries": {"web_search": ["Acme safety"]},
            "source_selection": {"web_search": True, "reddit": False},
            "must_have_terms": ["Acme"],
            "exclusions": ["rumor"],
            "lookback_hours": 24,
        }
    )

    async def unsafe_revision(*_args, **_kwargs):
        return {
            "query": "rumor safety 2024",
            "mutation_type": "broaden",
            "reason": "Unsafe mutation.",
        }

    async def keep_candidates(_profile, candidates, **_kwargs):
        return candidates

    monkeypatch.setattr(
        "backend.agents.research.search_controller._model_production_query_revision",
        unsafe_revision,
    )
    monkeypatch.setattr(
        "backend.agents.discovery.query_refiner.screen_candidates",
        keep_candidates,
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([adapter])).run(
            profile,
            source_selection={"web_search": True, "reddit": False},
            context=SourceAdapterContext(
                exploration_id="exploration-protected",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert adapter.queries == ["Acme safety"]
    assert result.profile.source_queries["web_search"] == ("Acme safety",)
    assert result.profile.must_have_terms == ("Acme",)
    assert result.profile.exclusions == ("rumor",)
    assert result.profile.source_selection["reddit"] is False
    attempts = list_query_attempt_records("exploration-protected")
    assert attempts[0]["stop_reason"] == "constraint_preservation_blocked"
    assert attempts[0]["adopted"] is True


def test_final_story_attribution_updates_originating_attempt(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    attempt = QueryAttempt(
        attempt_id="attempt-final",
        session_id="exploration-final",
        source="web_search",
        query="Acme safety",
        intent="production_probe_round_1",
        measured_count=2,
    )
    record_query_attempt(attempt)
    payload = NormalizedPayload(
        id="story-payload",
        source_type="web_search",
        source_name="Primary source",
        original_url="https://example.com/story",
        raw_text="Acme safety evidence.",
        metadata={"adaptive_query_attempt_id": "attempt-final"},
    )
    included = ArticleFetchResult(
        payload=payload,
        original_url=payload.original_url,
        final_url=payload.original_url,
        canonical_url=payload.original_url,
        title="Acme safety",
        text="Acme safety evidence.",
        excerpt="Acme safety evidence.",
        domain="example.com",
        status="fetched",
        tier="main",
    )

    explore._attribute_adaptive_query_attempts([included])

    persisted = list_query_attempt_records("exploration-final")[0]
    assert persisted["included_count"] == 1
    assert persisted["included_story_ids"] == ["https://example.com/story"]
