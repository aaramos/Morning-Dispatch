from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import sqlite3

import pytest

from backend.agents.digestor.base import NormalizedPayload
from backend.agents.discovery.registry import SourceRegistry
from backend.agents.discovery.runner import DiscoveryRunner
from backend.agents.discovery.hacker_news import HackerNewsSourceAdapter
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
    _validated_revision,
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


class AdaptiveFamilyFakeAdapter:
    cost_profile = CostProfile(label="test", timeout_seconds=2.0)
    good_for = ("broad_discovery",)

    def __init__(self, name: str) -> None:
        self.name = name
        self.profiles: list[TopicProfile] = []
        self.queries: list[str] = []

    async def query(
        self,
        profile: TopicProfile,
        _context: SourceAdapterContext,
    ) -> list[Candidate]:
        self.profiles.append(profile)
        query = profile.query_for_source(self.name)
        self.queries.append(query)
        count = 1 if len(self.queries) == 1 else 5
        ticker = (
            profile.source_queries.get("markets", ("NVDA",))[0]
            if self.name == "markets"
            else None
        )
        return [
            _family_candidate(
                self.name,
                index,
                query=query,
                ticker=ticker,
                score=0.2 if count == 1 else 0.9,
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


def _family_candidate(
    source: str,
    index: int,
    *,
    query: str,
    ticker: str | None,
    score: float,
) -> Candidate:
    metadata = {
        "title": f"Acme market evidence {index}",
        "story_cluster_id": f"{source}-cluster-{index}",
        "authority_tier": "primary",
        "search_query": query,
    }
    if ticker:
        metadata["ticker"] = ticker
    return Candidate(
        adapter=source,
        payload=NormalizedPayload(
            id=f"{source}-{len(query)}-{index}",
            source_type="market_snapshot" if source == "markets" else source,
            source_name="Primary source",
            original_url=f"https://{source}.example/item/{len(query)}/{index}",
            published_at=datetime.now(UTC).isoformat(),
            raw_text=f"Acme market evidence {index} from an approved source.",
            metadata=metadata,
        ),
        score=score,
        reason="Matches the requested evidence.",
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


def test_hacker_news_zero_result_revision_must_materially_broaden() -> None:
    accepted = _validated_revision(
        {
            "query": "coding agents",
            "mutation_type": "broaden",
        },
        current_query=("autonomous pull request remediation benchmark failures"),
        required_terms=[],
        forbidden_terms=[],
        source="hacker_news",
        observed_result_count=0,
    )

    assert accepted == ("coding agents", "broaden")
    with pytest.raises(ValueError, match="must be broadened"):
        _validated_revision(
            {
                "query": "coding agents reliability",
                "mutation_type": "narrow",
            },
            current_query="coding agents",
            required_terms=[],
            forbidden_terms=[],
            source="hacker_news",
            observed_result_count=0,
        )
    with pytest.raises(ValueError, match="materially reduce"):
        _validated_revision(
            {
                "query": "coding agents reliability",
                "mutation_type": "broaden",
            },
            current_query="coding agents",
            required_terms=[],
            forbidden_terms=[],
            source="hacker_news",
            observed_result_count=0,
        )
    with pytest.raises(ValueError, match="2-6 salient terms"):
        _validated_revision(
            {
                "query": "one two three four five six seven",
                "mutation_type": "broaden",
            },
            current_query="one two three four five six seven eight",
            required_terms=[],
            forbidden_terms=[],
            source="hacker_news",
            observed_result_count=0,
        )


def _productive_query_execution(query: str) -> ProductionQueryExecution[dict]:
    return ProductionQueryExecution(
        candidates=[{"query": query, "id": index} for index in range(5)],
        observation_records=[
            {
                "url": f"https://example.com/{len(query)}/{index}",
                "cluster_id": f"cluster-{index}",
                "score": 0.9,
                "title": f"AI agent framework result {index}",
            }
            for index in range(5)
        ],
        elapsed_time_ms=5,
    )


def test_hacker_news_invalid_revision_gets_one_semantic_repair(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    initial_query = "autonomous pull request remediation benchmark failures"
    executed_queries: list[str] = []
    model_calls: list[dict | None] = []

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        if query == initial_query:
            return ProductionQueryExecution(elapsed_time_ms=4)
        return _productive_query_execution(query)

    async def revise(
        _source,
        _query,
        _observation,
        *,
        semantic_repair=None,
        **_kwargs,
    ):
        model_calls.append(semantic_repair)
        if semantic_repair is None:
            return {
                "query": initial_query,
                "mutation_type": "broaden",
            }
        assert "validation_error" in semantic_repair
        assert semantic_repair["current_query_sha256"] in set(
            semantic_repair["prior_query_sha256"]
        )
        assert semantic_repair["observation"]["result_count"] == 0
        assert "2-6 salient terms" in semantic_repair["instruction"]
        return {
            "query": "coding agents",
            "mutation_type": "broaden",
        }

    monkeypatch.setattr(
        "backend.agents.research.search_controller._model_production_query_revision",
        revise,
    )
    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-semantic-repair",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            intent_terms=["AI", "agent", "framework"],
            max_rounds=3,
            max_model_calls=2,
        )
    )

    assert len(model_calls) == 2
    assert executed_queries == [initial_query, "coding agents"]
    assert result.model_calls_used == 2
    assert result.stop_reason == "sufficient_evidence"
    first_attempt = list_query_attempt_records("hn-semantic-repair")[0]
    assert first_attempt["budget"]["query_revision_repair_count"] == 1
    assert first_attempt["budget"]["query_revision_repair_status"] == "succeeded"
    assert (
        first_attempt["budget"]["query_revision_validation_status"]
        == "valid_after_repair"
    )


def test_hacker_news_invalid_revision_twice_fails_closed(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    initial_query = "autonomous pull request remediation benchmark failures"
    executed_queries: list[str] = []
    model_calls = 0

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        return ProductionQueryExecution(elapsed_time_ms=4)

    async def invalid_revision(_source, _query, _observation):
        nonlocal model_calls
        model_calls += 1
        return {
            "query": initial_query,
            "mutation_type": "broaden",
        }

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-bounded-blocker",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            intent_terms=["AI", "agent", "framework"],
            max_rounds=3,
            max_model_calls=2,
            query_revision_call=invalid_revision,
        )
    )

    assert model_calls == 2
    assert executed_queries == [initial_query]
    assert result.stop_reason == "constraint_preservation_blocked"
    attempt = list_query_attempt_records("hn-bounded-blocker")[0]
    assert attempt["budget"]["query_revision_repair_count"] == 1
    assert attempt["budget"]["query_revision_repair_status"] == "failed"
    assert (
        attempt["budget"]["query_revision_validation_status"] == "invalid_after_repair"
    )


def test_hacker_news_semantic_repair_respects_model_call_budget(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    initial_query = "autonomous pull request remediation benchmark failures"
    model_calls = 0

    async def execute(_query: str) -> ProductionQueryExecution[dict]:
        return ProductionQueryExecution(elapsed_time_ms=4)

    async def invalid_revision(_source, _query, _observation):
        nonlocal model_calls
        model_calls += 1
        return {
            "query": initial_query,
            "mutation_type": "broaden",
        }

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-repair-budget",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            intent_terms=["AI", "agent", "framework"],
            max_rounds=2,
            max_model_calls=1,
            query_revision_call=invalid_revision,
        )
    )

    assert model_calls == 1
    assert result.model_calls_used == 1
    assert result.stop_reason == "model_budget_exhausted"
    attempt = list_query_attempt_records("hn-repair-budget")[0]
    assert attempt["budget"]["query_revision_repair_count"] == 0
    assert (
        attempt["budget"]["query_revision_repair_status"]
        == "not_attempted_model_budget"
    )


def test_hacker_news_two_term_zero_result_query_can_substitute_intent_terms(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    executed_queries: list[str] = []

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        if query == "AI agents":
            return ProductionQueryExecution(elapsed_time_ms=4)
        return _productive_query_execution(query)

    async def revise(_source, _query, _observation):
        return {
            "query": "agent frameworks",
            "mutation_type": "broaden",
        }

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-two-term-substitution",
            source="hacker_news",
            initial_query="AI agents",
            execute_query=execute,
            intent_terms=["AI", "agent", "framework"],
            max_rounds=2,
            max_model_calls=1,
            query_revision_call=revise,
        )
    )

    assert executed_queries == ["AI agents", "agent frameworks"]
    assert result.stop_reason == "sufficient_evidence"


def test_hacker_news_revision_must_overlap_immutable_intent() -> None:
    with pytest.raises(ValueError, match="immutable research intent"):
        _validated_revision(
            {
                "query": "weather forecasts",
                "mutation_type": "diversify",
            },
            current_query="AI agents",
            required_terms=[],
            forbidden_terms=[],
            intent_terms=["AI", "agent", "framework"],
            source="hacker_news",
            observed_result_count=1,
        )


def test_hacker_news_model_outage_does_not_trigger_repair(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    model_calls = 0

    async def execute(_query: str) -> ProductionQueryExecution[dict]:
        return ProductionQueryExecution(elapsed_time_ms=4)

    async def outage(_source, _query, _observation):
        nonlocal model_calls
        model_calls += 1
        raise RuntimeError("model_unavailable")

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-model-outage",
            source="hacker_news",
            initial_query="AI agents",
            execute_query=execute,
            intent_terms=["AI", "agent", "framework"],
            max_rounds=3,
            max_model_calls=2,
            query_revision_call=outage,
        )
    )

    assert model_calls == 1
    assert result.stop_reason == "model_unavailable"
    attempt = list_query_attempt_records("hn-model-outage")[0]
    assert attempt["budget"]["query_revision_repair_count"] == 0
    assert attempt["budget"]["query_revision_repair_status"] == "not_requested"


def test_hacker_news_semantic_repair_never_replays_prior_query_hash(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    executed_queries: list[str] = []
    revisions = iter(
        [
            {
                "query": "coding agent reliability",
                "mutation_type": "diversify",
            },
            {
                "query": "AI agents",
                "mutation_type": "diversify",
            },
            {
                "query": "agent frameworks",
                "mutation_type": "diversify",
            },
        ]
    )

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        if query == "agent frameworks":
            return _productive_query_execution(query)
        return ProductionQueryExecution(
            candidates=[{"query": query}],
            observation_records=[
                {
                    "url": f"https://example.com/sparse/{len(query)}",
                    "cluster_id": f"sparse-{len(query)}",
                    "score": 0.2,
                    "title": f"Sparse AI agent result for {query}",
                }
            ],
            elapsed_time_ms=4,
        )

    async def revise(_source, _query, _observation):
        return next(revisions)

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-no-repeated-hash",
            source="hacker_news",
            initial_query="AI agents",
            execute_query=execute,
            intent_terms=["AI", "agent", "framework", "coding", "reliability"],
            max_rounds=4,
            max_model_calls=3,
            query_revision_call=revise,
        )
    )

    assert executed_queries == [
        "AI agents",
        "coding agent reliability",
        "agent frameworks",
    ]
    assert len({query.casefold() for query in executed_queries}) == 3
    assert result.model_calls_used == 3
    attempts = list_query_attempt_records("hn-no-repeated-hash")
    assert attempts[1]["budget"]["query_revision_repair_count"] == 1
    assert attempts[1]["budget"]["query_revision_repair_status"] == "succeeded"


def test_hacker_news_recovery_consumes_last_observation_without_repeating_query(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    executed_queries: list[str] = []
    initial_query = "autonomous pull request remediation benchmark failures"

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        if query == initial_query:
            return ProductionQueryExecution(elapsed_time_ms=4)
        return ProductionQueryExecution(
            candidates=[{"query": query, "id": index} for index in range(5)],
            observation_records=[
                {
                    "url": f"https://example.com/{index}",
                    "cluster_id": f"cluster-{index}",
                    "score": 0.9,
                    "title": f"Coding agent result {index}",
                }
                for index in range(5)
            ],
            elapsed_time_ms=5,
        )

    first = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-recovery",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            max_rounds=1,
            max_model_calls=0,
        )
    )
    consumed_observations = []

    async def recover(_source, current_query, observation):
        assert current_query == initial_query
        consumed_observations.append(observation)
        return {
            "query": "coding agents",
            "mutation_type": "broaden",
        }

    second = asyncio.run(
        run_production_adaptive_source_search(
            session_id="hn-recovery",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            max_rounds=2,
            max_model_calls=1,
            query_revision_call=recover,
        )
    )

    assert first.stop_reason == "query_budget_exhausted"
    assert executed_queries == [initial_query, "coding agents"]
    assert consumed_observations[0].result_count == 0
    assert second.stop_reason == "sufficient_evidence"
    persisted = list_query_attempt_records("hn-recovery")
    assert [record["query"] for record in persisted] == [
        initial_query,
        "coding agents",
    ]
    assert persisted[1]["parent_attempt_id"] == persisted[0]["attempt_id"]


def test_hacker_news_all_provider_failures_surface_source_error(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()

    async def fail_provider(_query, **_kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        "backend.agents.discovery.hacker_news.fetch_hn",
        fail_provider,
    )
    profile = TopicProfile.from_dict(
        {
            "topic_id": "hn-provider-error",
            "statement": "Vector database updates",
            "source_queries": {
                "hacker_news": ["vector databases"],
            },
            "source_selection": {"hacker_news": True},
        }
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([HackerNewsSourceAdapter()])).run(
            profile,
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id="hn-provider-error",
                lookback_hours=24 * 365,
                candidate_limit=8,
            ),
            adaptive_search=True,
        )
    )

    assert result.candidates == ()
    assert result.statuses[0].status == "failed"
    assert result.statuses[0].reason_code == "source_error"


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


@pytest.mark.parametrize(
    "source",
    [
        "web_search",
        "google_news",
        "reddit",
        "podcasts",
        "foreign_media",
        "academic",
        "regulatory",
        "hacker_news",
        "youtube",
        "markets",
        "collections",
        "gmail",
    ],
)
def test_every_adaptive_source_family_revises_with_truthful_lineage(
    source,
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFamilyFakeAdapter(source)
    source_queries = (
        {"markets": ["NVDA", "TSM"]}
        if source == "markets"
        else {source: ["Acme market"]}
    )
    profile = TopicProfile.from_dict(
        {
            "topic_id": f"topic-{source}",
            "statement": "Track Acme market evidence",
            "scope": "Acme market evidence",
            "source_queries": source_queries,
            "source_selection": {
                source: True,
                "gmail": source == "gmail",
                "collections": source == "collections",
            },
            "gmail_rules": {
                "include_senders": ["approved@example.com"],
                "approval_required": True,
            },
            "requested_sources": [
                {
                    "adapter": "collections",
                    "ref": "approved-private-collection",
                }
            ],
        }
    )

    async def revise(source_name, current_query, _observation, **_kwargs):
        if source_name == "markets":
            assert current_query == "NVDA, TSM"
            return {
                "query": "NVDA",
                "mutation_type": "narrow",
                "reason": "TSM returned low-relevance evidence.",
            }
        return {
            "query": f"{current_query} primary evidence",
            "mutation_type": "narrow",
            "reason": "The first probe was sparse.",
        }

    async def keep_candidates(_profile, candidates, **_kwargs):
        return candidates

    monkeypatch.setattr(
        "backend.agents.research.search_controller._model_production_query_revision",
        revise,
    )
    monkeypatch.setattr(
        "backend.agents.discovery.query_refiner.screen_candidates",
        keep_candidates,
    )

    exploration_id = f"family-{source}"
    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([adapter])).run(
            profile,
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id=exploration_id,
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert len(adapter.queries) == 2
    assert len(result.candidates) == 6
    assert all(
        candidate.payload.metadata.get("adaptive_query_attempt_id")
        for candidate in result.candidates
    )
    attempts = list_query_attempt_records(exploration_id)
    assert [attempt["stop_reason"] for attempt in attempts] == [
        "revision_requested",
        "sufficient_evidence",
    ]
    assert attempts[1]["parent_attempt_id"] == attempts[0]["attempt_id"]
    assert attempts[1]["mutation_type"] == "narrow"
    assert attempts[1]["adopted"] is True
    assert attempts[1]["observation"]["result_count"] == 5
    if source == "markets":
        assert adapter.queries == ["NVDA TSM", "NVDA"]
        assert result.profile.source_queries["markets"] == ("NVDA",)
        assert {
            candidate.payload.metadata["ticker"] for candidate in result.candidates
        } == {"NVDA"}
    if source in {"gmail", "collections"}:
        for observed_profile in adapter.profiles:
            assert observed_profile.gmail_rules == profile.gmail_rules
            assert observed_profile.requested_sources == profile.requested_sources
            assert observed_profile.source_selection == profile.source_selection


def test_unselected_private_sources_never_probe_or_persist_lineage(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    gmail = AdaptiveFamilyFakeAdapter("gmail")
    collections = AdaptiveFamilyFakeAdapter("collections")
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-private-disabled",
            "statement": "Track Acme market evidence",
            "source_queries": {
                "gmail": ["Acme market"],
                "collections": ["Acme market"],
            },
            "source_selection": {"gmail": False, "collections": False},
            "gmail_rules": {
                "include_senders": ["approved@example.com"],
                "approval_required": True,
            },
        }
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([gmail, collections])).run(
            profile,
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id="private-disabled",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert gmail.queries == []
    assert collections.queries == []
    assert result.candidates == ()
    assert {status.status for status in result.statuses} == {"skipped"}
    assert list_query_attempt_records("private-disabled") == []


def test_markets_rejects_prose_and_unapproved_ticker_without_invention(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFamilyFakeAdapter("markets")
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-market-safe",
            "statement": "Track Nvidia and TSMC market evidence",
            "scope": "Nvidia and TSMC market evidence",
            "source_queries": {"markets": ["NVDA", "TSM"]},
            "source_selection": {"markets": True},
        }
    )

    async def unsafe_revision(*_args, **_kwargs):
        return {
            "query": "AAPL Apple growth opportunity",
            "mutation_type": "diversify",
            "reason": "Invent a different company.",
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
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id="market-safe",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert adapter.queries == ["NVDA TSM"]
    assert result.profile.source_queries["markets"] == ("NVDA", "TSM")
    assert all(
        candidate.payload.metadata["ticker"] in {"NVDA", "TSM"}
        for candidate in result.candidates
    )
    attempts = list_query_attempt_records("market-safe")
    assert len(attempts) == 1
    assert attempts[0]["query"] == "NVDA, TSM"
    assert attempts[0]["stop_reason"] == "constraint_preservation_blocked"
    assert attempts[0]["adopted"] is True


def test_markets_never_probe_when_constraints_remove_all_approved_tickers(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFamilyFakeAdapter("markets")
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-market-excluded",
            "statement": "Track Nvidia market evidence",
            "source_queries": {"markets": ["NVDA"]},
            "source_selection": {"markets": True},
            "exclusions": ["NVDA"],
        }
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([adapter])).run(
            profile,
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id="market-excluded",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert adapter.queries == []
    assert result.candidates == ()
    assert result.statuses[0].reason_code == "constraint_preservation_blocked"
    assert list_query_attempt_records("market-excluded") == []


def test_markets_never_substitutes_a_canned_ticker_basket(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    adapter = AdaptiveFamilyFakeAdapter("markets")
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-market-no-ticker",
            "statement": "Track broad public market conditions",
            "source_selection": {"markets": True},
        }
    )

    result = asyncio.run(
        DiscoveryRunner(SourceRegistry([adapter])).run(
            profile,
            source_selection=profile.source_selection,
            context=SourceAdapterContext(
                exploration_id="market-no-ticker",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    assert adapter.queries == []
    assert result.candidates == ()
    assert result.statuses[0].reason_code == "query_unavailable"
    assert "no canned ticker basket" in str(result.statuses[0].message)
    assert list_query_attempt_records("market-no-ticker") == []


def test_failed_market_probe_persists_terminal_error_lineage(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()

    async def fail(_query: str) -> ProductionQueryExecution[dict]:
        return ProductionQueryExecution(
            error="provider failed token=never-persist",
            elapsed_time_ms=7,
        )

    result = asyncio.run(
        run_production_adaptive_source_search(
            session_id="market-failed",
            source="markets",
            initial_query="NVDA, TSM",
            execute_query=fail,
            allowed_market_tickers=["NVDA", "TSM"],
        )
    )

    assert result.stop_reason == "source_error"
    assert result.final_attempt_id is None
    attempt = list_query_attempt_records("market-failed")[0]
    assert attempt["stop_reason"] == "source_error"
    assert attempt["adopted"] is False
    assert "never-persist" not in str(attempt["error_detail"])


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


def test_fresh_search_ignores_prior_attempt_and_requeries_from_scratch(
    monkeypatch,
    tmp_path,
) -> None:
    """A source-only retry (fresh_search=True) must NOT resume a prior attempt.

    Regression for the recovery-drill bug: the source-only retry reused the same
    exploration_id, so run_production_adaptive_source_search loaded the prior
    (capped) attempt and tried to resume it — bailing to empty without ever
    re-querying the starved source. With fresh_search=True the prior records
    are ignored and the search starts from the initial query again.
    """
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    initial_query = "autonomous pull request remediation benchmark failures"
    executed_queries: list[str] = []

    async def execute(query: str) -> ProductionQueryExecution[dict]:
        executed_queries.append(query)
        return ProductionQueryExecution(
            candidates=[{"query": query, "id": index} for index in range(3)],
            observation_records=[
                {
                    "url": f"https://example.com/{index}",
                    "cluster_id": f"cluster-{index}",
                    "score": 0.9,
                    "title": f"Result {index}",
                }
                for index in range(3)
            ],
            elapsed_time_ms=5,
        )

    # First pass: one attempt recorded under this session (the "initial"
    # discovery that a later source-only retry should ignore).
    asyncio.run(
        run_production_adaptive_source_search(
            session_id="fresh-search-recovery",
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            max_rounds=1,
            max_model_calls=0,
        )
    )
    prior_count = len(list_query_attempt_records("fresh-search-recovery"))
    assert prior_count == 1

    # Source-only retry with fresh_search=True under the SAME session id: it
    # must re-run from the initial query as a brand-new attempt, ignoring the
    # prior record it would otherwise try to resume.
    executed_queries.clear()
    retry = asyncio.run(
        run_production_adaptive_source_search(
            session_id="fresh-search-recovery",  # same session as initial
            source="hacker_news",
            initial_query=initial_query,
            execute_query=execute,
            max_rounds=2,
            max_model_calls=0,
            fresh_search=True,
        )
    )

    # The retry ran the initial query fresh (it did not skip execution).
    assert executed_queries == [initial_query]
    assert len(retry.attempts) == 1
    assert retry.attempts[0].parent_attempt_id is None
    assert retry.stop_reason == "model_budget_exhausted"


def test_query_revision_evidence_surfaced_into_source_issues(
    monkeypatch,
    tmp_path,
) -> None:
    """A constraint-preserving-blocked revision must be diagnosable at the
    requested_source_issues surface, not only inside query_attempts.budget_json.

    The runner's AdapterStatus must carry validation_status (and error) through
    _build_source_issues so the human-facing reason is not the only evidence.
    """
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()

    class EmptyAdapter:
        name = "web_search"
        cost_profile = CostProfile(label="test", timeout_seconds=2.0)
        good_for = ("broad_discovery",)

        async def query(self, _profile, _context) -> list[Candidate]:
            return []

        async def fetch(self, candidate: Candidate) -> NormalizedPayload:
            return candidate.payload

    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-evidence-surface",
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
        # Violates protected exclusions -> validation fails on repair.
        return {
            "query": "rumor safety 2024",
            "mutation_type": "broaden",
            "reason": "Unsafe mutation.",
        }

    monkeypatch.setattr(
        "backend.agents.research.search_controller._model_production_query_revision",
        unsafe_revision,
    )

    discovery = asyncio.run(
        DiscoveryRunner(SourceRegistry([EmptyAdapter()])).run(
            profile,
            source_selection={"web_search": True, "reddit": False},
            context=SourceAdapterContext(
                exploration_id="exploration-evidence-surface",
                lookback_hours=24,
                candidate_limit=20,
            ),
            adaptive_search=True,
        )
    )

    # The revision was rejected for violating protected constraints.
    assert discovery.statuses[0].reason_code == "constraint_preservation_blocked"

    # The human-facing message now carries the machine validation evidence.
    message = discovery.statuses[0].message or ""
    assert "validation: invalid_after_repair" in message

    # The evidence is also persisted in the DB under budget_json.
    attempts = list_query_attempt_records("exploration-evidence-surface")
    assert attempts
    assert attempts[0]["stop_reason"] == "constraint_preservation_blocked"
    assert (
        attempts[0]["budget"]["query_revision_validation_status"]
        == "invalid_after_repair"
    )

    # And it reaches requested_source_issues through _build_source_issues.
    issues = explore._build_source_issues(
        discovery.profile,
        discovery,
        {"web_search": True, "reddit": False},
    )
    assert any(
        "validation: invalid_after_repair" in issue["reason"]
        for issue in issues
    )
