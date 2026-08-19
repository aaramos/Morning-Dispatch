from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.agents.inference_contract import RequiredInferenceError
from backend.agents.digestor.base import NormalizedPayload
from backend.agents.discovery.runner import DiscoveryRunner
from backend.agents.discovery.types import (
    AdapterStatus,
    Candidate,
    DiscoveryResult,
    TopicProfile,
)
from backend.agents.librarian.articles import ArticleFetchResult
from backend.agents.librarian.enrichment import (
    refine_ranked_articles_with_model,
)
from backend.app.core.config import get_settings
from backend.app.db import database
from backend.app.main import create_app
from backend.app.services import explore
from backend.app.services.exploration_executor import execute_v2_source_retry
from backend.app.services.pipeline_budget import PipelineBudgetTracker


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
    explore.ensure_runtime_dirs(get_settings())


def _payload(source: str, index: int) -> NormalizedPayload:
    return NormalizedPayload(
        id=f"{source}-{index}",
        source_type="reddit_post" if source == "reddit" else "foreign_web",
        source_name=source,
        original_url=f"https://{source}.example/story-{index}",
        published_at=datetime.now(UTC).isoformat(),
        raw_text=f"Acme safety evidence from {source} lane {index}.",
        metadata={"title": f"Acme safety {source} {index}"},
    )


def _candidate(source: str, index: int) -> Candidate:
    return Candidate(
        adapter=source,
        payload=_payload(source, index),
        score=0.9,
        reason="Acme safety evidence.",
    )


def _article(payload: NormalizedPayload, *, title: str | None = None) -> ArticleFetchResult:
    return ArticleFetchResult(
        payload=payload,
        original_url=payload.original_url,
        final_url=payload.original_url,
        canonical_url=payload.original_url,
        title=title or str(payload.metadata.get("title") or "Acme safety"),
        text=payload.raw_text,
        excerpt=payload.raw_text,
        domain=f"{payload.source_name}.example",
        status="fetched",
        tier="main",
        link_score=0.9,
    )


def test_invalid_librarian_output_fails_v2_without_brief_and_surfaces_blocker(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = database.upsert_topic_profile(
        {
            "statement": "Track Acme agent safety evidence",
            "scope": "Acme agent safety evidence",
            "source_selection": {"web_search": True},
            "content_limits": {"target_items": 1},
        }
    )
    candidate = _candidate("web_search", 1)
    candidate_article = replace(
        _article(candidate.payload),
        text=(
            "Acme published production agent safety evidence with detailed "
            "reliability evaluations, incident measurements, deployment controls, "
            "and independent benchmark methodology for engineering teams."
        ),
    )

    class InvalidLibrarianClient:
        config = SimpleNamespace(
            model="invalid-librarian",
            provider="test",
            route_name="test-invalid-librarian",
        )

        def __init__(self) -> None:
            self.calls = 0

        async def complete_json(self, **_kwargs):
            self.calls += 1
            return {"items": []}

    invalid_client = InvalidLibrarianClient()

    async def fake_discovery(self, profile, **_kwargs):
        del self
        return DiscoveryResult(
            profile=profile,
            candidates=(candidate,),
            statuses=(
                AdapterStatus(
                    name="web_search",
                    status="completed",
                    candidate_count=1,
                ),
            ),
        )

    async def fake_fetch(_payloads, **_kwargs):
        return [candidate_article]

    async def fake_dates(_profile, results, **kwargs):
        assert kwargs["required_inference"] is True
        return results, {}

    def fake_model_route(agent_name, **_kwargs):
        return SimpleNamespace(
            client=invalid_client if agent_name == "librarian" else None
        )

    monkeypatch.setattr(DiscoveryRunner, "run", fake_discovery)
    monkeypatch.setattr(explore, "fetch_articles_for_payloads", fake_fetch)
    monkeypatch.setattr(
        explore,
        "_adjudicate_dates_before_source_window_filter",
        fake_dates,
    )
    monkeypatch.setattr(
        explore,
        "prepare_issue_articles",
        lambda _digest, articles: list(articles),
    )
    monkeypatch.setattr(
        explore,
        "select_early_rank_candidates",
        lambda articles, **_kwargs: (
            list(articles),
            {"input_count": len(articles), "selected_count": len(articles)},
        ),
    )
    monkeypatch.setattr(
        explore.model_routing,
        "client_for_agent",
        fake_model_route,
    )

    with pytest.raises(RequiredInferenceError) as raised:
        asyncio.run(
            explore.run_scheduled(
                topic["topic_id"],
                source_selection={"web_search": True},
                research_version=2,
            )
        )

    assert raised.value.stage == "librarian"
    assert raised.value.code == "invalid_response"
    assert raised.value.attempts == 2
    assert invalid_client.calls == 2

    explorations = database.list_explorations(limit=10)
    failed = next(
        item
        for item in explorations
        if item["topic_id"] == topic["topic_id"]
    )
    assert failed["status"] == "failed"
    assert failed["research_version"] == 2
    assert failed["brief_ref"] is None
    assert "brief" not in failed["progress"]
    assert failed["progress"]["agentic_blocker"] == {
        "status": "blocked",
        "stage": "librarian",
        "code": "invalid_response",
        "model_status": "schema_error",
        "attempts": 2,
        "safe_to_retry": True,
        "semantic_fallback_used": False,
    }
    assert failed["progress"]["agentic_inference"]["status"] == "blocked"
    assert (
        failed["progress"]["agentic_inference"]["semantic_fallback_count"]
        == 0
    )

    client = TestClient(create_app(), client=("127.0.0.1", 50000))
    detail = client.get(
        f"/api/explore/explorations/{failed['exploration_id']}"
    )
    events = client.get(
        f"/api/research/explorations/{failed['exploration_id']}/events"
    )

    assert detail.status_code == 200
    assert detail.json()["research_version"] == 2
    assert detail.json()["progress"]["agentic_blocker"]["stage"] == "librarian"
    assert events.status_code == 200
    assert events.json()["research_version"] == 2
    assert events.json()["agentic_blocker"]["code"] == "invalid_response"
    assert all(item["research_version"] == 2 for item in events.json()["items"])


def test_production_v2_uses_source_only_retry_and_runs_later_stages_once(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    topic = database.upsert_topic_profile(
        {
            "statement": "Track Acme safety",
            "scope": "Acme safety",
            "source_selection": {
                "gmail": False,
                "podcasts": False,
                "web_search": True,
                "reddit": True,
            },
            "content_limits": {
                "target_items": 2,
                "min_items": {"web_search": 1, "reddit": 1},
            },
        }
    )
    discovery_calls: list[dict[str, bool]] = []
    fetch_calls: list[list[str]] = []
    core_calls: list[list[str]] = []
    date_required_flags: list[bool] = []
    web_candidate = _candidate("web_search", 1)
    reddit_candidate = _candidate("reddit", 1)

    async def fake_discovery(
        self,
        profile,
        *,
        source_selection,
        **kwargs,
    ):
        del self
        discovery_calls.append(dict(source_selection))
        assert kwargs["adaptive_search"] is True
        if len(discovery_calls) == 1:
            return DiscoveryResult(
                profile=profile,
                candidates=(web_candidate,),
                statuses=(
                    AdapterStatus(
                        name="web_search",
                        status="completed",
                        candidate_count=1,
                    ),
                    AdapterStatus(
                        name="reddit",
                        status="partial",
                        candidate_count=0,
                    ),
                ),
            )
        return DiscoveryResult(
            profile=profile,
            candidates=(reddit_candidate,),
            statuses=(
                AdapterStatus(
                    name="reddit",
                    status="completed",
                    candidate_count=1,
                ),
            ),
        )

    async def fake_fetch(payloads, **_kwargs):
        payload_list = list(payloads)
        fetch_calls.append([payload.id for payload in payload_list])
        return [_article(payload) for payload in payload_list]

    async def fake_dates(_profile, results, **kwargs):
        date_required_flags.append(bool(kwargs.get("required_inference")))
        return results, {}

    async def fake_core(*, fetched_articles, progress, **_kwargs):
        core_calls.append([result.payload.id for result in fetched_articles])
        progress["_intermediates"] = {
            "enriched": list(fetched_articles),
            "ranked": list(fetched_articles),
            "after_audit": list(fetched_articles),
            "after_editorial": list(fetched_articles),
            "after_critic": list(fetched_articles),
        }
        return list(fetched_articles)

    async def no_report(**_kwargs):
        return None

    monkeypatch.setattr(DiscoveryRunner, "run", fake_discovery)
    monkeypatch.setattr(explore, "fetch_articles_for_payloads", fake_fetch)
    monkeypatch.setattr(
        explore,
        "_adjudicate_dates_before_source_window_filter",
        fake_dates,
    )
    monkeypatch.setattr(explore, "_run_digest_core", fake_core)
    monkeypatch.setattr(
        explore,
        "_build_reporting_log_with_timeout",
        no_report,
    )
    monkeypatch.setattr(
        database,
        "render_ingested_issue",
        lambda *_args, **_kwargs: "<html>v2 source retry</html>",
    )

    result = asyncio.run(
        explore.run_scheduled(
            topic["topic_id"],
            source_selection={"web_search": True, "reddit": True},
            research_version=2,
        )
    )

    assert result is not None
    assert discovery_calls == [
        {
            "gmail": False,
            "podcasts": False,
            "web_search": True,
            "foreign_media": False,
            "youtube": False,
            "collections": False,
            "markets": False,
            "reddit": True,
            "google_news": False,
            "academic": False,
            "regulatory": False,
            "hacker_news": False,
        },
        {
            "gmail": False,
            "podcasts": False,
            "web_search": False,
            "foreign_media": False,
            "youtube": False,
            "collections": False,
            "markets": False,
            "reddit": True,
            "google_news": False,
            "academic": False,
            "regulatory": False,
            "hacker_news": False,
        },
    ]
    assert fetch_calls == [["web_search-1"], ["reddit-1"]]
    assert core_calls == [["web_search-1"], ["reddit-1"]]
    assert date_required_flags == [True, True]
    progress = result["exploration"]["progress"]
    executor = progress["agentic_executor"]
    assert executor["retry_scope"] == "source_only"
    assert executor["retried_sources"] == ["reddit"]
    assert executor["reused_sources"] == ["web_search"]
    assert executor["retry_eligibility"] == [
        {
            "source": "reddit",
            "lane_priority": "required",
            "required_floor": 1,
            "measured_count": 0,
            "status": "starved",
            "trigger": "required_floor_unsatisfied",
            "eligible": True,
            "reason_code": "required_floor_unsatisfied",
        }
    ]
    assert executor["attempt_two_source_scope"] == {
        "enabled_sources": ["reddit"],
        "excluded_reused_sources": ["web_search"],
        "disjoint_from_reused_sources": True,
    }
    assert executor["full_pipeline_retries"] == 0
    assert executor["measured_gain"] == 1
    assert executor["initial_included_by_source"]["web_search"] == 1
    assert executor["initial_included_by_source"]["reddit"] == 0
    assert executor["required_floors"]["web_search"] == 1
    assert executor["required_floors"]["reddit"] == 1
    assert executor["final_included_by_source"]["web_search"] == 1
    assert executor["final_included_by_source"]["reddit"] == 1
    assert executor["net_included_gain_by_source"]["web_search"] == 0
    assert executor["net_included_gain_by_source"]["reddit"] == 1
    assert executor["final_included_gain"] == 1
    assert executor["required_floors_satisfied"] is True
    assert executor["reused_artifact_counts"] == {
        "discovery": 1,
        "fetch": 1,
        "enrichment": 1,
        "audit": 1,
    }
    assert executor["reused_artifacts"]["discovery"][0]["source"] == "web_search"
    assert executor["reused_artifacts"]["discovery"][0]["byte_for_byte"] is True
    assert executor["source_artifact_reuse_observed"] is True
    assert executor["global_recompute"]["source_balance"] is True
    assert executor["budget"]["attempt_stage_seconds"][0]["stage"] == "discovery"
    persisted = database.get_exploration(
        result["exploration"]["exploration_id"]
    )
    assert persisted is not None
    persisted_executor = persisted["progress"]["agentic_executor"]
    assert persisted_executor["reused_artifacts"] == executor["reused_artifacts"]
    assert persisted_executor["reused_artifact_counts"]["discovery"] == 1


def test_production_v2_retries_only_hacker_news_floor_deficit(
    monkeypatch,
    tmp_path,
) -> None:
    configure_runtime(monkeypatch, tmp_path)
    database.init_database()
    drill_source_selection = {
        "gmail": False,
        "podcasts": False,
        "web_search": False,
        "foreign_media": False,
        "youtube": False,
        "collections": False,
        "markets": False,
        "reddit": False,
        "google_news": True,
        "academic": False,
        "regulatory": False,
        "hacker_news": True,
    }
    topic = database.upsert_topic_profile(
        {
            "statement": (
                "Current open-source AI agent framework releases and evaluations"
            ),
            "scope": (
                "Current open-source AI agent framework releases and evaluations"
            ),
            "source_queries": {
                "google_news": [
                    "Current open-source AI agent framework releases and evaluations"
                ],
                "hacker_news": [
                    "autonomous pull request remediation benchmark failures"
                ],
            },
            "source_selection": drill_source_selection,
            "content_limits": {
                "target_items": 3,
                "min_items": {"hacker_news": 2},
            },
        }
    )
    discovery_calls: list[dict[str, bool]] = []
    fetch_calls: list[list[str]] = []
    core_calls: list[list[str]] = []
    rendered_results: list[ArticleFetchResult] = []

    google_payload = NormalizedPayload(
        id="google-1",
        source_type="gmail_link",
        source_name="Google News",
        original_url="https://news.example/google-story",
        published_at=datetime.now(UTC).isoformat(),
        raw_text="Google coverage of a current open-source agent release.",
        metadata={
            "title": "Current agent framework release",
            "search_provider": "google_news_rss",
        },
    )
    initial_hn_payload = NormalizedPayload(
        id="hn-initial-random-id",
        source_type="hacker_news_story",
        source_name="Hacker News",
        original_url="https://framework.example/release-one",
        published_at=datetime.now(UTC).isoformat(),
        raw_text="Hacker News discussion of the first framework release.",
        metadata={
            "title": "Agent framework release one",
            "hn_object_id": "hn-item-one",
        },
    )
    retried_same_hn_payload = replace(
        initial_hn_payload,
        id="hn-retry-different-random-id",
    )
    retried_new_hn_payload = NormalizedPayload(
        id="hn-retry-new",
        source_type="hacker_news_story",
        source_name="Hacker News",
        original_url="https://framework.example/release-two",
        published_at=datetime.now(UTC).isoformat(),
        raw_text="Hacker News discussion of a second framework release.",
        metadata={
            "title": "Agent framework release two",
            "hn_object_id": "hn-item-two",
        },
    )
    google_candidate = Candidate(
        adapter="google_news",
        payload=google_payload,
        score=0.9,
    )
    initial_hn_candidate = Candidate(
        adapter="hacker_news",
        payload=initial_hn_payload,
        score=0.9,
    )
    retried_same_hn_candidate = Candidate(
        adapter="hacker_news",
        payload=retried_same_hn_payload,
        score=0.9,
    )
    retried_new_hn_candidate = Candidate(
        adapter="hacker_news",
        payload=retried_new_hn_payload,
        score=0.9,
    )

    async def fake_discovery(
        self,
        profile,
        *,
        source_selection,
        **kwargs,
    ):
        del self
        discovery_calls.append(dict(source_selection))
        assert kwargs["adaptive_search"] is True
        if len(discovery_calls) == 1:
            return DiscoveryResult(
                profile=profile,
                candidates=(google_candidate, initial_hn_candidate),
                statuses=(
                    AdapterStatus(
                        name="google_news",
                        status="completed",
                        candidate_count=1,
                    ),
                    AdapterStatus(
                        name="hacker_news",
                        status="partial",
                        candidate_count=1,
                    ),
                ),
            )
        return DiscoveryResult(
            profile=profile,
            candidates=(
                retried_same_hn_candidate,
                retried_new_hn_candidate,
            ),
            statuses=(
                AdapterStatus(
                    name="hacker_news",
                    status="completed",
                    candidate_count=2,
                ),
            ),
        )

    async def fake_fetch(payloads, **_kwargs):
        payload_list = list(payloads)
        fetch_calls.append([payload.id for payload in payload_list])
        return [_article(payload) for payload in payload_list]

    async def fake_dates(_profile, results, **_kwargs):
        return results, {}

    async def fake_core(*, fetched_articles, progress, **_kwargs):
        core_calls.append([result.payload.id for result in fetched_articles])
        progress["_intermediates"] = {
            "enriched": list(fetched_articles),
            "ranked": list(fetched_articles),
            "after_audit": list(fetched_articles),
            "after_editorial": list(fetched_articles),
            "after_critic": list(fetched_articles),
        }
        return list(fetched_articles)

    async def no_report(**_kwargs):
        return None

    def fake_render(
        _title,
        _snapshot,
        _payloads,
        article_results,
        *_args,
        **_kwargs,
    ):
        rendered_results.extend(article_results)
        return "<html>HN floor retry</html>"

    monkeypatch.setattr(DiscoveryRunner, "run", fake_discovery)
    monkeypatch.setattr(explore, "fetch_articles_for_payloads", fake_fetch)
    monkeypatch.setattr(
        explore,
        "_adjudicate_dates_before_source_window_filter",
        fake_dates,
    )
    monkeypatch.setattr(explore, "_run_digest_core", fake_core)
    monkeypatch.setattr(
        explore,
        "_build_reporting_log_with_timeout",
        no_report,
    )
    monkeypatch.setattr(
        database,
        "render_ingested_issue",
        fake_render,
    )

    result = asyncio.run(
        explore.run_scheduled(
            topic["topic_id"],
            source_selection=drill_source_selection,
            research_version=2,
        )
    )

    assert result is not None
    assert len(discovery_calls) == 2
    assert discovery_calls[1]["hacker_news"] is True
    assert discovery_calls[1]["google_news"] is False
    assert fetch_calls == [
        ["google-1", "hn-initial-random-id"],
        ["hn-retry-different-random-id", "hn-retry-new"],
    ]
    assert core_calls == fetch_calls

    executor = result["exploration"]["progress"]["agentic_executor"]
    assert executor["retry_scope"] == "source_only"
    assert executor["retried_sources"] == ["hacker_news"]
    assert executor["reused_sources"] == ["google_news"]
    assert executor["full_pipeline_retries"] == 0
    assert executor["measured_gain"] == 1
    assert executor["initial_included_by_source"]["google_news"] == 1
    assert executor["initial_included_by_source"]["hacker_news"] == 1
    assert executor["required_floors"] == {
        "google_news": 1,
        "hacker_news": 2,
    }
    assert executor["effective_source_floors"] == {
        "google_news": 1,
        "hacker_news": 2,
    }
    assert executor["initial_floor_deficits"] == {
        "google_news": 0,
        "hacker_news": 1,
    }
    assert executor["final_included_by_source"]["google_news"] == 1
    assert executor["final_included_by_source"]["hacker_news"] == 2
    assert executor["net_included_gain_by_source"]["google_news"] == 0
    assert executor["net_included_gain_by_source"]["hacker_news"] == 1
    assert executor["final_floor_deficits"] == {
        "google_news": 0,
        "hacker_news": 0,
    }
    assert executor["recovered_sources"] == ["hacker_news"]
    assert executor["final_included_gain"] == 1
    assert executor["required_floors_satisfied"] is True
    assert executor["stop_reason"] == "retry_completed"
    assert executor["attempt_two_source_scope"] == {
        "enabled_sources": ["hacker_news"],
        "excluded_reused_sources": ["google_news"],
        "disjoint_from_reused_sources": True,
    }
    assert executor["reused_artifacts"]["discovery"][0]["source"] == (
        "google_news"
    )
    assert (
        executor["reused_artifacts"]["discovery"][0]["byte_for_byte"]
        is True
    )
    for stage in ("fetch", "enrichment", "audit"):
        records = executor["reused_artifacts"][stage]
        assert len(records) == 1
        assert records[0]["source"] == "google_news"
        assert records[0]["artifact_count"] == 1
        assert records[0]["before_sha256"] == records[0]["after_sha256"]
        assert records[0]["byte_for_byte"] is True
    assert sum(
        item.tier != "dropped"
        and item.payload.source_type == "hacker_news_story"
        for item in rendered_results
    ) == 2
    assert sum(
        item.tier != "dropped"
        and item.payload.metadata.get("search_provider")
        == "google_news_rss"
        for item in rendered_results
    ) == 1


def test_v2_retry_eligibility_includes_zero_candidate_failed_lanes() -> None:
    profile = TopicProfile.from_dict(
        {
            "topic_id": "retryable-failures",
            "statement": "Acme safety",
            "scope": "Acme safety",
            "source_selection": {
                "web_search": True,
                "reddit": True,
                "academic": True,
                "regulatory": True,
            },
        }
    )
    discovery = DiscoveryResult(
        profile=profile,
        candidates=(),
        statuses=(
            AdapterStatus(
                name="web_search",
                status="completed",
                candidate_count=0,
            ),
            AdapterStatus(
                name="reddit",
                status="partial",
                candidate_count=0,
            ),
            AdapterStatus(
                name="academic",
                status="failed",
                candidate_count=0,
            ),
            AdapterStatus(
                name="regulatory",
                status="timed_out",
                candidate_count=0,
            ),
        ),
    )

    assert explore._selected_sources_missing_candidates(
        discovery,
        profile.source_selection,
    ) == ["web_search"]
    assert explore._selected_sources_missing_candidates(
        discovery,
        profile.source_selection,
        include_retryable_failures=True,
    ) == ["academic", "reddit", "regulatory", "web_search"]


def test_agentic_digest_clusters_and_early_ranks_before_batched_refinement(
    monkeypatch,
) -> None:
    profile = TopicProfile.from_dict(
        {
            "topic_id": "topic-v2-core",
            "statement": "Acme safety",
            "scope": "Acme safety",
            "source_selection": {"web_search": True},
            "content_limits": {
                "target_items": 1,
                "min_items": {"web_search": 1},
            },
            "pipeline_limits": {"model_refinement_items": 4},
        }
    )
    first = _article(_payload("web_search", 1), title="Acme safety update")
    duplicate = replace(
        _article(_payload("web_search", 2), title="Acme safety update!"),
        canonical_url=first.canonical_url,
    )
    third = _article(_payload("web_search", 3), title="Acme safety analysis")
    refinement_calls: list[dict[str, Any]] = []
    enrichment_translation_clients: list[Any] = []

    class Resolution:
        def __init__(self, client=None):
            self.client = client

    translator = object()

    def route(agent, **_kwargs):
        return Resolution(translator if agent == "translation" else None)

    async def fake_enrich(results, *, translation_client, **_kwargs):
        enrichment_translation_clients.append(translation_client)
        return list(results)

    async def fake_refine(results, **kwargs):
        refinement_calls.append(
            {
                "count": len(results),
                "batch_size": kwargs["batch_size"],
                "translation_client": kwargs["translation_client"],
            }
        )
        return list(results)

    async def fake_audit(_profile, results, **_kwargs):
        return list(results), [], {"status": "completed", "issues": []}

    async def fake_editorial(_digest, results, **_kwargs):
        return list(results), []

    async def fake_critic(_digest, _payloads, results, **_kwargs):
        return list(results), []

    monkeypatch.setattr(explore.model_routing, "client_for_agent", route)
    monkeypatch.setattr(explore, "enrich_articles", fake_enrich)
    monkeypatch.setattr(
        explore,
        "refine_ranked_articles_with_model",
        fake_refine,
    )
    monkeypatch.setattr(explore, "apply_source_audit", fake_audit)
    monkeypatch.setattr(explore, "apply_editorial_decisions", fake_editorial)
    monkeypatch.setattr(explore, "apply_critic_repairs", fake_critic)
    monkeypatch.setattr(
        explore,
        "apply_brief_quality_checks",
        lambda results: (list(results), []),
    )
    progress: dict[str, Any] = {}

    results = asyncio.run(
        explore._run_digest_core(
            profile=profile,
            payloads=[first.payload, duplicate.payload, third.payload],
            fetched_articles=[first, duplicate, third],
            inference_run_id="v2-core",
            progress=progress,
            persist=lambda: None,
            agentic_v2=True,
        )
    )

    assert progress["story_clustering"]["input_count"] == 3
    assert progress["story_clustering"]["output_count"] == 2
    assert progress["story_clustering"]["stage"] == "pre_editorial"
    assert enrichment_translation_clients == [None]
    assert refinement_calls == [
        {
                "count": 2,
                "batch_size": 8,
                "translation_client": translator,
        }
    ]
    assert sum(result.tier != "dropped" for result in results) == 1


def test_librarian_v2_batches_multiple_articles_per_model_request() -> None:
    class BatchClient:
        def __init__(self) -> None:
            self.calls = 0

        async def complete_json(self, *, prompt, **_kwargs):
            import json

            self.calls += 1
            request = json.loads(prompt)
            return {
                "items": [
                    {
                        "id": item["id"],
                        "title": f"Batch title {item['id']}",
                        "summary": "Batch-generated grounded summary.",
                        "keywords": ["batch"],
                        "content_type": "article",
                    }
                    for item in request["items"]
                ]
            }

    client = BatchClient()
    articles = []
    for index in range(7):
        payload = replace(
            _payload("web_search", index),
            source_type="gmail_link",
        )
        articles.append(_article(payload))

    enriched = asyncio.run(
        refine_ranked_articles_with_model(
            articles,
            model_client=client,
            model_max_items=7,
            batch_size=4,
        )
    )

    assert client.calls == 2
    assert len(enriched) == 7
    assert all(item.enrichment_source == "model" for item in enriched)
    assert enriched[0].metadata["librarian_batch"]["batch_size"] == 4
    assert enriched[-1].metadata["librarian_batch"]["batch_size"] == 3


def test_executor_skips_optional_starvation_and_stops_after_no_gain() -> None:
    optional_profile = TopicProfile.from_dict(
        {
            "topic_id": "optional",
            "statement": "Acme safety",
            "scope": "Acme safety",
            "source_selection": {
                "gmail": False,
                "podcasts": False,
                "web_search": True,
                "reddit": True,
            },
            "pipeline_limits": {"optional_sources": ["reddit"]},
            "content_limits": {"min_items": {"reddit": 0}},
        }
    )
    web = _candidate("web_search", 1)
    initial = DiscoveryResult(
        profile=optional_profile,
        candidates=(web,),
        statuses=(
            AdapterStatus(
                name="web_search",
                status="completed",
                candidate_count=1,
            ),
            AdapterStatus(
                name="reddit",
                status="completed",
                candidate_count=0,
            ),
        ),
    )
    retry_calls = 0

    async def must_not_retry(_sources):
        nonlocal retry_calls
        retry_calls += 1
        raise AssertionError("optional lane was retried")

    optional_result = asyncio.run(
        execute_v2_source_retry(
            profile=optional_profile,
            source_selection=optional_profile.source_selection,
            initial=initial,
            retry_discovery=must_not_retry,
            budget_tracker=PipelineBudgetTracker(max_probe_rounds=3),
            starved_sources=("reddit",),
            total_target_met=True,
        )
    )

    assert retry_calls == 0
    assert (
        optional_result.evidence["stop_reason"]
        == "target_met_non_required_lane"
    )
    assert optional_result.evidence["skipped_optional_sources"] == ["reddit"]
    assert optional_result.evidence["retry_eligibility"][0]["eligible"] is False
    assert optional_result.evidence["reuse_not_applicable"] is True

    preferred_profile = replace(
        optional_profile,
        pipeline_limits={},
    )
    preferred_initial = replace(initial, profile=preferred_profile)

    async def empty_retry(_sources):
        return DiscoveryResult(
            profile=preferred_profile,
            candidates=(),
            statuses=(
                AdapterStatus(
                    name="reddit",
                    status="completed",
                    candidate_count=0,
                ),
            ),
        )

    no_gain = asyncio.run(
        execute_v2_source_retry(
            profile=preferred_profile,
            source_selection=preferred_profile.source_selection,
            initial=preferred_initial,
            retry_discovery=empty_retry,
            budget_tracker=PipelineBudgetTracker(max_probe_rounds=3),
            starved_sources=("reddit",),
            total_target_met=False,
        )
    )

    assert no_gain.evidence["stop_reason"] == "no_measured_gain"
    assert no_gain.evidence["retry_scope"] == "source_only"
    assert no_gain.discovery.candidates[0] is web
    assert no_gain.evidence["reused_artifact_counts"] == {"discovery": 1}
    assert no_gain.evidence["source_artifact_reuse_observed"] is True
    assert no_gain.evidence["full_pipeline_retries"] == 0
    assert no_gain.evidence["attempt_two_source_scope"] == {
        "enabled_sources": ["reddit"],
        "excluded_reused_sources": ["web_search"],
        "disjoint_from_reused_sources": True,
    }
    assert no_gain.evidence["reused_artifacts"]["discovery"][0][
        "byte_for_byte"
    ] is True


def test_executor_does_not_retry_after_aggregate_budget_exhaustion() -> None:
    profile = TopicProfile.from_dict(
        {
            "topic_id": "budgeted",
            "statement": "Acme safety",
            "scope": "Acme safety",
            "source_selection": {
                "gmail": False,
                "podcasts": False,
                "web_search": True,
            },
            "requested_sources": [
                {"adapter": "web_search", "ref": "Primary source"}
            ],
        }
    )
    initial = DiscoveryResult(
        profile=profile,
        candidates=(),
        statuses=(
            AdapterStatus(
                name="web_search",
                status="failed",
                candidate_count=0,
            ),
        ),
    )
    tracker = PipelineBudgetTracker(max_probe_rounds=1)
    tracker.record_probe_rounds()

    async def must_not_retry(_sources):
        raise AssertionError("exhausted budget retried a source")

    result = asyncio.run(
        execute_v2_source_retry(
            profile=profile,
            source_selection=profile.source_selection,
            initial=initial,
            retry_discovery=must_not_retry,
            budget_tracker=tracker,
        )
    )

    assert result.evidence["retry_scope"] == "none"
    assert result.evidence["stop_reason"] == "query_budget_exhausted"


def test_executed_retry_without_reusable_lane_is_explicitly_not_applicable() -> None:
    profile = TopicProfile.from_dict(
        {
            "topic_id": "no-reusable-lane",
            "statement": "Acme safety",
            "scope": "Acme safety",
            "source_selection": {
                "gmail": False,
                "podcasts": False,
                "web_search": False,
                "reddit": True,
            },
        }
    )
    initial = DiscoveryResult(
        profile=profile,
        candidates=(),
        statuses=(
            AdapterStatus(
                name="reddit",
                status="partial",
                candidate_count=0,
            ),
        ),
    )

    async def successful_retry(_sources):
        return DiscoveryResult(
            profile=profile,
            candidates=(_candidate("reddit", 1),),
            statuses=(
                AdapterStatus(
                    name="reddit",
                    status="completed",
                    candidate_count=1,
                ),
            ),
        )

    result = asyncio.run(
        execute_v2_source_retry(
            profile=profile,
            source_selection=profile.source_selection,
            initial=initial,
            retry_discovery=successful_retry,
            budget_tracker=PipelineBudgetTracker(max_probe_rounds=3),
            starved_sources=("reddit",),
            total_target_met=False,
        )
    )

    assert result.evidence["retry_scope"] == "source_only"
    assert result.evidence["reuse_not_applicable"] is True
    assert result.evidence["reused_sources"] == []
    assert result.evidence["reused_artifacts"] == {"discovery": []}
    assert result.evidence["attempt_two_source_scope"] == {
        "enabled_sources": ["reddit"],
        "excluded_reused_sources": [],
        "disjoint_from_reused_sources": True,
    }


def test_revision_evidence_enrichment_appends_validation_detail():
    """query_revision_blocked status surfaces validation_status + error."""
    from backend.agents.discovery.runner import _enrich_revision_evidence_message

    base = AdapterStatus(
        name="web_search",
        status="partial",
        candidate_count=0,
        elapsed_ms=120,
        timeout_seconds=20.0,
        message="The query revision could not be completed safely.",
        reason_code="query_revision_blocked",
    )
    result = SimpleNamespace(
        revision_evidence={
            "query_revision_validation_status": "model_error",
            "query_revision_validation_error": "connection reset",
        }
    )
    enriched = _enrich_revision_evidence_message(base, "query_revision_blocked", result)
    assert enriched.message == (
        "The query revision could not be completed safely. "
        "(validation: model_error; connection reset)"
    )
    assert enriched.reason_code == "query_revision_blocked"
    assert enriched.status == "partial"


def test_revision_evidence_enrichment_noops_without_evidence():
    from backend.agents.discovery.runner import _enrich_revision_evidence_message

    base = AdapterStatus(
        name="web_search",
        status="partial",
        candidate_count=0,
        message="The query revision could not be completed safely.",
        reason_code="query_revision_blocked",
    )
    assert (
        _enrich_revision_evidence_message(base, "query_revision_blocked", SimpleNamespace(revision_evidence={}))
        is base
    )
    # Non-terminal reasons are never enriched even with stray evidence.
    assert (
        _enrich_revision_evidence_message(base, "sufficient_evidence", SimpleNamespace(revision_evidence={"query_revision_validation_status": "model_error"}))
        is base
    )
