from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import logging
import re
from time import monotonic
from typing import Any

from backend.agents.brief_quality import apply_brief_quality_checks
from backend.agents.critic import apply_critic_repairs
from backend.agents.discovery import (
    DiscoveryRunner,
    DiscoveryResult,
    Candidate,
    SourceAdapterContext,
    TopicProfile,
    default_source_registry,
)
from backend.agents.discovery.must_have import (
    article_result_must_have_evaluation,
    must_have_enabled,
    must_have_evidence,
    must_have_reason,
)
from backend.agents.discovery.runner import (
    TOPIC_RELEVANCE_DEFERRED_KEY,
    derive_adjacent_terms,
    evaluate_post_fetch_topic_relevance,
)
from backend.agents.digestor.base import NormalizedPayload
from backend.agents.inference_contract import (
    RequiredInferenceError,
    required_timeout,
)
from backend.app.services import brief_settings, email_delivery, model_routing
from backend.app.services.profile_patch import _community_sources_requested
from backend.app.services.source_window import (  # noqa: F401 — re-exported for tests/adapters
    _DATE_METADATA_KEYS,
    _STRICT_SOURCE_WINDOW_TYPES,
    _adapter_from_payload_type,
    _adjudicate_dates_before_source_window_filter,
    _apply_source_window_filter,
    _article_published_at,
    _article_text_or_url_date,
    _date_from_text,
    _date_from_url,
    _foreign_language_coverage_notes,
    _parse_datetime_hint,
    _reserve_sort_key,
    _revive_out_of_window,
    _served_undated_items_from_results,
)
from backend.app.services.exploration_progress import (  # noqa: F401 — re-exported for tests
    _PIPELINE_STAGES,
    _discard_progress_persist_state,
    _fail_running_pipeline_stages,
    _init_reasoning_bucket,
    _initial_progress,
    _persist_progress,
    _persist_progress_async,
    _persistable_progress,
    _reasoning_flusher,
    _set_candidate_count,
    _set_exclusion_reasons,
    _set_pipeline_stage,
    _set_source_status,
)
from backend.app.services.build_queue import (  # noqa: F401 — re-exported for main.py/routes
    BuildCancelled,
    _raise_if_cancelled,
    _signal_build_queue,
    cancel_exploration,
    start_build_queue,
    stop_build_queue,
)
from backend.app.services.brief_strategy import selected_source_labels, summarize_search_strategy
from backend.app.services.brief_title import tight_brief_title
from backend.app.services.exploration_executor import (
    enforce_global_target_with_floors,
    execute_v2_source_retry,
    select_early_rank_candidates,
)
from backend.app.services.pipeline_budget import (
    PipelineBudgetTracker,
    activate_model_call_budget,
    active_model_call_budget,
    reset_model_call_budget,
)
from backend.app.services.story_clustering import cluster_article_results
from backend.app.services.strategy_learning import apply_active_strategy_overlay
from backend.app.services.source_retry import artifact_reuse_record
from backend.agents.editor import prepare_issue_articles
from backend.agents.editorial_decisions import apply_editorial_decisions
from backend.agents.librarian.articles import ArticleFetchResult, fetch_articles_for_payloads
from backend.agents.librarian.enrichment import (
    MAX_FOREIGN_TRANSLATIONS_PER_RUN,
    enrich_articles,
    refine_ranked_articles_with_model,
)
from backend.agents.source_audit import apply_source_audit
from backend.app.core.config import ensure_runtime_dirs, get_settings
from backend.app.core.prompt_loader import load_prompt
from backend.app.db import database
from backend.agents.discovery import foreign_media
from backend.agents.discovery.collections_source import collections_status, setup_collections_root
from backend.agents.discovery.markets import markets_available


logger = logging.getLogger(__name__)

_EXPLORE_MODEL_REFINEMENT_LIMIT = 250
# V2 sends multiple independently-scored articles in each Librarian request.
# Eight keeps the response comfortably inside the existing bounded JSON schema
# while allowing the normal 24-30 article refinement workload to leave model-call
# capacity for source audit, editorial, and critic stages.
_V2_LIBRARIAN_BATCH_SIZE = 8
# Hard wall-clock ceiling on the rank-stage model refinement (per-article librarian
# enrichment + foreign translation). That stage fans out one model call per article,
# serialized by the model server's concurrency=1; a foreign-heavy or contended run can
# otherwise grind for an hour-plus with no timeout and no cancel checkpoint, jamming the
# single-worker build queue behind a zombie run. On timeout we proceed with the already
# deterministically-enriched articles so the build completes instead of hanging.
_RANK_REFINE_BUDGET_SECONDS = 900
_REPORTING_LOG_TIMEOUT_SECONDS = 20
# Placeholder publishing duration rendered into the brief's stats sidebar so the
# brief can be rendered ONCE: the real duration is only known after rendering, and
# is patched over this sentinel's formatted text before the single write (P5).
# The value is absurd on purpose so its formatted form cannot occur naturally.
_PUBLISHING_SENTINEL_SECONDS = 987654321.123
# Source types that require an outbound HTTP article fetch (they compete for the
# article-fetch budget). Everything else is "direct" — built straight from the
# discovered payload text — so it must NOT consume the HTTP fetch budget (P1).
_HTTP_FETCH_SOURCE_TYPES = {"gmail_link", "foreign_web", "hacker_news_story"}
_DIRECT_FETCH_SOURCE_TYPES = {
    "gmail",
    "reddit_thread",
    "reddit_post",
    "podcast_episode",
    "youtube_video",
    "collection_chunk",
    "market_snapshot",
    "sec_filing",
    "fred_series",
}
# Minimum HTTP fetch slots reserved for fetch-heavy, recency-fragile lanes so a
# flood of newsletter links can never starve them before they reach the brief.
_RESERVED_FETCH_FLOOR = 10
# Fetch/enrich oversample factor: how many candidates per source enter the
# fetch+enrichment funnel relative to that source's final *inclusion* cap. The
# inclusion cap is enforced later in `_enforce_inclusion_limits`, so the brief
# stays bounded; this headroom exists purely so recency/audit/editorial attrition
# can't reduce a source to a single item. Bump this if sources still come up thin.
_FETCH_OVERSAMPLE = 2


def save_topic_profile(payload: dict[str, Any]) -> dict[str, Any]:
    from backend.app.services.refinement import _canonicalize_must_have
    raw_terms = list(payload.get("must_have_terms") or [])
    raw_aliases = dict(payload.get("must_have_aliases") or {})
    canonical_terms, canonical_aliases = _canonicalize_must_have(raw_terms, raw_aliases)
    
    payload = dict(payload)
    payload["must_have_terms"] = canonical_terms
    payload["must_have_aliases"] = canonical_aliases

    profile = TopicProfile.from_dict(payload)
    stored = profile.to_dict()
    if payload.get("scheduled_research_version") in {1, 2}:
        stored["scheduled_research_version"] = int(payload["scheduled_research_version"])
    return database.upsert_topic_profile(stored)


async def podcast_show_candidates(topic_id: str) -> dict[str, Any] | None:
    """Discover candidate podcast SHOWS for the picker (show-subscription model).

    Returns shows whose content matches the interest (any time), each with a
    usual-content summary, latest-episode metadata, a staleness flag, and whether
    the user has already subscribed. Subscribed shows not surfaced by discovery are
    appended so the user always sees their full current list.
    """
    record = database.get_topic_profile(topic_id)
    if record is None:
        return None
    from backend.agents.digestor.podcast import discover_candidate_shows
    from backend.agents.discovery.adapters import _podcast_discovery_refs, _subscribed_podcast_shows

    profile = TopicProfile.from_dict(record["profile"])
    staleness = int(getattr(get_settings(), "podcast_staleness_days", 60) or 60)
    queries = _podcast_discovery_refs(profile)
    candidates = await discover_candidate_shows(queries, staleness_days=staleness)

    subscribed = _subscribed_podcast_shows(profile)
    subscribed_feeds = {s["feed_url"].strip().lower() for s in subscribed}
    discovered_feeds: set[str] = set()
    for candidate in candidates:
        feed_key = str(candidate.get("feed_url") or "").strip().lower()
        discovered_feeds.add(feed_key)
        candidate["subscribed"] = feed_key in subscribed_feeds
    for show in subscribed:
        if show["feed_url"].strip().lower() not in discovered_feeds:
            candidates.append(
                {
                    "feed_url": show["feed_url"],
                    "title": show["title"],
                    "description": "",
                    "subscribed": True,
                    "latest_episode_title": None,
                    "latest_published_at": None,
                    "stale": None,
                }
            )
    return {"topic_id": topic_id, "staleness_days": staleness, "queries": queries, "candidates": candidates}


def save_podcast_subscriptions(topic_id: str, shows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Persist the user's confirmed podcast shows onto the topic profile.

    Stored as requested_sources entries (adapter=podcasts, with feed_url) so the
    discovery adapter's subscription path picks them up on every build.
    """
    record = database.get_topic_profile(topic_id)
    if record is None:
        return None
    profile = dict(record["profile"])
    profile["topic_id"] = topic_id
    profile["statement"] = record["statement"]

    existing = [s for s in profile.get("requested_sources", []) if isinstance(s, dict)]
    # Keep every non-podcast-feed requested source; replace the podcast feed set.
    kept = [
        s
        for s in existing
        if not (str(s.get("adapter") or "").strip() == "podcasts" and str(s.get("feed_url") or "").strip())
    ]
    seen: set[str] = set()
    for show in shows:
        feed_url = str(show.get("feed_url") or "").strip()
        if not feed_url or feed_url.lower() in seen:
            continue
        seen.add(feed_url.lower())
        title = str(show.get("title") or show.get("ref") or "Podcast").strip()
        kept.append(
            {
                "adapter": "podcasts",
                "ref": title,
                "source_name": title,
                "feed_url": feed_url,
                "has_feed": True,
            }
        )
    profile["requested_sources"] = kept
    return save_topic_profile(profile)


async def source_status() -> dict[str, Any]:
    settings = get_settings()
    web_enabled = bool(
        settings.web_search_tavily_api_key
        or settings.web_search_brave_api_key
        or settings.web_search_serpapi_api_key
    )
    gmail_health = email_delivery.gmail_credentials_health(settings)
    gmail_enabled = bool(gmail_health.get("valid"))
    gmail_reason = None if gmail_enabled else str(gmail_health.get("reason") or "Reconnect Gmail in Admin Sources.")
    podcast_sources = _all_configured_podcast_sources()
    podcast_enabled = bool(
        settings.podcastindex_api_key
        and settings.podcastindex_api_secret
    ) or bool(podcast_sources)
    youtube_quota = database.youtube_quota_summary()
    youtube_units = int(youtube_quota.get("units_used") or 0)
    youtube_enabled = bool(settings.youtube_api_key)
    youtube_reason = None
    if not youtube_enabled:
        youtube_reason = "Add a YouTube Data API key in Admin Sources."
    elif youtube_units >= 8000:
        youtube_reason = f"YouTube quota is high today ({youtube_units}/10000 units used)."
    collections = collections_status(settings.collections_root)
    collections_enabled = bool(collections.get("root_exists")) and int(collections.get("collection_count") or 0) > 0
    if not collections.get("root_exists"):
        collections_reason = "Create the Collections folder to use local files."
    elif int(collections.get("collection_count") or 0) <= 0:
        collections_reason = "Add a top-level folder inside Collections."
    elif int(collections.get("indexed_count") or 0) <= 0:
        collections_reason = "Ready. Add text or markdown files to improve results."
    else:
        collections_reason = None
    market_enabled = markets_available()
    market_reason = None if market_enabled else "Install yfinance to use free market data."
    return {
        "sources": {
            "web_search": {
                "label": "Web",
                "enabled": web_enabled,
                "setup_required": not web_enabled,
                "reason": None if web_enabled else "Add a Brave, Tavily, or SerpAPI key in Admin Sources.",
            },
            "foreign_media": {
                "label": "Foreign Media",
                "enabled": web_enabled,
                "setup_required": not web_enabled,
                "reason": None if web_enabled else "Foreign media uses Web Search. Add a Brave, Tavily, or SerpAPI key in Admin Sources.",
            },
            "gmail": {
                "label": "Gmail",
                "enabled": gmail_enabled,
                "setup_required": not gmail_enabled,
                "reason": gmail_reason,
            },

            "podcasts": {
                "label": "Podcast",
                "enabled": podcast_enabled,
                "setup_required": not podcast_enabled,
                "reason": None if podcast_enabled else "Add Podcast Index credentials in Admin Sources.",
                "configured_source_count": len(podcast_sources),
            },
            "youtube": {
                "label": "YouTube",
                "enabled": youtube_enabled,
                "setup_required": not youtube_enabled,
                "reason": youtube_reason,
                "quota_units_used": youtube_units,
            },
            "collections": {
                "label": "Collections",
                "enabled": collections_enabled,
                "setup_required": not bool(collections.get("root_exists")),
                "reason": collections_reason,
                "root_path": collections.get("root_path"),
                "collection_count": collections.get("collection_count", 0),
                "indexed_count": collections.get("indexed_count", 0),
                "unsupported_count": collections.get("unsupported_count", 0),
                "failed_count": collections.get("failed_count", 0),
            },
            "markets": {
                "label": "Markets",
                "enabled": market_enabled,
                "setup_required": not market_enabled,
                "reason": market_reason,
                "mode": settings.markets_mode,
                "max_core_companies": settings.markets_max_core_companies,
                "max_related_companies": settings.markets_max_related_companies,
            },
            "reddit": {
                "label": "Reddit",
                "enabled": True,
                "setup_required": False,
                "reason": None,
                "mode": "public-json-rss",
            },
            "google_news": {
                "label": "Google News",
                "enabled": True,
                "setup_required": False,
                "reason": None,
                "mode": "public-rss",
            },
            "academic": {
                "label": "Academic",
                "enabled": True,
                "setup_required": False,
                "reason": None,
                "mode": "arxiv-openalex",
            },
            "regulatory": {
                "label": "Regulatory",
                "enabled": True,
                "setup_required": False,
                "reason": None,
                "mode": "public-api",
            },
            "hacker_news": {
                "label": "Hacker News",
                "enabled": True,
                "setup_required": False,
                "reason": None,
                "mode": "algolia-api",
            },
        }
    }


def save_web_search_credentials(*, provider: str, api_key: str) -> dict[str, Any]:
    settings = get_settings()
    clean_provider = provider.strip().lower()
    folder_map = {
        "tavily": "tavily",
        "brave": "brave",
        "serpapi": "serpapi",
        "serper": "serper",
    }
    folder = folder_map.get(clean_provider)
    if folder is None:
        raise ValueError("Unsupported web-search provider")
    path = settings.secrets_dir / folder / "api_key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path.parent)
    path.write_text(api_key.strip() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path)
    return {
        "provider": clean_provider,
        "configured": True,
    }


def save_youtube_credentials(*, api_key: str) -> dict[str, Any]:
    settings = get_settings()
    path = settings.secrets_dir / "youtube" / "api_key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path.parent)
    path.write_text(api_key.strip() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path)
    return {
        "configured": True,
    }


def setup_collections() -> dict[str, Any]:
    settings = get_settings()
    if settings.collections_root is None:
        raise ValueError("Collections root is not configured")
    return setup_collections_root(settings.collections_root)


def cleanup_expired_exploration_briefs(retention_days: int = 90) -> int:
    cutoff = datetime.now(UTC) - timedelta(days=max(1, retention_days))
    return database.clear_expired_exploration_briefs(
        before_started_at=cutoff.isoformat(timespec="seconds")
    )


def purge_expired_deleted_explorations() -> int:
    return database.purge_expired_deleted_explorations()


async def run_discovery(
    topic_id: str,
    *,
    mode: str = "show_now",
    source_selection: dict[str, bool] | None = None,
    candidate_limit: int = 250,
    lookback_hours: int | None = None,
    research_version: int | None = None,
) -> dict[str, Any] | None:
    record = database.get_topic_profile(topic_id)
    if record is None:
        return None

    profile = _strengthen_profile_for_run(TopicProfile.from_dict(record["profile"]))
    merged_selection = _merged_source_selection(profile, source_selection)
    resolved_lookback_hours = _resolve_lookback_hours(profile, lookback_hours)
    resolved_candidate_limit = _resolve_candidate_limit(profile, candidate_limit)
    exploration = database.create_exploration(
        topic_id=topic_id,
        mode=mode,
        source_selection=merged_selection,
        research_version=research_version,
    )
    try:
        context = SourceAdapterContext(
            exploration_id=str(exploration["exploration_id"]),
            candidate_limit=resolved_candidate_limit,
            lookback_hours=resolved_lookback_hours,
        )
        runner_kwargs: dict[str, Any] = {}
        if int(exploration.get("research_version") or 1) == 2:
            runner_kwargs["adaptive_search"] = True
        result = await DiscoveryRunner(default_source_registry()).run(
            profile,
            source_selection=merged_selection,
            context=context,
            **runner_kwargs,
        )
        completed = database.update_exploration_status(
            str(exploration["exploration_id"]),
            status="complete",
        )
        return {
            "exploration": completed or exploration,
            "discovery": result.to_dict(),
        }
    except BuildCancelled as exc:
        exploration_id = str(exploration["exploration_id"])
        progress: dict[str, Any] = {}
        progress["cancel_requested"] = True
        progress["error"] = str(exc) or "Build stopped by user."
        _set_pipeline_stage(progress, "done", "failed")
        _persist_progress(exploration_id, progress, flush=True)
        database.update_exploration_status(
            exploration_id,
            status="failed",
        )
        return None
    except Exception:  # pragma: no cover - important path for production reliability.
        logger.exception(
            "Exploration discovery %s failed for topic profile %s",
            exploration["exploration_id"],
            topic_id,
        )
        database.update_exploration_status(
            str(exploration["exploration_id"]),
            status="failed",
        )
        raise


async def run_show_now(
    topic_id: str,
    *,
    source_selection: dict[str, bool] | None = None,
    candidate_limit: int = 250,
    lookback_hours: int | None = None,
) -> dict[str, Any] | None:
    return await _run_exploration(
        topic_id,
        mode="show_now",
        source_selection=source_selection,
        candidate_limit=candidate_limit,
        lookback_hours=lookback_hours,
    )


def start_show_now(
    topic_id: str,
    *,
    mode: str = "show_now",
    source_selection: dict[str, bool] | None = None,
    candidate_limit: int = 250,
    lookback_hours: int | None = None,
    research_version: int | None = None,
) -> dict[str, Any] | None:
    record = database.get_topic_profile(topic_id)
    if record is None:
        return None

    profile = TopicProfile.from_dict(record["profile"])
    merged_selection = _merged_source_selection(profile, source_selection)
    resolved_lookback_hours = _resolve_lookback_hours(profile, lookback_hours)
    resolved_candidate_limit = _resolve_candidate_limit(profile, candidate_limit)
    exploration = database.create_exploration(
        topic_id=topic_id,
        mode=mode,
        source_selection=merged_selection,
        status="queued",
        research_version=research_version,
    )
    initial_progress = _initial_progress(merged_selection)
    initial_progress["queue"] = {
        "status": "queued",
        "message": "Build queued. Waiting for the current brief build to finish.",
        "action": "build",
    }
    initial_progress["queue_options"] = {
        "candidate_limit": resolved_candidate_limit,
        "lookback_hours": resolved_lookback_hours,
    }
    database.update_exploration_progress(
        str(exploration["exploration_id"]),
        progress=initial_progress,
    )
    _signal_build_queue()
    return database.get_exploration(exploration["exploration_id"])


def start_rebuild(
    exploration_id: str,
    *,
    source_selection: dict[str, bool] | None = None,
    candidate_limit: int = 250,
    lookback_hours: int | None = None,
    research_version: int | None = None,
) -> dict[str, Any] | None:
    exploration = database.get_exploration(exploration_id)
    if exploration is None or exploration.get("deleted_at"):
        return None
    topic_id = str(exploration["topic_id"])
    topic = database.get_topic_profile(topic_id)
    if topic is None:
        return None
    profile = TopicProfile.from_dict(topic["profile"])
    merged_selection = _merged_source_selection(profile, source_selection or exploration.get("source_selection"))
    resolved_lookback_hours = _resolve_lookback_hours(profile, lookback_hours)
    resolved_candidate_limit = _resolve_candidate_limit(profile, candidate_limit)
    progress = _initial_progress(merged_selection)
    progress["queue"] = {
        "status": "queued",
        "message": "Rebuild queued. The full pipeline will run again.",
        "action": "rebuild",
    }
    progress["queue_options"] = {
        "candidate_limit": resolved_candidate_limit,
        "lookback_hours": resolved_lookback_hours,
    }
    database.clear_inference_metrics_for_run(exploration_id)
    rebuilt = database.reset_exploration_for_rebuild(
        exploration_id,
        source_selection=merged_selection,
        progress=progress,
        research_version=research_version,
    )
    if rebuilt is None:
        return None
    _signal_build_queue()
    return database.get_exploration(exploration_id)


async def run_scheduled(
    topic_id: str,
    *,
    source_selection: dict[str, bool] | None = None,
    candidate_limit: int = 250,
    lookback_hours: int | None = None,
    research_version: int | None = None,
    execution_kind: str = "production",
    publish_brief: bool = True,
    profile_override: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    return await _run_exploration(
        topic_id,
        mode="scheduled",
        source_selection=source_selection,
        candidate_limit=candidate_limit,
        lookback_hours=lookback_hours,
        research_version=research_version,
        execution_kind=execution_kind,
        publish_brief=publish_brief,
        profile_override=profile_override,
    )


async def _run_exploration(
    topic_id: str,
    *,
    mode: str,
    source_selection: dict[str, bool] | None,
    candidate_limit: int,
    lookback_hours: int | None,
    existing_exploration: dict[str, Any] | None = None,
    research_version: int | None = None,
    execution_kind: str = "production",
    publish_brief: bool = True,
    profile_override: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    started_at = monotonic()
    record = database.get_topic_profile(topic_id)
    if record is None:
        return None

    resolved_research_version = int(
        research_version
        or (existing_exploration or {}).get("research_version")
        or get_settings().research_version
    )
    profile_payload = dict(profile_override or record["profile"])
    if resolved_research_version == 2 and profile_override is None:
        profile_payload = apply_active_strategy_overlay(topic_id, profile_payload)
    profile_payload["topic_id"] = topic_id
    profile_payload.setdefault("statement", record["statement"])
    profile = TopicProfile.from_dict(profile_payload)
    merged_selection = _merged_source_selection(profile, source_selection)
    lookback_hours = _resolve_lookback_hours(profile, lookback_hours)
    candidate_limit = _resolve_candidate_limit(profile, candidate_limit)

    exploration = existing_exploration
    if exploration is None:
        exploration = database.create_exploration(
            topic_id=topic_id,
            mode=mode,
            source_selection=merged_selection,
            research_version=research_version,
            execution_kind=execution_kind,
        )

    exploration_id = str(exploration["exploration_id"])
    is_agentic_v2 = int(exploration.get("research_version") or 1) == 2
    pipeline_budget: PipelineBudgetTracker | None = None
    pipeline_budget_token = None
    if is_agentic_v2:
        pipeline_budget = active_model_call_budget()
        if pipeline_budget is None:
            pipeline_budget, pipeline_budget_token = activate_model_call_budget(
                _v2_budget_limit(
                    profile,
                    "max_model_calls",
                    _v2_default_model_call_limit(profile),
                ),
                max_probe_rounds=_v2_budget_limit(
                    profile,
                    "max_query_rounds",
                    24,
                ),
                max_build_minutes=(
                    _v2_budget_limit(profile, "max_build_seconds", 240)
                    / 60.0
                ),
                # The build-time value is an operator target, not a kill switch.
                # Required inference remains bounded by per-call timeouts and the
                # aggregate model-call cap. Enforcing this target as a hard
                # deadline cancelled healthy local-model responses midway through
                # the librarian stage and left the user with no brief.
                enforce_build_time_limit=False,
            )
    database.update_exploration_status(exploration_id, status="running")
    progress = _initial_progress(merged_selection)
    if is_agentic_v2:
        _ensure_required_inference_progress(progress)
    prior_progress = existing_exploration.get("progress") if existing_exploration else {}
    queue_action = ""
    if isinstance(prior_progress, dict):
        queue_action = str((prior_progress.get("queue") or {}).get("action") or "")
    progress["queue"] = {
        "status": "running",
        "message": "Running the full pipeline now." if queue_action == "rebuild" else "Building now.",
        "action": queue_action or "build",
    }
    database.update_exploration_progress(exploration_id, progress=progress)

    registry = default_source_registry()
    _set_pipeline_stage(progress, "discovery", "running")
    await _persist_progress_async(exploration_id, progress, flush=True)
    try:
        current_profile = profile
        low_yield_mode = False
        threshold = 0.45
        max_attempts = 1 if is_agentic_v2 else 2

        for attempt in range(1, max_attempts + 1):
            _raise_if_cancelled(exploration_id)
            context = SourceAdapterContext(
                exploration_id=exploration_id,
                candidate_limit=candidate_limit,
                lookback_hours=lookback_hours,
            )

            def on_adapter_status(status) -> None:
                _set_source_status(progress, status)
                _persist_progress(exploration_id, progress)

            _set_pipeline_stage(progress, "discovery", "running")
            await _persist_progress_async(exploration_id, progress, flush=True)
            runner = DiscoveryRunner(registry)
            discovery_started = monotonic()
            runner_kwargs: dict[str, Any] = {}
            if is_agentic_v2:
                runner_kwargs["adaptive_search"] = True
            discovery = await runner.run(
                current_profile,
                source_selection=merged_selection,
                context=context,
                on_adapter_status=on_adapter_status,
                low_yield=low_yield_mode,
                **runner_kwargs,
            )
            initial_discovery_seconds = monotonic() - discovery_started
            if pipeline_budget is not None:
                pipeline_budget.record_stage(
                    "discovery",
                    initial_discovery_seconds,
                    attempt=1,
                    scope="full",
                )
                _synchronize_query_budget(
                    pipeline_budget,
                    exploration_id,
                )
                progress["agentic_executor"] = {
                    "retry_scope": "none",
                    "retried_sources": [],
                    "reused_sources": [],
                    "budget": pipeline_budget.to_dict(),
                }
            # DiscoveryRunner returns the source-specific queries actually adopted
            # after measured V2 probes. All downstream fetch/rank/audit stages use
            # that strategy for this build.
            current_profile = discovery.profile
            _raise_if_cancelled(exploration_id)
            _set_pipeline_stage(progress, "discovery", "done")
            _set_exclusion_reasons(progress, discovery.exclusions)
            _set_requested_source_issues(progress, _build_source_issues(current_profile, discovery, merged_selection))
            if getattr(discovery, "notes", None):
                progress["source_filter_notes"] = [
                    *list(progress.get("source_filter_notes") or []),
                    *discovery.notes,
                ]
            foreign_notes = _foreign_language_coverage_notes(current_profile, discovery.candidates)
            if foreign_notes:
                progress["source_filter_notes"] = [
                    *list(progress.get("source_filter_notes") or []),
                    *foreign_notes,
                ]
            await _persist_progress_async(exploration_id, progress, flush=True)

            for status in discovery.statuses:
                _set_source_status(progress, status)
            _set_candidate_count(progress, len(discovery.payloads()))

            payloads = discovery.payloads()
            selected_fetch_payloads, source_fetch_budgets = _select_fetch_payloads_for_budget(
                list(discovery.candidates),
                profile=current_profile,
                max_articles=brief_settings.pipeline_limits_for_profile(
                    get_settings(),
                    current_profile,
                )["article_fetches"],
                cutoff=(datetime.now(UTC) - timedelta(hours=int(lookback_hours))) if lookback_hours else None,
            )
            if pipeline_budget is not None:
                stage_seconds = {
                    "discovery": round(
                        pipeline_budget.stage_seconds.get("discovery", 0.0)
                        + pipeline_budget.stage_seconds.get(
                            "discovery_retry",
                            0.0,
                        ),
                        3,
                    )
                }
            else:
                stage_seconds = {
                    "discovery": round(monotonic() - started_at, 3)
                }
            _set_pipeline_stage(progress, "fetch", "running")
            await _persist_progress_async(exploration_id, progress, flush=True)

            stage_started = monotonic()
            _raise_if_cancelled(exploration_id)
            pipeline_limits = brief_settings.pipeline_limits_for_profile(get_settings(), current_profile)
            fetched_articles = await fetch_articles_for_payloads(
                selected_fetch_payloads,
                max_articles=pipeline_limits["article_fetches"],
                concurrency=pipeline_limits["article_fetch_concurrency"],
            )
            _raise_if_cancelled(exploration_id)
            stage_seconds["fetching"] = round(monotonic() - stage_started, 3)
            if pipeline_budget is not None:
                pipeline_budget.record_stage(
                    "fetching",
                    stage_seconds["fetching"],
                    attempt=1,
                    scope="full",
                )
            if source_fetch_budgets:
                progress["source_fetch_budgets"] = source_fetch_budgets
                await _persist_progress_async(exploration_id, progress)

            fetched_articles, date_review_summary = await _adjudicate_dates_before_source_window_filter(
                current_profile,
                fetched_articles,
                lookback_hours=lookback_hours,
                inference_run_id=exploration_id,
                max_candidates=pipeline_limits["date_adjudication_candidates"],
                low_yield=low_yield_mode,
                required_inference=is_agentic_v2,
            )
            _raise_if_cancelled(exploration_id)
            if date_review_summary:
                progress["source_date_review"] = date_review_summary
                await _persist_progress_async(exploration_id, progress)
            fetched_articles, source_window_issues, recency_reserve = _apply_source_window_filter(
                current_profile,
                fetched_articles,
                lookback_hours=lookback_hours,
            )
            fetched_articles, must_have_fetch_summary = _apply_must_have_article_gate(
                current_profile,
                fetched_articles,
                stage="post_fetch",
            )
            _record_must_have_summary(progress, "post_fetch", must_have_fetch_summary)
            # Re-apply the topic-relevance gate on FULL fetched text. Thin title-only
            # shells bypass the discovery-time keyword gate (no judgeable body yet) and
            # were flagged as deferred; now that their article text exists, judge them
            # against the SAME core+adjacent vocabulary so unrelated content cannot slip
            # through unchecked. Recency is untouched here — only topical fit is judged.
            fetched_articles, topic_relevance_summary = _apply_post_fetch_topic_relevance(
                current_profile,
                fetched_articles,
                low_yield=low_yield_mode,
            )
            _record_topic_relevance_summary(progress, topic_relevance_summary)
            progress["source_window"] = {
                "status": "completed",
                "source_scope": _source_scope_label(lookback_hours),
                "excluded_count": len(source_window_issues),
            }
            if source_window_issues:
                progress["source_filter_notes"] = [
                    *list(progress.get("source_filter_notes") or []),
                    *source_window_issues,
                ]
            _set_pipeline_stage(progress, "fetch", "done")
            await _persist_progress_async(exploration_id, progress, flush=True)

            stage_started = monotonic()
            _raise_if_cancelled(exploration_id)

            article_results = await _run_digest_core(
                profile=current_profile,
                payloads=payloads,
                fetched_articles=fetched_articles,
                lookback_hours=lookback_hours,
                inference_run_id=exploration_id,
                progress=progress,
                persist=lambda: _persist_progress(exploration_id, progress),
                persist_flush=lambda: _persist_progress_async(exploration_id, progress, flush=True),
                threshold=threshold,
                low_yield=low_yield_mode,
                recency_reserve=recency_reserve,
                agentic_v2=is_agentic_v2,
                budget_tracker=pipeline_budget,
            )
            _raise_if_cancelled(exploration_id)
            stage_seconds["editorial"] = _elapsed_stage_seconds(stage_started)
            if pipeline_budget is not None:
                pipeline_budget.record_stage(
                    "editorial",
                    stage_seconds["editorial"],
                    attempt=1,
                    scope="full",
                )
                progress["agentic_executor"] = {
                    **dict(progress.get("agentic_executor") or {}),
                    "budget": pipeline_budget.to_dict(),
                }
            await _persist_progress_async(exploration_id, progress, flush=True)

            # Check yield to see if it is low content yield
            included_count = sum(1 for r in article_results if r.tier != "dropped")
            target_yield = 3
            if isinstance(current_profile.content_limits, dict) and current_profile.content_limits.get("target_items") is not None:
                target_yield = int(current_profile.content_limits["target_items"])
            source_starved = _selected_source_starvation(
                discovery=discovery,
                source_selection=merged_selection,
                article_results=article_results,
            )
            # A selected source that searched but found nothing at all (zero
            # candidates) also deserves a query-modification retry (P3) — there is
            # no reserve to fall back on, so broadening its queries is the only lever.
            missing_sources = _selected_sources_missing_candidates(
                discovery=discovery,
                source_selection=merged_selection,
                include_retryable_failures=is_agentic_v2,
            )
            starved_sources = sorted(set(source_starved) | set(missing_sources))
            _update_strategy_repair_result(
                progress,
                attempt=attempt,
                included_count=included_count,
                starved_sources=starved_sources,
            )

            if (
                is_agentic_v2
                and pipeline_budget is not None
                and starved_sources
            ):
                (
                    discovery,
                    current_profile,
                    payloads,
                    fetched_articles,
                    article_results,
                    source_window_issues,
                    recency_reserve,
                ) = await _run_v2_source_only_retry_pipeline(
                    exploration_id=exploration_id,
                    profile=current_profile,
                    discovery=discovery,
                    source_selection=merged_selection,
                    starved_sources=starved_sources,
                    context=context,
                    registry=registry,
                    on_adapter_status=on_adapter_status,
                    fetched_articles=fetched_articles,
                    article_results=article_results,
                    source_window_issues=source_window_issues,
                    recency_reserve=recency_reserve,
                    progress=progress,
                    stage_seconds=stage_seconds,
                    pipeline_budget=pipeline_budget,
                    lookback_hours=lookback_hours,
                    threshold=threshold,
                    total_target_met=included_count >= target_yield,
                )
                included_count = sum(
                    1
                    for result in article_results
                    if result.tier != "dropped"
                )
                starved_sources = _selected_source_starvation(
                    discovery=discovery,
                    source_selection=merged_selection,
                    article_results=article_results,
                )

            if (included_count < target_yield or starved_sources) and attempt < max_attempts:
                if starved_sources:
                    logger.info(
                        "Attempt %d did not include final items for source(s): %s. Retrying with broadened per-source queries and a widened (adjacent) topic target; thresholds and recency stay strict.",
                        attempt,
                        ", ".join(starved_sources),
                    )
                    progress["queue"] = {
                        "status": "running",
                        "message": f"Initial run lacked final stories from {', '.join(starved_sources)}. Retrying with broadened search strategy...",
                        "action": queue_action or "build",
                    }
                else:
                    logger.info(
                        "Attempt %d yielded only %d items (target: %d). Retrying with broadened queries and a widened (adjacent) topic target; thresholds and recency stay strict.",
                        attempt,
                        included_count,
                        target_yield,
                    )
                    progress["queue"] = {
                        "status": "running",
                        "message": f"Initial run yielded low content ({included_count} item(s)). Retrying with broadened search strategy...",
                        "action": queue_action or "build",
                    }
                await _persist_progress_async(exploration_id, progress, flush=True)

                # 1. Broaden search queries using LLM-assisted helper. When specific
                # sources came up empty, scope the broadening to those lanes (P3).
                before_repair = current_profile
                current_profile = await broaden_queries_with_agent(
                    current_profile,
                    starved_sources=starved_sources,
                )
                _record_strategy_repair(
                    progress,
                    before=before_repair,
                    after=current_profile,
                    attempt=attempt,
                    retry_attempt=attempt + 1,
                    included_count=included_count,
                    target_yield=target_yield,
                    starved_sources=starved_sources,
                )
                await _persist_progress_async(exploration_id, progress)

                # 2. Enter low-yield recovery. This now WIDENS the topic target (the
                # relevance gate and audit judge against the broadened/adjacent
                # vocabulary) rather than relaxing the gates: the relevance threshold
                # and recency window stay strict, so off-topic and stale content are
                # still rejected. Adjacent items are tagged so they rank below core.
                low_yield_mode = True

                # Reset pipeline stages and rerun
                progress["pipeline"] = {stage: "pending" for stage in _PIPELINE_STAGES}
                await _persist_progress_async(exploration_id, progress, flush=True)
                continue

            break

        if is_agentic_v2 and execution_kind == "production" and included_count == 0:
            selected_sources = sorted(
                source
                for source, enabled in merged_selection.items()
                if enabled and source != "collections"
            )
            executor = dict(progress.get("agentic_executor") or {})
            retry_stop_reason = str(
                executor.get("stop_reason") or "not_attempted"
            )
            progress["build_failure"] = {
                "stage": "source_selection",
                "code": "source_starvation",
                "retryable": True,
                "sources": selected_sources,
                "retry_stop_reason": retry_stop_reason,
                "included_article_count": 0,
            }
            progress["error"] = (
                "No eligible stories survived the selected sources after the "
                "bounded retry. Review source availability or broaden the "
                "strategy, then retry."
            )
            await _persist_progress_async(
                exploration_id,
                progress,
                flush=True,
            )
            raise RuntimeError(progress["error"])

        _attribute_adaptive_query_attempts(article_results)
        # Extract intermediates and compile/save reporting log
        intermediates = progress.pop("_intermediates", {})
        try:
            report_data = await _build_reporting_log_with_timeout(
                exploration_id=exploration_id,
                discovery=discovery,
                fetched_articles=fetched_articles,
                source_window_issues=source_window_issues or [],
                enriched_articles=intermediates.get("enriched", []),
                ranked_articles=intermediates.get("ranked", []),
                after_audit=intermediates.get("after_audit", []),
                after_editorial=intermediates.get("after_editorial", []),
                after_critic=intermediates.get("after_critic", []),
                final_results=article_results,
                progress=progress,
            )
            if report_data is not None:
                progress["candidate_reporting_status"] = {
                    "status": "saved",
                    "candidate_count": len(report_data),
                }
        except Exception as exc:
            logger.exception("Failed to compile or save reporting log for exploration %s: %s", exploration_id, exc)
            progress["candidate_reporting_status"] = {
                "status": "failed",
                "message": "Candidate lifecycle reporting could not be saved; the brief continued without it.",
            }
        _add_final_source_mix_issues(progress, discovery, article_results, merged_selection)
        # Feedback loop (item 6): learn promoted sources from whatever produced
        # included content on every run mode, not just scheduled ones, so the loop
        # is active for all sources and shapes future discovery queries.
        if execution_kind == "production":
            _promote_explore_sources(topic_id=topic_id, discovery=discovery, article_results=article_results)
        _set_pipeline_stage(progress, "done", "running")
        progress["queue"] = {
            **dict(progress.get("queue") or {}),
            "status": "running",
            "message": "Finalizing the brief.",
            "action": queue_action or "build",
        }
        _set_candidate_count(progress, len(payloads))
        await _persist_progress_async(exploration_id, progress, flush=True)

        stage_started = monotonic()
        _raise_if_cancelled(exploration_id)
        title = _brief_title(current_profile)
        configured_source_count = _selected_source_count(discovery, merged_selection)
        snapshot = database.ingested_snapshot(payloads, configured_source_count, article_results)
        newsletter_source_notes = _newsletter_source_notes_for_brief(payloads, article_results)

        def build_stats() -> dict[str, Any]:
            stats = database.build_digest_stats(
                configured_source_count=configured_source_count,
                newsletter_count=len(newsletter_source_notes),
                link_count=sum(1 for payload in payloads if payload.source_type == "gmail_link"),
                podcast_episode_count=sum(1 for payload in payloads if payload.source_type == "podcast_episode"),
                article_results=article_results,
                duration_seconds=round(monotonic() - started_at, 3),
                inference_run_id=exploration_id,
                stage_seconds=stage_seconds,
            )
            stats["search_strategy"] = _brief_search_strategy(current_profile, merged_selection, lookback_hours)
            return stats

        digest_stats = build_stats()
        _apply_model_health_to_progress(progress, digest_stats)
        brief_ref: str | None = None
        if publish_brief:
            # Render ONCE (P5): the publishing duration can only be known after the
            # render, so the stats sidebar is rendered with a sentinel stage value and
            # the measured duration is patched into the HTML afterwards.
            digest_stats["stage_seconds"]["publishing"] = _PUBLISHING_SENTINEL_SECONDS
            sentinel_text = database._format_stage_duration(_PUBLISHING_SENTINEL_SECONDS)
            html = database.render_ingested_issue(
                title,
                snapshot,
                payloads,
                article_results,
                lookback_hours,
                generated_at=database.utc_now(),
                issue_id=exploration_id,
                digest_stats=digest_stats,
                newsletter_payloads=newsletter_source_notes,
                source_selection=merged_selection,
                enable_strategy_feedback=is_agentic_v2,
            )
            stage_seconds["publishing"] = _elapsed_stage_seconds(stage_started)
            if pipeline_budget is not None:
                pipeline_budget.record_stage(
                    "publishing",
                    stage_seconds["publishing"],
                    attempt=1,
                    scope="full",
                )
            digest_stats["stage_seconds"]["publishing"] = stage_seconds["publishing"]
            html = html.replace(
                sentinel_text,
                database._format_stage_duration(stage_seconds["publishing"]),
            )
            brief_ref = _write_exploration_brief(exploration_id, html)
            database.record_served_undated_items(
                current_profile.topic_id,
                _served_undated_items_from_results(article_results),
            )
        else:
            # Shadow builds perform discovery, fetching, ranking, editorial review,
            # and evaluation, but deliberately stop before publication.
            stage_seconds["publishing"] = 0.0
            digest_stats["stage_seconds"]["publishing"] = 0.0

        if pipeline_budget is not None:
            progress["agentic_executor"] = {
                **dict(progress.get("agentic_executor") or {}),
                "budget": pipeline_budget.to_dict(),
                "retry_scope": str(
                    (
                        progress.get("agentic_executor")
                        or {}
                    ).get("retry_scope")
                    or "none"
                ),
            }

        progress["brief"] = {
            "title": title,
            "stats": digest_stats,
            "candidate_count": len(payloads),
            "published": publish_brief,
        }
        if publish_brief:
            progress["brief"]["html_path"] = f"/api/explore/explorations/{exploration_id}/brief/html"
            progress["brief"]["snapshot"] = snapshot
        if int(exploration.get("research_version") or 1) == 2:
            from backend.agents.research.evaluator import evaluate_completed_brief
            from backend.app.db.research import list_query_attempt_records

            evaluation_items = [
                {
                    "url": result.canonical_url or result.final_url or result.original_url,
                    "title": result.title,
                    "source_name": result.payload.source_name,
                    "adapter": _adapter_from_payload_type(
                        result.payload.source_type,
                        result.payload.metadata,
                    ),
                    "score": (
                        result.relevance_score
                        if result.relevance_score is not None
                        else result.link_score
                    ),
                    "novelty_score": (
                        result.payload.metadata or {}
                    ).get("novelty_score"),
                    "previously_seen": bool(
                        (result.payload.metadata or {}).get("previously_seen")
                    ),
                    "word_count": len((result.text or "").split()),
                    "adaptive_query_attempt_id": (
                        result.payload.metadata or {}
                    ).get("adaptive_query_attempt_id"),
                }
                for result in article_results
                if result.fetched and result.tier != "dropped"
            ]
            query_attempts = list_query_attempt_records(exploration_id)
            source_states = progress.get("sources")
            failed_source_count = sum(
                1
                for state in (
                    source_states.values()
                    if isinstance(source_states, dict)
                    else []
                )
                if isinstance(state, dict)
                and str(state.get("status") or "") in {"failed", "error"}
            )
            evaluation = evaluate_completed_brief(
                exploration_id,
                evaluation_items,
                context={
                    "objectives": profile_payload.get("subtopics") or [],
                    "selected_source_count": configured_source_count,
                    "failed_source_count": failed_source_count,
                    "query_attempt_count": len(query_attempts),
                    "productive_query_count": sum(
                        int(attempt.get("included_count") or 0) > 0
                        for attempt in query_attempts
                    ),
                    "reading_target": profile_payload.get("depth"),
                    "model_call_count": digest_stats.get("model_call_count"),
                    "duration_seconds": round(monotonic() - started_at, 3),
                },
            )
            progress["agentic_evaluation"] = {
                "objective_coverage": evaluation.objective_coverage,
                "evidence_quality": evaluation.evidence_quality,
                "source_diversity": evaluation.source_diversity,
                "duplication_score": evaluation.duplication_score,
                "uniqueness_score": evaluation.uniqueness_score,
                "novelty_score": evaluation.novelty_score,
                "unsupported_claim_rate": evaluation.unsupported_claim_rate,
                "query_efficiency": evaluation.query_efficiency,
                "source_failure_rate": evaluation.source_failure_rate,
                "reading_target_adherence": evaluation.reading_target_adherence,
                "user_feedback_score": evaluation.user_feedback_score,
                "model_cost": evaluation.model_cost,
                "time_cost_seconds": evaluation.time_cost_seconds,
                "composite_score": evaluation.composite_score,
            }
        if progress.get("requested_source_issues"):
            progress["built_with_issues"] = True
        _set_pipeline_stage(progress, "done", "done")
        await _persist_progress_async(exploration_id, progress, flush=True)

        _raise_if_cancelled(exploration_id)
        completed = database.update_exploration_status(
            exploration_id,
            status="complete",
            brief_ref=brief_ref,
        )
        return {
            "exploration": completed or exploration,
            "discovery": discovery.to_dict(),
            "brief": {
                "title": title,
                "snapshot": snapshot,
                "stats": digest_stats,
                "published": publish_brief,
                **(
                    {"html_path": f"/api/explore/explorations/{exploration_id}/brief/html"}
                    if publish_brief
                    else {}
                ),
            },
        }
    except RequiredInferenceError as exc:
        logger.warning(
            "Agentic V2 exploration %s blocked at required %s inference (%s)",
            exploration_id,
            exc.stage,
            exc.code,
        )
        await _persist_required_inference_blocker(
            exploration_id,
            progress,
            exc,
        )
        raise
    except Exception as exc:  # pragma: no cover - important path for production reliability.
        logger.exception(
            "Exploration %s failed for topic profile %s",
            exploration_id,
            topic_id,
        )
        _fail_running_pipeline_stages(progress)
        progress["error"] = str(exc)
        await _persist_progress_async(exploration_id, progress, flush=True)
        database.update_exploration_status(
            exploration_id,
            status="failed",
        )
        raise
    finally:
        if pipeline_budget_token is not None:
            reset_model_call_budget(pipeline_budget_token)
        _discard_progress_persist_state(exploration_id)


def _ensure_required_inference_progress(
    progress: dict[str, Any],
) -> dict[str, Any]:
    existing = progress.get("agentic_inference")
    if isinstance(existing, dict):
        return existing
    state = {
        "status": "running",
        "required_stages": [
            "librarian",
            "source_audit",
            "editorial",
            "critic",
        ],
        "completed_stages": [],
        "semantic_fallback_count": 0,
        "blocker_count": 0,
    }
    progress["agentic_inference"] = state
    return state


async def _persist_required_inference_blocker(
    exploration_id: str,
    progress: dict[str, Any],
    error: RequiredInferenceError,
) -> None:
    """Persist the safe blocker that build-event streams expose to clients."""
    _fail_running_pipeline_stages(progress)
    required_progress = _ensure_required_inference_progress(progress)
    required_progress.update(
        {
            "status": "blocked",
            "blocker_count": int(required_progress.get("blocker_count") or 0)
            + 1,
            "semantic_fallback_count": 0,
        }
    )
    progress["agentic_blocker"] = error.to_progress()
    progress["error"] = str(error)
    await _persist_progress_async(exploration_id, progress, flush=True)
    database.update_exploration_status(
        exploration_id,
        status="failed",
    )


def _mark_required_inference_complete(
    progress: dict[str, Any],
    stage: str,
) -> None:
    state = _ensure_required_inference_progress(progress)
    completed = [
        str(item)
        for item in state.get("completed_stages", [])
        if str(item)
    ]
    if stage not in completed:
        completed.append(stage)
    state["completed_stages"] = completed
    state["semantic_fallback_count"] = 0
    if set(completed) >= set(state["required_stages"]):
        state["status"] = "complete"


def _apply_model_health_to_progress(progress: dict[str, Any], stats: dict[str, Any]) -> None:
    model_calls = int(stats.get("model_call_count") or 0)
    model_successes = int(stats.get("model_success_count") or 0)
    model_failures = int(stats.get("model_failure_count") or 0)
    included_articles = int(stats.get("included_article_count") or 0)
    if not model_calls:
        return
    if model_successes > 0 and included_articles > 0:
        progress["model_health"] = {
            "status": "ok",
            "message": f"AI completed {model_successes}/{model_calls} model call(s).",
        }
        return

    if model_successes == 0:
        message = "AI review did not complete; the brief was built with fallback checks."
    elif included_articles == 0:
        message = "AI ran, but no eligible stories survived the source checks."
    else:
        message = "AI review completed with some failed model calls."
    progress["model_health"] = {
        "status": "degraded",
        "message": message,
        "model_call_count": model_calls,
        "model_success_count": model_successes,
        "model_failure_count": model_failures,
        "included_article_count": included_articles,
    }
    issues = list(progress.get("source_audit_issues") or [])
    issue = {"source_name": "AI review", "reason": message}
    if issue not in issues:
        issues.append(issue)
    progress["source_audit_issues"] = issues
    progress["built_with_issues"] = True


async def _build_reporting_log_with_timeout(
    *,
    exploration_id: str,
    discovery: DiscoveryResult,
    fetched_articles: list[ArticleFetchResult],
    source_window_issues: list[dict[str, Any]],
    enriched_articles: list[ArticleFetchResult],
    ranked_articles: list[ArticleFetchResult],
    after_audit: list[ArticleFetchResult],
    after_editorial: list[ArticleFetchResult],
    after_critic: list[ArticleFetchResult],
    final_results: list[ArticleFetchResult],
    progress: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Build the diagnostic lifecycle report without blocking brief publication."""

    def _compile_and_save() -> list[dict[str, Any]]:
        from backend.app.services.reporting import compile_reporting_data, save_reporting_log

        report_data = compile_reporting_data(
            exploration_id=exploration_id,
            discovery=discovery,
            fetched_articles=fetched_articles,
            source_window_issues=source_window_issues,
            enriched_articles=enriched_articles,
            ranked_articles=ranked_articles,
            after_audit=after_audit,
            after_editorial=after_editorial,
            after_critic=after_critic,
            final_results=final_results,
            progress=dict(progress),
        )
        save_reporting_log(exploration_id, report_data)
        return report_data

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_compile_and_save),
            timeout=_REPORTING_LOG_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "Candidate lifecycle reporting timed out for exploration %s after %ss; continuing brief publication.",
            exploration_id,
            _REPORTING_LOG_TIMEOUT_SECONDS,
        )
        progress["candidate_reporting_status"] = {
            "status": "timed_out",
            "message": "Candidate lifecycle reporting took too long and was skipped so the brief could publish.",
        }
        progress["built_with_issues"] = True
        return None


def _add_final_source_mix_issues(
    progress: dict[str, Any],
    discovery: DiscoveryResult,
    article_results: list[ArticleFetchResult],
    source_selection: dict[str, bool],
) -> None:
    payload_adapters = {candidate.payload.id: candidate.adapter for candidate in discovery.candidates}
    included_counts: dict[str, int] = {}
    for result in article_results:
        if result.fetched and result.tier != "dropped":
            adapter = payload_adapters.get(result.payload.id, _adapter_from_payload_type(result.payload.source_type, result.payload.metadata))
            if adapter:
                included_counts[adapter] = included_counts.get(adapter, 0) + 1
    candidate_counts = {status.name: status.candidate_count for status in discovery.statuses}
    statuses = {status.name: status for status in discovery.statuses}
    selected_non_gmail = {
        source
        for source, enabled in source_selection.items()
        if enabled and source not in {"gmail", "collections"}
    }
    if not selected_non_gmail:
        return
    issues = list(progress.get("requested_source_issues") or [])
    for source in sorted(selected_non_gmail):
        if included_counts.get(source, 0) > 0:
            continue
        candidate_count = candidate_counts.get(source, 0)
        if candidate_count > 0:
            reason = (
                f"{_adapter_label(source)} returned {candidate_count} candidate(s), "
                "but none survived fetch, audit, ranking, and review into the final brief."
            )
        elif statuses.get(source) and statuses[source].message:
            reason = str(statuses[source].message)
        else:
            reason = f"{_adapter_label(source)} was selected but returned no usable candidates for this run."
        issue = {"source_name": _adapter_label(source), "reason": reason}
        if issue not in issues:
            issues.append(issue)
    if issues != list(progress.get("requested_source_issues") or []):
        progress["requested_source_issues"] = issues
        progress["built_with_issues"] = True
    if not any(included_counts.get(source, 0) for source in selected_non_gmail) and included_counts.get("gmail", 0):
        issues = list(progress.get("requested_source_issues") or [])
        issue = {
            "source_name": "Source mix",
            "reason": "Requested non-Gmail sources produced no included stories; this brief is relying on Gmail/newsletter fallback content.",
        }
        if issue not in issues:
            issues.append(issue)
        progress["requested_source_issues"] = issues
        progress["built_with_issues"] = True


def _selected_source_starvation(
    discovery: DiscoveryResult,
    source_selection: dict[str, bool],
    article_results: list[ArticleFetchResult],
) -> list[str]:
    candidate_counts = {status.name: status.candidate_count for status in discovery.statuses}
    selected_sources = {
        source
        for source, enabled in source_selection.items()
        if enabled and candidate_counts.get(source, 0) > 0
    }
    if not selected_sources:
        return []

    included_counts = _included_by_selected_source(
        source_selection,
        article_results,
        payload_adapters={
            candidate.payload.id: candidate.adapter
            for candidate in discovery.candidates
        },
    )

    return [
        source
        for source in sorted(selected_sources)
        if included_counts.get(source, 0)
        < brief_settings.source_min_items(
            source,
            discovery.profile.content_limits,
        )
    ]


def _included_by_selected_source(
    source_selection: dict[str, bool],
    article_results: list[ArticleFetchResult],
    *,
    payload_adapters: dict[str, str] | None = None,
) -> dict[str, int]:
    counts = {
        source: 0
        for source, enabled in source_selection.items()
        if enabled
    }
    for result in article_results:
        if not (result.fetched and result.tier != "dropped"):
            continue
        adapter = (payload_adapters or {}).get(
            result.payload.id,
            _result_adapter(result),
        )
        if adapter in counts:
            counts[adapter] += 1
    return dict(sorted(counts.items()))


def _required_source_floors(
    profile: TopicProfile,
    source_selection: dict[str, bool],
) -> dict[str, int]:
    return {
        source: floor
        for source, enabled in sorted(source_selection.items())
        if enabled
        and (
            floor := brief_settings.source_min_items(
                source,
                profile.content_limits,
            )
        )
        > 0
    }


def _source_floor_evidence(
    *,
    initial_counts: dict[str, int],
    final_counts: dict[str, int],
    required_floors: dict[str, int],
) -> dict[str, object]:
    sources = sorted(
        set(initial_counts)
        | set(final_counts)
        | set(required_floors)
    )
    net_gain = {
        source: final_counts.get(source, 0) - initial_counts.get(source, 0)
        for source in sources
    }
    initial_deficits = {
        source: max(
            0,
            floor - initial_counts.get(source, 0),
        )
        for source, floor in sorted(required_floors.items())
    }
    final_deficits = {
        source: max(
            0,
            floor - final_counts.get(source, 0),
        )
        for source, floor in sorted(required_floors.items())
    }
    return {
        "initial_included_by_source": {
            source: initial_counts.get(source, 0)
            for source in sources
        },
        "required_floors": dict(sorted(required_floors.items())),
        "effective_source_floors": dict(sorted(required_floors.items())),
        "initial_floor_deficits": initial_deficits,
        "final_included_by_source": {
            source: final_counts.get(source, 0)
            for source in sources
        },
        "final_floor_deficits": final_deficits,
        "net_included_gain_by_source": net_gain,
        "recovered_sources": [
            source
            for source in sorted(required_floors)
            if initial_deficits[source] > 0
            and final_deficits[source] == 0
            and net_gain.get(source, 0) > 0
        ],
        "required_floors_satisfied": all(
            final_counts.get(source, 0) >= floor
            for source, floor in required_floors.items()
        ),
    }


def _source_local_article_artifact(
    result: ArticleFetchResult,
) -> dict[str, Any]:
    artifact = asdict(result)
    artifact.pop("tier", None)
    metadata = artifact.get("metadata")
    if isinstance(metadata, dict):
        artifact["metadata"] = {
            key: value
            for key, value in metadata.items()
            if key != "agentic_drop_reason"
        }
    return artifact


def _source_stage_reuse_records(
    *,
    sources: list[str],
    before: list[ArticleFetchResult],
    after: list[ArticleFetchResult],
    payload_adapters: dict[str, str],
) -> list[dict[str, Any]]:
    def grouped(
        results: list[ArticleFetchResult],
        source: str,
    ) -> list[dict[str, Any]]:
        artifacts = [
            _source_local_article_artifact(result)
            for result in results
            if payload_adapters.get(
                result.payload.id,
                _result_adapter(result),
            )
            == source
        ]
        return sorted(
            artifacts,
            key=lambda artifact: json.dumps(
                artifact,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
        )

    records: list[dict[str, Any]] = []
    for source in sources:
        before_artifacts = grouped(before, source)
        if not before_artifacts:
            continue
        records.append(
            artifact_reuse_record(
                source,
                before_artifacts,
                grouped(after, source),
            )
        )
    return records


def _fetch_floor_for_adapter(adapter: str, profile: TopicProfile, *, cap: int) -> int:
    """HTTP fetch slots guaranteed to a lane before lanes compete for the rest."""
    base = brief_settings.source_min_items(adapter, profile.content_limits)
    if adapter in {"web_search", "foreign_media"}:
        return min(cap, max(base, _RESERVED_FETCH_FLOOR))
    return min(cap, base)


def _selected_sources_missing_candidates(
    discovery: DiscoveryResult,
    source_selection: dict[str, bool],
    *,
    include_retryable_failures: bool = False,
) -> list[str]:
    """Selected zero-candidate sources eligible for a bounded query retry."""
    statuses = {status.name: status for status in discovery.statuses}
    missing: list[str] = []
    retryable_statuses = {"completed"}
    if include_retryable_failures:
        retryable_statuses.update({"partial", "failed", "timed_out"})
    for source, enabled in source_selection.items():
        if not enabled or source == "collections":
            continue
        status = statuses.get(source)
        if status is None:
            continue
        if status.status in retryable_statuses and status.candidate_count <= 0:
            missing.append(source)
    return sorted(missing)


def _record_strategy_repair(
    progress: dict[str, Any],
    *,
    before: TopicProfile,
    after: TopicProfile,
    attempt: int,
    retry_attempt: int,
    included_count: int,
    target_yield: int,
    starved_sources: list[str],
) -> None:
    before_sources = _compact_source_queries(before)
    after_sources = _compact_source_queries(after)
    changed_sources = sorted(
        source
        for source in set(before_sources) | set(after_sources)
        if before_sources.get(source, []) != after_sources.get(source, [])
    )
    before_podcast = _compact_podcast_strategy(before)
    after_podcast = _compact_podcast_strategy(after)
    podcast_changed = before_podcast != after_podcast
    trigger = "source_starvation" if starved_sources else "low_yield"
    repairs = list(progress.get("strategy_repairs") or [])
    repairs.append(
        {
            "status": "retrying",
            "trigger": trigger,
            "attempt": attempt,
            "retry_attempt": retry_attempt,
            "reason": (
                f"Selected source lane(s) produced no final content: {', '.join(starved_sources)}."
                if starved_sources
                else f"Only {included_count} visible item(s) survived; target is {target_yield}."
            ),
            "starved_sources": list(starved_sources),
            "included_count_before_retry": included_count,
            "target_yield": target_yield,
            "before_search_queries": list(before.search_queries),
            "after_search_queries": list(after.search_queries),
            "before_source_queries": before_sources,
            "after_source_queries": after_sources,
            "changed_sources": changed_sources,
            "before_podcast_strategy": before_podcast,
            "after_podcast_strategy": after_podcast,
            "podcast_strategy_changed": podcast_changed,
            "changed": (
                list(before.search_queries) != list(after.search_queries)
                or bool(changed_sources)
                or podcast_changed
            ),
            "persisted_to_topic_profile": False,
        }
    )
    progress["strategy_repairs"] = repairs


def _update_strategy_repair_result(
    progress: dict[str, Any],
    *,
    attempt: int,
    included_count: int,
    starved_sources: list[str],
) -> None:
    repairs = progress.get("strategy_repairs")
    if not isinstance(repairs, list):
        return
    for entry in reversed(repairs):
        if not isinstance(entry, dict):
            continue
        if int(entry.get("retry_attempt") or 0) != attempt:
            continue
        if isinstance(entry.get("retry_result"), dict):
            return
        target_yield = int(entry.get("target_yield") or 0)
        entry["retry_result"] = {
            "included_count": included_count,
            "remaining_starved_sources": list(starved_sources),
            "status": "improved" if included_count >= target_yield and not starved_sources else "still_weak",
        }
        entry["status"] = "completed"
        return


def _compact_source_queries(profile: TopicProfile) -> dict[str, list[str]]:
    return {
        source: list(queries)[:8]
        for source, queries in profile.source_queries.items()
        if queries
    }


def _compact_podcast_strategy(profile: TopicProfile) -> dict[str, list[str]]:
    return {
        "direct_episode_queries": list(profile.direct_episode_queries)[:8],
        "related_episode_queries": list(profile.related_episode_queries)[:8],
        "negative_constraints": list(profile.negative_constraints)[:8],
        "priority_terms": list(profile.priority_terms)[:8],
    }


def _candidate_known_stale(candidate: Candidate, cutoff: datetime) -> bool:
    """True only when a candidate's *already-known* date is confidently before the cutoff.

    Mirrors the URL-date and published_at rejection paths in
    `_source_window_rejection_reason`, so pre-dropping these before the fetch
    budget changes no final outcome — it just stops the budget being spent on
    candidates that recency would drop anyway. Undated candidates return False
    (kept) so their date can still be resolved after fetch; the strict-undated
    decision stays in the post-fetch window filter.
    """
    payload = candidate.payload
    url_date = _date_from_url(getattr(payload, "original_url", None))
    if url_date is not None and url_date < cutoff:
        return True
    values: list[Any] = [getattr(payload, "published_at", None)]
    metadata = payload.metadata if isinstance(getattr(payload, "metadata", None), dict) else {}
    for key in _DATE_METADATA_KEYS:
        values.append(metadata.get(key))
    for value in values:
        parsed = _parse_datetime_hint(value)
        if parsed is not None:
            return parsed < cutoff
    return False


def _candidate_known_in_window_date(candidate: Candidate, cutoff: datetime) -> bool:
    payload = candidate.payload
    url_date = _date_from_url(getattr(payload, "original_url", None))
    if url_date is not None:
        return url_date >= cutoff
    values: list[Any] = [getattr(payload, "published_at", None)]
    metadata = payload.metadata if isinstance(getattr(payload, "metadata", None), dict) else {}
    for key in _DATE_METADATA_KEYS:
        values.append(metadata.get(key))
    for value in values:
        parsed = _parse_datetime_hint(value)
        if parsed is not None:
            return parsed >= cutoff
    return False


def _select_fetch_payloads_for_budget(
    candidates: list[Candidate],
    *,
    profile: TopicProfile,
    max_articles: int,
    cutoff: datetime | None = None,
) -> tuple[list[NormalizedPayload], dict[str, int]]:
    source_selection = profile.source_selection or {}

    # Recency pre-screen (P0): when a bounded window is active, drop candidates we
    # already know are stale BEFORE allocating the fetch budget, so the budget
    # targets the in-window (or not-yet-dated) pool instead of being spent on
    # items recency would discard right after fetching them.
    if cutoff is not None:
        candidates = [c for c in candidates if not _candidate_known_stale(c, cutoff)]

    # Direct sources need no outbound fetch, so they bypass the HTTP budget
    # entirely (P1) — they are merely capped at their per-source inclusion limit
    # so the candidate pool that flows into enrichment stays bounded.
    direct_grouped: dict[str, list[Candidate]] = {}
    fetch_grouped: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        adapter = str(candidate.adapter or "").strip()
        if not adapter or source_selection.get(adapter) is False:
            continue
        source_type = str(candidate.payload.source_type or "")
        if source_type in _HTTP_FETCH_SOURCE_TYPES:
            fetch_grouped.setdefault(adapter, []).append(candidate)
        elif source_type in _DIRECT_FETCH_SOURCE_TYPES:
            direct_grouped.setdefault(adapter, []).append(candidate)

    direct_payloads: list[NormalizedPayload] = []
    for adapter, cands in direct_grouped.items():
        cands.sort(key=lambda item: item.score, reverse=True)
        inclusion_cap = _source_inclusion_limit(profile, adapter)
        if inclusion_cap <= 0:
            continue
        # Oversample into enrichment so recency/audit attrition can't strip the
        # source down to one item; the inclusion cap is re-applied downstream.
        cap = min(len(cands), inclusion_cap * _FETCH_OVERSAMPLE)
        direct_payloads.extend(candidate.payload for candidate in cands[:cap])

    budgets: dict[str, int] = {}
    selected_fetch: list[tuple[float, NormalizedPayload]] = []
    if max_articles > 0 and fetch_grouped:
        for adapter in fetch_grouped:
            if cutoff is not None:
                fetch_grouped[adapter].sort(
                    key=lambda c: (not _candidate_known_in_window_date(c, cutoff), -c.score)
                )
            else:
                fetch_grouped[adapter].sort(key=lambda item: item.score, reverse=True)
        adapters = sorted(
            fetch_grouped.keys(),
            key=lambda adapter: fetch_grouped[adapter][0].score if fetch_grouped.get(adapter) else 0.0,
            reverse=True,
        )

        max_budget: dict[str, int] = {}
        floor_budget: dict[str, int] = {}
        for adapter in adapters:
            max_allowed = _source_inclusion_limit(profile, adapter)
            available = len(fetch_grouped[adapter])
            if max_allowed <= 0 or available <= 0:
                continue
            # Fetch headroom beyond the inclusion cap (bounded by what's available
            # and, collectively, by the global article-fetch budget below) so a lane
            # survives recency/audit attrition. Inclusion is re-capped downstream.
            cap = min(available, max(max_allowed * _FETCH_OVERSAMPLE, _RESERVED_FETCH_FLOOR))
            max_budget[adapter] = cap
            floor_budget[adapter] = _fetch_floor_for_adapter(adapter, profile, cap=cap)

        if max_budget:
            remaining = max_articles
            budgets = {adapter: 0 for adapter in max_budget}

            # Floor pass: every fetch lane gets its reserved slots first.
            while remaining > 0:
                progressed = False
                for adapter in adapters:
                    floor = floor_budget.get(adapter, 0)
                    if floor <= 0 or budgets[adapter] >= floor:
                        continue
                    budgets[adapter] += 1
                    remaining -= 1
                    progressed = True
                    if remaining <= 0:
                        break
                if not progressed:
                    break

            # Fill pass: distribute the remainder up to each lane's max.
            while remaining > 0:
                progressed = False
                for adapter in adapters:
                    if budgets[adapter] >= max_budget.get(adapter, 0):
                        continue
                    budgets[adapter] += 1
                    remaining -= 1
                    progressed = True
                    if remaining <= 0:
                        break
                if not progressed:
                    break

            for adapter in adapters:
                take = budgets.get(adapter, 0)
                if take <= 0:
                    continue
                selected_fetch.extend(
                    (candidate.score, candidate.payload)
                    for candidate in fetch_grouped[adapter][:take]
                )

    selected_fetch.sort(key=lambda item: item[0], reverse=True)
    payloads = direct_payloads + [payload for _, payload in selected_fetch]
    budgets = {adapter: count for adapter, count in budgets.items() if count > 0}
    return payloads, budgets


def _promote_explore_sources(
    *,
    topic_id: str,
    discovery: DiscoveryResult,
    article_results: list[ArticleFetchResult],
) -> None:
    kept_payloads = [
        result.payload
        for result in article_results
        if result.tier != "dropped" and result.status == "fetched"
    ]
    if not kept_payloads:
        return

    payload_adapters: dict[str, str] = {
        candidate.payload.id: candidate.adapter
        for candidate in discovery.candidates
    }
    promoted: list[dict[str, Any]] = []
    seen: set[tuple[str, str, bool, str | None]] = set()
    for payload in kept_payloads:
        adapter = payload_adapters.get(payload.id) or _infer_payload_adapter(payload)
        source = _extract_promoted_source(adapter=adapter, payload=payload)
        if source is None:
            continue
        key = (
            source["adapter"],
            source["ref"],
            source["has_feed"],
            source.get("feed_url"),
        )
        if key in seen:
            continue
        seen.add(key)
        promoted.append(source)

    if not promoted:
        return

    for source in promoted:
        try:
            database.add_promoted_source(
                topic_id=topic_id,
                adapter=source["adapter"],
                ref=source["ref"],
                has_feed=source["has_feed"],
                feed_url=source.get("feed_url"),
            )
        except Exception:
            logger.exception("Failed to persist explore promoted source for topic %s", topic_id)

    topic = database.get_topic_profile(topic_id)
    if topic is None:
        return
    refreshed = _normalize_promoted_sources(
        [*database.list_promoted_sources(topic_id), *topic["profile"].get("promoted_sources", [])],
    )
    profile = dict(topic["profile"])
    profile["promoted_sources"] = refreshed
    profile["topic_id"] = topic_id
    profile["statement"] = str(topic.get("statement") or profile.get("statement") or "")
    profile["schedule"] = topic.get("schedule")
    database.upsert_topic_profile(profile)


def _attribute_adaptive_query_attempts(
    article_results: list[ArticleFetchResult],
) -> None:
    attributions: dict[str, list[str]] = {}
    for result in article_results:
        if result.tier == "dropped":
            continue
        metadata = dict(result.payload.metadata or {})
        attempt_id = str(
            metadata.get("adaptive_query_attempt_id") or ""
        ).strip()
        if not attempt_id:
            continue
        story_id = str(
            result.canonical_url
            or result.final_url
            or result.original_url
            or result.payload.id
        ).strip()
        if story_id:
            attributions.setdefault(attempt_id, []).append(story_id)
    if not attributions:
        return
    from backend.app.db.research import attribute_query_attempt_inclusions

    attribute_query_attempt_inclusions(attributions)


async def _run_v2_source_only_retry_pipeline(
    *,
    exploration_id: str,
    profile: TopicProfile,
    discovery: DiscoveryResult,
    source_selection: dict[str, bool],
    starved_sources: list[str],
    context: SourceAdapterContext,
    registry: Any,
    on_adapter_status: Callable[[Any], None],
    fetched_articles: list[ArticleFetchResult],
    article_results: list[ArticleFetchResult],
    source_window_issues: list[dict[str, Any]],
    recency_reserve: list[ArticleFetchResult],
    progress: dict[str, Any],
    stage_seconds: dict[str, float],
    pipeline_budget: PipelineBudgetTracker,
    lookback_hours: int | None,
    threshold: float,
    total_target_met: bool,
) -> tuple[
    DiscoveryResult,
    TopicProfile,
    list[NormalizedPayload],
    list[ArticleFetchResult],
    list[ArticleFetchResult],
    list[dict[str, Any]],
    list[ArticleFetchResult],
]:
    """Retry starved V2 lanes and carry successful pipeline artifacts forward."""
    initial_included_by_source = _included_by_selected_source(
        source_selection,
        article_results,
        payload_adapters={
            candidate.payload.id: candidate.adapter
            for candidate in discovery.candidates
        },
    )
    required_floors = _required_source_floors(
        profile,
        source_selection,
    )
    initial_intermediates = {
        key: list(value)
        for key, value in dict(progress.get("_intermediates") or {}).items()
        if isinstance(value, list)
    }

    async def retry_discovery(
        retry_sources: tuple[str, ...],
    ) -> DiscoveryResult:
        retry_selection = {
            source: bool(enabled) and source in retry_sources
            for source, enabled in source_selection.items()
        }
        return await DiscoveryRunner(registry).run(
            profile,
            source_selection=retry_selection,
            context=context,
            on_adapter_status=on_adapter_status,
            low_yield=False,
            adaptive_search=True,
            # Source-only retries must re-query the starved source from scratch,
            # not resume a prior (possibly capped) attempt.
            fresh_search=True,
        )

    execution = await execute_v2_source_retry(
        profile=profile,
        source_selection=source_selection,
        initial=discovery,
        retry_discovery=retry_discovery,
        budget_tracker=pipeline_budget,
        starved_sources=tuple(starved_sources),
        total_target_met=total_target_met,
    )
    discovery = execution.discovery
    _synchronize_query_budget(pipeline_budget, exploration_id)
    evidence = dict(execution.evidence)
    evidence.update(
        _source_floor_evidence(
            initial_counts=initial_included_by_source,
            final_counts=initial_included_by_source,
            required_floors=required_floors,
        )
    )
    evidence["final_included_gain"] = 0
    retried_sources = set(evidence.get("retried_sources") or [])
    if not retried_sources or int(evidence.get("measured_gain") or 0) <= 0:
        progress["agentic_executor"] = {
            **evidence,
            "budget": pipeline_budget.to_dict(),
        }
        await _persist_progress_async(
            exploration_id,
            progress,
            flush=True,
        )
        return (
            discovery,
            discovery.profile,
            discovery.payloads(),
            fetched_articles,
            article_results,
            source_window_issues,
            recency_reserve,
        )

    retry_candidates = [
        candidate
        for candidate in discovery.candidates
        if candidate.adapter in retried_sources
    ]
    pipeline_limits = brief_settings.pipeline_limits_for_profile(
        get_settings(),
        discovery.profile,
    )
    retry_payloads, retry_fetch_budgets = _select_fetch_payloads_for_budget(
        retry_candidates,
        profile=discovery.profile,
        max_articles=pipeline_limits["article_fetches"],
        cutoff=(
            datetime.now(UTC) - timedelta(hours=int(lookback_hours))
            if lookback_hours
            else None
        ),
    )
    fetch_started = monotonic()
    retry_fetched = await fetch_articles_for_payloads(
        retry_payloads,
        max_articles=pipeline_limits["article_fetches"],
        concurrency=pipeline_limits["article_fetch_concurrency"],
    )
    retry_fetch_seconds = monotonic() - fetch_started
    pipeline_budget.record_stage(
        "fetching",
        retry_fetch_seconds,
        attempt=2,
        scope="source_only",
    )
    stage_seconds["fetching"] = round(
        stage_seconds.get("fetching", 0.0) + retry_fetch_seconds,
        3,
    )
    if retry_fetch_budgets:
        progress["source_retry_fetch_budgets"] = retry_fetch_budgets
    retry_fetched, retry_date_summary = (
        await _adjudicate_dates_before_source_window_filter(
            discovery.profile,
            retry_fetched,
            lookback_hours=lookback_hours,
            inference_run_id=exploration_id,
            max_candidates=pipeline_limits["date_adjudication_candidates"],
            low_yield=False,
            required_inference=True,
        )
    )
    retry_fetched, retry_window_issues, retry_reserve = (
        _apply_source_window_filter(
            discovery.profile,
            retry_fetched,
            lookback_hours=lookback_hours,
        )
    )
    retry_fetched, retry_must_have = _apply_must_have_article_gate(
        discovery.profile,
        retry_fetched,
        stage="source_retry_post_fetch",
    )
    _record_must_have_summary(
        progress,
        "source_retry_post_fetch",
        retry_must_have,
    )
    retry_fetched, retry_topic_summary = _apply_post_fetch_topic_relevance(
        discovery.profile,
        retry_fetched,
        low_yield=False,
    )
    _record_topic_relevance_summary(
        progress,
        retry_topic_summary,
    )

    retry_core_started = monotonic()
    retry_results = await _run_digest_core(
        profile=discovery.profile,
        payloads=retry_payloads,
        fetched_articles=retry_fetched,
        lookback_hours=lookback_hours,
        inference_run_id=exploration_id,
        progress=progress,
        persist=lambda: _persist_progress(exploration_id, progress),
        persist_flush=lambda: _persist_progress_async(
            exploration_id,
            progress,
            flush=True,
        ),
        threshold=threshold,
        low_yield=False,
        recency_reserve=retry_reserve,
        agentic_v2=True,
        budget_tracker=pipeline_budget,
    )
    retry_core_seconds = monotonic() - retry_core_started
    pipeline_budget.record_stage(
        "editorial",
        retry_core_seconds,
        attempt=2,
        scope="source_only",
    )
    stage_seconds["editorial"] = round(
        stage_seconds.get("editorial", 0.0) + retry_core_seconds,
        3,
    )

    successful_results = [
        result
        for result in article_results
        if _result_adapter(result) not in retried_sources
    ]
    successful_fetched = [
        result
        for result in fetched_articles
        if _result_adapter(result) not in retried_sources
    ]
    merged_results, final_clustering = cluster_article_results(
        [*successful_results, *retry_results]
    )
    merged_results = _enforce_inclusion_limits(
        discovery.profile,
        merged_results,
        recency_reserve=[
            *(
                result
                for result in recency_reserve
                if _result_adapter(result) not in retried_sources
            ),
            *retry_reserve,
        ],
        progress=progress,
    )
    merged_results = enforce_global_target_with_floors(
        merged_results,
        profile=discovery.profile,
        adapter_for_result=_result_adapter,
    )
    final_included_by_source = _included_by_selected_source(
        source_selection,
        merged_results,
        payload_adapters={
            candidate.payload.id: candidate.adapter
            for candidate in discovery.candidates
        },
    )
    floor_evidence = _source_floor_evidence(
        initial_counts=initial_included_by_source,
        final_counts=final_included_by_source,
        required_floors=required_floors,
    )
    net_gain_by_source = dict(
        floor_evidence["net_included_gain_by_source"]
    )
    final_gain = max(
        0,
        sum(
            int(net_gain_by_source.get(source, 0))
            for source in retried_sources
        ),
    )
    retry_intermediates = {
        key: list(value)
        for key, value in dict(progress.get("_intermediates") or {}).items()
        if isinstance(value, list)
    }
    progress["_intermediates"] = {
        key: [
            *(
                result
                for result in initial_intermediates.get(key, [])
                if _result_adapter(result) not in retried_sources
            ),
            *retry_intermediates.get(key, []),
        ]
        for key in set(initial_intermediates) | set(retry_intermediates)
    }
    reused_sources = sorted(evidence.get("reused_sources") or [])
    payload_adapters = {
        candidate.payload.id: candidate.adapter
        for candidate in discovery.candidates
    }
    final_fetched = [*successful_fetched, *retry_fetched]
    reused_artifacts = {
        **dict(evidence.get("reused_artifacts") or {}),
        "fetch": _source_stage_reuse_records(
            sources=reused_sources,
            before=fetched_articles,
            after=final_fetched,
            payload_adapters=payload_adapters,
        ),
        "enrichment": _source_stage_reuse_records(
            sources=reused_sources,
            before=initial_intermediates.get("enriched", []),
            after=progress["_intermediates"].get("enriched", []),
            payload_adapters=payload_adapters,
        ),
        "audit": _source_stage_reuse_records(
            sources=reused_sources,
            before=initial_intermediates.get("after_audit", []),
            after=progress["_intermediates"].get("after_audit", []),
            payload_adapters=payload_adapters,
        ),
    }
    all_reuse_records = [
        record
        for records in reused_artifacts.values()
        if isinstance(records, list)
        for record in records
        if isinstance(record, dict)
    ]
    evidence.update(
        {
            **floor_evidence,
            "reused_artifacts": reused_artifacts,
            "source_artifact_reuse_observed": (
                bool(all_reuse_records)
                and all(
                    record.get("byte_for_byte") is True
                    for record in all_reuse_records
                )
            ),
            "final_included_gain": final_gain,
            "stop_reason": (
                "retry_completed"
                if final_gain > 0
                else "no_measured_gain"
            ),
            "reused_artifact_counts": {
                **dict(evidence.get("reused_artifact_counts") or {}),
                "fetch": len(successful_fetched),
                "enrichment": sum(
                    _result_adapter(result) not in retried_sources
                    for result in initial_intermediates.get("enriched", [])
                ),
                "audit": sum(
                    _result_adapter(result) not in retried_sources
                    for result in initial_intermediates.get("after_audit", [])
                ),
            },
            "global_recompute": {
                "story_clustering": final_clustering.to_dict(),
                "source_balance": True,
                "final_selection": True,
            },
            "date_review": retry_date_summary,
        }
    )
    progress["agentic_executor"] = {
        **evidence,
        "budget": pipeline_budget.to_dict(),
    }
    await _persist_progress_async(
        exploration_id,
        progress,
        flush=True,
    )
    return (
        discovery,
        discovery.profile,
        discovery.payloads(),
        final_fetched,
        merged_results,
        [*source_window_issues, *retry_window_issues],
        [
            *(
                result
                for result in recency_reserve
                if _result_adapter(result) not in retried_sources
            ),
            *retry_reserve,
        ],
    )


def _all_configured_podcast_sources() -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for digest in database.list_digests(include_archived=False):
        for source in digest.get("sources", []):
            if not isinstance(source, dict) or source.get("type") not in {"podcast_rss", "podcast_search"}:
                continue
            key = str(source.get("feed_url") or source.get("query") or source.get("title") or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            sources.append(dict(source))
    return sources


def _infer_payload_adapter(payload: Any) -> str | None:
    if not isinstance(payload, ArticleFetchResult):
        source_type = str(payload.source_type).strip()
        metadata = dict(getattr(payload, "metadata", {}))
    else:
        source_type = str(payload.payload.source_type).strip()
        metadata = dict(payload.payload.metadata)
    if source_type == "podcast_episode":
        return "podcasts"
    if source_type == "youtube_video":
        return "youtube"
    if source_type == "reddit_post":
        return "reddit"
    if source_type == "foreign_web":
        return "foreign_media"
    if source_type == "collection_chunk":
        return "collections"
    if source_type == "market_snapshot":
        return "markets"
    if source_type == "academic_paper":
        return "academic"
    if source_type == "regulatory_filing":
        return "regulatory"
    if source_type == "hacker_news_story":
        return "hacker_news"
    if source_type in {"gmail", "gmail_link"}:
        if metadata.get("search_query") or metadata.get("search_provider"):
            if metadata.get("search_provider") == "google_news_rss":
                return "google_news"
            return "web_search"
        return "gmail"
    return None


def _extract_promoted_source(*, adapter: str | None, payload: Any) -> dict[str, Any] | None:
    if not adapter:
        return None
    normalized_adapter = str(adapter).strip()
    if not normalized_adapter:
        return None

    if isinstance(payload, ArticleFetchResult):
        payload_obj = payload.payload
    else:
        payload_obj = payload
    metadata = dict(payload_obj.metadata)
    source_name = str(payload_obj.source_name).strip()

    if normalized_adapter == "gmail":
        ref = str(metadata.get("sender_email") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "podcasts":
        ref = str(metadata.get("podcast_title") or metadata.get("podcast") or source_name).strip()
        if not ref:
            return None
        feed_url = str(metadata.get("feed_url") or "").strip() or None
        return {
            "adapter": normalized_adapter,
            "ref": ref,
            "has_feed": bool(feed_url),
            "feed_url": feed_url,
        }

    if normalized_adapter == "web_search":
        ref = str(metadata.get("search_query") or payload_obj.original_url or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "youtube":
        ref = str(metadata.get("channel_name") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "collections":
        ref = str(metadata.get("collection_name") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "markets":
        ref = str(metadata.get("ticker") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "reddit":
        ref = str(metadata.get("subreddit") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    if normalized_adapter == "google_news":
        ref = str(metadata.get("publisher") or source_name).strip()
        if not ref:
            return None
        return {"adapter": normalized_adapter, "ref": ref, "has_feed": False, "feed_url": None}

    return None


def _normalize_promoted_sources(values: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str, bool, str | None]] = set()
    for value in values:
        if isinstance(value, dict):
            candidate = value
            adapter = str(candidate.get("adapter") or "").strip()
            ref = str(candidate.get("ref") or "").strip()
            if not adapter or not ref:
                continue
            has_feed = bool(candidate.get("has_feed"))
            feed_url = str(candidate.get("feed_url") or "").strip() or None
        elif isinstance(value, tuple) and len(value) >= 2:
            adapter = str(value[0]).strip()
            ref = str(value[1]).strip()
            if not adapter or not ref:
                continue
            has_feed = False
            feed_url = None
        else:
            continue

        key = (adapter, ref, has_feed, feed_url)
        if key in seen:
            continue
        seen.add(key)
        normalized.append({
            "adapter": adapter,
            "ref": ref,
            "has_feed": has_feed,
            "feed_url": feed_url,
        })
    return normalized


def read_brief_html(exploration_id: str) -> str | None:
    exploration = database.get_exploration(exploration_id)
    if exploration is None or exploration.get("deleted_at") or not exploration.get("brief_ref"):
        return None
    path = Path(str(exploration["brief_ref"]))
    settings = get_settings()
    output_dir = (settings.data_dir / "digest-output").resolve()
    try:
        resolved_path = path.resolve()
    except OSError:
        return None
    if output_dir not in (resolved_path, *resolved_path.parents):
        return None
    try:
        return resolved_path.read_text(encoding="utf-8")
    except OSError:
        return None


def _digest_interest_text(profile: TopicProfile) -> str:
    """Ranking interest text, with the adjacent vocabulary folded into the POSITIVE
    portion (before any ``Avoid:`` clause) so the editor scores tangential items on
    the expanded terms without disturbing exclusion handling."""
    base = profile.search_text()
    if not profile.adjacent_terms:
        return base
    adjacent = " ".join(profile.adjacent_terms)
    parts = re.split(r"(\bAvoid:\s*)", base, maxsplit=1)
    if len(parts) == 3:
        positive, sep, avoid = parts
        return f"{positive.strip()} {adjacent} {sep}{avoid}".strip()
    return f"{base} {adjacent}".strip()


async def _run_digest_core(
    *,
    profile: TopicProfile,
    payloads: list[Any],
    fetched_articles: list[ArticleFetchResult],
    lookback_hours: int | None = 24,
    inference_run_id: str,
    progress: dict[str, Any],
    persist: Callable[[], None],
    persist_flush: Callable[[], Awaitable[None]] | None = None,
    threshold: float = 0.45,
    low_yield: bool = False,
    recency_reserve: list[ArticleFetchResult] | None = None,
    agentic_v2: bool = False,
    budget_tracker: PipelineBudgetTracker | None = None,
) -> list[ArticleFetchResult]:
    async def flush_progress() -> None:
        # Stage-boundary persistence: route the DB write off the event loop when
        # an async flusher was provided (P4); fall back to the sync persist for
        # callers (tests) that only pass the simple callback.
        if persist_flush is not None:
            await persist_flush()
        else:
            persist()

    digest = {
        "id": profile.topic_id,
        "name": _brief_title(profile),
        # Fold the adjacent vocabulary into the ranking interest so tangential items
        # kept by the widened low-yield gate can clear the relevance threshold on the
        # SAME expanded terms (they are still ranked below core via the topic_adjacency
        # tag). Recency/threshold are untouched — only the scoring vocabulary widens.
        "interest": _digest_interest_text(profile),
        "threshold": threshold,
        "content_limits": dict(profile.content_limits),
        "recency_weighting": profile.recency_weighting,
        # Survey-mode topics (statement asks for a broad survey / community results)
        # preserve source-audit context items through the editorial stage instead of
        # dropping them, so a survey keeps breadth. Deterministic, no gate weakening.
        "survey_mode": bool(_community_sources_requested(str(profile.statement or ""))),
    }
    _set_pipeline_stage(progress, "summarize", "running")
    await flush_progress()

    settings = get_settings()
    brief_model = profile.models.get("brief")
    if agentic_v2:
        fetched_articles, clustering_evidence = cluster_article_results(
            fetched_articles
        )
        progress["story_clustering"] = {
            **clustering_evidence.to_dict(),
            "stage": "pre_editorial",
        }
    translation_client = model_routing.client_for_agent(
        "translation",
        settings=settings,
        items=fetched_articles,
        model_override=brief_model,
    ).client
    enrichment_kwargs: dict[str, Any] = {
        "model_max_items": 0,
        # V2 translates only the early-ranked survivors below. V1 retains its
        # existing pre-rank translation behavior.
        "translation_client": None if agentic_v2 else translation_client,
    }
    if agentic_v2:
        enrichment_kwargs["defer_foreign_translation"] = True
    enriched_articles = await enrich_articles(
        fetched_articles,
        **enrichment_kwargs,
    )
    enriched_articles = database.apply_feedback_to_candidates(profile.topic_id, enriched_articles)
    ranked_articles = prepare_issue_articles(digest, enriched_articles)
    if agentic_v2:
        ranked_articles, early_rank_evidence = select_early_rank_candidates(
            ranked_articles,
            profile=profile,
            max_candidates=brief_settings.pipeline_limits_for_profile(
                get_settings(),
                profile,
            )["model_refinement_items"],
            adapter_for_result=_result_adapter,
        )
        progress["early_rank"] = early_rank_evidence

    _set_pipeline_stage(progress, "summarize", "done")
    _set_pipeline_stage(progress, "rank", "running")
    await flush_progress()

    settings = get_settings()
    pipeline_limits = brief_settings.pipeline_limits_for_profile(settings, profile)
    brief_model = profile.models.get("brief")
    librarian_resolution = model_routing.client_for_agent(
        "librarian",
        settings=settings,
        items=ranked_articles,
        model_override=brief_model,
    )
    librarian_client = librarian_resolution.client

    if librarian_client is not None:
        ranked_articles = database.apply_cached_model_enrichments(
            ranked_articles,
            model_name=_model_client_name(librarian_client, settings.librarian_model),
            limit=settings.librarian_model_max_items,
        )

    refine_timeout = _RANK_REFINE_BUDGET_SECONDS
    if budget_tracker is not None and budget_tracker.enforce_build_time_limit:
        refine_timeout = max(
            0.001,
            min(refine_timeout, budget_tracker.remaining_seconds()),
        )
    refinement_kwargs: dict[str, Any] = {}
    if agentic_v2:
        refinement_kwargs["batch_size"] = _V2_LIBRARIAN_BATCH_SIZE
        refinement_kwargs["required_inference"] = True
    try:
        article_results = await asyncio.wait_for(
            refine_ranked_articles_with_model(
                ranked_articles,
                model_client=librarian_client,
                translation_client=translation_client,
                model_max_items=min(
                    settings.librarian_model_max_items,
                    pipeline_limits["model_refinement_items"],
                    _EXPLORE_MODEL_REFINEMENT_LIMIT,
                ),
                inference_run_id=inference_run_id,
                metrics_mode="agentic_v2" if agentic_v2 else "single",
                **refinement_kwargs,
            ),
            timeout=refine_timeout,
        )
    except (TimeoutError, asyncio.TimeoutError):
        if agentic_v2:
            raise required_timeout("librarian")
        logger.warning(
            "Rank-stage model refinement exceeded %ss; proceeding with the "
            "deterministically-enriched articles so the build cannot jam the queue.",
            _RANK_REFINE_BUDGET_SECONDS,
        )
        article_results = list(ranked_articles)
        progress["built_with_issues"] = True
    if agentic_v2:
        _mark_required_inference_complete(progress, "librarian")
    _set_pipeline_stage(progress, "audit", "running")
    progress["source_audit"] = {
        "status": "running",
        "message": "Auditing candidate sources for freshness, fit, and source quality.",
    }
    await flush_progress()
    audit_client = model_routing.client_for_agent(
        "source_audit",
        settings=settings,
        items=article_results,
        model_override=brief_model,
    ).client
    audit_kwargs: dict[str, Any] = {}
    if agentic_v2:
        audit_kwargs["required_inference"] = True
    article_results, audit_decisions, audit_summary = await apply_source_audit(
        profile,
        article_results,
        lookback_hours=lookback_hours,
        model_client=audit_client,
        inference_run_id=inference_run_id,
        max_candidates=pipeline_limits["source_audit_candidates"],
        low_yield=low_yield,
        **audit_kwargs,
    )
    if agentic_v2:
        _mark_required_inference_complete(progress, "source_audit")
    after_audit = list(article_results)
    progress["source_audit"] = audit_summary
    if audit_summary.get("issues"):
        progress["source_filter_notes"] = [
            *list(progress.get("source_filter_notes") or []),
            *list(audit_summary.get("issues") or []),
        ]
    if audit_summary.get("model_issue") or audit_summary.get("status") == "failed":
        issue_reason = str(audit_summary.get("model_issue") or "Source audit could not complete.").strip()
        issue = {"source_name": "Source Audit", "reason": issue_reason}
        progress["source_audit_issues"] = [
            *list(progress.get("source_audit_issues") or []),
            issue,
        ]
        progress["built_with_issues"] = True
    _set_pipeline_stage(progress, "audit", "done" if audit_summary.get("status") != "failed" else "failed")
    await flush_progress()
    _init_reasoning_bucket(progress, "editorial", persist)
    _init_reasoning_bucket(progress, "critic", persist)
    _set_pipeline_stage(progress, "rank", "done")
    _set_pipeline_stage(progress, "review", "running")
    await flush_progress()

    flush_reasoning = _reasoning_flusher(progress, persist)

    editorial_client = model_routing.client_for_agent(
        "editorial",
        settings=settings,
        items=article_results,
        model_override=brief_model,
    ).client
    review_kwargs: dict[str, Any] = {}
    if agentic_v2:
        review_kwargs["required_inference"] = True
    article_results, _editorial_decisions = await apply_editorial_decisions(
        digest,
        article_results,
        model_client=editorial_client,
        reasoning_callback=flush_reasoning("editorial"),
        inference_run_id=inference_run_id,
        max_candidates=pipeline_limits["editorial_candidates"],
        **review_kwargs,
    )
    if agentic_v2:
        _mark_required_inference_complete(progress, "editorial")
    after_editorial = list(article_results)
    critic_client = model_routing.client_for_agent(
        "critic",
        settings=settings,
        items=article_results,
        model_override=brief_model,
    ).client
    article_results, _critic_decisions = await apply_critic_repairs(
        digest,
        payloads,
        article_results,
        model_client=critic_client,
        reasoning_callback=flush_reasoning("critic"),
        inference_run_id=inference_run_id,
        max_articles=pipeline_limits["critic_articles"],
        max_newsletter_records=pipeline_limits["critic_newsletter_records"],
        **review_kwargs,
    )
    if agentic_v2:
        _mark_required_inference_complete(progress, "critic")
    after_critic = list(article_results)
    article_results, _quality_decisions = apply_brief_quality_checks(article_results)
    _set_pipeline_stage(progress, "review", "done")

    if librarian_client is not None:
        database.cache_model_enrichments(article_results, model_name=_model_client_name(librarian_client, settings.librarian_model))
    final_results = _enforce_inclusion_limits(
        profile, article_results, recency_reserve=recency_reserve or [], progress=progress
    )
    if agentic_v2:
        final_results = enforce_global_target_with_floors(
            final_results,
            profile=profile,
            adapter_for_result=_result_adapter,
        )

    progress["_intermediates"] = {
        "enriched": enriched_articles,
        "ranked": ranked_articles,
        "after_audit": after_audit,
        "after_editorial": after_editorial,
        "after_critic": after_critic,
    }
    return final_results


def _result_adapter(result: ArticleFetchResult) -> str:
    adapter = _adapter_from_payload_type(result.payload.source_type, result.payload.metadata)
    return adapter or result.payload.source_type or "web_search"


def _source_inclusion_limit(profile: TopicProfile, adapter: str) -> int:
    """Per-source inclusion cap, clamped to the unified system ceiling (item 7)."""
    per_source = profile.content_limits.get("per_source") if isinstance(profile.content_limits, dict) else {}
    max_allowed = brief_settings.source_inclusion_max(adapter)
    if isinstance(per_source, dict) and adapter in per_source:
        try:
            limit = min(int(per_source[adapter]), max_allowed)
        except (TypeError, ValueError):
            limit = max_allowed
    else:
        limit = max_allowed
    if adapter == "foreign_media":
        # Region-focus boost: widen the foreign inclusion cap by 50% (clamped to
        # the system ceiling) when the brief explicitly selected regions.
        limit = foreign_media.boost_foreign_cap(limit, profile, ceiling=max_allowed)
    return limit


def _apply_must_have_article_gate(
    profile: TopicProfile,
    results: list[ArticleFetchResult],
    *,
    stage: str,
) -> tuple[list[ArticleFetchResult], dict[str, Any]]:
    summary: dict[str, Any] = {
        "enabled": must_have_enabled(profile),
        "stage": stage,
        "checked_count": 0,
        "matched_count": 0,
        "excluded_count": 0,
        "missed_terms": {},
    }
    if not summary["enabled"]:
        return results, summary

    updated: list[ArticleFetchResult] = []
    missed_counts: dict[str, int] = {}
    for result in results:
        if result.tier == "dropped":
            updated.append(result)
            continue
        summary["checked_count"] += 1
        evaluation = article_result_must_have_evaluation(profile, result)
        if evaluation.passed:
            summary["matched_count"] += 1
            updated.append(_mark_must_have_match(result, evaluation, stage=stage))
            continue
        summary["excluded_count"] += 1
        for term in evaluation.missed_terms:
            missed_counts[term] = missed_counts.get(term, 0) + 1
        updated.append(_drop_for_must_have(result, evaluation, stage=stage))
    summary["missed_terms"] = missed_counts
    return updated, summary


def _apply_post_fetch_topic_relevance(
    profile: TopicProfile,
    results: list[ArticleFetchResult],
    *,
    low_yield: bool = False,
) -> tuple[list[ArticleFetchResult], dict[str, Any]]:
    """Re-judge thin-shell items that bypassed the discovery-time topic gate.

    Only items flagged ``topic_relevance_deferred`` (a title/URL shell with no
    judgeable body at discovery) are re-checked here, now that their fetched full
    text is available. Judging reuses the SAME core+adjacent vocabulary as the
    discovery gate (`evaluate_post_fetch_topic_relevance`): genuinely off-topic
    shells are dropped; shells that match only via the adjacent vocabulary are
    flagged ``topic_adjacency`` so the ranker keeps them below core matches. Recency
    is never consulted here.
    """
    summary: dict[str, Any] = {
        "checked_count": 0,
        "kept_count": 0,
        "adjacent_count": 0,
        "dropped_count": 0,
    }
    updated: list[ArticleFetchResult] = []
    for result in results:
        if result.tier == "dropped" or not _topic_relevance_deferred(result):
            updated.append(result)
            continue
        summary["checked_count"] += 1
        verdict, adjacency_only = evaluate_post_fetch_topic_relevance(
            profile,
            _post_fetch_topic_text(result),
            low_yield=low_yield,
        )
        if verdict == "drop":
            summary["dropped_count"] += 1
            updated.append(_drop_for_topic_relevance(result))
            continue
        if verdict == "keep" and adjacency_only:
            summary["adjacent_count"] += 1
            updated.append(_flag_result_topic_adjacency(result))
            continue
        summary["kept_count"] += 1
        updated.append(result)
    return updated, summary


def _topic_relevance_deferred(result: ArticleFetchResult) -> bool:
    payload_metadata = result.payload.metadata if isinstance(result.payload.metadata, dict) else {}
    result_metadata = result.metadata if isinstance(result.metadata, dict) else {}
    return bool(
        payload_metadata.get(TOPIC_RELEVANCE_DEFERRED_KEY)
        or result_metadata.get(TOPIC_RELEVANCE_DEFERRED_KEY)
    )


def _post_fetch_topic_text(result: ArticleFetchResult) -> str:
    metadata = result.payload.metadata if isinstance(result.payload.metadata, dict) else {}
    return " ".join(
        str(value)
        for value in (
            result.title,
            result.text,
            result.excerpt,
            result.editor_summary,
            metadata.get("link_text"),
            metadata.get("title"),
            metadata.get("subject"),
            result.original_url,
        )
        if value
    )


def _flag_result_topic_adjacency(result: ArticleFetchResult) -> ArticleFetchResult:
    metadata = {**dict(result.metadata or {}), "topic_adjacency": True}
    return replace(result, metadata=metadata)


def _drop_for_topic_relevance(result: ArticleFetchResult) -> ArticleFetchResult:
    reason = "Filtered after fetch because the full text did not overlap the confirmed topic."
    metadata = {
        **dict(result.metadata or {}),
        "topic_relevance_rejected": True,
        "topic_relevance_rejection_stage": "post_fetch",
        "topic_relevance_rejection_reason": reason,
    }
    return replace(result, tier="dropped", metadata=metadata)


def _record_topic_relevance_summary(
    progress: dict[str, Any] | None,
    summary: dict[str, Any],
) -> None:
    if progress is None or not summary.get("checked_count"):
        return
    progress["post_fetch_topic_relevance"] = dict(summary)


def _mark_must_have_match(
    result: ArticleFetchResult,
    evaluation: Any,
    *,
    stage: str,
) -> ArticleFetchResult:
    evidence = must_have_evidence(evaluation)
    if not evidence:
        return result
    metadata = {
        **dict(result.metadata or {}),
        "must_have_matches": evidence,
        "must_have_match_stage": stage,
    }
    return replace(result, metadata=metadata)


def _drop_for_must_have(
    result: ArticleFetchResult,
    evaluation: Any,
    *,
    stage: str,
) -> ArticleFetchResult:
    reason = must_have_reason(evaluation) or "Missing required must-have term."
    metadata = {
        **dict(result.metadata or {}),
        "must_have_rejected": True,
        "must_have_rejection_stage": stage,
        "must_have_rejection_reason": reason,
        "must_have_missed_terms": list(evaluation.missed_terms),
    }
    return replace(result, tier="dropped", metadata=metadata)


def _result_satisfies_must_have(profile: TopicProfile, result: ArticleFetchResult) -> bool:
    if not must_have_enabled(profile):
        return True
    return article_result_must_have_evaluation(profile, result).passed


def _record_must_have_summary(
    progress: dict[str, Any] | None,
    stage: str,
    summary: dict[str, Any],
) -> None:
    if progress is None or not summary.get("enabled"):
        return
    bucket = dict(progress.get("must_have") or {})
    bucket[stage] = {
        "checked_count": int(summary.get("checked_count") or 0),
        "matched_count": int(summary.get("matched_count") or 0),
        "excluded_count": int(summary.get("excluded_count") or 0),
        "missed_terms": dict(summary.get("missed_terms") or {}),
    }
    progress["must_have"] = bucket
    excluded_count = int(summary.get("excluded_count") or 0)
    if excluded_count <= 0:
        return
    missed_terms = dict(summary.get("missed_terms") or {})
    missed_label = ", ".join(f"{term}: {count}" for term, count in sorted(missed_terms.items()))
    reason = f"Must-have gate removed {excluded_count} item(s) at {stage.replace('_', ' ')}."
    if missed_label:
        reason = f"{reason} Misses: {missed_label}."
    issue = {"source_name": "Must-Have Gate", "reason": reason}
    notes = list(progress.get("source_filter_notes") or [])
    if issue not in notes:
        notes.append(issue)
        progress["source_filter_notes"] = notes


def _enforce_inclusion_limits(
    profile: TopicProfile,
    results: list[ArticleFetchResult],
    *,
    recency_reserve: list[ArticleFetchResult] | None = None,
    progress: dict[str, Any] | None = None,
) -> list[ArticleFetchResult]:
    results, must_have_summary = _apply_must_have_article_gate(
        profile,
        results,
        stage="final",
    )
    _record_must_have_summary(progress, "final", must_have_summary)
    counts: dict[str, int] = {}
    updated: list[ArticleFetchResult] = []
    for r in results:
        adapter = _result_adapter(r)
        limit = _source_inclusion_limit(profile, adapter)
        if r.tier != "dropped":
            current = counts.get(adapter, 0)
            if current >= limit:
                updated.append(replace(r, tier="dropped"))
            else:
                counts[adapter] = current + 1
                updated.append(r)
        else:
            updated.append(r)

    # Generalized per-source floor (item 3): every active source that produced
    # candidates is guaranteed a minimum number of slots in the brief, reviving
    # its best dropped (loosely related) items when nothing survived review.
    updated = _apply_source_floors(profile, updated, recency_reserve=recency_reserve or [])
    updated, post_floor_summary = _apply_must_have_article_gate(
        profile,
        updated,
        stage="final",
    )
    _record_must_have_summary(progress, "final_post_floor", post_floor_summary)
    return updated


def _apply_source_floors(
    profile: TopicProfile,
    results: list[ArticleFetchResult],
    *,
    recency_reserve: list[ArticleFetchResult] | None = None,
) -> list[ArticleFetchResult]:
    selection = profile.source_selection or {}
    # Out-of-window items, grouped per adapter, available only as a last resort.
    reserve_by_adapter: dict[str, list[ArticleFetchResult]] = {}
    for r in recency_reserve or []:
        reserve_by_adapter.setdefault(_result_adapter(r), []).append(r)
    # Adapters that produced in-window candidates (dropped or kept) OR have an
    # out-of-window reserve we could fall back to.
    present_adapters: set[str] = {_result_adapter(r) for r in results}
    candidate_adapters = present_adapters | set(reserve_by_adapter)
    updated = list(results)
    for adapter in sorted(candidate_adapters):
        if selection and selection.get(adapter) is not True:
            continue
        floor = brief_settings.source_min_items(adapter, profile.content_limits)
        if floor <= 0:
            continue
        limit = _source_inclusion_limit(profile, adapter)
        target = min(floor, limit)
        active = sum(
            1 for r in updated
            if r.tier != "dropped" and _result_adapter(r) == adapter
        )
        if active >= target:
            continue
        needed = target - active
        # First, revive in-window dropped items (loosely related but on-topic and
        # fresh) that clear the relevance bar — these are preferred over stale ones.
        revival: list[tuple[float, int]] = []
        for index, r in enumerate(updated):
            if _result_adapter(r) != adapter or r.tier != "dropped":
                continue
            if r.status == "error":
                continue
            if (r.metadata or {}).get("out_of_window"):
                continue
            if not _result_satisfies_must_have(profile, r):
                continue
            if r.link_score >= brief_settings.SOURCE_FLOOR_SCORE_THRESHOLD:
                revival.append((r.link_score, index))
        revival.sort(key=lambda item: item[0], reverse=True)
        in_window_take = revival[:needed]
        for _, index in in_window_take:
            updated[index] = replace(updated[index], tier="main")
        remaining = needed - len(in_window_take)
        # Only when a SELECTED source would otherwise be empty/short of its floor do
        # we surface the freshest out-of-window reserve item(s), clearly labeled
        # (P0). "No content means no content" stays rare: this fires only when the
        # source genuinely returned nothing usable inside the window.
        if remaining > 0 and active + len(in_window_take) == 0:
            pool = sorted(
                [
                    item
                    for item in reserve_by_adapter.get(adapter, [])
                    if _result_satisfies_must_have(profile, item)
                ],
                key=_reserve_sort_key,
                reverse=True,
            )
            for item in pool[:remaining]:
                updated.append(_revive_out_of_window(item))
    return updated


def _newsletter_source_notes_for_brief(
    payloads: list[NormalizedPayload],
    article_results: list[ArticleFetchResult],
) -> list[NormalizedPayload]:
    kept_gmail_links = [
        result.payload
        for result in article_results
        if result.fetched and result.tier != "dropped" and result.payload.source_type in {"gmail", "gmail_link"}
    ]
    if not kept_gmail_links:
        return []

    kept_message_ids = {
        str(payload.metadata.get("gmail_message_id") or "").strip()
        for payload in kept_gmail_links
        if str(payload.metadata.get("gmail_message_id") or "").strip()
    }
    kept_sources = {
        str(payload.source_name or payload.metadata.get("sender_email") or "").strip().lower()
        for payload in kept_gmail_links
        if str(payload.source_name or payload.metadata.get("sender_email") or "").strip()
    }

    notes: list[NormalizedPayload] = []
    seen: set[str] = set()
    for payload in payloads:
        if payload.source_type != "gmail":
            continue
        message_id = str(payload.metadata.get("gmail_message_id") or "").strip()
        source_name = str(payload.source_name or payload.metadata.get("sender_email") or "").strip().lower()
        if message_id and message_id in kept_message_ids:
            key = f"message:{message_id}"
        elif source_name and source_name in kept_sources:
            key = f"source:{source_name}"
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        notes.append(payload)
    return notes


def _model_client_name(model_client: Any, fallback: str | None) -> str:
    config = getattr(model_client, "config", None)
    model = getattr(config, "model", None)
    return str(model or fallback or "unknown")


def _write_exploration_brief(exploration_id: str, html: str) -> str:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    output_dir = settings.data_dir / "digest-output"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"exploration-{exploration_id}.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def _set_requested_source_issues(progress: dict[str, Any], issues: list[dict[str, str]]) -> None:
    progress["requested_source_issues"] = issues
    progress["built_with_issues"] = bool(issues)


def exploration_requested_source_issues(exploration: dict[str, Any]) -> list[dict[str, str]]:
    return exploration_build_issues(exploration, include_source_audit=False)


def exploration_build_issues(
    exploration: dict[str, Any],
    *,
    include_source_audit: bool = True,
) -> list[dict[str, str]]:
    progress = exploration.get("progress")
    if not isinstance(progress, dict):
        return []
    issues: list[dict[str, str]] = []
    requested = progress.get("requested_source_issues")
    if isinstance(requested, list):
        issues.extend(_normalize_issue_list(requested))
    if include_source_audit:
        audit = progress.get("source_audit_issues")
        if isinstance(audit, list):
            issues.extend(_normalize_issue_list(audit, action_required_only=True))
    return issues


def _normalize_issue_list(raw_issues: list[Any], *, action_required_only: bool = False) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for issue in raw_issues:
        if not isinstance(issue, dict):
            continue
        source_name = str(issue.get("source_name") or issue.get("ref") or "").strip()
        reason = str(issue.get("reason") or "").strip()
        if action_required_only and not _is_action_required_audit_issue(source_name, reason):
            continue
        if source_name and reason:
            issues.append({"source_name": source_name, "reason": reason})
    return issues


def _is_action_required_audit_issue(source_name: str, reason: str) -> bool:
    normalized_name = source_name.strip().lower()
    normalized = reason.strip().lower()
    return normalized_name in {"source audit", "ai review"} or normalized.startswith("audit could not complete")


def _requested_source_issues(
    profile: TopicProfile,
    discovery: DiscoveryResult,
    source_selection: dict[str, bool],
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for requested in profile.requested_sources:
        adapter = str(requested.get("adapter") or "").strip()
        source_name = str(requested.get("ref") or requested.get("source_name") or "").strip()
        if not adapter or not source_name:
            continue
        if source_selection.get(adapter) is False:
            issues.append({
                "source_name": source_name,
                "reason": f"{_adapter_label(adapter)} was not selected for this brief.",
            })
            continue
        if _requested_source_found(adapter=adapter, source_name=source_name, discovery=discovery):
            continue
        status = next((item for item in discovery.statuses if item.name == adapter), None)
        limited_drop_count = _requested_source_limit_drops(
            discovery=discovery,
            adapter=adapter,
            source_name=source_name,
        )
        if status and status.message:
            reason = status.message
        elif adapter == "markets":
            reason = "Markets price data was requested, but no usable ticker or price items were returned for this run."
        elif limited_drop_count > 0 and adapter == "gmail":
            reason = "Gmail sender candidates were found during discovery, but they were removed by discovery lane/capacity limits."
        elif status and status.status in {"timed_out", "failed", "skipped"}:
            reason = f"{_adapter_label(adapter)} {status.status.replace('_', ' ')}."
        else:
            reason = "Source could not be found or returned no usable items."
        issues.append({"source_name": source_name, "reason": reason})
    return issues


def _build_source_issues(
    profile: TopicProfile,
    discovery: DiscoveryResult,
    source_selection: dict[str, bool],
) -> list[dict[str, str]]:
    issues = _requested_source_issues(profile, discovery, source_selection)
    statuses = {status.name: status for status in discovery.statuses}
    for source, enabled in source_selection.items():
        if not enabled or source in {"collections"}:
            continue
        status = statuses.get(source)
        if status is None:
            continue
        if status.candidate_count > 0:
            continue
        if status.message or status.status in {"failed", "timed_out", "skipped"}:
            if status.message:
                reason = status.message
            else:
                reason = f"{_adapter_label(source)} {status.status.replace('_', ' ')}."
        elif source == "markets":
            reason = "Markets price data returned no usable ticker items."

        elif source == "podcasts":
            reason = "Podcasts were selected but returned no usable episodes. Check show targets or broaden the query."
        elif source == "youtube":
            reason = "YouTube was selected but returned no videos with usable transcripts."
        elif source == "foreign_media":
            reason = "Foreign media was selected but no native-language results survived filtering."
        elif source == "web_search":
            reason = "Web search returned no usable results."
        elif source == "gmail":
            reason = "Gmail was selected but no approved newsletter items were usable."
        else:
            reason = f"{_adapter_label(source)} returned no usable items."
        issue = {"source_name": _adapter_label(source), "reason": reason}
        if issue not in issues:
            issues.append(issue)
    return issues


def _requested_source_reference_matches(
    source_name: str,
    values: list[Any],
) -> bool:
    needle = source_name.strip().lower()
    if not needle:
        return False
    parts: list[str] = []
    for value in values:
        if isinstance(value, dict):
            parts.extend(
                str(item)
                for item in value.values()
                if isinstance(item, (str, int, float)) and str(item).strip()
            )
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, (str, int, float)) and str(item).strip():
                    parts.append(str(item))
        elif isinstance(value, (str, int, float)):
            text = str(value)
            if text:
                parts.append(text)
    haystack = " ".join(parts).lower()
    return needle in haystack or (haystack and haystack in needle)


def _requested_source_limit_drops(
    *,
    discovery: DiscoveryResult,
    adapter: str,
    source_name: str,
) -> int:
    drop_count = 0
    for exclusion in discovery.exclusions:
        if str(exclusion.get("adapter") or "").strip() != adapter:
            continue
        if not _is_discovery_limit_exclusion(exclusion):
            continue
        if _requested_source_reference_matches(
            source_name,
            [
                exclusion.get("source_name"),
                exclusion.get("subject"),
                exclusion.get("parent_subject"),
                exclusion.get("sender_email"),
                exclusion.get("link_text"),
                exclusion.get("original_url"),
                exclusion.get("title"),
                exclusion.get("metadata"),
            ],
        ):
            drop_count += 1
    return drop_count


def _is_discovery_limit_exclusion(exclusion: dict[str, Any]) -> bool:
    excluded_by = exclusion.get("excluded_by")
    if isinstance(excluded_by, (list, tuple, set)):
        for value in excluded_by:
            if str(value).strip().lower() == "discovery_limits":
                return True
    reason = str(exclusion.get("reason") or "").lower()
    return "duplicate" in reason and "capacity" in reason


def _requested_source_found(*, adapter: str, source_name: str, discovery: DiscoveryResult) -> bool:
    needle = source_name.strip().lower()
    if not needle:
        return False
    if adapter == "markets" and needle in {"market data", "market", "markets"}:
        return any(candidate.adapter == "markets" for candidate in discovery.candidates)
    for candidate in discovery.candidates:
        if candidate.adapter != adapter:
            continue
        if _requested_source_reference_matches(
            source_name,
            [
                candidate.payload.source_name,
                candidate.payload.original_url,
                candidate.payload.metadata,
            ],
        ):
            return True
    return False


def _resolve_lookback_hours(profile: TopicProfile, lookback_hours: int | None) -> int | None:
    if lookback_hours is not None:
        return _bounded_lookback_hours(lookback_hours)
    if profile.lookback_hours is not None:
        return _bounded_lookback_hours(profile.lookback_hours)
    if profile.recency_weighting == "all_available":
        return None  # No temporal constraint — cast widest net, skip age filtering
    if profile.recency_weighting == "last_year":
        return 8760
    if profile.recency_weighting == "recent":
        return 72
    return 24


def _resolve_candidate_limit(profile: TopicProfile, candidate_limit: int | None) -> int:
    saved_limit = None
    if isinstance(profile.content_limits, dict):
        saved_limit = profile.content_limits.get("total_items")
    if saved_limit is not None:
        try:
            return max(1, min(int(saved_limit), brief_settings.MAX_CANDIDATE_BUDGET))
        except (TypeError, ValueError):
            pass
    if candidate_limit is not None:
        return max(1, min(int(candidate_limit), brief_settings.MAX_CANDIDATE_BUDGET))
    return brief_settings.MAX_CANDIDATE_BUDGET


def _v2_budget_limit(
    profile: TopicProfile,
    key: str,
    default: int,
) -> int:
    limits = (
        profile.pipeline_limits
        if isinstance(profile.pipeline_limits, dict)
        else {}
    )
    try:
        value = int(limits.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(1, value)


def _v2_default_model_call_limit(profile: TopicProfile) -> int:
    """Derive the hard ceiling from the pipeline's configured maximum workload."""
    settings = get_settings()
    limits = brief_settings.pipeline_limits_for_profile(settings, profile)
    librarian_items = min(
        int(settings.librarian_model_max_items),
        int(limits["model_refinement_items"]),
        _EXPLORE_MODEL_REFINEMENT_LIMIT,
    )
    librarian_calls = (
        (librarian_items + _V2_LIBRARIAN_BATCH_SIZE - 1)
        // _V2_LIBRARIAN_BATCH_SIZE
    )
    source_audit_calls = (
        int(limits["source_audit_candidates"]) + 3
    ) // 4
    repair_calls = 2
    editorial_and_critic_calls = 4
    return max(
        1,
        librarian_calls
        + source_audit_calls
        + MAX_FOREIGN_TRANSLATIONS_PER_RUN
        + repair_calls
        + editorial_and_critic_calls,
    )


def _synchronize_query_budget(
    tracker: PipelineBudgetTracker,
    exploration_id: str,
) -> None:
    """Fold production adaptive query attempts into the aggregate V2 budget."""
    from backend.app.db.research import list_query_attempt_records

    measured = len(list_query_attempt_records(exploration_id))
    tracker.current_probe_rounds = max(
        tracker.current_probe_rounds,
        measured,
    )


async def broaden_queries_with_agent(
    profile: TopicProfile,
    *,
    starved_sources: list[str] | None = None,
) -> TopicProfile:
    """Uses LLM to broaden search queries by removing narrow qualifiers/terms.

    When `starved_sources` is provided (sources that returned no usable content),
    the broadened queries are also folded into each starved source's per-source
    queries (P3), so the retry's discovery for those lanes uses fresh angles even
    if the model only returned a flat broadened list.
    """
    settings = get_settings()
    try:
        resolution = model_routing.client_for_agent("refinement", settings=settings)
        client = resolution.client
        if client is None:
            logger.warning("No LLM client configured for refinement agent. Skipping query broadening.")
            return profile

        prompt_data = {
            "statement": profile.statement,
            "scope": profile.scope,
            "exclusions": list(profile.exclusions),
            "search_queries": list(profile.search_queries),
            "source_queries": {key: list(val) for key, val in profile.source_queries.items()},
            "direct_episode_queries": list(profile.direct_episode_queries),
            "related_episode_queries": list(profile.related_episode_queries),
            "negative_constraints": list(profile.negative_constraints),
            "priority_terms": list(profile.priority_terms),
            "must_have_terms": list(profile.must_have_terms),
            "must_have_aliases": {key: list(value) for key, value in (profile.must_have_aliases or {}).items()},
        }
        if starved_sources:
            # Tell the model which lanes came up empty so it can target them.
            prompt_data["starved_sources"] = list(starved_sources)

        system_prompt = load_prompt("query_broadening")
        prompt_str = json.dumps(prompt_data, ensure_ascii=False)

        logger.info("Running query broadening agent...")
        payload = await client.complete_json(
            system=system_prompt,
            prompt=prompt_str,
            max_tokens=1000,
        )

        broadened_search = payload.get("search_queries")
        broadened_source = payload.get("source_queries")
        broadened_podcast_fields = {
            "direct_episode_queries": payload.get("direct_episode_queries"),
            "related_episode_queries": payload.get("related_episode_queries"),
            "negative_constraints": payload.get("negative_constraints"),
            "priority_terms": payload.get("priority_terms"),
        }

        cleaned_search: list[str] = []
        if isinstance(broadened_search, list):
            cleaned_search = [str(q).strip() for q in broadened_search if str(q).strip()]
        if cleaned_search:
            from backend.agents.discovery.query_refiner import enforce_must_have_on_queries

            cleaned_search = enforce_must_have_on_queries(profile, cleaned_search)

        cleaned_source: dict[str, tuple[str, ...]] = {}
        if isinstance(broadened_source, dict):
            for key, val in broadened_source.items():
                if isinstance(val, list):
                    cleaned_val = [str(q).strip() for q in val if str(q).strip()]
                    if cleaned_val:
                        from backend.agents.discovery.query_refiner import enforce_must_have_on_queries

                        cleaned_val = enforce_must_have_on_queries(profile, cleaned_val)
                    if cleaned_val:
                        cleaned_source[key] = tuple(cleaned_val)

        # Per-source targeting (P3): ensure each starved lane gets the broadened
        # queries even when the model only returned a flat search list.
        if starved_sources and cleaned_search:
            for source in starved_sources:
                existing = list(cleaned_source.get(source) or profile.source_queries.get(source, ()))
                seen = {q.strip().lower() for q in existing}
                for query in cleaned_search:
                    key = query.strip().lower()
                    if key and key not in seen:
                        existing.append(query)
                        seen.add(key)
                if existing:
                    cleaned_source[source] = tuple(existing)

        updates: dict[str, Any] = {}
        if cleaned_search:
            updates["search_queries"] = tuple(cleaned_search)
        if cleaned_source:
            merged = {key: tuple(val) for key, val in profile.source_queries.items()}
            merged.update(cleaned_source)
            updates["source_queries"] = merged
        for field, raw_values in broadened_podcast_fields.items():
            if not isinstance(raw_values, list):
                continue
            existing_values = [str(q).strip() for q in getattr(profile, field, ()) if str(q).strip()]
            merged_values = list(existing_values)
            seen_values = {query.lower() for query in merged_values}
            limit = max(16, len(existing_values))
            for query in (str(q).strip() for q in raw_values if str(q).strip()):
                key = query.lower()
                if key and key not in seen_values:
                    merged_values.append(query)
                    seen_values.add(key)
                if len(merged_values) >= limit:
                    break
            if merged_values != existing_values:
                updates[field] = tuple(merged_values)

        if starved_sources and "podcasts" in starved_sources and cleaned_search and "related_episode_queries" not in updates:
            existing_related = list(profile.related_episode_queries)
            seen_related = {query.strip().lower() for query in existing_related}
            for query in cleaned_search:
                key = query.strip().lower()
                if key and key not in seen_related:
                    existing_related.append(query)
                    seen_related.add(key)
                if len(existing_related) >= 8:
                    break
            if existing_related:
                updates["related_episode_queries"] = tuple(existing_related)

        if updates:
            # Fold the tangential vocabulary these broadened queries introduce into
            # the profile's adjacent-term set so the low-yield relevance gate widens
            # its topic target to the SAME terms instead of lowering the bar.
            adjacent_queries: list[str] = list(cleaned_search)
            for values in cleaned_source.values():
                adjacent_queries.extend(values)
            for raw_values in broadened_podcast_fields.values():
                if isinstance(raw_values, list):
                    adjacent_queries.extend(str(q).strip() for q in raw_values if str(q).strip())
            adjacent_terms = derive_adjacent_terms(profile, adjacent_queries)
            if adjacent_terms != profile.adjacent_terms:
                updates["adjacent_terms"] = adjacent_terms
            logger.info("Broadened queries: %s", updates)
            return replace(profile, **updates)

    except Exception as exc:
        logger.exception("Failed to broaden queries: %s", exc)

    return profile


def _strengthen_profile_for_run(profile: TopicProfile) -> TopicProfile:
    """Repair older saved profiles with deterministic, source-agnostic facts from the statement."""
    detected = _exclusions_from_text(" ".join([profile.statement, profile.scope]))
    if not detected:
        return profile
    exclusions = tuple(_merge_terms(profile.exclusions, detected))
    if exclusions == profile.exclusions:
        return profile
    return replace(profile, exclusions=exclusions)


def _exclusions_from_text(text: str) -> list[str]:
    lowered = text.lower()
    exclusions: list[str] = []
    if "msn" in lowered:
        exclusions.append("MSN")
    if "yahoo" in lowered:
        exclusions.append("Yahoo News")
    if exclusions and re.search(r"\bnot\s+(?:like|from)\b", lowered):
        exclusions.append("syndicated aggregator reposts")
    return exclusions


def _merge_terms(existing: tuple[str, ...] | list[str], incoming: list[str] | tuple[str, ...], *, limit: int = 16) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *incoming]:
        value = str(item or "").strip()
        key = value.lower()
        if not value or key in seen:
            continue
        merged.append(value)
        seen.add(key)
        if len(merged) >= limit:
            break
    return merged


def _bounded_lookback_hours(value: int) -> int:
    try:
        hours = int(value)
    except (TypeError, ValueError):
        return 24
    return min(brief_settings.MAX_LOOKBACK_HOURS, max(1, hours))


def _adapter_label(adapter: str) -> str:
    labels = {
        "web_search": "Web Search",
        "foreign_media": "Foreign Media",
        "gmail": "Gmail",
        "podcasts": "Podcasts",
        "youtube": "YouTube",
        "collections": "Collections",
        "markets": "Markets",
    }
    return labels.get(adapter, adapter.replace("_", " ").title())


def _brief_search_strategy(
    profile: TopicProfile,
    source_selection: dict[str, bool],
    lookback_hours: int | None,
) -> dict[str, Any]:
    profile = _strengthen_profile_for_run(profile)
    selected_sources = selected_source_labels(source_selection)
    queries = _strategy_queries(profile)
    exclusions = [item for item in profile.exclusions[:3] if item]
    scope = _source_scope_label(lookback_hours)
    return {
        "summary": summarize_search_strategy(
            statement=profile.scope or profile.statement,
            sources=selected_sources,
            source_scope=scope,
            exclusions=exclusions,
            keywords=list(profile.keywords),
        ),
        "queries": queries,
        "strategy_axes": _strategy_axes(profile),
        "sources": selected_sources,
        "source_scope": scope,
        "exclusions": exclusions,
    }


def _strategy_axes(profile: TopicProfile) -> list[str]:
    combined = " ".join(
        [
            profile.scope or profile.statement,
            *profile.keywords,
            *profile.subtopics,
            *profile.search_queries,
            *[query for queries in profile.source_queries.values() for query in queries],
        ]
    ).lower()
    axes: list[str] = []
    if any(term in combined for term in ("frontier ai", "frontier lab", "openai", "anthropic", "model developer", "scaling law")):
        axes.append("Frontier lab demand signals")
    if any(term in combined for term in ("hbm", "dram", "nand", "memory")):
        axes.append("Memory and storage supply chain")
    if any(term in combined for term in ("capex", "capital expenditure", "spending")):
        axes.append("AI infrastructure spending and CapEx")
    return axes[:5]


def _strategy_queries(profile: TopicProfile) -> list[str]:
    queries: list[str] = []
    for query in profile.search_queries:
        if query and query not in queries:
            queries.append(query)
        if len(queries) >= 3:
            return queries
    for adapter_queries in profile.source_queries.values():
        for query in adapter_queries:
            if query and query not in queries:
                queries.append(query)
            if len(queries) >= 3:
                return queries
    if not queries and profile.keywords:
        queries.append(" ".join(profile.keywords[:8]))
    return queries[:3]


def _source_scope_label(lookback_hours: int | None) -> str:
    if lookback_hours is None:
        return "all available"
    try:
        hours = max(1, int(lookback_hours))
    except (TypeError, ValueError):
        hours = 24
    if hours % 24 == 0:
        days = hours // 24
        return "last 24 hours" if days == 1 else f"last {days} days"
    return "last hour" if hours == 1 else f"last {hours} hours"


def _elapsed_stage_seconds(started_at: float) -> float:
    return round(max(0.001, monotonic() - started_at), 3)


def _brief_title(profile: TopicProfile) -> str:
    scope = profile.scope or profile.statement or "Explore"
    return tight_brief_title(scope, keywords=profile.keywords)


def _selected_source_count(discovery: DiscoveryResult, source_selection: dict[str, bool]) -> int:
    discovered_names = {status.name for status in discovery.statuses}
    selected = [name for name, enabled in source_selection.items() if enabled and name in discovered_names]
    return len(selected)


def _merged_source_selection(
    profile: TopicProfile,
    source_selection: dict[str, bool] | None,
) -> dict[str, bool]:
    return {**profile.source_selection, **(source_selection or {})}


async def re_enrich_deterministic_articles(exploration_id: str) -> dict[str, Any] | None:
    import sqlite3
    exploration = database.get_exploration(exploration_id)
    if exploration is None or exploration.get("deleted_at"):
        return None

    # Load topic profile
    topic_id = str(exploration["topic_id"])
    topic = database.get_topic_profile(topic_id)
    if topic is None:
        return None
    profile = TopicProfile.from_dict(topic["profile"])

    # Load HTML brief
    html = read_brief_html(exploration_id)
    if html is None:
        return None

    # Extract all article URLs from the brief HTML
    urls = set(re.findall(r'href="(https?://[^"#\s]+)"', html))
    if not urls:
        return {"status": "success", "message": "No article URLs found in brief"}

    # Query articles from DB
    article_results = []
    settings = get_settings()

    # Get model client
    from backend.agents.librarian.enrichment import enrich_article_with_model
    temp_payload = NormalizedPayload(
        source_type="web_search",
        source_name="Web",
        original_url="http://example.com",
    )
    temp_result = ArticleFetchResult(
        payload=temp_payload,
        original_url="http://example.com",
        final_url="http://example.com",
        canonical_url="http://example.com",
        title="Temp",
        text="",
        excerpt="",
        domain="example.com",
        status="fetched",
        keywords=(),
    )
    brief_model = profile.models.get("brief")
    librarian_resolution = model_routing.client_for_agent(
        "librarian",
        settings=settings,
        items=[temp_result],
        model_override=brief_model,
    )
    librarian_client = librarian_resolution.client
    translation_client = model_routing.client_for_agent(
        "translation",
        settings=settings,
        items=[temp_result],
        model_override=brief_model,
    ).client
    model_name = _model_client_name(librarian_client, settings.librarian_model)

    re_enriched_count = 0

    with database.connect() as connection:
        connection.row_factory = sqlite3.Row
        for url in urls:
            row = connection.execute(
                "SELECT * FROM articles WHERE canonical_url = ? OR original_url = ?",
                (url, url)
            ).fetchone()
            if not row:
                continue

            # Hydrate ArticleFetchResult
            metadata = {}
            if row["metadata"]:
                try:
                    metadata = json.loads(row["metadata"])
                except Exception:
                    pass
            metadata["article_id"] = row["id"]

            payload = NormalizedPayload(
                source_type=row["content_type"] or "web_search",
                source_name=row["publisher"] or "Web",
                original_url=row["original_url"] or row["canonical_url"],
                published_at=row["published_at"],
                metadata=metadata,
            )
            result = ArticleFetchResult(
                payload=payload,
                original_url=row["original_url"] or row["canonical_url"],
                final_url=row["canonical_url"],
                canonical_url=row["canonical_url"],
                title=row["title"],
                text=row["cleaned_text"] or "",
                excerpt=row["summary"] or "",
                domain=row["domain"],
                status=row["fetch_status"] or "fetched",
                keywords=tuple(json.loads(row["keywords"]) if row["keywords"] else []),
                content_type=row["content_type"] or "article",
            )

            # Check if this article has a model cache entry
            cache_row = connection.execute(
                "SELECT * FROM model_enrichment_cache WHERE canonical_url = ? AND model_name = ?",
                (result.canonical_url, model_name)
            ).fetchone()

            # If no cache entry exists, it means it fell back to deterministic summarization
            # Rerun model enrichment
            if not cache_row and librarian_client is not None and result.text:
                try:
                    enriched = await enrich_article_with_model(
                        result,
                        model_client=librarian_client,
                        translation_client=translation_client,
                    )
                    if enriched.enrichment_source in {"model", "model_fallback"}:
                        # Update article summary/keywords in DB
                        connection.execute(
                            """
                            UPDATE articles
                            SET summary = ?, keywords = ?, content_type = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                enriched.editor_summary or enriched.excerpt,
                                json.dumps(list(enriched.keywords)),
                                enriched.content_type,
                                database.utc_now(),
                                row["id"]
                            )
                        )
                        # Cache the model enrichment
                        database.cache_model_enrichments(
                            [enriched],
                            model_name=model_name
                        )
                        result = enriched
                        re_enriched_count += 1
                except Exception as exc:
                    logger.warning("Failed to re-enrich %s: %s", url, exc)

            article_results.append(result)

    # Re-render HTML brief if any articles were enriched
    if re_enriched_count > 0:
        payloads = [result.payload for result in article_results]
        lookback_hours = _resolve_lookback_hours(profile, exploration.get("source_selection").get("lookback_hours") if (exploration.get("source_selection") and isinstance(exploration.get("source_selection"), dict)) else None)
        configured_source_count = len(exploration.get("source_selection") or {})
        # Generate stats and render
        snapshot = database.ingested_snapshot(payloads, configured_source_count, article_results)
        newsletter_source_notes = _newsletter_source_notes_for_brief(payloads, article_results)

        # Build stats (use a dummy start time or exploration started_at)
        try:
            started_dt = datetime.fromisoformat(exploration["started_at"])
            duration = (datetime.now(UTC) - started_dt).total_seconds()
        except Exception:
            duration = 10.0

        digest_stats = database.build_digest_stats(
            configured_source_count=configured_source_count,
            newsletter_count=len(newsletter_source_notes),
            link_count=sum(1 for payload in payloads if payload.source_type == "gmail_link"),
            podcast_episode_count=sum(1 for payload in payloads if payload.source_type == "podcast_episode"),
            article_results=article_results,
            duration_seconds=duration,
            inference_run_id=exploration_id,
            stage_seconds={"re_enrich": 1.0},
        )
        if exploration.get("source_selection"):
            digest_stats["search_strategy"] = _brief_search_strategy(profile, exploration.get("source_selection"), lookback_hours)

        html = database.render_ingested_issue(
            title=_brief_title(profile),
            snapshot=snapshot,
            payloads=payloads,
            article_results=article_results,
            lookback_hours=lookback_hours,
            generated_at=database.utc_now(),
            issue_id=exploration_id,
            digest_stats=digest_stats,
            newsletter_payloads=newsletter_source_notes,
            source_selection=exploration.get("source_selection") if isinstance(exploration.get("source_selection"), dict) else None,
            enable_strategy_feedback=(
                int(exploration.get("research_version") or 1) == 2
            ),
        )
        _write_exploration_brief(exploration_id, html)

        # Update progress snapshot / stats in DB
        progress = dict(exploration["progress"] or {})
        progress["brief"] = {
            "title": _brief_title(profile),
            "html_path": f"/api/explore/explorations/{exploration_id}/brief/html",
            "snapshot": snapshot,
            "stats": digest_stats,
            "candidate_count": len(payloads),
        }
        database.update_exploration_progress(exploration_id, progress=progress)

    return database.get_exploration(exploration_id)
