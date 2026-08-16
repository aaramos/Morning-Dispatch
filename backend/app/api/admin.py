from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.agents.digestor.gmail import required_scopes
from backend.agents.digestor.podcast import discover_podcasts
from backend.app.core.config import Settings, ensure_runtime_dirs, get_settings, reset_settings_cache
from backend.app.db import database
from backend.app.db.explorations import (
    get_exploration,
    list_exploration_events,
    list_explorations_page,
)
from backend.app.db.research import get_brief_evaluation
from backend.app.services import (
    email_delivery,
    brief_settings,
    gmail_allowlist,
    mcp_status,
    model_catalog,
    model_jobs,
    model_routing,
    scheduler,
    secret_health,
    verification,
)

logger = logging.getLogger(__name__)

TAILSCALE_NETWORKS = (
    ip_network("100.64.0.0/10"),
    ip_network("fd7a:115c:a1e0::/48"),
)


class ClientSecretPayload(BaseModel):
    client_secret_json: str = Field(min_length=20)


class OAuthCompletePayload(BaseModel):
    callback_url: str = Field(min_length=20)


class ModelJobPayload(BaseModel):
    model_name: str = Field(min_length=1, max_length=180)
    limit_count: int = Field(default=100, ge=1, le=1000)
    include_cached: bool = False


class ModelSelectionPayload(BaseModel):
    provider: str = Field(default="local", max_length=40)
    model_name: str = Field(min_length=1, max_length=180)


class ModelRoutePayload(BaseModel):
    provider: str = Field(default="local", max_length=40)
    model: str | None = Field(default=None, max_length=180)
    allow_private_cloud: bool = False


class ModelRoutesPayload(BaseModel):
    routes: dict[str, ModelRoutePayload] = Field(default_factory=dict)


class ModelApiKeyPayload(BaseModel):
    api_key: str = Field(min_length=1, max_length=1000)


class DeliverySettingsPayload(BaseModel):
    recipient_email: str = Field(default="", max_length=254)
    enabled: bool = False


class BriefDefaultsPayload(BaseModel):
    lookback_hours: int | None = Field(default=168, ge=1, le=brief_settings.MAX_LOOKBACK_HOURS)
    content_limits: dict[str, Any] = Field(default_factory=dict)
    youtube_presets: dict[str, int] = Field(default_factory=dict)
    podcast_presets: dict[str, int] = Field(default_factory=dict)
    gmail_presets: dict[str, int] = Field(default_factory=dict)


class PipelineLimitsPayload(BaseModel):
    article_fetches: int = Field(default=brief_settings.MAX_ARTICLE_FETCHES, ge=1, le=brief_settings.MAX_ARTICLE_FETCHES)
    article_fetch_concurrency: int = Field(default=brief_settings.DEFAULT_PIPELINE_LIMITS["article_fetch_concurrency"], ge=1, le=brief_settings.MAX_ARTICLE_FETCH_CONCURRENCY)
    model_refinement_items: int = Field(default=brief_settings.MODEL_REFINEMENT_LIMIT, ge=0, le=brief_settings.MODEL_REFINEMENT_LIMIT)
    date_adjudication_candidates: int = Field(default=brief_settings.DATE_ADJUDICATION_CANDIDATES, ge=1, le=brief_settings.DATE_ADJUDICATION_CANDIDATES)
    source_audit_candidates: int = Field(default=brief_settings.MAX_AUDIT_CANDIDATES, ge=1, le=brief_settings.MAX_AUDIT_CANDIDATES)
    editorial_candidates: int = Field(default=brief_settings.MAX_EDITORIAL_CANDIDATES, ge=1, le=brief_settings.MAX_EDITORIAL_CANDIDATES)
    critic_articles: int = Field(default=brief_settings.MAX_CRITIC_ARTICLES, ge=1, le=brief_settings.MAX_CRITIC_ARTICLES)
    critic_newsletter_records: int = Field(default=brief_settings.MAX_NEWSLETTER_RECORDS, ge=0, le=brief_settings.MAX_NEWSLETTER_RECORDS)


class PodcastSourcePayload(BaseModel):
    type: str = Field(default="podcast_rss")
    title: str | None = Field(default=None, max_length=180)
    feed_url: str | None = Field(default=None, max_length=1200)
    site_url: str | None = Field(default=None, max_length=1200)
    author: str | None = Field(default=None, max_length=180)
    query: str | None = Field(default=None, max_length=220)
    aggregator: str | None = Field(default=None, max_length=80)
    transcription: str = Field(default="auto", max_length=40)


class PodcastCredentialsPayload(BaseModel):
    api_key: str = Field(min_length=1, max_length=1000)
    api_secret: str = Field(min_length=1, max_length=1000)


class FredCredentialsPayload(BaseModel):
    api_key: str = Field(min_length=1, max_length=1000)


class GmailSenderPayload(BaseModel):
    sender: str = Field(min_length=3, max_length=254)
    sender_name: str | None = Field(default=None, max_length=120)


def require_admin_network(request: Request) -> None:
    host = request.client.host if request.client else ""
    try:
        client_ip = ip_address(host)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Admin API requires loopback or Tailscale access") from exc

    if client_ip.is_loopback or any(client_ip in network for network in TAILSCALE_NETWORKS):
        return
    raise HTTPException(status_code=403, detail="Admin API requires loopback or Tailscale access")


router = APIRouter(prefix="/api/admin", dependencies=[Depends(require_admin_network)])

_ADMIN_LIBRARY_MAX_BYTES = 150 * 1024
_ADMIN_DETAIL_MAX_BYTES = 128 * 1024
_TOPIC_PROFILE_SUMMARY_KEYS = {
    "name",
    "statement",
    "scope",
    "source_selection",
    "lookback_hours",
    "recency_weighting",
    "content_limits",
    "pipeline_limits",
    "schedule_config",
    "delivery_config",
    "status",
    "scheduled_research_version",
}


@router.get("/gmail/status")
def gmail_status(request: Request) -> dict[str, Any]:
    settings = _settings()
    redirect_uri = _callback_url(request, settings)
    redirect_warning = _redirect_warning(redirect_uri)
    health = email_delivery.gmail_credentials_health(settings)
    token_scopes = email_delivery.gmail_token_scopes(settings)
    scopes = required_scopes(hosted_mcp_enabled=settings.gmail_remote_mcp_enabled)
    missing_scopes = sorted(set(scopes) - token_scopes) if settings.gmail_credentials_path.exists() else []
    cloud_scope = "https://www.googleapis.com/auth/cloud-platform"
    requires_reconnect = bool(missing_scopes) or bool(health.get("requires_reconnect"))
    return {
        "configured": bool(health.get("configured")),
        "connected": bool(health.get("valid")),
        "client_secret_path": str(settings.gmail_client_secret_path),
        "credentials_path": str(settings.gmail_credentials_path),
        "scopes": scopes,
        "token_scopes": sorted(token_scopes),
        "missing_scopes": missing_scopes,
        "requires_reconnect": requires_reconnect,
        "reason": health.get("reason"),
        "hosted_gmail_mcp_enabled": settings.gmail_remote_mcp_enabled,
        "hosted_gmail_mcp_ready": bool(
            settings.gmail_remote_mcp_enabled
            and settings.google_cloud_project_id
            and cloud_scope in token_scopes
        ),
        "google_cloud_project_id": settings.google_cloud_project_id,
        "redirect_uri": redirect_uri,
        "oauth_redirect_ready": redirect_warning is None,
        "redirect_warning": redirect_warning,
        "network": "loopback-or-tailscale",
    }


@router.get("/brief-settings")
def brief_settings_status() -> dict[str, Any]:
    return brief_settings.brief_settings_status(_settings())


@router.put("/brief-settings/defaults")
def update_brief_defaults(payload: BriefDefaultsPayload) -> dict[str, Any]:
    return brief_settings.save_brief_defaults(_settings(), payload.model_dump())


@router.put("/brief-settings/pipeline-limits")
def update_pipeline_limits(payload: PipelineLimitsPayload) -> dict[str, Any]:
    return brief_settings.save_pipeline_limits(_settings(), payload.model_dump())


@router.get("/status")
async def admin_status(request: Request) -> dict[str, Any]:
    settings = _settings()
    catalog = await model_catalog.catalog_status(settings)
    mcp = await mcp_status.status(settings)
    gmail = gmail_status(request)
    scheduler_status = scheduler.status()
    secret_status = secret_health.status(settings)
    digests = [scheduler.decorate_digest_overview(overview) for overview in database.list_digest_overviews()]
    delivery_status = _delivery_status(request, settings, digests)
    podcast_status = _podcast_status(settings, digests)
    model_cache = database.model_cache_summary()
    inference_metrics = database.inference_metrics_summary()
    podcast_metrics = database.podcast_metrics_summary()
    agent_decisions = database.agent_decisions_summary()
    fetch_failures = database.fetch_failure_breakdown(limit=5)
    brief_review = database.brief_review(limit=8)
    digest_stats = database.latest_digest_stats()
    return {
        "system": {
            "environment": settings.environment,
            "research_version": settings.research_version,
            "supported_research_versions": [1, 2],
            "per_request_research_version": True,
            "database_path": str(settings.database_path),
            "data_dir": str(settings.data_dir),
            "secrets_dir": str(settings.secrets_dir),
            "public_base_url": settings.public_base_url,
            "release": _release_info(),
        },
        "delivery": delivery_status,
        "podcasts": podcast_status,
        "health": _admin_health(
            gmail=gmail,
            model={
                "enabled": settings.librarian_use_model,
                "model": settings.librarian_model,
                "local_model": settings.librarian_model,
                "api_key_configured": bool(settings.model_api_key),
                "catalog": catalog,
            },
            mcp=mcp,
            scheduler_status=scheduler_status,
            digests=digests,
            inference_metrics=inference_metrics,
            delivery=delivery_status,
            secret_status=secret_status,
        ),
        "secret_health": secret_status,
        "gmail": gmail,
        "model": {
            "enabled": settings.librarian_use_model,
            "model": settings.librarian_model,
            "local_model": settings.librarian_model,
            "base_url": settings.model_base_url,
            "api_key_configured": bool(settings.model_api_key),
            "max_items": settings.librarian_model_max_items,
            "selection_source": model_catalog.selected_model_source(settings),
            "selection_sources": {
                "local": model_catalog.selected_model_source(settings, provider="local"),
                "ollama": model_catalog.selected_model_source(settings, provider="ollama"),
            },
            "settings_path": str(settings.model_settings_path),
            "catalog": catalog,
            "routing": model_routing.routes_status(settings),
        },
        "mcp": mcp,
        "scheduler": scheduler_status,
        "digests": digests,
        "model_cache": model_cache,
        "inference_metrics": inference_metrics,
        "podcast_metrics": podcast_metrics,
        "agent_decisions": agent_decisions,
        "fetch_failures": fetch_failures,
        "brief_review": brief_review,
        "digest_stats": digest_stats,
        "model_jobs": database.list_model_enrichment_jobs(limit=8),
    }


@router.get("/v2-shadow-runs")
def v2_shadow_runs(
    topic_id: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Read-only sanitized qualification history; shadow artifacts are not served."""
    return {
        "summary": database.shadow_research_summary(),
        "runs": database.list_shadow_research_runs(
            topic_id=topic_id,
            limit=max(1, min(limit, 200)),
        ),
    }


def _topic_library_summary(topic: dict[str, Any]) -> dict[str, Any]:
    profile = topic.get("profile") if isinstance(topic.get("profile"), dict) else {}
    summarized_profile = {
        key: profile[key]
        for key in _TOPIC_PROFILE_SUMMARY_KEYS
        if key in profile
    }
    summarized_profile.setdefault("statement", topic.get("statement"))
    return {
        "topic_id": topic.get("topic_id"),
        "statement": topic.get("statement"),
        "schedule": topic.get("schedule"),
        "scheduled_research_version": int(
            topic.get("scheduled_research_version") or 1
        ),
        "created_at": topic.get("created_at"),
        "updated_at": topic.get("updated_at"),
        "profile": summarized_profile,
    }


def _filter_topic_page(
    topics: list[dict[str, Any]],
    *,
    search: str,
    page: int,
    page_size: int,
) -> tuple[list[dict[str, Any]], int]:
    needle = search.strip().casefold()
    filtered = [
        topic
        for topic in topics
        if not needle
        or needle in str(topic.get("topic_id") or "").casefold()
        or needle in str(topic.get("statement") or "").casefold()
        or needle in str(topic.get("profile", {}).get("name") or "").casefold()
    ]
    start = (page - 1) * page_size
    return filtered[start : start + page_size], len(filtered)


def _scheduled_topic_summary(topic: dict[str, Any]) -> dict[str, Any]:
    summary = _topic_library_summary(topic)
    latest = database.get_latest_exploration(
        topic_id=str(topic["topic_id"]),
        mode="scheduled",
    )
    if latest is not None:
        latest["progress"] = database._summarize_exploration_progress(
            dict(latest.get("progress") or {})
        )
    summary["latest_exploration"] = latest
    summary["next_run_at"] = scheduler.next_topic_profile_run_at(
        topic,
        latest,
    ).isoformat(timespec="seconds")
    return summary


def _payload_bytes(payload: dict[str, Any]) -> int:
    return len(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _compact_exploration_summary(exploration: dict[str, Any]) -> dict[str, Any]:
    compact = dict(exploration)
    progress = dict(compact.get("progress") or {})
    for key in (
        "requested_source_issues",
        "source_audit_issues",
        "source_filter_notes",
    ):
        value = progress.get(key)
        if isinstance(value, list):
            progress[key] = value[:10]
    sources = progress.get("sources")
    if isinstance(sources, dict):
        progress["sources"] = dict(list(sources.items())[:25])
    compact["progress"] = progress
    return compact


def _active_exploration_summary(
    exploration: dict[str, Any],
    *,
    queue_position: int | None,
    now: datetime,
) -> dict[str, Any]:
    """Return the bounded, reader-facing state needed by the activity panel."""
    full = database.get_exploration(str(exploration["exploration_id"])) or exploration
    compact = _compact_exploration_summary(exploration)
    progress = dict(compact.get("progress") or {})
    full_progress = dict(full.get("progress") or {})
    raw_events = full_progress.get("decision_events", [])
    events = [dict(item) for item in raw_events if isinstance(item, dict)]
    latest_event = events[-1] if events else None
    pipeline = progress.get("pipeline")
    current_stage = None
    if isinstance(pipeline, dict):
        current_stage = next(
            (str(stage) for stage, state in pipeline.items() if state == "running"),
            None,
        )

    started_at = str(compact.get("started_at") or "")
    elapsed_seconds = 0
    if started_at:
        try:
            started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            elapsed_seconds = max(0, int((now - started.astimezone(UTC)).total_seconds()))
        except ValueError:
            elapsed_seconds = 0

    topic = database.get_topic_profile(str(compact.get("topic_id") or ""))
    display_name = str((topic or {}).get("statement") or "").strip()
    if not display_name and isinstance((topic or {}).get("profile"), dict):
        display_name = str(topic["profile"].get("name") or "").strip()

    compact["progress"] = progress
    compact["display_name"] = display_name or str(compact.get("topic_id") or "Exploration")
    compact["queue_position"] = queue_position
    compact["current_stage"] = current_stage
    compact["elapsed_seconds"] = elapsed_seconds
    compact["heartbeat_at"] = (
        str((latest_event or {}).get("timestamp") or "")
        or started_at
    )
    compact["latest_event"] = latest_event
    return compact


def _enforce_library_payload_bound(payload: dict[str, Any]) -> dict[str, Any]:
    meta = payload["meta"]
    meta["payload_limit_bytes"] = _ADMIN_LIBRARY_MAX_BYTES
    meta["truncated_for_payload"] = False
    meta["payload_bytes"] = 0
    while _payload_bytes(payload) >= _ADMIN_LIBRARY_MAX_BYTES:
        removable = max(
            (
                ("explorations", len(payload["explorations"])),
                ("deleted_explorations", len(payload["deleted_explorations"])),
                ("topics", len(payload["topics"])),
                ("digests", len(payload["digests"])),
                ("legacy_digests", len(payload["legacy_digests"])),
            ),
            key=lambda item: item[1],
        )
        if removable[1] <= 0:
            break
        payload[removable[0]].pop()
        meta["truncated_for_payload"] = True
    meta["payload_bytes"] = _payload_bytes(payload)
    meta["payload_bytes"] = _payload_bytes(payload)
    return payload


@router.get("/library")
def admin_library(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    search: str = Query(default="", max_length=200),
    status: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        database.purge_expired_deleted_explorations()
    except Exception:
        logger.exception("Retention purge failed while loading Admin library")
    try:
        explorations, exploration_total = list_explorations_page(
            page=page,
            page_size=page_size,
            search=search,
            status=status,
        )
        deleted, deleted_total = list_explorations_page(
            page=page,
            page_size=min(page_size, 25),
            search=search,
            only_deleted=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    topics, topic_total = _filter_topic_page(
        database.list_topic_profiles(),
        search=search,
        page=page,
        page_size=page_size,
    )
    scheduled_topics, digest_total = _filter_topic_page(
        database.list_scheduled_topic_profiles(include_paused=True),
        search=search,
        page=page,
        page_size=page_size,
    )
    legacy = database.list_digests(include_archived=True)
    needle = search.strip().casefold()
    if needle:
        legacy = [
            digest
            for digest in legacy
            if needle in str(digest.get("name") or "").casefold()
            or needle in str(digest.get("interest") or "").casefold()
        ]
    legacy_total = len(legacy)
    start = (page - 1) * page_size
    payload = {
        "explorations": [_compact_exploration_summary(item) for item in explorations],
        "deleted_explorations": [
            _compact_exploration_summary(item) for item in deleted
        ],
        "topics": [_topic_library_summary(topic) for topic in topics],
        "digests": [_scheduled_topic_summary(topic) for topic in scheduled_topics],
        "legacy_digests": legacy[start : start + page_size],
        "meta": {
            "page": page,
            "page_size": page_size,
            "search": search,
            "status": status,
            "totals": {
                "explorations": exploration_total,
                "deleted_explorations": deleted_total,
                "topics": topic_total,
                "digests": digest_total,
                "legacy_digests": legacy_total,
            },
            "has_more": any(
                total > page * page_size
                for total in (
                    exploration_total,
                    topic_total,
                    digest_total,
                    legacy_total,
                )
            ),
            "detail_path_template": (
                "/api/admin/library/explorations/{exploration_id}"
            ),
        },
    }
    return _enforce_library_payload_bound(payload)


@router.get("/library/activity")
def admin_library_activity() -> dict[str, Any]:
    queued, queued_total = list_explorations_page(
        page=1,
        page_size=100,
        status="queued",
    )
    running, running_total = list_explorations_page(
        page=1,
        page_size=100,
        status="running",
    )
    now = datetime.now(UTC)
    queued = sorted(queued, key=lambda item: str(item.get("started_at") or ""))
    running = sorted(running, key=lambda item: str(item.get("started_at") or ""))
    items = [
        *[
            _active_exploration_summary(
                item,
                queue_position=None,
                now=now,
            )
            for item in running
        ],
        *[
            _active_exploration_summary(
                item,
                queue_position=position,
                now=now,
            )
            for position, item in enumerate(queued, start=1)
        ],
    ]
    recent_cutoff = now - timedelta(minutes=15)
    recent_terminal: list[dict[str, Any]] = []
    for terminal_status in ("failed", "complete"):
        terminal_items, _ = list_explorations_page(
            page=1,
            page_size=25,
            status=terminal_status,
        )
        for item in terminal_items:
            finished_at = str(item.get("finished_at") or "")
            if not finished_at:
                continue
            try:
                finished = datetime.fromisoformat(
                    finished_at.replace("Z", "+00:00")
                ).astimezone(UTC)
            except ValueError:
                continue
            if finished < recent_cutoff:
                continue
            recent_terminal.append(
                _active_exploration_summary(
                    item,
                    queue_position=None,
                    now=now,
                )
            )
    recent_terminal.sort(
        key=lambda item: str(item.get("finished_at") or ""),
        reverse=True,
    )
    recent_terminal = recent_terminal[:10]
    active_count = queued_total + running_total
    payload = {
        "items": items,
        "recent_items": recent_terminal,
        "meta": {
            "active_count": active_count,
            "returned": len(items),
            "recent_count": len(recent_terminal),
            "truncated": False,
            "poll_after_ms": 2_200,
            "payload_bytes": 0,
            "server_time": now.isoformat(timespec="seconds"),
        },
    }
    while _payload_bytes(payload) >= 64 * 1024 and (
        payload["recent_items"] or payload["items"]
    ):
        target = "recent_items" if payload["recent_items"] else "items"
        payload[target].pop()
        payload["meta"]["returned"] = len(payload["items"])
        payload["meta"]["recent_count"] = len(payload["recent_items"])
        payload["meta"]["truncated"] = True
    payload["meta"]["payload_bytes"] = _payload_bytes(payload)
    return payload


def _bounded_detail_payload(payload: dict[str, Any]) -> dict[str, Any]:
    payload["meta"]["payload_bytes"] = 0
    if _payload_bytes(payload) < _ADMIN_DETAIL_MAX_BYTES:
        payload["meta"]["payload_bytes"] = _payload_bytes(payload)
        return payload
    exploration = payload["exploration"]
    progress = dict(exploration.get("progress") or {})
    progress.pop("_intermediates", None)
    brief = progress.get("brief")
    if isinstance(brief, dict):
        brief.pop("snapshot", None)
    exploration["progress"] = progress
    payload["meta"]["truncated"] = True
    if _payload_bytes(payload) >= _ADMIN_DETAIL_MAX_BYTES:
        exploration["progress"] = database._summarize_exploration_progress(progress)
    if _payload_bytes(payload) >= _ADMIN_DETAIL_MAX_BYTES:
        payload["topic"] = (
            _topic_library_summary(payload["topic"])
            if isinstance(payload.get("topic"), dict)
            else None
        )
    while (
        _payload_bytes(payload) >= _ADMIN_DETAIL_MAX_BYTES
        and payload.get("events")
    ):
        payload["events"].pop(0)
    payload["meta"]["payload_bytes"] = _payload_bytes(payload)
    payload["meta"]["payload_bytes"] = _payload_bytes(payload)
    return payload


@router.get("/library/explorations/{exploration_id}")
def admin_library_detail(exploration_id: str) -> dict[str, Any]:
    exploration = get_exploration(exploration_id)
    if (
        exploration is None
        or str(exploration.get("execution_kind") or "production") != "production"
    ):
        raise HTTPException(status_code=404, detail="Exploration not found")
    topic = database.get_topic_profile(str(exploration["topic_id"]))
    evaluation = get_brief_evaluation(exploration_id)
    payload = {
        "exploration": exploration,
        "topic": topic,
        "events": list_exploration_events(exploration_id, limit=100),
        "evaluation": (
            {
                "evaluation_id": evaluation.evaluation_id,
                "objective_coverage": evaluation.objective_coverage,
                "evidence_quality": evaluation.evidence_quality,
                "source_diversity": evaluation.source_diversity,
                "duplication_score": evaluation.duplication_score,
                "user_rating": evaluation.user_rating,
                "feedback_reason": evaluation.feedback_reason,
                "evaluated_at": evaluation.evaluated_at,
            }
            if evaluation
            else None
        ),
        "meta": {
            "payload_limit_bytes": _ADMIN_DETAIL_MAX_BYTES,
            "truncated": False,
        },
    }
    return _bounded_detail_payload(payload)


@lru_cache(maxsize=1)
def _release_info() -> dict[str, str | None]:
    repo_root = Path(__file__).resolve().parents[3]
    env_timestamp = os.environ.get("MORNING_DISPATCH_RELEASE_TIMESTAMP", "").strip()
    env_revision = os.environ.get("MORNING_DISPATCH_RELEASE_REVISION", "").strip()
    timestamp = env_timestamp
    revision = env_revision
    if not timestamp:
        timestamp = _git_value(repo_root, ["log", "-1", "--format=%cI"])
    if not revision:
        revision = _git_value(repo_root, ["rev-parse", "--short", "HEAD"])
    if env_timestamp and env_revision:
        source = "environment"
    elif env_timestamp or env_revision:
        source = "mixed"
    else:
        source = "git"
    return {
        "timestamp": timestamp or None,
        "revision": revision or None,
        "source": source,
    }


def capture_release_identity() -> dict[str, str | None]:
    """Freeze release identity when the application process is created."""
    return dict(_release_info())


def _git_value(repo_root: Path, args: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return ""
    return result.stdout.strip()


@router.get("/secrets/status")
def secrets_status() -> dict[str, Any]:
    return secret_health.status(_settings())


def _admin_health(
    *,
    gmail: dict[str, Any],
    model: dict[str, Any],
    mcp: dict[str, Any],
    scheduler_status: dict[str, Any],
    digests: list[dict[str, Any]],
    inference_metrics: dict[str, Any],
    delivery: dict[str, Any],
    secret_status: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, str]] = []

    def add(name: str, status: str, message: str) -> None:
        checks.append({"name": name, "status": status, "message": message})

    if not gmail.get("configured") or not gmail.get("connected"):
        add("Gmail", "problem", "Gmail login is not complete.")
    elif gmail.get("requires_reconnect"):
        add("Gmail", "warning", "Gmail needs a reconnect to grant the required permissions.")
    else:
        add("Gmail", "ok", "Connected and ready to read newsletters.")

    model_catalog = model.get("catalog") if isinstance(model.get("catalog"), dict) else {}
    model_ready = bool(model.get("enabled") and model.get("api_key_configured") and model_catalog.get("available"))
    add(
        "Local model",
        "ok" if model_ready else "problem",
        f"Using {model.get('model')}."
        if model_ready
        else "The local model is not fully available for AI enrichment.",
    )

    scheduler_ready = bool(scheduler_status.get("enabled") and scheduler_status.get("running"))
    add(
        "Scheduler",
        "ok" if scheduler_ready else "warning",
        "Morning run is scheduled."
        if scheduler_ready
        else "Scheduler is not running; manual runs still work.",
    )

    latest_digest = digests[0] if digests else {}
    latest_status = latest_digest.get("latest_run_status")
    latest_failures = int(latest_digest.get("latest_failed_count") or 0)
    latest_fallbacks = int(latest_digest.get("latest_fallback_count") or 0)
    if not latest_digest:
        add("Latest run", "warning", "No digest has run yet.")
    elif latest_status != "completed":
        add("Latest run", "problem", "The latest digest did not complete.")
    elif latest_failures or latest_fallbacks:
        add(
            "Latest run",
            "warning",
            f"Completed with {latest_failures} fetch failure(s) and {latest_fallbacks} fallback item(s).",
        )
    else:
        add("Latest run", "ok", "Latest digest completed cleanly.")

    recent_capacity_errors = sum(
        1 for row in inference_metrics.get("recent", []) if row.get("status") == "model_capacity"
    )
    if recent_capacity_errors:
        add(
            "Model capacity",
            "problem",
            f"Recent oMLX capacity errors: {recent_capacity_errors}. Reduce model size or cache pressure before sleeping.",
        )
    else:
        add("Model capacity", "ok", "No recent model-capacity errors recorded.")

    email_status = delivery.get("email") if isinstance(delivery.get("email"), dict) else {}
    if email_status.get("enabled") and email_status.get("gmail_send_ready"):
        add("Email delivery", "ok", "Morning digest email delivery is enabled.")
    elif email_status.get("enabled"):
        add("Email delivery", "warning", "Reconnect Gmail to grant send permission before email delivery works.")
    else:
        add("Email delivery", "warning", "Digest email delivery is not enabled yet.")

    secret_summary = secret_status.get("summary") if isinstance(secret_status.get("summary"), dict) else {}
    secret_warnings = int(secret_summary.get("warning_count") or 0)
    add(
        "Secrets",
        "ok" if secret_warnings == 0 else "warning",
        "Secrets are stored with owner-only app permissions."
        if secret_warnings == 0
        else f"Secret storage has {secret_warnings} item(s) to review.",
    )

    problem_count = sum(1 for check in checks if check["status"] == "problem")
    warning_count = sum(1 for check in checks if check["status"] == "warning")
    safe_for_overnight = problem_count == 0
    return {
        "status": "ready" if safe_for_overnight else "needs_attention",
        "safe_for_overnight": safe_for_overnight,
        "headline": "Ready for overnight run" if safe_for_overnight else "Needs attention before overnight run",
        "problem_count": problem_count,
        "warning_count": warning_count,
        "checks": checks,
    }


@router.get("/model/catalog")
async def get_model_catalog() -> dict[str, Any]:
    return await model_catalog.catalog_status(_settings())


@router.post("/model/selection")
async def select_model(payload: ModelSelectionPayload) -> dict[str, Any]:
    settings = _settings()
    selected_model = payload.model_name.strip()
    provider = (payload.provider or "local").strip().lower()
    if provider not in ("local", "ollama"):
        raise HTTPException(status_code=400, detail="Unknown model provider")
    try:
        if provider == "ollama":
            models = await model_catalog.fetch_ollama_models(settings)
        else:
            models = await model_catalog.fetch_available_models(settings)
    except model_catalog.ModelCatalogError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    model_ids = {str(model["id"]) for model in models}
    if selected_model not in model_ids:
        label = "Ollama Cloud" if provider == "ollama" else "the local server"
        raise HTTPException(status_code=400, detail=f"Select a model currently available on {label}")

    model_catalog.save_selected_model(settings, selected_model, provider=provider)
    reset_settings_cache()
    updated_settings = _settings()
    return {
        "provider": provider,
        "model": selected_model,
        "models": {
            "local": updated_settings.librarian_model,
            "ollama": updated_settings.ollama_default_model,
        },
        "selection_source": model_catalog.selected_model_source(updated_settings, provider=provider),
        "catalog": await model_catalog.catalog_status(updated_settings),
    }


@router.post("/model/defaults/restore")
async def restore_default_models() -> dict[str, Any]:
    settings = _settings()
    model_catalog.restore_default_models(settings)
    reset_settings_cache()
    updated_settings = _settings()
    return {
        "models": {"local": updated_settings.librarian_model},
        "catalog": await model_catalog.catalog_status(updated_settings),
    }


@router.post("/model/routes")
def save_model_routes(payload: ModelRoutesPayload) -> dict[str, Any]:
    routes_payload = {agent: route.model_dump() for agent, route in payload.routes.items()}
    model_routing.save_routes(_settings(), routes_payload)
    # save_routes computed its status against the pre-write cached Settings;
    # rebuild so the response reflects the routes that were just saved.
    reset_settings_cache()
    return model_routing.routes_status(_settings())


@router.post("/model/api-key")
def save_model_api_key(payload: ModelApiKeyPayload) -> dict[str, Any]:
    try:
        model_routing.save_model_api_key(_settings(), payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    reset_settings_cache()
    return model_routing.routes_status(_settings())


@router.delete("/model/api-key")
def delete_model_api_key() -> dict[str, Any]:
    model_routing.clear_model_api_key(_settings())
    reset_settings_cache()
    return model_routing.routes_status(_settings())


@router.post("/model/ollama/api-key")
def save_ollama_api_key(payload: ModelApiKeyPayload) -> dict[str, Any]:
    try:
        model_routing.save_ollama_api_key(_settings(), payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    reset_settings_cache()
    return model_routing.routes_status(_settings())


@router.delete("/model/ollama/api-key")
def delete_ollama_api_key() -> dict[str, Any]:
    model_routing.clear_ollama_api_key(_settings())
    reset_settings_cache()
    return model_routing.routes_status(_settings())


@router.get("/model/jobs")
def list_model_jobs() -> dict[str, Any]:
    return {
        "jobs": database.list_model_enrichment_jobs(limit=20),
        "inference_metrics": database.inference_metrics_summary(),
    }


@router.get("/agent-decisions")
def list_agent_decisions() -> dict[str, Any]:
    return {
        "decisions": database.list_agent_decisions(limit=40),
        "summary": database.agent_decisions_summary(),
    }


@router.get("/fetch-failures")
def list_fetch_failures() -> dict[str, Any]:
    return database.fetch_failure_breakdown(limit=25)


@router.get("/brief-review")
def get_brief_review() -> dict[str, Any]:
    return database.brief_review(limit=25)


@router.get("/digest-stats")
def get_digest_stats() -> dict[str, Any]:
    return database.latest_digest_stats()


@router.get("/podcasts/discover")
async def discover_podcast_sources(query: str = "", limit: int = 8) -> dict[str, Any]:
    settings = _settings()
    configured = bool(settings.podcastindex_api_key and settings.podcastindex_api_secret)
    if not configured:
        return {
            "configured": False,
            "results": [],
            "message": "Podcast Index credentials are not configured. Manual RSS feeds still work.",
        }
    results = await discover_podcasts(query, limit=limit)
    return {"configured": True, "results": results, "message": None}


@router.post("/podcasts/credentials")
def save_podcast_credentials(payload: PodcastCredentialsPayload) -> dict[str, Any]:
    api_key = payload.api_key.strip()
    api_secret = payload.api_secret.strip()
    if not api_key or not api_secret:
        raise HTTPException(status_code=400, detail="Podcast Index API key and secret are required")
    settings = _settings()
    _write_secret_text(settings.secrets_dir / "podcastindex" / "api_key", api_key)
    _write_secret_text(settings.secrets_dir / "podcastindex" / "api_secret", api_secret)
    reset_settings_cache()
    refreshed_settings = _settings()
    digests = [scheduler.decorate_digest_overview(overview) for overview in database.list_digest_overviews()]
    return _podcast_status(refreshed_settings, digests)


@router.post("/fred/credentials")
def save_fred_credentials(payload: FredCredentialsPayload) -> dict[str, Any]:
    api_key = payload.api_key.strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="FRED API key is required")
    settings = _settings()
    _write_secret_text(settings.secrets_dir / "fred" / "api_key", api_key)
    reset_settings_cache()
    refreshed_settings = _settings()
    return secret_health.status(refreshed_settings)


@router.post("/digests/{digest_id}/podcast-sources")
def add_podcast_source(digest_id: str, payload: PodcastSourcePayload) -> dict[str, Any]:
    try:
        digest = database.add_podcast_source(digest_id, payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if digest is None:
        raise HTTPException(status_code=404, detail="Digest not found")
    return {"digest": digest, "sources": database.list_podcast_sources(digest_id)}


@router.delete("/digests/{digest_id}/podcast-sources/{source_key}")
def remove_podcast_source(digest_id: str, source_key: str) -> dict[str, Any]:
    digest = database.remove_podcast_source(digest_id, source_key)
    if digest is None:
        raise HTTPException(status_code=404, detail="Digest not found")
    return {"digest": digest, "sources": database.list_podcast_sources(digest_id)}


@router.patch("/digests/{digest_id}/delivery")
def update_digest_delivery(digest_id: str, payload: DeliverySettingsPayload) -> dict[str, Any]:
    email = payload.recipient_email.strip()
    if payload.enabled and not _looks_like_email(email):
        raise HTTPException(status_code=400, detail="Enter a valid recipient email address")
    updated = database.update_delivery_settings(
        digest_id=digest_id,
        recipient_email=email,
        enabled=payload.enabled,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Digest not found")
    return {
        **updated,
        **email_delivery.delivery_capability(_settings()),
    }


@router.post("/digests/{digest_id}/delivery/send-test")
def send_latest_digest_email(digest_id: str) -> dict[str, Any]:
    if database.get_digest(digest_id) is None:
        raise HTTPException(status_code=404, detail="Digest not found")
    result = email_delivery.send_latest_digest(digest_id)
    if result.get("status") == "failed":
        raise HTTPException(status_code=400, detail=result.get("error") or "Email delivery failed")
    return result


@router.post("/delivery/failures/{topic_id}/retry")
def retry_failed_delivery(topic_id: str) -> dict[str, Any]:
    result = email_delivery.retry_failed_delivery(topic_id)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=result.get("error") or "No failed delivery found")
    return result


@router.post("/delivery/failures/{topic_id}/clear")
def clear_failed_delivery(topic_id: str) -> dict[str, Any]:
    result = email_delivery.clear_failed_delivery(topic_id)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=result.get("error") or "No failed delivery found")
    return result





@router.get("/gmail/allowlist")
def list_gmail_allowlist() -> dict[str, Any]:
    return gmail_allowlist.allowlist_status()


@router.post("/gmail/allowlist")
def add_gmail_allowlist_sender(payload: GmailSenderPayload) -> dict[str, Any]:
    try:
        return gmail_allowlist.add_sender(payload.sender, sender_name=payload.sender_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/gmail/allowlist/{sender}/approve")
def approve_gmail_allowlist_sender(sender: str) -> dict[str, Any]:
    try:
        return gmail_allowlist.approve_sender(sender)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/gmail/allowlist/{sender}/reject")
def reject_gmail_allowlist_sender(sender: str) -> dict[str, Any]:
    try:
        return gmail_allowlist.reject_sender(sender)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/gmail/allowlist/{sender}")
def remove_gmail_allowlist_sender(sender: str) -> dict[str, Any]:
    try:
        return gmail_allowlist.remove_sender(sender)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc





@router.post("/model/jobs")
async def start_model_job(payload: ModelJobPayload) -> dict[str, Any]:
    job = await model_jobs.start_model_enrichment_job(
        model_name=payload.model_name.strip(),
        limit_count=payload.limit_count,
        include_cached=payload.include_cached,
    )
    return job


@router.post("/digests/{digest_id}/verification-run")
async def run_digest_verification(
    digest_id: str,
    publish: bool = False,
    force_podcast_refresh: bool = False,
) -> dict[str, Any]:
    result = await verification.run_controlled_verification(
        digest_id,
        publish=publish,
        force_podcast_refresh=force_podcast_refresh,
    )
    if result is None:
        raise HTTPException(status_code=404, detail="Digest not found")
    return result


@router.post("/gmail/client-secret")
def save_client_secret(payload: ClientSecretPayload) -> dict[str, Any]:
    settings = _settings()
    try:
        client_config = json.loads(payload.client_secret_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Client secret must be valid JSON") from exc

    if not isinstance(client_config, dict) or not (client_config.get("installed") or client_config.get("web")):
        raise HTTPException(status_code=400, detail="Client secret JSON must contain an installed or web OAuth client")

    _write_secret_json(settings.gmail_client_secret_path, client_config)
    return {"configured": True, "client_secret_path": str(settings.gmail_client_secret_path)}


@router.post("/gmail/oauth/start")
def start_gmail_oauth(request: Request) -> dict[str, str]:
    settings = _settings()
    if not settings.gmail_client_secret_path.exists():
        raise HTTPException(status_code=400, detail="Upload a Google OAuth client secret before connecting Gmail")
    redirect_uri = _callback_url(request, settings)
    redirect_warning = _redirect_warning(redirect_uri)
    if redirect_warning:
        raise HTTPException(status_code=400, detail=redirect_warning)

    try:
        flow = _oauth_flow(settings, redirect_uri)
        authorization_url, state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
        )
    except Exception as exc:
        logger.warning("Could not start Gmail OAuth flow: %s", exc)
        raise HTTPException(status_code=400, detail="Could not start Gmail OAuth flow") from exc

    _write_secret_json(
        settings.gmail_oauth_state_path,
        {
            "state": state,
            "code_verifier": flow.code_verifier,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    return {"authorization_url": authorization_url}


@router.get("/gmail/oauth/callback", response_class=HTMLResponse)
def gmail_oauth_callback(request: Request) -> HTMLResponse:
    settings = _settings()
    _finish_gmail_oauth(settings, request, str(request.url))

    return HTMLResponse(
        """
        <!doctype html>
        <html lang="en">
          <head><meta charset="utf-8" /><title>Gmail Connected</title></head>
          <body style="font-family: system-ui; padding: 32px;">
            <h1>Gmail connected</h1>
            <p>Dispatch saved the Gmail token. You can return to the admin screen.</p>
            <p><a href="/admin">Back to Admin</a></p>
          </body>
        </html>
        """
    )


@router.post("/gmail/oauth/complete")
def complete_gmail_oauth(payload: OAuthCompletePayload, request: Request) -> dict[str, bool]:
    settings = _settings()
    _finish_gmail_oauth(settings, request, payload.callback_url)
    return {"connected": True}


@router.post("/gmail/disconnect")
def disconnect_gmail() -> dict[str, bool]:
    settings = _settings()
    settings.gmail_credentials_path.unlink(missing_ok=True)
    settings.gmail_oauth_state_path.unlink(missing_ok=True)
    return {"connected": False}


def _settings() -> Settings:
    settings = get_settings()
    ensure_runtime_dirs(settings)
    settings.gmail_client_secret_path.parent.mkdir(parents=True, exist_ok=True)
    return settings


def _callback_url(request: Request, settings: Settings) -> str:
    base_url = (settings.public_base_url or str(request.base_url)).rstrip("/")
    return f"{base_url}/api/admin/gmail/oauth/callback"


def _delivery_status(request: Request, settings: Settings, digests: list[dict[str, Any]]) -> dict[str, Any]:
    base_url = (settings.public_base_url or str(request.base_url)).rstrip("/")
    digest_id = str(digests[0]["id"]) if digests else ""
    delivery_settings = database.get_delivery_settings(digest_id) if digest_id else {
        "digest_id": None,
        "recipient_email": "",
        "enabled": False,
        "last_delivery_status": None,
        "last_delivered_at": None,
        "last_error": None,
        "updated_at": None,
    }
    return {
        "latest_brief_path": "/brief",
        "latest_brief_url": f"{base_url}/brief",
        "email": {
            **delivery_settings,
            **email_delivery.delivery_capability(settings),
        },
        "scheduled_failures": _scheduled_delivery_failures(digests),
    }


def _scheduled_delivery_failures(digests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for digest in digests:
        digest_id = str(digest.get("id") or "")
        if not digest_id:
            continue
        delivery_settings = database.get_delivery_settings(digest_id)
        if delivery_settings.get("last_delivery_status") != "failed":
            continue
        failures.append(
            {
                "topic_id": digest_id,
                "name": str(digest.get("name") or "Scheduled brief"),
                "schedule": digest.get("schedule"),
                "error": str(delivery_settings.get("last_error") or "Email delivery failed."),
                "last_attempted_at": delivery_settings.get("updated_at"),
                "latest_exploration_id": None,
            }
        )
    for topic in database.list_scheduled_topic_profiles(include_paused=True):
        profile = topic.get("profile") if isinstance(topic.get("profile"), dict) else {}
        delivery_config = profile.get("delivery_config") if isinstance(profile.get("delivery_config"), dict) else {}
        if not delivery_config.get("delivery_disabled_after_failure") and delivery_config.get("last_delivery_status") != "failed":
            continue
        topic_id = str(topic.get("topic_id") or "")
        latest = database.get_latest_exploration(topic_id=topic_id, mode="scheduled")
        failures.append(
            {
                "topic_id": topic_id,
                "name": str(profile.get("scope") or topic.get("statement") or "Scheduled brief"),
                "schedule": topic.get("schedule"),
                "error": str(delivery_config.get("last_error") or delivery_config.get("last_delivery_error") or "Email delivery failed."),
                "last_attempted_at": delivery_config.get("last_delivery_attempted_at"),
                "latest_exploration_id": latest.get("exploration_id") if latest else None,
            }
        )
    return failures


def _podcast_status(settings: Settings, digests: list[dict[str, Any]]) -> dict[str, Any]:
    digest_id = str(digests[0]["id"]) if digests else None
    return {
        "aggregator_configured": bool(settings.podcastindex_api_key and settings.podcastindex_api_secret),
        "transcription_configured": bool(settings.podcast_transcribe_command),
        "sources": database.list_podcast_sources(digest_id) if digest_id else [],
        "audio_cache_dir": str(settings.data_dir / "podcast-audio"),
        "transcript_cache_dir": str(settings.data_dir / "podcast-transcripts"),
    }


def _looks_like_email(value: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", value))


def _oauth_flow(
    settings: Settings,
    redirect_uri: str,
    state: str | None = None,
    code_verifier: str | None = None,
) -> Any:
    from google_auth_oauthlib.flow import Flow

    return Flow.from_client_secrets_file(
        str(settings.gmail_client_secret_path),
        scopes=required_scopes(hosted_mcp_enabled=settings.gmail_remote_mcp_enabled),
        redirect_uri=redirect_uri,
        state=state,
        code_verifier=code_verifier,
    )


def _write_secret_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path)


def _write_secret_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path.parent)
    path.write_text(value.strip() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        logger.warning("Could not tighten permissions on %s", path)


def _read_oauth_state(path: Path) -> str | None:
    payload = _read_oauth_state_payload(path)
    state = payload.get("state")
    return str(state) if state else None


def _read_oauth_state_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _finish_gmail_oauth(settings: Settings, request: Request, authorization_response: str) -> None:
    oauth_state = _read_oauth_state_payload(settings.gmail_oauth_state_path)
    expected_state = oauth_state.get("state")
    code_verifier = oauth_state.get("code_verifier")
    returned_state = _state_from_authorization_response(authorization_response)
    if not expected_state or returned_state != expected_state:
        raise HTTPException(status_code=400, detail="OAuth state did not match. Start the Gmail connection again.")
    if not code_verifier:
        raise HTTPException(status_code=400, detail="OAuth session expired. Start the Gmail connection again.")

    try:
        redirect_uri = _callback_url(request, settings)
        flow = _oauth_flow(settings, redirect_uri, state=str(expected_state), code_verifier=str(code_verifier))
        _allow_private_http_redirect(redirect_uri)
        _fetch_token_accepting_extra_scopes(flow, authorization_response)
        credentials = flow.credentials
        _verify_gmail_credentials_scopes(credentials, settings)
        _write_secret_json(settings.gmail_credentials_path, json.loads(credentials.to_json()))
        settings.gmail_oauth_state_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("Gmail OAuth callback failed: %s", exc)
        raise HTTPException(status_code=400, detail="Gmail connection failed") from exc


def _fetch_token_accepting_extra_scopes(flow: Any, authorization_response: str) -> None:
    previous_value = os.environ.get("OAUTHLIB_RELAX_TOKEN_SCOPE")
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    try:
        flow.fetch_token(authorization_response=authorization_response)
    finally:
        if previous_value is None:
            os.environ.pop("OAUTHLIB_RELAX_TOKEN_SCOPE", None)
        else:
            os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = previous_value


def _verify_gmail_credentials_scopes(credentials: Any, settings: Settings) -> None:
    required = set(required_scopes(hosted_mcp_enabled=settings.gmail_remote_mcp_enabled))
    granted = _credential_scope_set(credentials)
    if granted and not required.issubset(granted):
        missing = sorted(required - granted)
        raise RuntimeError(f"Gmail did not grant required scope(s): {', '.join(missing)}")


def _credential_scope_set(credentials: Any) -> set[str]:
    raw_scopes = getattr(credentials, "granted_scopes", None) or getattr(credentials, "scopes", None) or []
    if isinstance(raw_scopes, str):
        return {scope for scope in raw_scopes.split() if scope}
    if isinstance(raw_scopes, list | tuple | set):
        return {str(scope) for scope in raw_scopes if scope}
    return set()


def _state_from_authorization_response(authorization_response: str) -> str | None:
    parsed = urlparse(authorization_response)
    query = parsed.query
    if not query:
        return None
    state = parse_qs(query).get("state", [None])[0]
    return str(state) if state else None


def _allow_private_http_redirect(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "http":
        return
    host = parsed.hostname or ""
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".ts.net"):
        os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")


def _redirect_warning(redirect_uri: str) -> str | None:
    parsed = urlparse(redirect_uri)
    host = parsed.hostname or ""
    if parsed.scheme == "https":
        try:
            ip_address(host)
        except ValueError:
            return None
        return "Google OAuth redirect URIs cannot use a raw IP address. Use the HTTPS MagicDNS name instead."

    if parsed.scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}:
        return None
    return "Google OAuth needs a localhost redirect or an HTTPS MagicDNS redirect URL."
