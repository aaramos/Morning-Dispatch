from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.agents.librarian.date_text import parse_iso_datetime
from backend.app.core.config import get_settings
from backend.app.db import database
from backend.app.services import digest_runner, email_delivery, explore, shadow_research
from backend.app.services.strategy_learning import run_scheduled_strategy_pair

logger = logging.getLogger(__name__)

SCHEDULE_HOURS = {
    "hourly": 1,
    "daily": 24,
    "weekdays": 24,
    "weekly": 168,
    "monthly": 720,
}

_task: asyncio.Task[None] | None = None
_running_digest_ids: set[str] = set()
_last_check_at: str | None = None
_last_error: str | None = None
_last_started_count = 0
_last_shadow_started_count = 0


async def start_scheduler() -> None:
    global _task
    settings = get_settings()
    if not settings.scheduler_enabled or _task is not None:
        return
    _task = asyncio.create_task(_scheduler_loop(settings.scheduler_interval_seconds))


async def stop_scheduler() -> None:
    global _task
    if _task is None:
        return
    _task.cancel()
    try:
        await _task
    except asyncio.CancelledError:
        pass
    _task = None


def status() -> dict[str, Any]:
    settings = get_settings()
    return {
        "enabled": settings.scheduler_enabled,
        "running": _task is not None and not _task.done(),
        "interval_seconds": settings.scheduler_interval_seconds,
        "daily_run_time": settings.scheduler_daily_run_time,
        "timezone": settings.scheduler_timezone,
        "last_check_at": _last_check_at,
        "last_started_count": _last_started_count,
        "last_shadow_started_count": _last_shadow_started_count,
        "last_error": _last_error,
        "running_digest_ids": sorted(_running_digest_ids),
        "v2_shadow": {
            "enabled": settings.v2_shadow_enabled,
            "topic_allowlist": list(settings.v2_shadow_topic_allowlist),
            "max_runs_per_tick": settings.v2_shadow_max_runs_per_tick,
            "candidate_limit": settings.v2_shadow_candidate_limit,
            "max_sources": settings.v2_shadow_max_sources,
            "max_model_calls": settings.v2_shadow_max_model_calls,
            **database.shadow_research_summary(),
        },
    }


async def run_due_digests_once(now: datetime | None = None) -> int:
    global _last_check_at, _last_error, _last_started_count, _last_shadow_started_count
    current_time = now or datetime.now(UTC)
    settings = get_settings()
    _last_check_at = current_time.isoformat(timespec="seconds")
    started_count = 0
    shadow_started_count = 0
    delivery_error_seen = False

    for digest in database.list_digests():
        digest_id = str(digest["id"])
        latest_run = database.get_latest_run_for_digest(digest_id)
        if not is_due(digest, latest_run, current_time):
            continue
        running_key = _running_key("digest", digest_id)
        if running_key in _running_digest_ids or digest_runner.is_digest_running(digest_id):
            continue

        _running_digest_ids.add(running_key)
        try:
            run = await digest_runner.run_digest(digest_id, trigger="scheduled", skip_if_running=True)
            if run is None:
                continue
            started_count += 1
            await email_delivery.deliver_scheduled_digest(run)
        except Exception as exc:  # pragma: no cover - scheduler must keep running.
            _last_error = f"{digest.get('name') or digest_id}: {exc}"
            logger.exception("Scheduled digest run failed for %s", digest_id)
        finally:
            _running_digest_ids.discard(running_key)

    for topic in database.list_scheduled_topic_profiles():
        topic_id = str(topic["topic_id"])
        schedule = str(topic.get("schedule") or "").strip()
        if not schedule:
            continue
        latest_run = database.get_latest_exploration(topic_id=topic_id, mode="scheduled")
        if not is_topic_due(topic, latest_run, current_time):
            continue

        running_key = _running_key("topic", topic_id)
        if running_key in _running_digest_ids:
            continue

        _running_digest_ids.add(running_key)
        started_count += 1
        try:
            research_version = int(topic.get("scheduled_research_version") or 1)
            if research_version == 2:
                result = await run_scheduled_strategy_pair(
                    topic_id=topic_id,
                    base_profile=topic.get("profile", {}),
                    comparison_key=f"scheduled:{_last_check_at}:{topic_id}",
                    runner=explore.run_scheduled,
                    runner_options={
                        "source_selection": topic.get("profile", {}).get(
                            "source_selection",
                            {},
                        ),
                        "research_version": research_version,
                    },
                )
            else:
                result = await explore.run_scheduled(
                    topic_id,
                    source_selection=topic.get("profile", {}).get(
                        "source_selection",
                        {},
                    ),
                    research_version=research_version,
                )
            if result is None:
                raise RuntimeError("Scheduled topic profile was not found.")
            delivery_config = topic.get("profile", {}).get("delivery_config") if isinstance(topic.get("profile"), dict) else {}
            exploration_id = str(result["exploration"]["exploration_id"])
            if _scheduled_email_enabled(delivery_config):
                if _scheduled_delivery_paused(delivery_config):
                    logger.warning("Scheduled email delivery is paused after a failed send for topic %s", topic_id)
                else:
                    deliveries = [
                        email_delivery.send_exploration_brief(exploration_id, recipient_email=recipient)
                        for recipient in _scheduled_recipient_emails(delivery_config)
                    ]
                    delivery = next((item for item in deliveries if item.get("status") == "failed"), deliveries[-1] if deliveries else {"status": "skipped", "error": "No delivery email configured."})
                    if delivery.get("status") == "failed" or delivery.get("status") == "skipped":
                        error = str(delivery.get("error") or "Email delivery failed.")
                        database.record_topic_delivery_result(topic_id=topic_id, status="failed", error=error)
                        _last_error = f"Scheduled explore {topic_id}: {error}"
                        delivery_error_seen = True
                        logger.warning("Scheduled email delivery failed for topic %s: %s", topic_id, error)
                    elif deliveries and all(item.get("status") == "sent" for item in deliveries):
                        database.record_topic_delivery_result(
                            topic_id=topic_id,
                            status="sent",
                            delivered_at=str(delivery.get("delivered_at") or datetime.now(UTC).isoformat(timespec="seconds")),
                        )
            if (
                research_version != 2
                and
                shadow_started_count < settings.v2_shadow_max_runs_per_tick
                and shadow_research.topic_is_shadow_eligible(topic, settings)
            ):
                shadow_started_count += 1
                try:
                    await shadow_research.run_v2_shadow(
                        topic,
                        production_exploration_id=exploration_id,
                        settings=settings,
                    )
                except Exception:
                    # Shadow qualification is strictly lower priority than the
                    # production brief and must never change delivery outcome.
                    logger.exception("V2 shadow qualification failed for topic %s", topic_id)
        except Exception as exc:  # pragma: no cover - scheduler must keep running.
            _last_error = f"Scheduled explore {topic_id}: {exc}"
            logger.exception("Scheduled topic profile run failed for %s", topic_id)
        finally:
            _running_digest_ids.discard(running_key)

    _last_started_count = started_count
    _last_shadow_started_count = shadow_started_count
    if started_count and not delivery_error_seen:
        _last_error = None
    return started_count


def _scheduled_email_enabled(delivery_config: Any) -> bool:
    return isinstance(delivery_config, dict) and bool(delivery_config.get("email_enabled"))


def _scheduled_recipient_emails(delivery_config: Any) -> list[str | None]:
    if not isinstance(delivery_config, dict):
        return [None]
    values = delivery_config.get("recipient_emails")
    if not isinstance(values, list):
        legacy = str(delivery_config.get("recipient_email") or "").strip()
        return [legacy] if legacy else [None]
    recipients: list[str | None] = []
    seen: set[str] = set()
    for value in values:
        email = str(value or "").strip()
        key = email.lower()
        if not email or key in seen:
            continue
        recipients.append(email)
        seen.add(key)
    return recipients


def _scheduled_delivery_paused(delivery_config: Any) -> bool:
    if not isinstance(delivery_config, dict):
        return False
    return bool(delivery_config.get("delivery_disabled_after_failure")) or delivery_config.get("last_delivery_status") == "failed"


def is_due(digest: dict[str, Any], latest_run: dict[str, Any] | None, now: datetime | None = None) -> bool:
    if str(digest.get("status") or "active") != "active":
        return False
    if latest_run is None:
        return True
    return next_run_at(digest, latest_run) <= (now or datetime.now(UTC))


def next_run_at(digest: dict[str, Any], latest_run: dict[str, Any] | None) -> datetime:
    latest_at = _latest_run_time(latest_run)
    if latest_at is None:
        return datetime.now(UTC)
    if str(digest.get("schedule") or "daily") == "daily":
        return _next_daily_run_after(latest_at)
    hours = SCHEDULE_HOURS.get(str(digest.get("schedule") or "daily"), 24)
    return latest_at + timedelta(hours=hours)


def is_topic_due(topic_profile: dict[str, Any], latest_run: dict[str, Any] | None, now: datetime | None = None) -> bool:
    if not str(topic_profile.get("schedule") or "").strip():
        return False
    if latest_run is None:
        return True
    return next_topic_profile_run_at(topic_profile, latest_run) <= (now or datetime.now(UTC))


def next_topic_profile_run_at(topic_profile: dict[str, Any], latest_run: dict[str, Any] | None) -> datetime:
    latest_at = _latest_exploration_time(latest_run)
    if latest_at is None:
        return datetime.now(UTC)
    schedule = str(topic_profile.get("schedule") or "daily")
    schedule_config = topic_profile.get("profile", {}).get("schedule_config") if isinstance(topic_profile.get("profile"), dict) else {}
    if isinstance(schedule_config, dict):
        run_time = _daily_run_time(str(schedule_config.get("time_of_day") or "08:00"))
        scheduler_zone = _scheduler_zone(str(schedule_config.get("timezone") or "America/Los_Angeles"))
    else:
        run_time = _daily_run_time("08:00")
        scheduler_zone = _scheduler_zone("America/Los_Angeles")
    if schedule == "daily":
        return _next_daily_run_after(latest_at, run_time=run_time, scheduler_zone=scheduler_zone)
    if schedule == "weekdays":
        return _next_weekday_run_after(latest_at, run_time=run_time, scheduler_zone=scheduler_zone)
    hours = SCHEDULE_HOURS.get(schedule, 24)
    return latest_at + timedelta(hours=hours)


def _scheduler_digest_status(digest: dict[str, Any], latest_run: dict[str, Any] | None) -> dict[str, Any]:
    settings = get_settings()
    next_at = next_run_at(digest, latest_run)
    return {
        "next_run_at": next_at.isoformat(timespec="seconds"),
        "due": is_due(digest, latest_run),
        "scheduler_daily_run_time": settings.scheduler_daily_run_time,
        "scheduler_timezone": settings.scheduler_timezone,
    }


def decorate_digest_overview(overview: dict[str, Any]) -> dict[str, Any]:
    latest_run = {
        "run_at": overview.get("latest_run_at"),
        "completed_at": overview.get("latest_completed_at"),
    } if overview.get("latest_run_id") else None
    return {**overview, **_scheduler_digest_status(overview, latest_run)}


async def _scheduler_loop(interval_seconds: int) -> None:
    await asyncio.sleep(5)
    while True:
        try:
            await run_due_digests_once()
        except Exception as exc:  # pragma: no cover - defensive guard around the loop itself.
            global _last_error
            _last_error = str(exc)
            logger.exception("Digest scheduler tick failed")
        await asyncio.sleep(interval_seconds)


def _latest_run_time(latest_run: dict[str, Any] | None) -> datetime | None:
    if not latest_run:
        return None
    raw_value = latest_run.get("completed_at") or latest_run.get("run_at")
    if not raw_value:
        return None
    return parse_iso_datetime(str(raw_value))


def _latest_exploration_time(latest_run: dict[str, Any] | None) -> datetime | None:
    if not latest_run:
        return None
    raw_value = latest_run.get("finished_at") or latest_run.get("started_at")
    if not raw_value:
        return None
    return parse_iso_datetime(str(raw_value))


def _running_key(kind: str, resource_id: str) -> str:
    return f"{kind}:{resource_id}"


def _next_daily_run_after(
    latest_at: datetime,
    *,
    run_time: time | None = None,
    scheduler_zone: ZoneInfo | None = None,
) -> datetime:
    settings = get_settings()
    run_time = run_time or _daily_run_time(settings.scheduler_daily_run_time)
    scheduler_zone = scheduler_zone or _scheduler_zone(settings.scheduler_timezone)
    latest_local = latest_at.astimezone(scheduler_zone)
    candidate = datetime.combine(latest_local.date(), run_time, tzinfo=scheduler_zone)
    if candidate <= latest_local:
        candidate += timedelta(days=1)
    return candidate.astimezone(UTC)


def _next_weekday_run_after(
    latest_at: datetime,
    *,
    run_time: time,
    scheduler_zone: ZoneInfo,
) -> datetime:
    latest_local = latest_at.astimezone(scheduler_zone)
    candidate = datetime.combine(latest_local.date(), run_time, tzinfo=scheduler_zone)
    if candidate <= latest_local:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate.astimezone(UTC)


def _daily_run_time(value: str) -> time:
    try:
        hour_text, minute_text = value.strip().split(":", 1)
        hour = int(hour_text)
        minute = int(minute_text)
    except (AttributeError, ValueError):
        return time(hour=5)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return time(hour=5)
    return time(hour=hour, minute=minute)


def _scheduler_zone(value: str) -> ZoneInfo:
    try:
        return ZoneInfo(value)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")
