from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings

from .core import (
    connect,
    logger,
    new_id,
    utc_now,
)

# Progress keys the frontend list view (App.tsx ProgressPanel + helpers) reads
# from `/api/explore/explorations` rows. Heavy diagnostic payloads (reasoning
# buckets, exclusion lists, intermediates, brief snapshots) are detail-only.
_EXPLORATION_SUMMARY_PROGRESS_KEYS = (
    "queue",
    "pipeline",
    "sources",
    "candidate_count",
    "source_audit",
    "source_audit_issues",
    "source_filter_notes",
    "requested_source_issues",
    "model_health",
    "built_with_issues",
    "agentic_blocker",
    "agentic_inference",
    "error",
)
_EXPLORATION_SUMMARY_BRIEF_KEYS = ("title", "stats", "html_path", "candidate_count")
_MAX_DECISION_EVENTS = 100
_MAX_EVENT_SUMMARY_CHARS = 600
_MAX_EVENT_DETAIL_CHARS = 2_000
_EVENT_SECRET_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|password|credential|authorization)"
)
_EVENT_SECRET_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9_-]{8,}|bearer\s+[a-z0-9._-]+|"
    r"(?:api[_-]?key|token|client_secret)\s*[=:]\s*\S+)"
)


def _bounded_text(value: object, limit: int) -> str:
    text = _EVENT_SECRET_RE.sub("[REDACTED]", str(value or "").strip())
    return text if len(text) <= limit else f"{text[: limit - 13]}… [truncated]"


def _safe_event_details(details: dict[str, Any] | None) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in (details or {}).items():
        if len(safe) >= 12:
            break
        if _EVENT_SECRET_KEY_RE.search(str(key)):
            continue
        normalized_key = _bounded_text(key, 80)
        if value is None or isinstance(value, (bool, int, float)):
            safe[normalized_key] = value
        elif isinstance(value, str):
            safe[normalized_key] = _bounded_text(value, _MAX_EVENT_DETAIL_CHARS)
        elif isinstance(value, list):
            safe[normalized_key] = [
                _bounded_text(item, 240)
                for item in value[:20]
                if item is not None
            ]
        elif isinstance(value, dict):
            safe[normalized_key] = {
                _bounded_text(item_key, 80): _bounded_text(item_value, 240)
                for item_key, item_value in list(value.items())[:20]
                if not _EVENT_SECRET_KEY_RE.search(str(item_key))
            }
    return safe


def _append_decision_event(
    progress: dict[str, Any],
    *,
    event_type: str,
    summary: str,
    status: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    updated = dict(progress)
    raw_events = updated.get("decision_events")
    events = [
        dict(item)
        for item in (raw_events if isinstance(raw_events, list) else [])
        if isinstance(item, dict)
    ][-_MAX_DECISION_EVENTS:]
    sequence = max(
        (int(item.get("sequence") or 0) for item in events),
        default=0,
    ) + 1
    event = {
        "sequence": sequence,
        "timestamp": utc_now(),
        "event": _bounded_text(event_type, 80),
        "summary": _bounded_text(summary, _MAX_EVENT_SUMMARY_CHARS),
    }
    if status:
        event["status"] = _bounded_text(status, 40)
    safe_details = _safe_event_details(details)
    if safe_details:
        event["details"] = safe_details
    events.append(event)
    updated["decision_events"] = events[-_MAX_DECISION_EVENTS:]
    return updated


def _progress_decision_summary(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> tuple[str, str, dict[str, Any]] | None:
    previous_queue = previous.get("queue") if isinstance(previous.get("queue"), dict) else {}
    current_queue = current.get("queue") if isinstance(current.get("queue"), dict) else {}
    queue_signature = (
        str(current_queue.get("status") or ""),
        str(current_queue.get("message") or ""),
    )
    previous_queue_signature = (
        str(previous_queue.get("status") or ""),
        str(previous_queue.get("message") or ""),
    )
    if queue_signature != previous_queue_signature and any(queue_signature):
        summary = queue_signature[1] or f"Build queue status changed to {queue_signature[0]}."
        return "build_status", summary, {"queue_status": queue_signature[0]}

    previous_pipeline = (
        previous.get("pipeline") if isinstance(previous.get("pipeline"), dict) else {}
    )
    current_pipeline = (
        current.get("pipeline") if isinstance(current.get("pipeline"), dict) else {}
    )
    changed_stages = {
        str(stage): str(state)
        for stage, state in current_pipeline.items()
        if previous_pipeline.get(stage) != state
    }
    if changed_stages:
        summary = "Build stages updated: " + ", ".join(
            f"{stage}={state}" for stage, state in list(changed_stages.items())[:8]
        )
        return "build_progress", summary, {"stages": changed_stages}
    return None

def create_exploration(
    *,
    topic_id: str,
    mode: str,
    source_selection: dict[str, bool],
    status: str = "running",
    research_version: int | None = None,
    execution_kind: str = "production",
) -> dict[str, Any]:
    if status not in {"queued", "running", "complete", "failed"}:
        raise ValueError("Unsupported exploration status")
    if research_version is None:
        research_version = get_settings().research_version
    if research_version not in {1, 2}:
        raise ValueError("research_version must be 1 or 2")
    if execution_kind not in {"production", "shadow"}:
        raise ValueError("execution_kind must be production or shadow")
    now = utc_now()
    exploration_id = new_id()
    initial_progress = _append_decision_event(
        {},
        event_type="exploration_created",
        summary=f"{mode.replace('_', ' ').title()} research build created.",
        status=status,
        details={
            "research_version": research_version,
            "execution_kind": execution_kind,
        },
    )
    with connect() as connection:
        connection.execute(
            """
            INSERT INTO explorations (
              exploration_id, topic_id, mode, source_selection_json, status,
              progress_json, brief_ref, emailed, research_version, execution_kind,
              started_at, finished_at
            )
            VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, NULL)
            """,
            (
                exploration_id,
                topic_id,
                mode,
                json.dumps(source_selection, sort_keys=True),
                status,
                json.dumps(initial_progress, sort_keys=True),
                research_version,
                execution_kind,
                now,
            ),
        )
    record = get_exploration(exploration_id)
    if record is None:
        raise RuntimeError("Exploration was not created")
    return record

def get_latest_exploration(
    *,
    topic_id: str,
    mode: str | None = None,
    status: str | None = None,
    execution_kind: str = "production",
) -> dict[str, Any] | None:
    conditions = ["topic_id = ?", "deleted_at IS NULL", "execution_kind = ?"]
    values: list[Any] = [topic_id, execution_kind]
    if mode is not None:
        conditions.append("mode = ?")
        values.append(mode)
    if status is not None:
        conditions.append("status = ?")
        values.append(status)
    query = f"""
        SELECT *
        FROM explorations
        WHERE {" AND ".join(conditions)}
        ORDER BY COALESCE(finished_at, started_at) DESC
        LIMIT 1
    """
    with connect() as connection:
        row = connection.execute(query, tuple(values)).fetchone()
    return _exploration_row_to_dict(row) if row else None


def get_latest_completed_production_exploration() -> dict[str, Any] | None:
    """Return the newest readable production brief candidate across topics."""
    with connect() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM explorations
            WHERE execution_kind = 'production'
              AND status = 'complete'
              AND deleted_at IS NULL
              AND brief_ref IS NOT NULL
            ORDER BY COALESCE(finished_at, started_at) DESC
            LIMIT 1
            """
        ).fetchone()
    return _exploration_row_to_dict(row) if row else None

def update_exploration_status(
    exploration_id: str,
    *,
    status: str,
    brief_ref: str | None = None,
    emailed: bool | None = None,
) -> dict[str, Any] | None:
    existing = get_exploration(exploration_id)
    if existing is None:
        return None
    finished_at = utc_now() if status in {"complete", "failed"} else existing.get("finished_at")
    progress = dict(existing.get("progress") or {})
    if status in {"complete", "failed"}:
        queue = dict(progress.get("queue") or {})
        queue["status"] = status
        if status == "complete":
            queue["message"] = "Brief ready."
        elif progress.get("cancel_requested"):
            queue["message"] = str(progress.get("error") or queue.get("message") or "Build stopped by user.")
        else:
            queue["message"] = "Build failed."
        progress["queue"] = queue
        progress = _append_decision_event(
            progress,
            event_type="exploration_completed" if status == "complete" else "exploration_failed",
            summary=str(queue.get("message") or f"Build {status}."),
            status=status,
        )
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET status = ?,
                brief_ref = COALESCE(?, brief_ref),
                emailed = COALESCE(?, emailed),
                finished_at = ?,
                progress_json = ?
            WHERE exploration_id = ?
            """,
            (
                status,
                brief_ref,
                None if emailed is None else int(emailed),
                finished_at,
                json.dumps(progress, sort_keys=True),
                exploration_id,
            ),
        )
    return get_exploration(exploration_id)

def cancel_exploration(exploration_id: str, *, reason: str = "Build stopped by user.") -> dict[str, Any] | None:
    existing = get_exploration(exploration_id)
    if existing is None:
        return None
    if existing.get("status") not in {"queued", "running"}:
        return existing
    progress = dict(existing.get("progress") or {})
    progress["cancel_requested"] = True
    progress["error"] = reason
    queue = dict(progress.get("queue") or {})
    queue["status"] = "failed"
    queue["message"] = reason
    progress["queue"] = queue
    pipeline = dict(progress.get("pipeline") or {})
    for stage, state in list(pipeline.items()):
        if state == "running":
            pipeline[stage] = "failed"
    progress["pipeline"] = pipeline
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET status = 'failed',
                finished_at = ?,
                progress_json = ?
            WHERE exploration_id = ?
              AND status IN ('queued', 'running')
            """,
            (utc_now(), json.dumps(progress, sort_keys=True), exploration_id),
        )
    return get_exploration(exploration_id)

def update_exploration_progress(
    exploration_id: str,
    *,
    progress: dict[str, Any],
) -> bool:
    existing = get_exploration(exploration_id)
    if existing is None:
        return False
    previous = dict(existing.get("progress") or {})
    updated = dict(progress)
    previous_events = previous.get("decision_events")
    if "decision_events" not in updated and isinstance(previous_events, list):
        updated["decision_events"] = previous_events
    decision = _progress_decision_summary(previous, updated)
    if decision:
        event_type, summary, details = decision
        updated = _append_decision_event(
            updated,
            event_type=event_type,
            summary=summary,
            status=str(existing.get("status") or ""),
            details=details,
        )
    with connect() as connection:
        cursor = connection.execute(
            """
            UPDATE explorations
            SET progress_json = ?
            WHERE exploration_id = ?
            """,
            (json.dumps(updated, sort_keys=True), exploration_id),
        )
        return cursor.rowcount > 0


def append_exploration_event(
    exploration_id: str,
    *,
    event_type: str,
    summary: str,
    status: str | None = None,
    details: dict[str, Any] | None = None,
) -> bool:
    existing = get_exploration(exploration_id)
    if existing is None:
        return False
    progress = _append_decision_event(
        dict(existing.get("progress") or {}),
        event_type=event_type,
        summary=summary,
        status=status or str(existing.get("status") or ""),
        details=details,
    )
    with connect() as connection:
        cursor = connection.execute(
            "UPDATE explorations SET progress_json = ? WHERE exploration_id = ?",
            (json.dumps(progress, sort_keys=True), exploration_id),
        )
    return cursor.rowcount > 0


def list_exploration_events(
    exploration_id: str,
    *,
    after: int = 0,
    limit: int = 50,
) -> list[dict[str, Any]]:
    exploration = get_exploration(exploration_id)
    if exploration is None:
        return []
    raw_events = exploration.get("progress", {}).get("decision_events")
    events = raw_events if isinstance(raw_events, list) else []
    return [
        dict(event)
        for event in events
        if isinstance(event, dict) and int(event.get("sequence") or 0) > max(0, after)
    ][: max(1, min(int(limit), 100))]

def claim_next_queued_exploration() -> dict[str, Any] | None:
    now = utc_now()
    with connect() as connection:
        row = connection.execute(
            """
            SELECT exploration_id
            FROM explorations
            WHERE status = 'queued'
              AND deleted_at IS NULL
            ORDER BY started_at ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        exploration_id = str(row["exploration_id"])
        connection.execute(
            """
            UPDATE explorations
            SET status = 'running',
                started_at = ?,
                finished_at = NULL
            WHERE exploration_id = ? AND status = 'queued'
            """,
            (now, exploration_id),
        )
    return get_exploration(exploration_id)

def requeue_running_explorations() -> int:
    with connect() as connection:
        cursor = connection.execute(
            """
            UPDATE explorations
            SET status = 'queued',
                finished_at = NULL
            WHERE status = 'running'
              AND deleted_at IS NULL
            """
        )
        return int(cursor.rowcount or 0)

def mark_exploration_emailed(exploration_id: str) -> dict[str, Any] | None:
    if get_exploration(exploration_id) is None:
        return None
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET emailed = 1
            WHERE exploration_id = ?
            """,
            (exploration_id,),
        )
    return get_exploration(exploration_id)

def get_exploration(exploration_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?",
            (exploration_id,),
        ).fetchone()
    return _exploration_row_to_dict(row) if row else None

def _summarize_exploration_progress(progress: dict[str, Any]) -> dict[str, Any]:
    summary = {key: progress[key] for key in _EXPLORATION_SUMMARY_PROGRESS_KEYS if key in progress}
    brief = progress.get("brief")
    if isinstance(brief, dict):
        summary["brief"] = {key: brief[key] for key in _EXPLORATION_SUMMARY_BRIEF_KEYS if key in brief}
    return summary

def list_explorations(
    topic_id: str | None = None,
    *,
    limit: int | None = None,
    include_deleted: bool = False,
    only_deleted: bool = False,
    summary_only: bool = False,
    include_shadow: bool = False,
) -> list[dict[str, Any]]:
    conditions: list[str] = []
    values: list[Any] = []
    if not include_shadow:
        conditions.append("execution_kind = 'production'")
    if topic_id:
        conditions.append("topic_id = ?")
        values.append(topic_id)
    if only_deleted:
        conditions.append("deleted_at IS NOT NULL")
    elif not include_deleted:
        conditions.append("deleted_at IS NULL")
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    limit_clause = "LIMIT ?" if limit is not None else ""
    if limit is not None:
        values.append(max(1, int(limit)))
    with connect() as connection:
        rows = connection.execute(
            f"""
            SELECT *
            FROM explorations
            {where}
            ORDER BY started_at DESC
            {limit_clause}
            """,
            tuple(values),
        ).fetchall()
    records = [_exploration_row_to_dict(row) for row in rows]
    if summary_only:
        for record in records:
            record["progress"] = _summarize_exploration_progress(record["progress"])
    return records


def list_explorations_page(
    *,
    page: int = 1,
    page_size: int = 25,
    search: str = "",
    status: str | None = None,
    only_deleted: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Return production exploration summaries with server-side filtering."""
    safe_page = max(1, int(page))
    safe_page_size = max(1, min(int(page_size), 100))
    conditions = ["e.execution_kind = 'production'"]
    values: list[Any] = []
    if only_deleted:
        conditions.append("e.deleted_at IS NOT NULL")
    else:
        conditions.append("e.deleted_at IS NULL")
    if status:
        if status not in {"queued", "running", "complete", "failed"}:
            raise ValueError("Unsupported exploration status filter")
        conditions.append("e.status = ?")
        values.append(status)
    normalized_search = search.strip().casefold()
    if normalized_search:
        conditions.append(
            """
            (
              LOWER(e.exploration_id) LIKE ?
              OR LOWER(e.topic_id) LIKE ?
              OR LOWER(COALESCE(t.statement, '')) LIKE ?
            )
            """
        )
        pattern = f"%{normalized_search}%"
        values.extend((pattern, pattern, pattern))
    where = " AND ".join(conditions)
    with connect() as connection:
        total = int(
            connection.execute(
                f"""
                SELECT COUNT(*) AS count
                FROM explorations e
                LEFT JOIN topic_profiles t ON t.topic_id = e.topic_id
                WHERE {where}
                """,
                tuple(values),
            ).fetchone()["count"]
        )
        rows = connection.execute(
            f"""
            SELECT e.*
            FROM explorations e
            LEFT JOIN topic_profiles t ON t.topic_id = e.topic_id
            WHERE {where}
            ORDER BY COALESCE(e.finished_at, e.started_at) DESC
            LIMIT ? OFFSET ?
            """,
            (*values, safe_page_size, (safe_page - 1) * safe_page_size),
        ).fetchall()
    records = [_exploration_row_to_dict(row) for row in rows]
    for record in records:
        record["progress"] = _summarize_exploration_progress(record["progress"])
    return records, total

def soft_delete_exploration(
    exploration_id: str,
    *,
    retention_days: int = 7,
) -> dict[str, Any] | None:
    existing = get_exploration(exploration_id)
    if existing is None:
        return None
    now_dt = datetime.now(UTC)
    deleted_at = now_dt.isoformat(timespec="seconds")
    delete_after = (now_dt + timedelta(days=max(1, retention_days))).isoformat(timespec="seconds")
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET deleted_at = COALESCE(deleted_at, ?),
                delete_after = COALESCE(delete_after, ?)
            WHERE exploration_id = ?
            """,
            (deleted_at, delete_after, exploration_id),
        )
        _hide_standalone_topic_if_fully_deleted(connection, str(existing["topic_id"]))
    return get_exploration(exploration_id)

def restore_exploration(exploration_id: str) -> dict[str, Any] | None:
    existing = get_exploration(exploration_id)
    if existing is None or not existing.get("deleted_at"):
        return existing
    now = utc_now()
    if str(existing.get("delete_after") or "") <= now:
        return None
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET deleted_at = NULL,
                delete_after = NULL,
                purged_at = NULL
            WHERE exploration_id = ?
            """,
            (exploration_id,),
        )
        _restore_topic_after_exploration_undo(connection, str(existing["topic_id"]))
    return get_exploration(exploration_id)

def purge_expired_deleted_explorations() -> int:
    now = utc_now()
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM explorations
            WHERE deleted_at IS NOT NULL
              AND delete_after IS NOT NULL
              AND delete_after <= ?
            """,
            (now,),
        ).fetchall()
        purged = 0
        for row in rows:
            record = _exploration_row_to_dict(row)
            topic_id = str(record.get("topic_id") or "")
            exploration_id = record["exploration_id"]
            try:
                _delete_exploration_artifacts(record)
                # Remove child rows that reference this exploration BEFORE deleting it.
                # `feedback` and `exploration_feedback` are the only tables that FK
                # explorations; without this the DELETE raises a FOREIGN KEY constraint
                # error. Historically that error propagated out of the inline purge and
                # 500'd the whole library-list endpoint, blanking every saved brief.
                connection.execute(
                    "DELETE FROM exploration_feedback WHERE exploration_id = ?",
                    (exploration_id,),
                )
                connection.execute(
                    "DELETE FROM feedback WHERE exploration_id = ?",
                    (exploration_id,),
                )
                connection.execute(
                    "DELETE FROM explorations WHERE exploration_id = ?",
                    (exploration_id,),
                )
                _delete_standalone_topic_if_orphaned(connection, topic_id)
                purged += 1
            except Exception:
                # One un-purgeable record must never abort the batch — or the callers
                # that run this inline (library listing, startup). Log and move on.
                logger.exception("Failed to purge expired-deleted exploration %s", exploration_id)
    return purged

def reset_exploration_for_rebuild(
    exploration_id: str,
    *,
    source_selection: dict[str, bool],
    progress: dict[str, Any],
    research_version: int | None = None,
) -> dict[str, Any] | None:
    existing = get_exploration(exploration_id)
    if existing is None or existing.get("deleted_at"):
        return None
    next_research_version = (
        int(research_version)
        if research_version in {1, 2}
        else int(existing.get("research_version") or 1)
    )
    now = utc_now()
    with connect() as connection:
        connection.execute(
            """
            UPDATE explorations
            SET status = 'queued',
                source_selection_json = ?,
                progress_json = ?,
                brief_ref = NULL,
                emailed = 0,
                research_version = ?,
                started_at = ?,
                finished_at = NULL
            WHERE exploration_id = ?
            """,
            (
                json.dumps(source_selection, sort_keys=True),
                json.dumps(progress, sort_keys=True),
                next_research_version,
                now,
                exploration_id,
            ),
        )
        connection.execute(
            "DELETE FROM source_watermarks WHERE digest_id = ?",
            (exploration_id,),
        )
    return get_exploration(exploration_id)

def clear_expired_exploration_briefs(*, before_started_at: str) -> int:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT exploration_id, brief_ref
            FROM explorations
            WHERE mode = 'show_now'
              AND brief_ref IS NOT NULL
              AND started_at < ?
            """,
            (before_started_at,),
        ).fetchall()
        cleared = 0
        for row in rows:
            brief_ref = str(row["brief_ref"] or "")
            if brief_ref:
                try:
                    Path(brief_ref).unlink(missing_ok=True)
                except OSError:
                    pass
            connection.execute(
                "UPDATE explorations SET brief_ref = NULL WHERE exploration_id = ?",
                (row["exploration_id"],),
            )
            cleared += 1
    return cleared

def _delete_exploration_artifacts(record: dict[str, Any]) -> None:
    settings = get_settings()
    output_dir = (settings.data_dir / "digest-output").resolve()
    exploration_id = str(record.get("exploration_id") or "").strip()
    paths: set[Path] = set()
    brief_ref = str(record.get("brief_ref") or "").strip()
    if brief_ref:
        paths.add(Path(brief_ref))
    if exploration_id:
        paths.update(output_dir.glob(f"exploration-{exploration_id}.*"))
    for path in paths:
        _unlink_if_under(path, output_dir)

def _unlink_if_under(path: Path, parent: Path) -> None:
    try:
        resolved_path = path.resolve()
    except OSError:
        return
    if parent not in (resolved_path, *resolved_path.parents):
        return
    try:
        resolved_path.unlink(missing_ok=True)
    except OSError:
        pass

def _hide_standalone_topic_if_fully_deleted(connection: sqlite3.Connection, topic_id: str) -> None:
    if not topic_id:
        return
    topic = connection.execute(
        "SELECT schedule, profile_json FROM topic_profiles WHERE topic_id = ?",
        (topic_id,),
    ).fetchone()
    if topic is None or str(topic["schedule"] or "").strip():
        return
    active_count = int(
        connection.execute(
            "SELECT COUNT(*) AS count FROM explorations WHERE topic_id = ? AND deleted_at IS NULL",
            (topic_id,),
        ).fetchone()["count"]
    )
    if active_count:
        return
    _set_topic_deleted(connection, topic_id, topic, deleted=True)

def _restore_topic_after_exploration_undo(connection: sqlite3.Connection, topic_id: str) -> None:
    if not topic_id:
        return
    topic = connection.execute(
        "SELECT schedule, profile_json FROM topic_profiles WHERE topic_id = ?",
        (topic_id,),
    ).fetchone()
    if topic is None or str(topic["schedule"] or "").strip():
        return
    _set_topic_deleted(connection, topic_id, topic, deleted=False)

def _delete_standalone_topic_if_orphaned(connection: sqlite3.Connection, topic_id: str) -> None:
    if not topic_id:
        return
    topic = connection.execute(
        "SELECT schedule, profile_json FROM topic_profiles WHERE topic_id = ?",
        (topic_id,),
    ).fetchone()
    if topic is None or str(topic["schedule"] or "").strip():
        return
    remaining_count = int(
        connection.execute(
            "SELECT COUNT(*) AS count FROM explorations WHERE topic_id = ?",
            (topic_id,),
        ).fetchone()["count"]
    )
    if remaining_count:
        return
    try:
        connection.execute("DELETE FROM exploration_feedback WHERE topic_id = ?", (topic_id,))
        connection.execute("UPDATE refinement_sessions SET topic_id = NULL WHERE topic_id = ?", (topic_id,))
        connection.execute("DELETE FROM promoted_sources WHERE topic_id = ?", (topic_id,))
        connection.execute("DELETE FROM topic_profiles WHERE topic_id = ?", (topic_id,))
    except sqlite3.IntegrityError as exc:
        logger.warning(
            "Failed to delete standalone topic_profile '%s' due to constraint violation: %s",
            topic_id,
            exc,
        )

def _set_topic_deleted(connection: sqlite3.Connection, topic_id: str, topic: sqlite3.Row, *, deleted: bool) -> None:
    try:
        profile = json.loads(str(topic["profile_json"] or "{}"))
    except json.JSONDecodeError:
        profile = {}
    if not isinstance(profile, dict):
        profile = {}
    profile["deleted"] = deleted
    profile["archived"] = deleted
    if deleted:
        profile["status"] = "deleted"
    elif profile.get("status") == "deleted":
        profile["status"] = "active"
    now = utc_now()
    connection.execute(
        """
        UPDATE topic_profiles
        SET profile_json = ?,
            updated_at = ?
        WHERE topic_id = ?
        """,
        (json.dumps(profile, sort_keys=True), now, topic_id),
    )

def _exploration_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    try:
        source_selection = json.loads(record.pop("source_selection_json") or "{}")
    except json.JSONDecodeError:
        source_selection = {}
    record["source_selection"] = source_selection if isinstance(source_selection, dict) else {}
    try:
        progress = json.loads(record.pop("progress_json") or "{}")
    except json.JSONDecodeError:
        progress = {}
    record["progress"] = progress if isinstance(progress, dict) else {}
    record["emailed"] = bool(record.get("emailed"))
    record["research_version"] = record.get("research_version") or 1
    return record
