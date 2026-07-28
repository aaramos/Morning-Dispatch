"""Persistence for non-publishing Agentic V2 scheduled qualification runs."""

from __future__ import annotations

import json
from typing import Any

from .core import connect, new_id, utc_now

_JSON_FIELDS = {
    "query_lineage": "query_lineage_json",
    "evaluation": "evaluation_json",
    "model_metrics": "model_metrics_json",
    "source_metrics": "source_metrics_json",
}
_TERMINAL_STATUSES = {"complete", "blocked", "failed"}


def create_shadow_research_run(
    *,
    topic_id: str,
    production_exploration_id: str | None,
    candidate_limit: int,
    source_limit: int,
    model_call_limit: int,
) -> dict[str, Any]:
    shadow_run_id = new_id()
    now = utc_now()
    with connect() as connection:
        connection.execute(
            """
            INSERT INTO shadow_research_runs (
              shadow_run_id, topic_id, production_exploration_id,
              research_version, status, candidate_limit, source_limit,
              model_call_limit,
              created_at, started_at
            )
            VALUES (?, ?, ?, 2, 'planning', ?, ?, ?, ?, ?)
            """,
            (
                shadow_run_id,
                topic_id,
                production_exploration_id,
                int(candidate_limit),
                int(source_limit),
                int(model_call_limit),
                now,
                now,
            ),
        )
    record = get_shadow_research_run(shadow_run_id)
    if record is None:
        raise RuntimeError("Shadow research run was not created")
    return record


def update_shadow_research_run(
    shadow_run_id: str,
    *,
    status: str,
    shadow_exploration_id: str | None = None,
    research_session_id: str | None = None,
    query_lineage: list[dict[str, Any]] | None = None,
    evaluation: dict[str, Any] | None = None,
    model_metrics: dict[str, Any] | None = None,
    source_metrics: dict[str, Any] | None = None,
    duration_seconds: float | None = None,
    error_detail: str | None = None,
) -> dict[str, Any] | None:
    if status not in {"planning", "running", *_TERMINAL_STATUSES}:
        raise ValueError("Unsupported shadow run status")
    existing = get_shadow_research_run(shadow_run_id)
    if existing is None:
        return None
    values: dict[str, Any] = {
        "status": status,
        "shadow_exploration_id": shadow_exploration_id,
        "research_session_id": research_session_id,
        "duration_seconds": duration_seconds,
        "error_detail": error_detail,
        "finished_at": utc_now() if status in _TERMINAL_STATUSES else None,
    }
    for field, column in _JSON_FIELDS.items():
        value = {
            "query_lineage": query_lineage,
            "evaluation": evaluation,
            "model_metrics": model_metrics,
            "source_metrics": source_metrics,
        }[field]
        values[column] = json.dumps(value, sort_keys=True) if value is not None else None
    with connect() as connection:
        connection.execute(
            """
            UPDATE shadow_research_runs
            SET status = ?,
                shadow_exploration_id = COALESCE(?, shadow_exploration_id),
                research_session_id = COALESCE(?, research_session_id),
                query_lineage_json = COALESCE(?, query_lineage_json),
                evaluation_json = COALESCE(?, evaluation_json),
                model_metrics_json = COALESCE(?, model_metrics_json),
                source_metrics_json = COALESCE(?, source_metrics_json),
                duration_seconds = COALESCE(?, duration_seconds),
                error_detail = ?,
                finished_at = COALESCE(?, finished_at)
            WHERE shadow_run_id = ?
            """,
            (
                values["status"],
                values["shadow_exploration_id"],
                values["research_session_id"],
                values["query_lineage_json"],
                values["evaluation_json"],
                values["model_metrics_json"],
                values["source_metrics_json"],
                values["duration_seconds"],
                values["error_detail"],
                values["finished_at"],
                shadow_run_id,
            ),
        )
    return get_shadow_research_run(shadow_run_id)


def get_shadow_research_run(shadow_run_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM shadow_research_runs WHERE shadow_run_id = ?",
            (shadow_run_id,),
        ).fetchone()
    return _shadow_run_row(row) if row else None


def list_shadow_research_runs(
    *,
    topic_id: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    where = "WHERE topic_id = ?" if topic_id else ""
    values: tuple[Any, ...] = (topic_id, max(1, min(int(limit), 200))) if topic_id else (
        max(1, min(int(limit), 200)),
    )
    with connect() as connection:
        rows = connection.execute(
            f"""
            SELECT *
            FROM shadow_research_runs
            {where}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            values,
        ).fetchall()
    return [_shadow_run_row(row) for row in rows]


def shadow_research_summary() -> dict[str, Any]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM shadow_research_runs
            GROUP BY status
            """
        ).fetchall()
        latest = connection.execute(
            """
            SELECT *
            FROM shadow_research_runs
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()
    return {
        "counts": {str(row["status"]): int(row["count"]) for row in rows},
        "latest_run": _shadow_run_row(latest) if latest else None,
    }


def _shadow_run_row(row: Any) -> dict[str, Any]:
    record = dict(row)
    for field, column in _JSON_FIELDS.items():
        try:
            value = json.loads(record.pop(column) or ("[]" if field == "query_lineage" else "{}"))
        except json.JSONDecodeError:
            value = [] if field == "query_lineage" else {}
        record[field] = value
    return record
