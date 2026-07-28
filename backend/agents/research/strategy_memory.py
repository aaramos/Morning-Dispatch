"""Strategy memory with bounded evidence, decay, and protected mutations."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Dict, Mapping, Optional, Tuple

from backend.agents.research.policy import apply_strategy_delta
from backend.agents.research.types import (
    ChangeAuthority,
    SearchStrategyVersion,
    StrategyDelta,
    StrategyMutationResult,
)
from backend.app.db.core import connect, new_id, utc_now

ALLOWED_SIGNAL_TYPES = {
    "too_repetitive",
    "off_topic",
    "useful_angle",
    "weak_source",
    "strong_source",
    "too_stale",
    "rating",
    "feedback_reason",
}
_MAX_SIGNAL_VALUE_CHARS = 160
_MAX_METADATA_ITEMS = 12


def _bounded_text(value: object, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _safe_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    for raw_key, value in list((metadata or {}).items())[:_MAX_METADATA_ITEMS]:
        key = _bounded_text(raw_key, 64)
        if not key:
            continue
        if value is None or isinstance(value, (bool, int, float)):
            safe[key] = value
        elif isinstance(value, str):
            safe[key] = _bounded_text(value, 200)
        elif isinstance(value, list):
            safe[key] = [_bounded_text(item, 80) for item in value[:10]]
    return safe


def record_strategy_evidence(
    topic_id: str,
    signal_type: str,
    signal_value: str,
    weight: float = 1.0,
    *,
    source_exploration_id: str | None = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist one bounded evidence event and return its sanitized record."""
    normalized_type = _bounded_text(signal_type, 64).casefold()
    if normalized_type not in ALLOWED_SIGNAL_TYPES:
        raise ValueError("Unsupported strategy evidence signal type")
    normalized_value = _bounded_text(signal_value, _MAX_SIGNAL_VALUE_CHARS)
    if not normalized_value:
        raise ValueError("Strategy evidence requires a signal value")
    numeric_weight = float(weight)
    if not math.isfinite(numeric_weight):
        raise ValueError("Strategy evidence weight must be finite")
    numeric_weight = round(max(0.0, min(1.0, numeric_weight)), 4)
    record = {
        "evidence_id": new_id(),
        "topic_id": topic_id,
        "signal_type": normalized_type,
        "signal_value": normalized_value,
        "weight": numeric_weight,
        "source_exploration_id": source_exploration_id,
        "metadata": _safe_metadata(metadata),
        "created_at": utc_now(),
    }
    with connect() as conn:
        if source_exploration_id:
            duplicate_count = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM strategy_memory_evidence
                WHERE topic_id = ? AND source_exploration_id = ?
                  AND signal_type = ? AND signal_value = ?
                """,
                (
                    topic_id,
                    source_exploration_id,
                    normalized_type,
                    normalized_value,
                ),
            ).fetchone()
            if duplicate_count is not None and int(duplicate_count["count"]) >= 3:
                raise ValueError("Duplicate strategy evidence limit reached")
        conn.execute(
            """
            INSERT INTO strategy_memory_evidence (
              evidence_id, topic_id, signal_type, signal_value, weight,
              source_exploration_id, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["evidence_id"],
                topic_id,
                normalized_type,
                normalized_value,
                numeric_weight,
                source_exploration_id,
                json.dumps(record["metadata"], sort_keys=True),
                record["created_at"],
            ),
        )
    return record


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone(UTC)


def _evidence_weight(
    *,
    base_weight: float,
    created_at: str,
    now: datetime,
    half_life_days: float,
    max_age_days: float,
) -> float:
    age_days = max(0.0, (now - _parse_time(created_at)).total_seconds() / 86_400)
    if age_days > max_age_days:
        return 0.0
    return float(base_weight) * (0.5 ** (age_days / half_life_days))


def _forbidden_keyword(profile: Mapping[str, Any], value: str) -> bool:
    normalized = value.casefold()
    forbidden = {
        str(item).strip().casefold()
        for key in ("exclusions", "negative_constraints", "forbidden_entities")
        for item in profile.get(key, [])
        if str(item).strip()
    }
    return normalized in forbidden


def evaluate_memory_evolution(
    current_strategy: SearchStrategyVersion,
    evidence_threshold: float = 3.0,
    *,
    half_life_days: float = 30.0,
    max_age_days: float = 180.0,
    now: datetime | None = None,
) -> Tuple[SearchStrategyVersion, StrategyMutationResult]:
    """Create one bounded challenger when fresh decayed evidence clears threshold."""
    if evidence_threshold <= 0:
        raise ValueError("evidence_threshold must be positive")
    if half_life_days <= 0 or max_age_days <= 0:
        raise ValueError("Evidence decay windows must be positive")
    learning = dict(current_strategy.query_configs.get("learning") or {})
    cutoff = str(learning.get("evidence_cutoff") or "")
    cutoff_id = str(learning.get("evidence_cutoff_id") or "")
    query = """
        SELECT *
        FROM strategy_memory_evidence
        WHERE topic_id = ?
    """
    values: list[Any] = [current_strategy.topic_id]
    if cutoff:
        query += " AND (created_at > ? OR (created_at = ? AND evidence_id > ?))"
        values.extend((cutoff, cutoff, cutoff_id))
    query += " ORDER BY created_at, evidence_id"
    with connect() as conn:
        rows = conn.execute(query, tuple(values)).fetchall()
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    totals: Dict[tuple[str, str], float] = defaultdict(float)
    latest_evidence_at = cutoff
    latest_evidence_id = cutoff_id
    for row in rows:
        effective = _evidence_weight(
            base_weight=float(row["weight"]),
            created_at=str(row["created_at"]),
            now=current_time,
            half_life_days=half_life_days,
            max_age_days=max_age_days,
        )
        totals[(str(row["signal_type"]), str(row["signal_value"]))] += effective
        row_cursor = (str(row["created_at"]), str(row["evidence_id"]))
        if row_cursor > (latest_evidence_at, latest_evidence_id):
            latest_evidence_at, latest_evidence_id = row_cursor

    delta = StrategyDelta()
    profile = current_strategy.profile_snapshot
    for (signal_type, signal_value), effective_weight in totals.items():
        # Sub-minute decay must not make a just-recorded threshold unattainable.
        if effective_weight + 0.001 < float(evidence_threshold):
            continue
        if signal_type in {"too_repetitive", "off_topic"}:
            if signal_value not in delta.remove_keywords:
                delta.remove_keywords.append(signal_value)
        elif signal_type == "useful_angle":
            if (
                not _forbidden_keyword(profile, signal_value)
                and signal_value not in delta.add_keywords
            ):
                delta.add_keywords.append(signal_value)
        elif signal_type == "weak_source":
            delta.adjust_sources[signal_value] = False
        elif signal_type == "strong_source":
            current_weight = float(
                current_strategy.query_configs.get("source_weights", {}).get(
                    signal_value,
                    1.0,
                )
            )
            delta.weight_adjustments[signal_value] = min(1.5, current_weight + 0.1)

    if not (
        delta.add_keywords
        or delta.remove_keywords
        or delta.adjust_sources
        or delta.weight_adjustments
    ):
        return current_strategy, StrategyMutationResult()

    delta.reasoning = (
        "Fresh feedback evidence cleared the configured decayed-weight threshold."
    )
    candidate, result = apply_strategy_delta(
        current_strategy,
        delta,
        authority=ChangeAuthority.AGENT,
    )
    if not result.applied_changes:
        return current_strategy, result
    candidate.is_active = False
    candidate.query_configs.setdefault("learning", {})["evidence_cutoff"] = (
        latest_evidence_at
    )
    candidate.query_configs["learning"]["evidence_cutoff_id"] = latest_evidence_id
    candidate.query_configs["learning"]["evidence_threshold"] = float(
        evidence_threshold
    )
    candidate.query_configs["learning"]["half_life_days"] = float(half_life_days)
    return candidate, result
