"""Database access layer for research domain models and strategy versioning."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from backend.agents.research.types import (
    BriefEvaluation,
    PlannerAction,
    PlannerActionKind,
    QueryAttempt,
    ResearchUncertainty,
    SearchStrategyVersion,
    UncertaintyKind,
    UncertaintyState,
)
from backend.app.db.core import connect, new_id, utc_now


def create_research_session(statement: str, profile_snapshot: Dict[str, Any], topic_id: Optional[str] = None) -> Dict[str, Any]:
    session_id = new_id()
    now = utc_now()

    with connect() as conn:
        conn.execute(
            """
            INSERT INTO research_sessions (session_id, statement, profile_json, status, topic_id, research_version, created_at, updated_at)
            VALUES (?, ?, ?, 'active', ?, 2, ?, ?)
            """,
            (session_id, statement, json.dumps(profile_snapshot), topic_id, now, now),
        )
        conn.commit()

    return {
        "session_id": session_id,
        "statement": statement,
        "profile": profile_snapshot,
        "status": "active",
        "topic_id": topic_id,
        "research_version": 2,
        "created_at": now,
        "updated_at": now,
    }


def get_research_session(session_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM research_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

    if not row:
        return None

    return {
        "session_id": row["session_id"],
        "statement": row["statement"],
        "profile": json.loads(row["profile_json"]),
        "status": row["status"],
        "topic_id": row["topic_id"],
        "research_version": row["research_version"] if "research_version" in row.keys() else 2,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def save_uncertainty(session_id: str, uncertainty: ResearchUncertainty) -> None:
    now = utc_now()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO research_uncertainties
            (uncertainty_id, session_id, kind, target, purpose_key, question, reason, gain, state, answer, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uncertainty.id,
                session_id,
                uncertainty.kind.value if isinstance(uncertainty.kind, UncertaintyKind) else uncertainty.kind,
                uncertainty.target,
                uncertainty.purpose_key,
                uncertainty.question,
                uncertainty.reason,
                uncertainty.expected_information_gain,
                uncertainty.state.value if isinstance(uncertainty.state, UncertaintyState) else uncertainty.state,
                uncertainty.answer,
                now,
                now,
            ),
        )
        conn.commit()


def list_uncertainties(session_id: str) -> List[ResearchUncertainty]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM research_uncertainties WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()

    result = []
    for r in rows:
        result.append(
            ResearchUncertainty(
                id=r["uncertainty_id"],
                kind=UncertaintyKind(r["kind"]),
                target=r["target"],
                purpose_key=r["purpose_key"] if "purpose_key" in r.keys() else f"{r['kind']}:{r['target']}",
                question=r["question"],
                reason=r["reason"],
                expected_information_gain=r["gain"],
                state=UncertaintyState(r["state"]),
                answer=r["answer"],
            )
        )
    return result


def record_agent_action(session_id: str, action: PlannerAction) -> None:
    now = utc_now()
    delta_str = json.dumps(action.strategy_delta.__dict__) if action.strategy_delta else None
    unc_id = action.uncertainty.id if action.uncertainty else None

    with connect() as conn:
        conn.execute(
            """
            INSERT INTO agent_actions
            (action_id, session_id, action_kind, uncertainty_id, delta_json, profile_patch_json,
             metrics_json, confidence, summary, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                action.id or new_id(),
                session_id,
                action.action_kind.value if isinstance(action.action_kind, PlannerActionKind) else action.action_kind,
                unc_id,
                delta_str,
                json.dumps(action.profile_patch, sort_keys=True),
                json.dumps(action.metrics, sort_keys=True),
                action.confidence,
                action.summary,
                now,
            ),
        )
        conn.commit()


def update_research_session(
    session_id: str,
    *,
    profile: Dict[str, Any] | None = None,
    status: str | None = None,
) -> Optional[Dict[str, Any]]:
    existing = get_research_session(session_id)
    if existing is None:
        return None
    next_profile = existing["profile"] if profile is None else profile
    next_status = existing["status"] if status is None else status
    now = utc_now()
    with connect() as conn:
        conn.execute(
            """
            UPDATE research_sessions
            SET profile_json = ?, status = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (json.dumps(next_profile, sort_keys=True), next_status, now, session_id),
        )
    return get_research_session(session_id)


def list_agent_actions(session_id: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_actions WHERE session_id = ? ORDER BY created_at, action_id",
            (session_id,),
        ).fetchall()
    return [
        {
            "id": row["action_id"],
            "session_id": row["session_id"],
            "action_kind": row["action_kind"],
            "uncertainty_id": row["uncertainty_id"],
            "strategy_delta": json.loads(row["delta_json"]) if row["delta_json"] else None,
            "profile_patch": json.loads(row["profile_patch_json"] or "{}"),
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "confidence": row["confidence"],
            "summary": row["summary"],
            "timestamp": row["created_at"],
        }
        for row in rows
    ]


def save_strategy_version(strategy: SearchStrategyVersion) -> None:
    with connect() as conn:
        existing = conn.execute(
            "SELECT * FROM strategy_versions WHERE version_id = ?",
            (strategy.version_id,),
        ).fetchone()
        immutable_payload = (
            strategy.topic_id,
            int(strategy.version_number),
            json.dumps(strategy.profile_snapshot, sort_keys=True),
            json.dumps(strategy.query_configs, sort_keys=True),
            strategy.created_at,
        )
        if existing is not None:
            persisted_payload = (
                existing["topic_id"],
                int(existing["version_number"]),
                json.dumps(json.loads(existing["profile_json"]), sort_keys=True),
                json.dumps(json.loads(existing["query_configs"]), sort_keys=True),
                existing["created_at"],
            )
            if persisted_payload != immutable_payload:
                raise ValueError("Strategy versions are immutable once persisted")
            if strategy.is_active and not bool(existing["is_active"]):
                _activate_strategy_version(
                    conn,
                    strategy.topic_id,
                    strategy.version_id,
                    reason="reactivated",
                )
            return
        collision = conn.execute(
            """
            SELECT version_id
            FROM strategy_versions
            WHERE topic_id = ? AND version_number = ?
            """,
            (strategy.topic_id, strategy.version_number),
        ).fetchone()
        if collision is not None:
            raise ValueError(
                "A different immutable strategy already uses this version number"
            )
        previous = conn.execute(
            """
            SELECT version_id
            FROM strategy_versions
            WHERE topic_id = ? AND is_active = 1
            """,
            (strategy.topic_id,),
        ).fetchone()
        now = utc_now()
        if strategy.is_active:
            conn.execute(
                """
                UPDATE strategy_versions
                SET is_active = 0, deactivated_at = ?
                WHERE topic_id = ? AND is_active = 1
                """,
                (now, strategy.topic_id),
            )
        conn.execute(
            """
            INSERT INTO strategy_versions
            (version_id, topic_id, version_number, profile_json, query_configs, is_active, created_at, deactivated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                strategy.version_id,
                strategy.topic_id,
                strategy.version_number,
                immutable_payload[2],
                immutable_payload[3],
                1 if strategy.is_active else 0,
                strategy.created_at,
                strategy.deactivated_at,
            ),
        )
        if strategy.is_active:
            _record_activation(
                conn,
                topic_id=strategy.topic_id,
                from_version_id=(
                    str(previous["version_id"]) if previous is not None else None
                ),
                to_version_id=strategy.version_id,
                reason="created",
            )
        conn.commit()


def get_active_strategy_version(topic_id: str) -> Optional[SearchStrategyVersion]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_versions WHERE topic_id = ? AND is_active = 1",
            (topic_id,),
        ).fetchone()

    if not row:
        return None

    return _strategy_from_row(row)


def get_strategy_version(
    topic_id: str,
    version_id: str,
) -> Optional[SearchStrategyVersion]:
    with connect() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM strategy_versions
            WHERE topic_id = ? AND version_id = ?
            """,
            (topic_id, version_id),
        ).fetchone()
    return _strategy_from_row(row) if row else None


def _strategy_from_row(row: Any) -> SearchStrategyVersion:
    return SearchStrategyVersion(
        version_id=row["version_id"],
        topic_id=row["topic_id"],
        version_number=row["version_number"],
        created_at=row["created_at"],
        profile_snapshot=json.loads(row["profile_json"]),
        query_configs=json.loads(row["query_configs"]),
        is_active=bool(row["is_active"]),
        deactivated_at=row["deactivated_at"],
    )


def list_strategy_versions(topic_id: str) -> List[SearchStrategyVersion]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM strategy_versions
            WHERE topic_id = ?
            ORDER BY version_number DESC, created_at DESC
            """,
            (topic_id,),
        ).fetchall()
    return [
        _strategy_from_row(row)
        for row in rows
    ]


def activate_strategy_version(
    topic_id: str,
    version_id: str,
    *,
    reason: str = "manual",
) -> Optional[SearchStrategyVersion]:
    with connect() as conn:
        if not _activate_strategy_version(conn, topic_id, version_id, reason=reason):
            return None
    return get_active_strategy_version(topic_id)


def _activate_strategy_version(
    conn: Any,
    topic_id: str,
    version_id: str,
    *,
    reason: str,
) -> bool:
    target = conn.execute(
        """
        SELECT version_id
        FROM strategy_versions
        WHERE topic_id = ? AND version_id = ?
        """,
        (topic_id, version_id),
    ).fetchone()
    if target is None:
        return False
    current = conn.execute(
        """
        SELECT version_id
        FROM strategy_versions
        WHERE topic_id = ? AND is_active = 1
        """,
        (topic_id,),
    ).fetchone()
    current_id = str(current["version_id"]) if current is not None else None
    if current_id == version_id:
        return True
    now = utc_now()
    conn.execute(
        """
        UPDATE strategy_versions
        SET is_active = 0, deactivated_at = ?
        WHERE topic_id = ? AND is_active = 1
        """,
        (now, topic_id),
    )
    conn.execute(
        """
        UPDATE strategy_versions
        SET is_active = 1, deactivated_at = NULL
        WHERE topic_id = ? AND version_id = ?
        """,
        (topic_id, version_id),
    )
    _record_activation(
        conn,
        topic_id=topic_id,
        from_version_id=current_id,
        to_version_id=version_id,
        reason=reason,
    )
    return True


def _record_activation(
    conn: Any,
    *,
    topic_id: str,
    from_version_id: str | None,
    to_version_id: str,
    reason: str,
) -> None:
    conn.execute(
        """
        INSERT INTO strategy_activation_events (
          activation_id, topic_id, from_version_id, to_version_id, reason, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            new_id(),
            topic_id,
            from_version_id,
            to_version_id,
            " ".join(str(reason or "manual").split())[:80],
            utc_now(),
        ),
    )


def record_query_attempt(
    attempt: QueryAttempt,
    *,
    observation: Dict[str, Any] | None = None,
    budget: Dict[str, Any] | None = None,
    adopted: bool = False,
    error_detail: str | None = None,
) -> None:
    now = utc_now()
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO query_attempts
            (attempt_id, session_id, source, query, intent, parent_attempt_id,
             mutation_type, expected_gain, measured_count, stop_reason,
             included_count, observation_json, budget_json, adopted, error_detail,
             included_story_ids_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?)
            """,
            (
                attempt.attempt_id or new_id(),
                attempt.session_id,
                attempt.source,
                _safe_query_text(attempt.query),
                attempt.intent,
                attempt.parent_attempt_id,
                attempt.mutation_type,
                attempt.expected_gain,
                attempt.measured_count,
                attempt.stop_reason,
                attempt.included_count,
                json.dumps(observation or {}, sort_keys=True),
                json.dumps(budget or {}, sort_keys=True),
                int(adopted),
                _safe_query_error(error_detail),
                now,
            ),
        )
        conn.commit()


def update_query_attempt_budget(
    attempt_id: str,
    updates: Dict[str, Any],
) -> None:
    """Merge bounded revision evidence into an existing attempt budget."""
    if not updates:
        return
    with connect() as conn:
        row = conn.execute(
            "SELECT budget_json FROM query_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        if row is None:
            return
        try:
            budget = json.loads(row["budget_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            budget = {}
        if not isinstance(budget, dict):
            budget = {}
        budget.update(updates)
        conn.execute(
            "UPDATE query_attempts SET budget_json = ? WHERE attempt_id = ?",
            (json.dumps(budget, sort_keys=True), attempt_id),
        )
        conn.commit()


def mark_query_attempt_adopted(attempt_id: str) -> None:
    """Make one attempt the final adopted query for its source execution."""
    with connect() as conn:
        row = conn.execute(
            "SELECT session_id, source FROM query_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        if row is None:
            return
        conn.execute(
            """
            UPDATE query_attempts
            SET adopted = CASE WHEN attempt_id = ? THEN 1 ELSE 0 END
            WHERE session_id = ? AND source = ?
            """,
            (attempt_id, row["session_id"], row["source"]),
        )


def attribute_query_attempt_inclusions(
    attempt_story_ids: Dict[str, List[str]],
) -> None:
    """Persist final brief-story attribution after downstream filtering."""
    with connect() as conn:
        for attempt_id, raw_story_ids in attempt_story_ids.items():
            story_ids = list(
                dict.fromkeys(
                    str(value).strip()
                    for value in raw_story_ids
                    if str(value).strip()
                )
            )[:500]
            conn.execute(
                """
                UPDATE query_attempts
                SET included_count = ?,
                    included_story_ids_json = ?
                WHERE attempt_id = ?
                """,
                (
                    len(story_ids),
                    json.dumps(story_ids, sort_keys=True),
                    attempt_id,
                ),
            )


def list_query_attempt_records(session_id: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM query_attempts WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()
    records: List[Dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        for key, column, fallback in (
            ("observation", "observation_json", {}),
            ("budget", "budget_json", {}),
            ("included_story_ids", "included_story_ids_json", []),
        ):
            try:
                record[key] = json.loads(record.pop(column) or json.dumps(fallback))
            except json.JSONDecodeError:
                record[key] = fallback
        record["adopted"] = bool(record.get("adopted"))
        records.append(record)
    return records


def _safe_query_error(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value)
    for marker in ("api_key=", "apikey=", "token=", "access_token="):
        start = text.casefold().find(marker)
        if start >= 0:
            end = text.find(" ", start)
            end = len(text) if end < 0 else end
            text = text[: start + len(marker)] + "[redacted]" + text[end:]
    return text[:240]


def _safe_query_text(value: str) -> str:
    text = str(value or "")
    for marker in (
        "api_key=",
        "apikey=",
        "token=",
        "access_token=",
        "client_secret=",
    ):
        start = text.casefold().find(marker)
        if start >= 0:
            end = text.find(" ", start)
            end = len(text) if end < 0 else end
            text = text[: start + len(marker)] + "[redacted]" + text[end:]
    return text[:500]


def list_query_attempts(session_id: str) -> List[QueryAttempt]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM query_attempts WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()

    result = []
    for r in rows:
        result.append(
            QueryAttempt(
                attempt_id=r["attempt_id"],
                session_id=r["session_id"],
                source=r["source"],
                query=r["query"],
                intent=r["intent"],
                parent_attempt_id=r["parent_attempt_id"],
                mutation_type=r["mutation_type"],
                expected_gain=r["expected_gain"],
                measured_count=r["measured_count"],
                stop_reason=r["stop_reason"],
                included_count=r["included_count"],
            )
        )
    return result


def save_brief_evaluation(evaluation: BriefEvaluation) -> None:
    with connect() as conn:
        existing = conn.execute(
            "SELECT evaluation_id FROM brief_evaluations WHERE exploration_id = ?",
            (evaluation.exploration_id,),
        ).fetchone()
        if existing is not None:
            conn.execute(
                """
                UPDATE brief_evaluations
                SET objective_coverage = ?, evidence_quality = ?,
                    source_diversity = ?, duplication_score = ?,
                    uniqueness_score = ?, novelty_score = ?,
                    unsupported_claim_rate = ?, query_efficiency = ?,
                    source_failure_rate = ?, reading_target_adherence = ?,
                    user_feedback_score = ?, model_cost = ?,
                    time_cost_seconds = ?, composite_score = ?,
                    metrics_json = ?, user_rating = ?, feedback_reason = ?,
                    evaluated_at = ?
                WHERE exploration_id = ?
                """,
                (
                    evaluation.objective_coverage,
                    evaluation.evidence_quality,
                    evaluation.source_diversity,
                    evaluation.duplication_score,
                    evaluation.uniqueness_score,
                    evaluation.novelty_score,
                    evaluation.unsupported_claim_rate,
                    evaluation.query_efficiency,
                    evaluation.source_failure_rate,
                    evaluation.reading_target_adherence,
                    evaluation.user_feedback_score,
                    evaluation.model_cost,
                    evaluation.time_cost_seconds,
                    evaluation.composite_score,
                    json.dumps(evaluation.metrics, sort_keys=True),
                    evaluation.user_rating,
                    evaluation.feedback_reason,
                    evaluation.evaluated_at,
                    evaluation.exploration_id,
                ),
            )
            return
        conn.execute(
            """
            INSERT INTO brief_evaluations
            (evaluation_id, exploration_id, objective_coverage, evidence_quality,
             source_diversity, duplication_score, uniqueness_score, novelty_score,
             unsupported_claim_rate, query_efficiency, source_failure_rate,
             reading_target_adherence, user_feedback_score, model_cost,
             time_cost_seconds, composite_score, metrics_json, user_rating,
             feedback_reason, evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evaluation.evaluation_id or new_id(),
                evaluation.exploration_id,
                evaluation.objective_coverage,
                evaluation.evidence_quality,
                evaluation.source_diversity,
                evaluation.duplication_score,
                evaluation.uniqueness_score,
                evaluation.novelty_score,
                evaluation.unsupported_claim_rate,
                evaluation.query_efficiency,
                evaluation.source_failure_rate,
                evaluation.reading_target_adherence,
                evaluation.user_feedback_score,
                evaluation.model_cost,
                evaluation.time_cost_seconds,
                evaluation.composite_score,
                json.dumps(evaluation.metrics, sort_keys=True),
                evaluation.user_rating,
                evaluation.feedback_reason,
                evaluation.evaluated_at,
            ),
        )
        conn.commit()


def get_brief_evaluation(exploration_id: str) -> Optional[BriefEvaluation]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM brief_evaluations WHERE exploration_id = ?",
            (exploration_id,),
        ).fetchone()

    if not row:
        return None

    return BriefEvaluation(
        evaluation_id=row["evaluation_id"],
        exploration_id=row["exploration_id"],
        objective_coverage=row["objective_coverage"],
        evidence_quality=row["evidence_quality"],
        source_diversity=row["source_diversity"],
        duplication_score=row["duplication_score"],
        uniqueness_score=row["uniqueness_score"],
        novelty_score=row["novelty_score"],
        unsupported_claim_rate=row["unsupported_claim_rate"],
        query_efficiency=row["query_efficiency"],
        source_failure_rate=row["source_failure_rate"],
        reading_target_adherence=row["reading_target_adherence"],
        user_feedback_score=row["user_feedback_score"],
        model_cost=row["model_cost"],
        time_cost_seconds=row["time_cost_seconds"],
        composite_score=row["composite_score"],
        metrics=json.loads(row["metrics_json"] or "{}"),
        user_rating=row["user_rating"],
        feedback_reason=row["feedback_reason"],
        evaluated_at=row["evaluated_at"],
    )


def update_brief_evaluation_feedback(
    exploration_id: str,
    *,
    user_rating: int,
    feedback_reason: str | None,
) -> Optional[BriefEvaluation]:
    feedback_score = round((int(user_rating) - 1) / 4.0, 4)
    with connect() as conn:
        existing = conn.execute(
            """
            SELECT composite_score, user_feedback_score
            FROM brief_evaluations
            WHERE exploration_id = ?
            """,
            (exploration_id,),
        ).fetchone()
        if existing is None:
            return None
        previous_feedback = (
            float(existing["user_feedback_score"])
            if existing["user_feedback_score"] is not None
            else 0.5
        )
        composite_score = max(
            0.0,
            min(
                1.0,
                float(existing["composite_score"])
                - (0.10 * previous_feedback)
                + (0.10 * feedback_score),
            ),
        )
        result = conn.execute(
            """
            UPDATE brief_evaluations
            SET user_rating = ?, feedback_reason = ?, user_feedback_score = ?,
                composite_score = ?
            WHERE exploration_id = ?
            """,
            (
                int(user_rating),
                feedback_reason,
                feedback_score,
                round(composite_score, 4),
                exploration_id,
            ),
        )
        if result.rowcount == 0:
            return None
    return get_brief_evaluation(exploration_id)


def save_strategy_experiment_result(
    *,
    topic_id: str,
    champion_version_id: str,
    challenger_version_id: str,
    comparison_key: str,
    champion_score: float,
    challenger_score: float,
) -> None:
    if not 0.0 <= float(champion_score) <= 1.0:
        raise ValueError("champion_score must be between 0 and 1")
    if not 0.0 <= float(challenger_score) <= 1.0:
        raise ValueError("challenger_score must be between 0 and 1")
    with connect() as conn:
        existing = conn.execute(
            """
            SELECT *
            FROM strategy_experiment_results
            WHERE challenger_version_id = ? AND comparison_key = ?
            """,
            (challenger_version_id, comparison_key),
        ).fetchone()
        if existing is not None:
            same = (
                str(existing["topic_id"]) == topic_id
                and str(existing["champion_version_id"]) == champion_version_id
                and float(existing["champion_score"]) == float(champion_score)
                and float(existing["challenger_score"]) == float(challenger_score)
            )
            if not same:
                raise ValueError("Experiment comparison records are immutable")
            return
        conn.execute(
            """
            INSERT INTO strategy_experiment_results (
              experiment_id, topic_id, champion_version_id, challenger_version_id,
              comparison_key, champion_score, challenger_score, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id(),
                topic_id,
                champion_version_id,
                challenger_version_id,
                comparison_key,
                champion_score,
                challenger_score,
                utc_now(),
            ),
        )


def list_strategy_experiment_results(
    challenger_version_id: str,
) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM strategy_experiment_results
            WHERE challenger_version_id = ?
            ORDER BY created_at, comparison_key
            """,
            (challenger_version_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def save_brief_feedback(
    *,
    exploration_id: str,
    topic_id: str,
    rating: int,
    reason: str | None,
    note: str | None,
) -> Dict[str, Any]:
    if not 1 <= int(rating) <= 5:
        raise ValueError("rating must be between 1 and 5")
    now = utc_now()
    record = {
        "feedback_id": new_id(),
        "exploration_id": exploration_id,
        "topic_id": topic_id,
        "rating": int(rating),
        "reason": reason,
        "note": note,
        "created_at": now,
    }
    with connect() as conn:
        count = conn.execute(
            """
            SELECT COUNT(*) AS count
            FROM brief_feedback_evidence
            WHERE exploration_id = ?
            """,
            (exploration_id,),
        ).fetchone()
        if count is not None and int(count["count"]) >= 20:
            raise ValueError("feedback limit reached for this exploration")
        conn.execute(
            """
            INSERT INTO brief_feedback_evidence (
              feedback_id, exploration_id, topic_id, rating, reason, note, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["feedback_id"],
                record["exploration_id"],
                record["topic_id"],
                record["rating"],
                record["reason"],
                record["note"],
                record["created_at"],
            ),
        )
    return record


def list_brief_feedback(
    exploration_id: str,
    *,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM brief_feedback_evidence
            WHERE exploration_id = ?
            ORDER BY created_at DESC, feedback_id DESC
            LIMIT ?
            """,
            (exploration_id, max(1, min(int(limit), 100))),
        ).fetchall()
    return [dict(row) for row in rows]


def create_strategy_experiment(
    *,
    topic_id: str,
    champion_version_id: str,
    challenger_version_id: str,
    min_evaluations: int,
    min_improvement: float,
) -> Dict[str, Any]:
    if not 2 <= int(min_evaluations) <= 20:
        raise ValueError("min_evaluations must be between 2 and 20")
    if not 0.0 <= float(min_improvement) <= 0.5:
        raise ValueError("min_improvement must be between 0 and 0.5")
    if champion_version_id == challenger_version_id:
        raise ValueError("champion and challenger must be different versions")
    now = utc_now()
    with connect() as conn:
        for version_id in (champion_version_id, challenger_version_id):
            exists = conn.execute(
                """
                SELECT 1
                FROM strategy_versions
                WHERE topic_id = ? AND version_id = ?
                """,
                (topic_id, version_id),
            ).fetchone()
            if exists is None:
                raise ValueError("Experiment strategy version does not exist")
        existing = conn.execute(
            """
            SELECT *
            FROM strategy_experiments
            WHERE topic_id = ? AND status = 'active'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (topic_id,),
        ).fetchone()
        if (
            existing is not None
            and str(existing["champion_version_id"]) == champion_version_id
            and str(existing["challenger_version_id"]) == challenger_version_id
            and int(existing["min_evaluations"]) == int(min_evaluations)
            and float(existing["min_improvement"]) == float(min_improvement)
        ):
            return dict(existing)
        conn.execute(
            """
            UPDATE strategy_experiments
            SET status = 'cancelled', updated_at = ?
            WHERE topic_id = ? AND status = 'active'
            """,
            (now, topic_id),
        )
        experiment_id = new_id()
        conn.execute(
            """
            INSERT INTO strategy_experiments (
              experiment_id, topic_id, champion_version_id, challenger_version_id,
              status, min_evaluations, min_improvement, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)
            """,
            (
                experiment_id,
                topic_id,
                champion_version_id,
                challenger_version_id,
                int(min_evaluations),
                float(min_improvement),
                now,
                now,
            ),
        )
    return get_strategy_experiment(experiment_id) or {}


def get_strategy_experiment(experiment_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
    return dict(row) if row else None


def get_active_strategy_experiment(topic_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM strategy_experiments
            WHERE topic_id = ? AND status = 'active'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (topic_id,),
        ).fetchone()
    return dict(row) if row else None


def update_strategy_experiment_status(
    experiment_id: str,
    status: str,
) -> Optional[Dict[str, Any]]:
    if status not in {"active", "promoted", "rejected", "cancelled"}:
        raise ValueError("Unsupported experiment status")
    with connect() as conn:
        result = conn.execute(
            """
            UPDATE strategy_experiments
            SET status = ?, updated_at = ?
            WHERE experiment_id = ?
            """,
            (status, utc_now(), experiment_id),
        )
        if result.rowcount == 0:
            return None
    return get_strategy_experiment(experiment_id)


def create_strategy_experiment_pair(
    *,
    experiment_id: str,
    comparison_key: str,
) -> Dict[str, Any]:
    clean_key = " ".join(str(comparison_key or "").split())[:160]
    if not clean_key:
        raise ValueError("comparison_key is required")
    now = utc_now()
    with connect() as conn:
        existing = conn.execute(
            """
            SELECT *
            FROM strategy_experiment_pairs
            WHERE experiment_id = ? AND comparison_key = ?
            """,
            (experiment_id, clean_key),
        ).fetchone()
        if existing is not None:
            return dict(existing)
        pair_id = new_id()
        conn.execute(
            """
            INSERT INTO strategy_experiment_pairs (
              pair_id, experiment_id, comparison_key, status, created_at
            )
            VALUES (?, ?, ?, 'planned', ?)
            """,
            (pair_id, experiment_id, clean_key, now),
        )
    return get_strategy_experiment_pair(pair_id) or {}


def get_strategy_experiment_pair(pair_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM strategy_experiment_pairs WHERE pair_id = ?",
            (pair_id,),
        ).fetchone()
    return dict(row) if row else None


def update_strategy_experiment_pair(
    pair_id: str,
    *,
    status: str,
    champion_exploration_id: str | None = None,
    challenger_exploration_id: str | None = None,
    error_detail: str | None = None,
) -> Optional[Dict[str, Any]]:
    if status not in {"planned", "running", "complete", "failed"}:
        raise ValueError("Unsupported experiment pair status")
    completed_at = utc_now() if status in {"complete", "failed"} else None
    with connect() as conn:
        existing = conn.execute(
            "SELECT * FROM strategy_experiment_pairs WHERE pair_id = ?",
            (pair_id,),
        ).fetchone()
        if existing is None:
            return None
        conn.execute(
            """
            UPDATE strategy_experiment_pairs
            SET status = ?,
                champion_exploration_id = ?,
                challenger_exploration_id = ?,
                error_detail = ?,
                completed_at = ?
            WHERE pair_id = ?
            """,
            (
                status,
                champion_exploration_id
                if champion_exploration_id is not None
                else existing["champion_exploration_id"],
                challenger_exploration_id
                if challenger_exploration_id is not None
                else existing["challenger_exploration_id"],
                (
                    " ".join(str(error_detail or "").split())[:240]
                    if error_detail
                    else None
                ),
                completed_at,
                pair_id,
            ),
        )
    return get_strategy_experiment_pair(pair_id)


def list_strategy_experiment_pairs(
    experiment_id: str,
    *,
    status: str | None = None,
) -> List[Dict[str, Any]]:
    conditions = ["experiment_id = ?"]
    values: list[Any] = [experiment_id]
    if status is not None:
        conditions.append("status = ?")
        values.append(status)
    with connect() as conn:
        rows = conn.execute(
            f"""
            SELECT *
            FROM strategy_experiment_pairs
            WHERE {" AND ".join(conditions)}
            ORDER BY created_at, pair_id
            """,
            tuple(values),
        ).fetchall()
    return [dict(row) for row in rows]
