from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from time import perf_counter
from typing import TYPE_CHECKING, Any, Iterable
from urllib.parse import urlparse

from backend.agents.agentic import AgentDecision
from backend.agents.inference_contract import (
    required_budget_exhausted,
    required_model_failure,
    required_model_unavailable,
)
from backend.agents.librarian.articles import ArticleFetchResult
from backend.agents.model import ModelClient, ModelClientError
from backend.agents.model.metrics import record_model_error_metric, record_model_response_metric
from backend.app.core.config import get_settings
from backend.app.core.prompt_loader import load_prompt
from backend.app.services.pipeline_budget import (
    ModelCallBudgetExceeded,
    claim_model_call_repair,
    configure_model_call_stage,
)

if TYPE_CHECKING:
    from backend.agents.discovery.types import TopicProfile

MAX_AUDIT_CANDIDATES = 150
RETRY_AUDIT_CANDIDATES = 4
# Audit candidates in small batches so each model response fits within its token
# budget. One all-candidates call overflows max_tokens on large pools, truncating
# the decision JSON mid-array (parse_error) and forcing the whole audit into a
# deterministic fallback.
AUDIT_CHUNK_SIZE = 20
# Required V2 audit responses must contain exactly one decision for every
# candidate. Keep those envelopes smaller than the legacy best-effort chunks so
# one malformed long response cannot block an otherwise healthy multi-source
# build.
REQUIRED_AUDIT_CHUNK_SIZE = 4
AUDIT_REASON_MAX_CHARS = 120
AUDIT_SUMMARY_MAX_CHARS = 160
AUDIT_DATE_MAX_CHARS = 10
AUDIT_CONSTRAINT_FAILURES = (
    "recency",
    "source_quality",
    "topic_fit",
    "duplicate",
    "thin_content",
)
URL_DATE_RE = re.compile(r"/(20\d{2})[/-](0?[1-9]|1[0-2])(?:[/-](0?[1-9]|[12]\d|3[01]))?")
SYNDICATED_AGGREGATOR_DOMAINS = {
    "finance.yahoo.com",
    "news.yahoo.com",
    "yahoo.com",
    "msn.com",
    "marketbeat.com",
}
LOW_QUALITY_DOMAINS = {
    "blog.maxthon.com",
    "katacoto.com",
    "marketgrowthreports.com",
}
SOCIAL_OR_VIDEO_DOMAINS = {
    "instagram.com",
    "threads.net",
    "youtube.com",
    "youtu.be",
}
MARKET_REPORT_PHRASES = (
    "market size",
    "market share",
    "market report",
    "market growth",
    "industry analysis",
    "forecast",
)
ENTITY_ALIASES = {
    "micron": ("micron", "mu"),
    "hynix": ("hynix", "sk hynix", "sk하이닉스", "하이닉스"),
    "kioxia": ("kioxia", "キオクシア"),
    "sandisk": ("sandisk", "sndk", "san disk"),
    "samsung": ("samsung", "samsung electronics", "삼성전자"),
    "tsmc": ("tsmc", "taiwan semiconductor", "台積電", "台积电"),
}


async def apply_source_audit(
    profile: TopicProfile | dict[str, Any],
    results: Iterable[ArticleFetchResult],
    *,
    lookback_hours: int | None,
    model_client: ModelClient | None = None,
    inference_run_id: str | None = None,
    max_candidates: int | None = None,
    low_yield: bool = False,
    required_inference: bool = False,
) -> tuple[list[ArticleFetchResult], list[AgentDecision], dict[str, Any]]:
    result_list = list(results)
    candidates = _candidate_indexes(result_list, max_candidates=max_candidates)
    summary = {
        "status": "skipped",
        "candidate_count": len(candidates),
        "included_count": len(candidates),
        "excluded_count": 0,
        "context_count": 0,
        "issues": [],
    }
    if not candidates:
        return result_list, [], summary

    settings = get_settings()
    client = model_client if model_client is not None else ModelClient.from_settings(settings)
    model_name = _client_model_name(client, settings.librarian_model) if client is not None else settings.librarian_model
    if client is None:
        if required_inference:
            raise required_model_unavailable("source_audit")
        return result_list, [
            AgentDecision(
                agent="source_audit",
                target="candidate_pool",
                decision="fallback",
                action="pass_through",
                reason="No model client was available, so source audit could not make judgment calls.",
                model_name=model_name,
                metadata={"candidate_count": len(candidates)},
            )
        ], {**summary, "status": "fallback"}

    cutoff = None
    if lookback_hours is not None:
        cutoff = datetime.now(UTC) - timedelta(hours=max(1, int(lookback_hours)))

    # Audit in small chunks so each model response stays within its token budget;
    # a single failing chunk degrades on its own instead of sinking the rest.
    profile_record = _profile_record(profile)
    chunk_size = REQUIRED_AUDIT_CHUNK_SIZE if required_inference else AUDIT_CHUNK_SIZE
    chunks = [candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)]
    if required_inference:
        try:
            configure_model_call_stage(
                "source_audit",
                planned_calls=len(chunks),
                repair_calls=1,
                downstream_reservations={"editorial": 2, "critic": 2},
            )
        except ModelCallBudgetExceeded as error:
            raise required_budget_exhausted("source_audit") from error
    merged_decisions: list[dict[str, Any]] = []
    summaries: list[str] = []
    total_elapsed_ms = 0
    model_ok_count = 0
    fallback_indexes: list[int] = []
    first_error: ModelClientError | None = None
    last_error: ModelClientError | None = None
    repair_available = True

    for position, chunk in enumerate(chunks):
        try:
            payload, elapsed_ms, repair_used = await _audit_chunk_with_retry(
                client,
                profile,
                result_list,
                chunk,
                lookback_hours=lookback_hours,
                inference_run_id=inference_run_id,
                low_yield=low_yield,
                position=position,
                required_inference=required_inference,
                allow_repair=(repair_available or not required_inference),
            )
            if required_inference and repair_used:
                repair_available = False
        except ModelCallBudgetExceeded as error:
            if required_inference:
                raise required_budget_exhausted("source_audit") from error
            raise
        except ModelClientError as error:
            if required_inference:
                raise required_model_failure(
                    "source_audit",
                    error,
                    attempts=int(getattr(error, "audit_attempts", 1)),
                ) from error
            first_error = first_error or error
            last_error = error
            # Deterministic fallback for just this chunk, so chunks that succeeded
            # are not discarded because one chunk's model call could not complete.
            for index in chunk:
                reason = _heuristic_exclusion_reason(profile_record, result_list[index])
                if reason:
                    merged_decisions.append(
                        {
                            "index": index,
                            "decision": "exclude",
                            "confidence": 0.72,
                            "constraint_failures": ["source_quality"],
                            "reason": reason,
                            "mode": "deterministic_fallback",
                        }
                    )
            fallback_indexes.extend(chunk)
            continue
        total_elapsed_ms += elapsed_ms
        model_ok_count += 1
        raw = payload.get("decisions") if isinstance(payload, dict) else None
        if isinstance(raw, list):
            merged_decisions.extend(raw)
        chunk_summary = payload.get("summary") if isinstance(payload, dict) else None
        if chunk_summary:
            summaries.append(str(chunk_summary))

    if model_ok_count == 0:
        # Every chunk failed — fall back exactly as the old all-or-nothing path did.
        error = last_error or ModelClientError("Source audit could not complete", status="model_error")
        return _heuristic_audit_result(
            profile,
            result_list,
            candidates,
            model_name=model_name,
            error=error,
            first_error=first_error if first_error is not error else None,
        )

    merged_payload = {"decisions": merged_decisions, "summary": " ".join(summaries)[:500]}
    updated, decisions, audit_summary = _apply_audit_payload(
        result_list,
        merged_payload,
        model_name=model_name,
        elapsed_ms=total_elapsed_ms,
        cutoff=cutoff,
    )
    audit_summary["candidate_count"] = len(candidates)
    if fallback_indexes:
        # Some chunks fell back to deterministic checks; report a partial audit
        # instead of overclaiming a clean model pass.
        audit_summary["status"] = "partial"
        audit_summary["fallback_count"] = len(fallback_indexes)
        note = (
            f"{len(fallback_indexes)} item(s) used deterministic source-quality checks "
            "because a model chunk could not complete."
        )
        existing = str(audit_summary.get("summary") or "").strip()
        audit_summary["summary"] = f"{existing} {note}".strip()
    return updated, decisions, audit_summary


def _audit_max_tokens(candidate_count: int) -> int:
    """Token budget sized to the chunk so the decision JSON is not truncated."""
    return max(900, min(4096, 256 + 130 * max(1, candidate_count)))


async def _audit_chunk_with_retry(
    client: ModelClient,
    profile: TopicProfile | dict[str, Any],
    result_list: list[ArticleFetchResult],
    chunk: list[int],
    *,
    lookback_hours: int | None,
    inference_run_id: str | None,
    low_yield: bool,
    position: int,
    required_inference: bool = False,
    allow_repair: bool = True,
) -> tuple[dict[str, Any], int, bool]:
    """Audit one chunk and perform one compact, bounded repair on failure.

    Raises ModelClientError when both the full and retry attempts fail, so the
    caller can apply its version-specific failure policy. Required V2 repair
    retains the complete original chunk; V1 keeps its legacy top-item retry.
    """
    try:
        payload, elapsed_ms = await _complete_audit(
            client,
            profile,
            result_list,
            chunk,
            lookback_hours=lookback_hours,
            inference_run_id=inference_run_id,
            article_id=f"source_audit_batch_{position}",
            max_tokens=_audit_max_tokens(len(chunk)),
            compact=False,
            low_yield=low_yield,
            required_inference=required_inference,
        )
        return payload, elapsed_ms, False
    except ModelClientError as first_error:
        if not allow_repair:
            first_error.audit_attempts = 1
            raise
        if required_inference:
            claim_model_call_repair("source_audit")
        retry_candidates = (
            list(chunk)
            if required_inference
            else _retry_candidate_indexes(result_list, chunk)
        )
        if not retry_candidates:
            raise
        try:
            payload, elapsed_ms = await _complete_audit(
                client,
                profile,
                result_list,
                retry_candidates,
                lookback_hours=lookback_hours,
                inference_run_id=inference_run_id,
                article_id=f"source_audit_retry_{position}",
                max_tokens=_audit_max_tokens(len(retry_candidates)),
                compact=True,
                low_yield=low_yield,
                required_inference=required_inference,
                repair_error=first_error if required_inference else None,
            )
        except ModelClientError as repair_error:
            repair_error.audit_attempts = 2
            raise
        return payload, elapsed_ms, True


async def _complete_audit(
    client: ModelClient,
    profile: TopicProfile | dict[str, Any],
    result_list: list[ArticleFetchResult],
    candidates: list[int],
    *,
    lookback_hours: int | None,
    inference_run_id: str | None,
    article_id: str,
    max_tokens: int,
    compact: bool,
    low_yield: bool = False,
    required_inference: bool = False,
    repair_error: ModelClientError | None = None,
) -> tuple[dict[str, Any], int]:
    response_indexes = (
        list(range(len(candidates))) if required_inference else list(candidates)
    )
    prompt = _audit_prompt(
        profile,
        result_list,
        candidates,
        lookback_hours,
        compact=compact,
        repair_issue=_audit_repair_issue(repair_error, response_indexes),
        response_indexes=response_indexes,
        strict_response=required_inference,
    )
    system_prompt = load_prompt("source_audit")
    if low_yield:
        adjacent_terms = _profile_adjacent_terms(profile)
        adjacent_clause = (
            " Tangential angles for this interest include: "
            + ", ".join(adjacent_terms)
            + "."
            if adjacent_terms
            else ""
        )
        system_prompt += (
            "\n\nCRITICAL: We are in a low-yield recovery mode. Core on-topic coverage "
            "was thin, so we are WIDENING the topic to accept tangentially-related, "
            "aligned items in addition to direct hits." + adjacent_clause + " "
            "Keep any article that is on-topic OR clearly adjacent to the stated "
            "interest (e.g. accessories, gear, sub-communities, or activities that go "
            "hand-in-hand with it). Still EXCLUDE articles that are genuinely unrelated "
            "to the interest — an unrelated subject is not rescued by low yield. "
            "Do NOT relax freshness or recency: stale items must still be excluded "
            "exactly as in normal mode."
        )
    started_at = perf_counter()
    completion_kwargs: dict[str, Any] = {
        "system": system_prompt,
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    if required_inference:
        completion_kwargs["response_schema"] = _required_audit_json_schema(
            response_indexes
        )
    try:
        if hasattr(client, "complete_json_with_metrics"):
            response, payload = await client.complete_json_with_metrics(
                **completion_kwargs
            )
            validation_issue = (
                _required_audit_payload_issue(payload, response_indexes)
                if required_inference
                else None
            )
            if validation_issue is not None:
                error_detail = _audit_validation_summary(validation_issue)
                record_model_response_metric(
                    run_id=inference_run_id,
                    article_id=article_id,
                    mode="source_audit",
                    model_client=client,
                    response=response,
                    system_prompt=system_prompt,
                    prompt=prompt,
                    status="schema_error",
                    schema_valid=False,
                    fallback_triggered=not required_inference,
                    error_detail=error_detail,
                )
                raise _AuditPayloadError(validation_issue)
            record_model_response_metric(
                run_id=inference_run_id,
                article_id=article_id,
                mode="source_audit",
                model_client=client,
                response=response,
                system_prompt=system_prompt,
                prompt=prompt,
            )
            if required_inference:
                payload = _map_audit_payload_indexes(payload, candidates)
            return payload, _elapsed_ms(started_at)
        payload = await client.complete_json(**completion_kwargs)
        validation_issue = (
            _required_audit_payload_issue(payload, response_indexes)
            if required_inference
            else None
        )
        if validation_issue is not None:
            raise _AuditPayloadError(validation_issue)
        if required_inference:
            payload = _map_audit_payload_indexes(payload, candidates)
        return payload, _elapsed_ms(started_at)
    except TimeoutError as exc:
        timeout_error = ModelClientError(
            "Source audit inference timed out",
            status="timeout",
        )
        _record_audit_error(
            timeout_error,
            client=client,
            inference_run_id=inference_run_id,
            article_id=article_id,
            prompt=prompt,
            started_at=started_at,
            system_prompt=system_prompt,
            fallback_triggered=not required_inference,
        )
        raise timeout_error from exc
    except ModelClientError as exc:
        # Parsed schema failures were already recorded with the real response
        # metrics and bounded shape diagnostics. Recording again here would make
        # one physical request count as two model calls.
        if not isinstance(exc, _AuditPayloadError):
            _record_audit_error(
                exc,
                client=client,
                inference_run_id=inference_run_id,
                article_id=article_id,
                prompt=prompt,
                started_at=started_at,
                system_prompt=system_prompt,
                fallback_triggered=not required_inference,
            )
        raise


def _valid_required_audit_payload(
    payload: object,
    candidates: list[int],
) -> bool:
    """Require exactly one valid judgment for every candidate in the chunk."""
    return _required_audit_payload_issue(payload, candidates) is None


class _AuditPayloadError(ModelClientError):
    """Schema failure carrying only bounded, non-content diagnostics."""

    def __init__(self, validation_issue: dict[str, Any]) -> None:
        super().__init__(
            "Source audit response failed schema validation",
            status="schema_error",
        )
        self.validation_issue = validation_issue


def _required_audit_json_schema(
    candidates: list[int],
) -> dict[str, object]:
    """Return the strict, bounded response envelope for one required chunk."""
    decision_schemas = [
        {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "const": index},
                "decision": {
                    "type": "string",
                    "enum": [
                        "include",
                        "exclude",
                        "include_as_context",
                    ],
                },
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": AUDIT_REASON_MAX_CHARS,
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "constraint_failures": {
                    "type": "array",
                    "maxItems": len(AUDIT_CONSTRAINT_FAILURES),
                    "uniqueItems": True,
                    "items": {
                        "type": "string",
                        "enum": list(AUDIT_CONSTRAINT_FAILURES),
                    },
                },
                "resolved_published_date": {
                    "type": "string",
                    "maxLength": AUDIT_DATE_MAX_CHARS,
                    "pattern": r"^(?:|\d{4}-\d{2}-\d{2})$",
                },
                "date_conflict": {"type": "boolean"},
                "date_conflict_reason": {
                    "type": "string",
                    "maxLength": AUDIT_REASON_MAX_CHARS,
                },
            },
            "required": [
                "index",
                "decision",
                "reason",
                "confidence",
                "constraint_failures",
                "resolved_published_date",
                "date_conflict",
                "date_conflict_reason",
            ],
            "additionalProperties": False,
        }
        for index in candidates
    ]
    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "minItems": len(candidates),
                "maxItems": len(candidates),
                "prefixItems": decision_schemas,
                "items": False,
            },
            "summary": {
                "type": "string",
                "maxLength": AUDIT_SUMMARY_MAX_CHARS,
            },
        },
        "required": ["decisions", "summary"],
        "additionalProperties": False,
    }


def _required_audit_payload_issue(
    payload: object,
    candidates: list[int],
) -> dict[str, Any] | None:
    """Return safe structural diagnostics, never raw model output."""
    if not isinstance(payload, dict):
        return {
            "code": "payload_not_object",
            "expected_count": len(candidates),
            "expected_indexes": list(candidates),
        }
    if set(payload) != {"decisions", "summary"}:
        return {
            "code": "top_level_fields",
            "expected_count": len(candidates),
            "expected_indexes": list(candidates),
        }
    summary = payload.get("summary")
    if (
        not isinstance(summary, str)
        or len(summary) > AUDIT_SUMMARY_MAX_CHARS
    ):
        return {
            "code": "summary",
            "expected_count": len(candidates),
            "expected_indexes": list(candidates),
        }
    decisions = payload.get("decisions")
    if not isinstance(decisions, list):
        return {
            "code": "decisions_not_array",
            "expected_count": len(candidates),
            "expected_indexes": list(candidates),
        }
    expected = set(candidates)
    seen: set[int] = set()
    duplicate_indexes: set[int] = set()
    unexpected_indexes: set[int] = set()
    invalid_entry_count = 0
    invalid_decision_count = 0
    invalid_field_count = 0
    allowed = {"include", "exclude", "include_as_context"}
    required_fields = {
        "index",
        "decision",
        "reason",
        "confidence",
        "constraint_failures",
        "resolved_published_date",
        "date_conflict",
        "date_conflict_reason",
    }
    actual_indexes: list[int] = []
    for item in decisions:
        if not isinstance(item, dict):
            invalid_entry_count += 1
            continue
        if set(item) != required_fields:
            invalid_field_count += 1
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            invalid_entry_count += 1
            continue
        actual_indexes.append(index)
        decision = str(item.get("decision") or "").strip().casefold()
        if index not in expected:
            unexpected_indexes.add(index)
        elif index in seen:
            duplicate_indexes.add(index)
        if decision not in allowed:
            invalid_decision_count += 1
        reason = item.get("reason")
        confidence = item.get("confidence")
        failures = item.get("constraint_failures")
        resolved_date = item.get("resolved_published_date")
        date_conflict = item.get("date_conflict")
        conflict_reason = item.get("date_conflict_reason")
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or len(reason) > AUDIT_REASON_MAX_CHARS
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0.0 <= float(confidence) <= 1.0
            or not isinstance(failures, list)
            or len(failures) > len(AUDIT_CONSTRAINT_FAILURES)
            or not all(
                isinstance(failure, str)
                and failure in AUDIT_CONSTRAINT_FAILURES
                for failure in failures
            )
            or len(set(failures)) != len(failures)
            or not isinstance(resolved_date, str)
            or len(resolved_date) > AUDIT_DATE_MAX_CHARS
            or not re.fullmatch(r"(?:|\d{4}-\d{2}-\d{2})", resolved_date)
            or not isinstance(date_conflict, bool)
            or not isinstance(conflict_reason, str)
            or len(conflict_reason) > AUDIT_REASON_MAX_CHARS
            or (date_conflict and not conflict_reason.strip())
        ):
            invalid_field_count += 1
        seen.add(index)
    missing_indexes = sorted(expected - seen)
    if (
        len(decisions) == len(candidates)
        and not missing_indexes
        and not duplicate_indexes
        and not unexpected_indexes
        and invalid_entry_count == 0
        and invalid_decision_count == 0
        and invalid_field_count == 0
        and actual_indexes == candidates
    ):
        return None
    return {
        "code": "incomplete_decision_coverage",
        "expected_count": len(candidates),
        "actual_count": len(decisions),
        "expected_indexes": list(candidates),
        "missing_indexes": missing_indexes,
        "unexpected_indexes": sorted(unexpected_indexes),
        "duplicate_indexes": sorted(duplicate_indexes),
        "invalid_entry_count": invalid_entry_count,
        "invalid_decision_count": invalid_decision_count,
        "invalid_field_count": invalid_field_count,
        "index_order_valid": actual_indexes == candidates,
    }


def _map_audit_payload_indexes(
    payload: dict[str, Any],
    candidate_indexes: list[int],
) -> dict[str, Any]:
    """Map chunk-local audit IDs back to result-list indexes after validation."""
    decisions = payload.get("decisions")
    if not isinstance(decisions, list):
        return payload
    mapped: list[dict[str, Any]] = []
    for item in decisions:
        if not isinstance(item, dict):
            continue
        local_index = item.get("index")
        if (
            isinstance(local_index, bool)
            or not isinstance(local_index, int)
            or not (0 <= local_index < len(candidate_indexes))
        ):
            continue
        mapped.append(
            {
                **item,
                "index": candidate_indexes[local_index],
            }
        )
    return {**payload, "decisions": mapped}


def _audit_repair_issue(
    error: ModelClientError | None,
    candidates: list[int],
) -> dict[str, Any] | None:
    if error is None:
        return None
    issue = getattr(error, "validation_issue", None)
    if isinstance(issue, dict):
        return dict(issue)
    status = str(getattr(error, "status", "") or "model_error")
    code = status if status in {"parse_error", "schema_error", "empty_output"} else "model_failure"
    return {
        "code": code,
        "expected_count": len(candidates),
        "expected_indexes": list(candidates),
    }


def _audit_validation_summary(issue: dict[str, Any]) -> str:
    """Serialize bounded shape diagnostics for metrics without model content."""
    return json.dumps(issue, sort_keys=True, separators=(",", ":"))[:1000]


def _record_audit_error(
    exc: ModelClientError,
    *,
    client: ModelClient,
    inference_run_id: str | None,
    article_id: str,
    prompt: str,
    started_at: float,
    system_prompt: str,
    fallback_triggered: bool = True,
) -> None:
    record_model_error_metric(
        run_id=inference_run_id,
        article_id=article_id,
        mode="source_audit",
        model_client=client,
        system_prompt=system_prompt,
        prompt=prompt,
        status=exc.status,
        error_detail=str(exc),
        total_ms=exc.total_ms if exc.total_ms is not None else _elapsed_ms(started_at),
        queue_wait_ms=exc.queue_wait_ms,
        ttft_ms=exc.ttft_ms,
        generation_ms=exc.generation_ms,
        prompt_tokens=exc.prompt_tokens,
        completion_tokens=exc.completion_tokens,
        tokens_per_sec=exc.tokens_per_sec,
        fallback_triggered=fallback_triggered,
    )


def _failed_audit_result(
    result_list: list[ArticleFetchResult],
    candidates: list[int],
    *,
    model_name: str | None,
    error: ModelClientError,
    first_error: ModelClientError | None = None,
) -> tuple[list[ArticleFetchResult], list[AgentDecision], dict[str, Any]]:
    friendly_reason = _friendly_model_error(error)
    metadata: dict[str, Any] = {
        "status": error.status,
        "reason": friendly_reason,
        "candidate_count": len(candidates),
    }
    if first_error is not None:
        metadata["first_attempt_status"] = first_error.status
        metadata["first_attempt_reason"] = _friendly_model_error(first_error)
    return result_list, [
        AgentDecision(
            agent="source_audit",
            target="candidate_pool",
            decision="fallback",
            action="pass_through",
            reason=f"Source audit could not complete, so unaudited candidates continued: {friendly_reason}",
            model_name=model_name,
            metadata=metadata,
        )
    ], {
        "status": "failed",
        "candidate_count": len(candidates),
        "included_count": len(candidates),
        "excluded_count": 0,
        "context_count": 0,
        "issues": [{"source_name": "Source Audit", "reason": f"Audit could not complete: {friendly_reason}"}],
    }


def _heuristic_audit_result(
    profile: TopicProfile | dict[str, Any],
    result_list: list[ArticleFetchResult],
    candidates: list[int],
    *,
    model_name: str | None,
    error: ModelClientError,
    first_error: ModelClientError | None = None,
) -> tuple[list[ArticleFetchResult], list[AgentDecision], dict[str, Any]]:
    profile_record = _profile_record(profile)
    updated = list(result_list)
    decisions: list[AgentDecision] = []
    issues: list[dict[str, str]] = []
    included_count = 0
    excluded_count = 0
    context_count = 0

    for index in candidates:
        result = updated[index]
        reason = _heuristic_exclusion_reason(profile_record, result)
        if reason:
            updated[index] = replace(
                result,
                tier="dropped",
                metadata={
                    **dict(result.metadata or {}),
                    "source_audit": {
                        "decision": "exclude",
                        "confidence": 0.72,
                        "constraint_failures": ["source_quality"],
                        "reason": reason,
                        "mode": "deterministic_fallback",
                    },
                },
            )
            excluded_count += 1
            issues.append({"source_name": result.title[:120], "reason": reason})
            decisions.append(
                AgentDecision(
                    agent="source_audit",
                    target=_target_for(result),
                    decision="exclude",
                    action="drop_article",
                    confidence=0.72,
                    reason=reason,
                    model_name=model_name,
                    metadata={"index": index, "mode": "deterministic_fallback"},
                )
            )
        else:
            included_count += 1

    friendly_reason = _friendly_model_error(error)
    metadata: dict[str, Any] = {
        "status": error.status,
        "reason": friendly_reason,
        "candidate_count": len(candidates),
        "mode": "deterministic_fallback",
        "excluded_count": excluded_count,
    }
    if first_error is not None:
        metadata["first_attempt_status"] = first_error.status
        metadata["first_attempt_reason"] = _friendly_model_error(first_error)
    decisions.append(
        AgentDecision(
            agent="source_audit",
            target="candidate_pool",
            decision="fallback",
            action="pre_rank_audit",
            reason=(
                "Model audit could not complete, so deterministic source-quality checks "
                f"excluded {excluded_count} obvious low-quality item(s)."
            ),
            model_name=model_name,
            metadata=metadata,
        )
    )
    return updated, decisions, {
        "status": "fallback",
        "candidate_count": len(candidates),
        "included_count": included_count,
        "excluded_count": excluded_count,
        "context_count": context_count,
        "issues": issues,
        "summary": (
            "Model audit could not complete; deterministic source-quality checks were applied "
            f"and excluded {excluded_count} obvious low-quality item(s)."
        ),
        "model_issue": friendly_reason,
    }


def _friendly_model_error(exc: ModelClientError) -> str:
    text = str(exc).strip()
    lowered = text.lower()
    if "401" in text or "unauthorized" in lowered:
        return "The local model server rejected the request; check the model API key in the Models tab."
    if "peer closed connection" in lowered or "incomplete chunked read" in lowered:
        return "The local model connection closed before the audit finished."
    if exc.status == "parse_error":
        return "The model returned text that was not valid audit JSON."
    if exc.status == "timeout":
        return "The model did not finish the audit in time."
    return text or exc.status or "The model call failed."


def _retry_candidate_indexes(results: list[ArticleFetchResult], candidates: list[int]) -> list[int]:
    if len(candidates) <= 1:
        return []
    ranked = sorted(
        candidates,
        key=lambda index: (
            float(results[index].relevance_score or 0.0),
            float(results[index].link_score or 0.0),
        ),
        reverse=True,
    )
    return ranked[: min(RETRY_AUDIT_CANDIDATES, len(ranked))]


def _heuristic_exclusion_reason(profile_record: dict[str, Any], result: ArticleFetchResult) -> str | None:
    metadata = dict(result.payload.metadata or {})
    url = result.final_url or result.original_url or result.payload.original_url or ""
    host = (result.domain or urlparse(url).netloc.lower().removeprefix("www.")).lower()
    host = host.removeprefix("www.")
    title = str(result.title or result.payload.source_name or "")
    title_lower = title.casefold()
    url_lower = str(url or "").casefold()
    text_lower = " ".join(
        [
            str(profile_record.get("statement") or ""),
            str(profile_record.get("scope") or ""),
            " ".join(str(item) for item in profile_record.get("search_queries") or []),
            " ".join(str(item) for item in profile_record.get("exclusions") or []),
            title,
            result.editor_summary or "",
            result.excerpt or "",
        ]
    ).casefold()
    source_type = result.payload.source_type

    if _host_matches(host, LOW_QUALITY_DOMAINS):
        return "Excluded by deterministic fallback because this domain is a low-quality blog or SEO source."
    if (
        source_type != "market_snapshot"
        and _host_matches(host, SYNDICATED_AGGREGATOR_DOMAINS)
        and _profile_discourages_aggregators(text_lower)
    ):
        return "Excluded by deterministic fallback because the brief asked to avoid Yahoo/MSN-like syndicated sources."
    if source_type == "foreign_web" and _host_matches(host, SOCIAL_OR_VIDEO_DOMAINS):
        return "Excluded by deterministic fallback because Foreign Media should not rank social or video pages as article coverage."
    if "/tag/" in url_lower or title_lower.startswith("tag ") or title_lower == "tag - blocksandfiles":
        return "Excluded by deterministic fallback because tag/archive pages are not article coverage."
    if any(phrase in title_lower for phrase in MARKET_REPORT_PHRASES):
        return "Excluded by deterministic fallback because generic market-report pages are low-signal for a current news brief."
    if source_type == "foreign_web" and _looks_like_english_page_for_foreign_result(metadata, title, result.excerpt or ""):
        return "Excluded by deterministic fallback because the result is not native-language foreign coverage."
    return None


def _host_matches(host: str, domains: set[str]) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def _profile_discourages_aggregators(text: str) -> bool:
    return any(marker in text for marker in ("yahoo", "msn", "aggregator", "syndicated", "not like msn", "not like yahoo"))


def _matches_requested_entity(profile_text: str, result: ArticleFetchResult) -> bool:
    requested_groups = [
        aliases
        for key, aliases in ENTITY_ALIASES.items()
        if key in profile_text or any(alias in profile_text for alias in aliases)
    ]
    if not requested_groups:
        return True
    result_text = " ".join(
        [
            result.title,
            result.payload.source_name,
            result.domain or "",
            result.editor_summary or "",
            result.excerpt or "",
        ]
    ).casefold()
    return any(any(alias.casefold() in result_text for alias in aliases) for aliases in requested_groups)


def _looks_like_english_page_for_foreign_result(metadata: dict[str, Any], title: str, summary: str) -> bool:
    source_language = str(metadata.get("source_language") or "").strip().lower()
    if not source_language or source_language == "en":
        return False
    combined = f"{title} {summary}"
    if "(english)" in combined.casefold() or " united states (english)" in combined.casefold():
        return True
    letters = re.findall(r"[A-Za-z]", combined)
    non_ascii = re.findall(r"[^\x00-\x7f]", combined)
    return len(letters) > 120 and len(non_ascii) < 4


def _audit_prompt(
    profile: TopicProfile | dict[str, Any],
    results: list[ArticleFetchResult],
    indexes: list[int],
    lookback_hours: int | None,
    *,
    compact: bool = False,
    repair_issue: dict[str, Any] | None = None,
    response_indexes: list[int] | None = None,
    strict_response: bool = False,
) -> str:
    if lookback_hours is not None:
        cutoff = datetime.now(UTC) - timedelta(hours=max(1, int(lookback_hours)))
        source_scope = {
            "lookback_hours": lookback_hours,
            "cutoff_utc": cutoff.isoformat(timespec="seconds"),
            "instruction": (
                "For strict recent briefs, exclude stale current-looking pages. "
                "If an article is outside the requested window, choose exclude unless it is essential background; "
                "essential background must be include_as_context, never ranked as fresh news."
            ),
        }
    else:
        source_scope = {
            "lookback_hours": None,
            "cutoff_utc": None,
            "instruction": (
                "No time window is set — all available content is in scope. "
                "Do not exclude articles solely based on age."
            ),
        }
    profile_record = _profile_record(profile)
    audit_indexes = list(response_indexes) if response_indexes is not None else list(indexes)
    if len(audit_indexes) != len(indexes):
        raise ValueError("Source audit response index count must match candidates")
    records = [
        _article_record(audit_index, results[result_index], compact=compact)
        for result_index, audit_index in zip(indexes, audit_indexes, strict=True)
    ]
    if compact:
        instructions = (
            "Judge freshness, topic fit, originality, and source quality from only "
            "the supplied fields. Use explicit date evidence only. Return compact "
            "JSON with one decision per audit index. Keep each reason under 120 "
            "characters. "
            + (
                "Include every schema field; use empty arrays, empty strings, "
                "and false when no optional evidence applies."
                if strict_response
                else "Omit optional fields when empty or false."
            )
        )
    else:
        instructions = (
            "Make judgment calls about freshness, topic fit, originality, and source quality. "
            "For broad landscape or learning briefs, do not collapse the issue to only a few articles: "
            "when the candidate pool is below the desired item count, prefer include_as_context for useful "
            "but overlapping background and exclude only stale, off-topic, inaccessible, or clearly promotional items. "
            "Treat provider dates as weak evidence when URL paths, snippets, or article text imply an older date. "
            "When published_at is null/empty, infer the publication date from the dateline, body text, "
            "url_date_hint, metadata_dates, or snippet and report it in resolved_published_date as ISO YYYY-MM-DD. "
            "When the only date evidence is relative phrasing (e.g. 'submitted 3 days ago', '5 hours ago', "
            "'last week', 'yesterday') — common on Reddit and forum listings — compute the absolute date by "
            "subtracting it from current_date and report that ISO date in resolved_published_date. "
            "Also report resolved_published_date when published_at IS set but the article text, dateline, "
            "url_date_hint, or snippet shows a credibly OLDER date that conflicts with it — in that case set "
            "date_conflict to true and explain the evidence in date_conflict_reason. Prefer the older, "
            "evidence-backed date over an optimistic provider/search date. "
            "Never invent or guess dates: only fill resolved_published_date from explicit evidence in the "
            "supplied fields, and leave it an empty string (with date_conflict false) when you are not confident. "
            "Treat MSN/Yahoo-like instructions as a request to avoid syndicated aggregator reposts, even on adjacent domains. "
            "Translated foreign-media items are allowed; judge them on the translated summary and provenance quality, "
            "but do not reject an item solely because it was translated. "
            "Return JSON only."
        )
    decision_schema: dict[str, str] = {
        "index": "integer article index",
        "decision": "include|exclude|include_as_context",
        "reason": "required; <=120 characters",
        "confidence": "optional number 0.0-1.0",
        "constraint_failures": "optional array using recency|source_quality|topic_fit|duplicate|thin_content",
        "resolved_published_date": "optional ISO YYYY-MM-DD from explicit evidence",
        "date_conflict": "optional true only for a credibly older conflicting date",
        "date_conflict_reason": "optional; <=120 characters when date_conflict is true",
    }
    if strict_response:
        decision_schema.update(
            {
                "confidence": "required number 0.0-1.0",
                "constraint_failures": (
                    "required array using only recency|source_quality|topic_fit|"
                    "duplicate|thin_content; use [] when empty"
                ),
                "resolved_published_date": (
                    "required ISO YYYY-MM-DD from explicit evidence; use an "
                    "empty string when unresolved"
                ),
                "date_conflict": "required boolean",
                "date_conflict_reason": (
                    "required; <=120 characters; use an empty string when "
                    "date_conflict is false"
                ),
            }
        )
    request = {
            "task": "Audit candidate sources before ranking a Morning Dispatch brief.",
            "user_request": profile_record["statement"],
            "refined_scope": profile_record["scope"],
            "search_strategy": profile_record["search_queries"],
            "current_date": datetime.now(UTC).date().isoformat(),
            "source_scope": source_scope,
            "coverage_goal": _coverage_goal(profile),
            "exclusions": profile_record["exclusions"],
            "instructions": instructions,
            "allowed_decisions": ["include", "exclude", "include_as_context"],
            "decision_contract": {
                "expected_count": len(audit_indexes),
                "expected_indexes": audit_indexes,
                "instruction": (
                    "Return exactly one decision for every expected index, with no "
                    "missing, duplicate, or additional indexes."
                ),
            },
            "articles": records,
            "schema": {
                "decisions": [decision_schema],
                "summary": (
                    "required; <=160 characters"
                    if strict_response
                    else "optional; <=160 characters"
                ),
            },
        }
    if repair_issue is not None:
        request["repair_turn"] = {
            "instruction": (
                "The previous response was structurally invalid. Return a complete "
                "replacement JSON object, not a patch. Include exactly one valid "
                "decision for every expected index."
            ),
            "validation_issue": repair_issue,
        }
    return json.dumps(request, ensure_ascii=False)


def _profile_record(profile: TopicProfile | dict[str, Any]) -> dict[str, Any]:
    if not isinstance(profile, dict):
        return {
            "statement": profile.statement,
            "scope": profile.scope,
            "search_queries": list(profile.search_queries),
            "exclusions": list(profile.exclusions),
        }
    return {
        "statement": str(profile.get("statement") or profile.get("name") or ""),
        "scope": str(profile.get("scope") or profile.get("interest") or profile.get("name") or ""),
        "search_queries": list(profile.get("search_queries") or []),
        "exclusions": list(profile.get("exclusions") or []),
    }


def _profile_adjacent_terms(profile: TopicProfile | dict[str, Any]) -> list[str]:
    if not isinstance(profile, dict):
        terms = profile.adjacent_terms
    else:
        terms = profile.get("adjacent_terms") or ()
    return [str(term).strip() for term in terms if str(term).strip()]


def _coverage_goal(profile: TopicProfile | dict[str, Any]) -> dict[str, Any]:
    if not isinstance(profile, dict):
        limits = profile.content_limits
    else:
        limits = profile.get("content_limits")
    desired_items = None
    if isinstance(limits, dict):
        try:
            desired_items = int(limits.get("target_items") or limits.get("total_items"))
        except (TypeError, ValueError):
            desired_items = None
    return {
        "desired_items": desired_items,
        "instruction": (
            "The final brief should approach this count when enough relevant candidates exist; "
            "source audit should remove genuine bad fits, not enforce a tiny shortlist."
        ),
    }


def _adapter_of(result: ArticleFetchResult) -> str:
    payload = result.payload
    source_type = payload.source_type
    metadata = payload.metadata if isinstance(payload.metadata, dict) else {}
    if source_type == "gmail_link":
        if metadata.get("search_query") or metadata.get("search_provider"):
            return "web_search"
        return "gmail"
    return {
        "gmail": "gmail",
        "reddit_thread": "reddit",
        "reddit_post": "reddit",
        "podcast_episode": "podcasts",
        "youtube_video": "youtube",
        "collection_chunk": "collections",
        "market_snapshot": "markets",
        "sec_filing": "sec_filings",
        "fred_series": "fred",
    }.get(source_type, "web_search")


def _candidate_indexes(results: list[ArticleFetchResult], *, max_candidates: int | None = None) -> list[int]:
    limit = _candidate_limit(max_candidates, MAX_AUDIT_CANDIDATES)
    eligible = [
        (index, result)
        for index, result in enumerate(results)
        if result.tier != "dropped" and (result.fetched or result.link_score >= 0.55)
    ]
    grouped: dict[str, list[tuple[int, ArticleFetchResult]]] = {}
    for index, result in eligible:
        adapter = _adapter_of(result)
        grouped.setdefault(adapter, []).append((index, result))
    selected_indexes: list[int] = []
    adapters = sorted(grouped.keys())
    pointers = {adapter: 0 for adapter in adapters}
    while len(selected_indexes) < limit:
        added = False
        for adapter in adapters:
            ptr = pointers[adapter]
            if ptr < len(grouped[adapter]):
                selected_indexes.append(grouped[adapter][ptr][0])
                pointers[adapter] += 1
                added = True
                if len(selected_indexes) >= limit:
                    break
        if not added:
            break
    return selected_indexes


def _candidate_limit(value: int | None, maximum: int) -> int:
    if value is None:
        return maximum
    try:
        return max(1, min(int(value), maximum))
    except (TypeError, ValueError):
        return maximum


def _article_record(index: int, result: ArticleFetchResult, *, compact: bool = False) -> dict[str, Any]:
    metadata = dict(result.payload.metadata or {})
    result_metadata = dict(result.metadata or {})
    url = result.final_url or result.original_url or result.payload.original_url or ""
    if compact:
        return {
            "index": index,
            "title": result.title[:220],
            "url": url[:320],
            "domain": result.domain
            or urlparse(url).netloc.lower().removeprefix("www."),
            "source": result.payload.source_name[:120],
            "source_type": result.payload.source_type,
            "published_at": result.payload.published_at,
            "metadata_dates": _metadata_dates(metadata),
            "url_date_hint": _url_date_hint(url),
            "summary": (result.editor_summary or result.excerpt or "")[:180],
            "text_sample": (result.text or "")[:140],
        }
    return {
        "index": index,
        "title": result.title,
        "url": url,
        "domain": result.domain or urlparse(url).netloc.lower().removeprefix("www."),
        "source": result.payload.source_name,
        "source_type": result.payload.source_type,
        "published_at": result.payload.published_at,
        "fetched_at": result.payload.fetched_at,
        "metadata_dates": _metadata_dates(metadata),
        "url_date_hint": _url_date_hint(url),
        "summary": (result.editor_summary or result.excerpt or "")[:500],
        "text_sample": (result.text or "")[:420],
        "translation": _translation_record(result_metadata.get("translation") or metadata.get("translation")),
        "relevance_score": result.relevance_score,
        "link_score": result.link_score,
    }


def _metadata_dates(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = ("published_at", "published", "date", "created_at", "updated_at", "search_result_date", "pub_date")
    return {key: metadata.get(key) for key in keys if metadata.get(key)}


def _translation_record(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        key: value.get(key)
        for key in ("translated", "source_language", "source_language_name", "mode", "error")
        if value.get(key) is not None
    }


def _url_date_hint(url: str) -> str | None:
    match = URL_DATE_RE.search(str(url or ""))
    if not match:
        return None
    year, month, day = match.groups()
    parts = [year]
    if month:
        parts.append(month.zfill(2))
    if day:
        parts.append(day.zfill(2))
    return "-".join(parts)


def _apply_audit_payload(
    results: list[ArticleFetchResult],
    payload: dict[str, Any],
    *,
    model_name: str,
    elapsed_ms: int,
    cutoff: datetime | None = None,
) -> tuple[list[ArticleFetchResult], list[AgentDecision], dict[str, Any]]:
    updated = list(results)
    decisions: list[AgentDecision] = []
    issues: list[dict[str, str]] = []
    included_count = 0
    excluded_count = 0
    context_count = 0
    raw_decisions = payload.get("decisions", [])
    if not isinstance(raw_decisions, list):
        raw_decisions = []

    for raw in raw_decisions:
        if not isinstance(raw, dict):
            continue
        index = _safe_int(raw.get("index"))
        if index is None or not (0 <= index < len(updated)):
            continue
        result = updated[index]
        decision = str(raw.get("decision") or "").strip().lower()
        confidence = _safe_confidence(raw.get("confidence"))
        failures = _string_list(raw.get("constraint_failures"))
        reason = str(raw.get("reason") or "").strip()[:320]
        action = "include"

        # AI date resolution: backfill a date when the rule-based extractor found
        # none, AND override an existing date when the model reports an explicit
        # conflict (a credibly older date from the supplied text/url/snippet). The
        # window is then enforced on the resolved date.
        result, model_date, model_recency_reason = _apply_model_resolved_date(
            result,
            str(raw.get("resolved_published_date") or "").strip(),
            cutoff,
            date_conflict=_truthy(raw.get("date_conflict")),
            conflict_reason=str(raw.get("date_conflict_reason") or "").strip()[:200],
        )
        if model_recency_reason:
            decision = "exclude"
            confidence = max(confidence, 0.9)
            failures = sorted(set(failures) | {"recency"})
            reason = model_recency_reason

        metadata = {**dict(result.metadata or {}), "source_audit": {
            "decision": decision,
            "confidence": confidence,
            "constraint_failures": failures,
            "reason": reason,
            "resolved_published_date": model_date or "",
        }}

        if decision == "exclude" and confidence >= 0.5 and _is_protected_from_audit_exclusion(result):
            updated[index] = replace(result, metadata=metadata)
            included_count += 1
            action = "preserve_approved_source"
        elif decision == "exclude" and confidence >= 0.5 and result.payload.source_type != "market_snapshot":
            updated[index] = replace(result, tier="dropped", metadata=metadata)
            excluded_count += 1
            action = "drop_article"
            issues.append({"source_name": result.title[:120], "reason": reason or "Excluded by source audit."})
        elif decision == "include_as_context" and confidence >= 0.45:
            updated[index] = replace(result, tier="lower_confidence", section="Context", metadata=metadata)
            context_count += 1
            action = "include_as_context"
        else:
            updated[index] = replace(result, metadata=metadata)
            included_count += 1

        decisions.append(
            AgentDecision(
                agent="source_audit",
                target=_target_for(result),
                decision=decision or "include",
                action=action,
                confidence=confidence,
                reason=reason,
                model_name=model_name,
                metadata={"index": index, "constraint_failures": failures},
            )
        )

    decisions.append(
        AgentDecision(
            agent="source_audit",
            target="candidate_pool",
            decision="completed",
            action="pre_rank_audit",
            reason=str(payload.get("summary") or "Source audit reviewed candidates before ranking.")[:320],
            model_name=model_name,
            metadata={"elapsed_ms": elapsed_ms, "decision_count": len(raw_decisions)},
        )
    )
    return updated, decisions, {
        "status": "completed",
        "included_count": included_count,
        "excluded_count": excluded_count,
        "context_count": context_count,
        "issues": issues,
        "summary": str(payload.get("summary") or "").strip()[:500],
    }


_AUDIT_DATE_METADATA_KEYS = (
    "published_at",
    "published",
    "publication_date",
    "date",
    "pub_date",
    "search_result_date",
)
_SERVED_ONCE_METADATA_KEYS = ("served_once", "served_once_note", "served_once_key", "date_status")


def _apply_model_resolved_date(
    result: ArticleFetchResult,
    raw_date: str,
    cutoff: datetime | None,
    *,
    date_conflict: bool = False,
    conflict_reason: str = "",
) -> tuple[ArticleFetchResult, str, str]:
    """Resolve a publish date from the model and enforce the recency window on it.

    Two cases:
      * Backfill — no deterministic date exists: trust the model's inferred date.
      * Conflict override — a date already exists, but the model flagged
        date_conflict and supplied a credibly OLDER date from the article
        text/url/snippet. We prefer the older, evidence-backed date.

    A random model guess never overrides an existing date: an override requires
    both the conflict flag AND a date strictly older than the current one.

    Returns the (possibly updated) result, the ISO date applied (or ""), and a
    recency-rejection reason when that date falls outside the requested window.
    """
    if not raw_date:
        return result, "", ""
    parsed = _parse_model_date(raw_date)
    if parsed is None:
        return result, "", ""
    iso = parsed.date().isoformat()

    existing_raw = _existing_date_text(result)
    existing_dt = _existing_published_datetime(result)
    conflict_meta: dict[str, str] = {}
    if existing_raw:
        # Only override an existing date with explicit conflict evidence, and only
        # toward an older date (prefer the more reliable, older page evidence).
        if not date_conflict:
            return result, "", ""
        if existing_dt is not None and parsed >= existing_dt:
            return result, "", ""
        if existing_dt is not None and iso == existing_dt.date().isoformat():
            return result, "", ""
        date_source = "source_audit"
        conflict_meta = {
            "date_conflict_original": existing_dt.date().isoformat() if existing_dt else existing_raw,
            "date_conflict_resolved": iso,
        }
        if conflict_reason:
            conflict_meta["date_conflict_reason"] = conflict_reason
    else:
        date_source = "model"

    payload = replace(result.payload, published_at=iso)
    # A real date supersedes the "shown once" placeholder so it displays the date
    # and is not recorded as an undated item.
    metadata = {
        key: value
        for key, value in dict(result.metadata or {}).items()
        if key not in _SERVED_ONCE_METADATA_KEYS
    }
    metadata["date_source"] = date_source
    metadata.update(conflict_meta)
    updated = replace(result, payload=payload, metadata=metadata)
    reason = ""
    if cutoff is not None and parsed < cutoff:
        if date_source == "source_audit":
            reason = f"Published {iso} based on article text; outside the requested recency window."
        else:
            reason = f"Published {iso}; outside the requested recency window."
    return updated, iso, reason


def _has_existing_date(result: ArticleFetchResult) -> bool:
    return bool(_existing_date_text(result))


def _existing_date_text(result: ArticleFetchResult) -> str:
    value = str(getattr(result.payload, "published_at", "") or "").strip()
    if value:
        return value
    for meta in (result.payload.metadata, result.metadata):
        if isinstance(meta, dict):
            for key in _AUDIT_DATE_METADATA_KEYS:
                candidate = str(meta.get(key) or "").strip()
                if candidate:
                    return candidate
    return ""


def _existing_published_datetime(result: ArticleFetchResult) -> datetime | None:
    return _parse_model_date(_existing_date_text(result))


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in {"true", "yes", "1"}


def _parse_model_date(raw: str) -> datetime | None:
    match = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", str(raw or ""))
    if not match:
        return None
    try:
        # End-of-day UTC so a same-day article is not excluded on a time boundary.
        return datetime(
            int(match.group(1)), int(match.group(2)), int(match.group(3)), 23, 59, 59, tzinfo=UTC
        )
    except ValueError:
        return None


def _target_for(result: ArticleFetchResult) -> str:
    return result.final_url or result.original_url or result.title


def _client_model_name(client: ModelClient | None, fallback: str | None) -> str | None:
    if client is None:
        return fallback
    config = getattr(client, "config", None)
    return str(getattr(config, "model", None) or fallback or "")


def _is_protected_from_audit_exclusion(result: ArticleFetchResult) -> bool:
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    payload_metadata = result.payload.metadata if isinstance(result.payload.metadata, dict) else {}
    return (
        result.payload.source_type == "podcast_episode"
        and bool(metadata.get("subscribed_show") or payload_metadata.get("subscribed_show"))
    )


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_confidence(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.0


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item or "").strip()]


def _elapsed_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))
