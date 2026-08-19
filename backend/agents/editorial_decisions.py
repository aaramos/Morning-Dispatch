from __future__ import annotations

import json
from dataclasses import replace
from math import isfinite
from time import perf_counter
from typing import Any, Iterable
from urllib.parse import urlparse
from collections.abc import Callable

from backend.agents.agentic import AgentDecision
from backend.agents.editor import core_topic_tokens, result_is_core_topic
from backend.agents.inference_contract import (
    required_invalid_response,
    required_model_failure,
    required_model_unavailable,
    required_timeout,
)
from backend.agents.librarian.articles import ArticleFetchResult
from backend.agents.model import ModelClient, ModelClientError
from backend.agents.model.metrics import (
    record_model_error_metric,
    record_model_response_metric,
)
from backend.app.core.config import get_settings
from backend.app.core.prompt_loader import load_prompt

MAX_EDITORIAL_CANDIDATES = 500
MAX_EDITORIAL_REASON_CHARS = 280
MIN_REQUIRED_EDITORIAL_MAX_TOKENS = 1600
MAX_REQUIRED_EDITORIAL_MAX_TOKENS = 8000
REQUIRED_EDITORIAL_TOKENS_PER_CANDIDATE = 96
ALLOWED_SECTIONS = {
    "Models & Labs",
    "Agents & Developer Tools",
    "AI Infrastructure",
    "Business & Markets",
    "Security & Policy",
    "Product & Work",
    "Noteworthy",
}


async def apply_editorial_decisions(
    digest: dict[str, Any],
    results: Iterable[ArticleFetchResult],
    *,
    model_client: ModelClient | None = None,
    reasoning_callback: Callable[[str], None] | None = None,
    inference_run_id: str | None = None,
    max_candidates: int | None = None,
    required_inference: bool = False,
) -> tuple[list[ArticleFetchResult], list[AgentDecision]]:
    result_list = list(results)
    core_tokens = core_topic_tokens(str(digest.get("interest") or ""))
    candidates = _candidate_indexes(result_list, max_candidates=max_candidates)
    if not candidates:
        return result_list, []
    if len(candidates) < 2:
        return _normalize_lead(result_list, core_tokens), [
            AgentDecision(
                agent="editorial",
                target="issue",
                decision="skipped",
                action="single_candidate",
                reason="Only one candidate article was available, so no batch editorial model call was needed.",
                model_name=get_settings().librarian_model,
                metadata={"candidate_count": len(candidates)},
            )
        ]

    settings = get_settings()
    client = model_client if model_client is not None else ModelClient.from_settings(settings)
    model_name = _client_model_name(client, settings.librarian_model) if client is not None else settings.librarian_model
    if client is None:
        if required_inference:
            raise required_model_unavailable("editorial")
        return _normalize_lead(result_list, core_tokens), [
            AgentDecision(
                agent="editorial",
                target="issue",
                decision="fallback",
                action="deterministic_ranking",
                reason="No model client was available, so deterministic ranking selected the issue order.",
                model_name=model_name,
            )
        ]

    prompt = _editorial_prompt(digest, result_list, candidates)
    started_at = perf_counter()
    system_prompt = load_prompt("editorial")
    payload: dict[str, Any] = {}
    response_schema = (
        _editorial_json_schema(candidates)
        if required_inference
        else None
    )
    max_tokens = (
        _required_editorial_max_tokens(len(candidates))
        if required_inference
        else 1600
    )
    for schema_attempt in range(1, 3 if required_inference else 2):
        attempt_prompt = (
            prompt
            if schema_attempt == 1
            else (
                f"{prompt}\n\nYour previous response failed the required response "
                "schema. Return exactly one decision for every supplied article "
                "index, in the supplied order, with all required fields and no "
                "additional fields. Return JSON only."
            )
        )
        request_kwargs: dict[str, Any] = {
            "system": system_prompt,
            "prompt": attempt_prompt,
            "max_tokens": max_tokens,
            "on_token": reasoning_callback,
        }
        if response_schema is not None:
            request_kwargs["response_schema"] = response_schema
        try:
            if hasattr(client, "complete_json_with_metrics"):
                response, payload = await client.complete_json_with_metrics(
                    **request_kwargs
                )
                valid = _valid_editorial_payload(
                    payload,
                    candidates,
                    exact_coverage=required_inference,
                )
                record_model_response_metric(
                    run_id=inference_run_id,
                    article_id=(
                        "editorial_batch"
                        if schema_attempt == 1
                        else "editorial_schema_repair"
                    ),
                    mode="editorial",
                    model_client=client,
                    response=response,
                    system_prompt=system_prompt,
                    prompt=attempt_prompt,
                    status="success" if valid else "schema_error",
                    schema_valid=valid,
                    fallback_triggered=False,
                    error_detail=(
                        None
                        if valid
                        else "Editorial response failed schema validation"
                    ),
                )
            else:
                payload = await client.complete_json(**request_kwargs)
                valid = _valid_editorial_payload(
                    payload,
                    candidates,
                    exact_coverage=required_inference,
                )
        except TimeoutError as exc:
            if required_inference:
                raise required_timeout("editorial") from exc
            raise
        except ModelClientError as exc:
            if required_inference:
                record_model_error_metric(
                    run_id=inference_run_id,
                    article_id=(
                        "editorial_batch"
                        if schema_attempt == 1
                        else "editorial_schema_repair"
                    ),
                    mode="editorial",
                    model_client=client,
                    system_prompt=system_prompt,
                    prompt=attempt_prompt,
                    status=exc.status,
                    error_detail=f"Editorial inference failed ({exc.status})",
                    total_ms=exc.total_ms,
                    queue_wait_ms=exc.queue_wait_ms,
                    ttft_ms=exc.ttft_ms,
                    generation_ms=exc.generation_ms,
                    prompt_tokens=exc.prompt_tokens,
                    completion_tokens=exc.completion_tokens,
                    tokens_per_sec=exc.tokens_per_sec,
                    fallback_triggered=False,
                )
                raise required_model_failure(
                    "editorial",
                    exc,
                    attempts=schema_attempt,
                ) from exc
            return _normalize_lead(result_list, core_tokens), [
                AgentDecision(
                    agent="editorial",
                    target="issue",
                    decision="fallback",
                    action="deterministic_ranking",
                    reason=f"Editorial model failed, so deterministic ranking was used: {exc.status}",
                    model_name=model_name,
                    metadata={"status": exc.status, "elapsed_ms": _elapsed_ms(started_at)},
                )
            ]
        if valid:
            break
        if not required_inference:
            break
    else:  # pragma: no cover - loop always exits through break or exception.
        raise required_invalid_response("editorial")
    if required_inference and not _valid_editorial_payload(
        payload,
        candidates,
        exact_coverage=True,
    ):
        raise required_invalid_response("editorial")

    updated, decisions = _apply_editorial_payload(
        result_list,
        payload,
        model_name=model_name,
        core_tokens=core_tokens,
        survey_mode=bool(digest.get("survey_mode")),
    )
    decisions.append(
        AgentDecision(
            agent="editorial",
            target="issue",
            decision="completed",
            action="batch_article_selection",
            confidence=None,
            reason="Editorial agent reviewed candidate articles in one compact batch.",
            model_name=model_name,
            metadata={"candidate_count": len(candidates), "elapsed_ms": _elapsed_ms(started_at)},
        )
    )
    return _normalize_lead(updated, core_tokens), decisions


def _valid_editorial_payload(
    payload: object,
    candidates: list[int],
    *,
    exact_coverage: bool = False,
) -> bool:
    if not isinstance(payload, dict):
        return False
    decisions = payload.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        return False
    allowed = {"lead", "include", "exclude", "demote"}
    if exact_coverage:
        if set(payload) != {"decisions"} or len(decisions) != len(candidates):
            return False
        required_fields = {
            "index",
            "decision",
            "section",
            "confidence",
            "reason",
        }
        for candidate, item in zip(candidates, decisions, strict=True):
            if not isinstance(item, dict) or set(item) != required_fields:
                return False
            index = item.get("index")
            if type(index) is not int or index != candidate:
                return False
            decision = item.get("decision")
            if not isinstance(decision, str) or decision not in allowed:
                return False
            section = item.get("section")
            if section is not None and (
                not isinstance(section, str)
                or section not in ALLOWED_SECTIONS
            ):
                return False
            confidence = item.get("confidence")
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not isfinite(float(confidence))
                or not 0 <= float(confidence) <= 1
            ):
                return False
            reason = item.get("reason")
            if (
                not isinstance(reason, str)
                or not reason.strip()
                or len(reason) > MAX_EDITORIAL_REASON_CHARS
            ):
                return False
        return True
    return any(
        isinstance(item, dict)
        and _safe_int(item.get("index")) in candidates
        and str(item.get("decision") or "").strip().casefold() in allowed
        for item in decisions
    )


def _editorial_json_schema(candidates: list[int]) -> dict[str, object]:
    allowed_sections = sorted(ALLOWED_SECTIONS)
    item_schemas = [
        {
            "type": "object",
            "properties": {
                "index": {"type": "integer", "const": index},
                "decision": {
                    "type": "string",
                    "enum": ["lead", "include", "exclude", "demote"],
                },
                "section": {
                    "type": ["string", "null"],
                    "enum": [*allowed_sections, None],
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_EDITORIAL_REASON_CHARS,
                },
            },
            "required": [
                "index",
                "decision",
                "section",
                "confidence",
                "reason",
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
                "prefixItems": item_schemas,
                "items": False,
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }


def _required_editorial_max_tokens(candidate_count: int) -> int:
    return min(
        MAX_REQUIRED_EDITORIAL_MAX_TOKENS,
        max(
            MIN_REQUIRED_EDITORIAL_MAX_TOKENS,
            320 + (
                max(0, int(candidate_count))
                * REQUIRED_EDITORIAL_TOKENS_PER_CANDIDATE
            ),
        ),
    )


def _candidate_indexes(results: list[ArticleFetchResult], *, max_candidates: int | None = None) -> list[int]:
    limit = _candidate_limit(max_candidates, MAX_EDITORIAL_CANDIDATES)
    return [
        index
        for index, result in enumerate(results[:limit])
        if result.tier != "dropped" and (result.fetched or result.link_score >= 0.55)
    ]


def _candidate_limit(value: int | None, maximum: int) -> int:
    if value is None:
        return maximum
    try:
        return max(1, min(int(value), maximum))
    except (TypeError, ValueError):
        return maximum


def _editorial_prompt(digest: dict[str, Any], results: list[ArticleFetchResult], indexes: list[int]) -> str:
    records = [_article_record(index, results[index]) for index in indexes]
    confirmed_topic = str(digest.get("interest") or "").strip()
    return json.dumps(
        {
            "digest_name": digest.get("name"),
            "digest_interest": digest.get("interest"),
            "confirmed_topic": confirmed_topic,
            "coverage_goal": _coverage_goal(digest.get("content_limits")),
            "instructions": (
                f"The reader's confirmed topic is: {confirmed_topic!r}. "
                "Rank and select by TOPICAL FIT FIRST, newsworthiness SECOND. "
                "The lead story MUST be squarely on the confirmed topic — never lead with an "
                "item that is merely dramatic, tragic, or attention-grabbing but off-topic. "
                "Order on-topic items ahead of tangential ones, and tangential ahead of unrelated. "
                "Choose the best Morning Dispatch issue from these already-approved sources. "
                "Among on-topic candidates, prefer concrete, timely, high-signal stories. "
                "Aim for the requested visible story count when enough relevant candidates exist. "
                "Reject ads, signup pages, thin promos, duplicates, and off-topic items. "
                "Return JSON only."
            ),
            "allowed_decisions": ["lead", "include", "exclude", "demote"],
            "allowed_sections": sorted(ALLOWED_SECTIONS),
            "articles": records,
            "schema": {
                "decisions": [
                    {
                        "index": "integer article index",
                        "decision": "lead|include|exclude|demote",
                        "section": "allowed section or null",
                        "confidence": "0.0-1.0",
                        "reason": "short reason",
                    }
                ]
            },
        },
        ensure_ascii=False,
    )


def _coverage_goal(content_limits: Any) -> dict[str, Any]:
    if not isinstance(content_limits, dict):
        return {"target_visible_items": None}
    try:
        target = int(content_limits.get("target_items") or content_limits.get("total_items"))
    except (TypeError, ValueError):
        target = None
    return {
        "target_visible_items": target,
        "lead_items": content_limits.get("lead_items"),
        "quality_floor": content_limits.get("quality_floor"),
    }


def _article_record(index: int, result: ArticleFetchResult) -> dict[str, Any]:
    return {
        "index": index,
        "title": result.title,
        "domain": result.domain or _domain(result.final_url or result.original_url),
        "source": result.payload.source_name,
        "summary": (result.editor_summary or result.excerpt)[:520],
        "keywords": list(result.keywords[:6]),
        "section": result.section,
        "tier": result.tier,
        "fetched": result.fetched,
        "relevance_score": result.relevance_score,
        "link_score": result.link_score,
    }


def _apply_editorial_payload(
    results: list[ArticleFetchResult],
    payload: dict[str, Any],
    *,
    model_name: str,
    core_tokens: set[str] | None = None,
    survey_mode: bool = False,
) -> tuple[list[ArticleFetchResult], list[AgentDecision]]:
    updated = list(results)
    core_tokens = core_tokens or set()
    decisions: list[AgentDecision] = []
    raw_decisions = payload.get("decisions", [])
    if not isinstance(raw_decisions, list):
        return updated, decisions

    # Enforce the lead-is-on-topic rule in code so a degraded or permissive model
    # cannot promote an off-topic story to the lead: when ANY core-topic candidate
    # exists, a model "lead" vote for a non-core item is ignored.
    has_core = any(
        result.tier != "dropped" and result.fetched and result_is_core_topic(result, core_tokens)
        for result in updated
    )

    lead_index: int | None = None
    lead_confidence = -1.0

    for raw in raw_decisions:
        if not isinstance(raw, dict):
            continue
        index = _safe_int(raw.get("index"))
        if index is None or not (0 <= index < len(updated)):
            continue
        result = updated[index]
        decision = str(raw.get("decision") or "").strip().lower()
        confidence = _safe_confidence(raw.get("confidence"))
        reason = str(raw.get("reason") or "").strip()[:280]
        section = _safe_section(raw.get("section"))
        action = "none"

        if decision == "exclude" and confidence >= 0.55 and _is_protected_from_editorial_exclusion(result):
            action = "preserve_approved_source"
        elif (
            decision == "exclude"
            and confidence >= 0.55
            and survey_mode
            and result.tier == "lower_confidence"
        ):
            # Survey-mode topics keep source-audit context items (already tiered
            # lower_confidence by the audit) instead of editorial re-dropping them.
            # The audit already applied the relevance/quality gate; this only
            # preserves breadth, it does not weaken the floor.
            action = "preserve_survey_context"
        elif decision == "exclude" and confidence >= 0.55 and result.payload.source_type != "market_snapshot":
            updated[index] = replace(result, tier="dropped")
            action = "drop"
        elif decision == "demote":
            updated[index] = replace(result, tier="lower_confidence", section=section or result.section)
            action = "demote"
        elif decision == "include":
            next_tier = "main" if result.fetched else "lower_confidence"
            updated[index] = replace(result, tier=next_tier, section=section or result.section)
            action = "include"
        elif decision == "lead" and result.fetched and confidence > lead_confidence:
            if has_core and not result_is_core_topic(result, core_tokens):
                # Reject an off-topic lead vote; record it as a no-op for traceability.
                action = "lead_rejected_off_topic"
            else:
                lead_index = index
                lead_confidence = confidence
                if section:
                    updated[index] = replace(result, section=section)
                action = "candidate_lead"
        elif section and result.tier != "dropped":
            updated[index] = replace(result, section=section)
            action = "section_update"

        if decision in {"lead", "include", "exclude", "demote"}:
            decisions.append(
                AgentDecision(
                    agent="editorial",
                    target=_target_for(result),
                    decision=decision,
                    action=action,
                    confidence=confidence,
                    reason=reason,
                    model_name=model_name,
                    metadata={"index": index, "section": section},
                )
            )

    if lead_index is not None and updated[lead_index].tier != "dropped":
        updated = [
            replace(result, tier="lead" if index == lead_index else ("main" if result.tier == "lead" else result.tier))
            for index, result in enumerate(updated)
        ]

    return updated, decisions


def _normalize_lead(
    results: list[ArticleFetchResult],
    core_tokens: set[str] | None = None,
) -> list[ArticleFetchResult]:
    core_tokens = core_tokens or set()
    normalized = list(results)
    # When core-topic coverage exists, the auto-lead must be a core-topic item; a
    # non-core item can never claim the lead slot even as a deterministic fallback.
    require_core = any(
        result.tier != "dropped" and result.fetched and result_is_core_topic(result, core_tokens)
        for result in normalized
    )
    lead_seen = False
    for index, result in enumerate(normalized):
        if result.tier == "dropped" or not result.fetched:
            if result.tier == "lead":
                normalized[index] = replace(result, tier="lower_confidence")
            continue
        lead_eligible = not require_core or result_is_core_topic(result, core_tokens)
        if not lead_seen and lead_eligible:
            normalized[index] = replace(result, tier="lead")
            lead_seen = True
        elif result.tier == "lead":
            normalized[index] = replace(result, tier="main")
    return normalized


def _is_protected_from_editorial_exclusion(result: ArticleFetchResult) -> bool:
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


def _safe_section(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    section = value.strip()
    return section if section in ALLOWED_SECTIONS else None


def _target_for(result: ArticleFetchResult) -> str:
    return result.canonical_url or result.final_url or result.original_url or result.title


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    return urlparse(url).netloc.removeprefix("www.") or None


def _elapsed_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def _client_model_name(client: Any, fallback: str | None) -> str | None:
    config = getattr(client, "config", None)
    model = getattr(config, "model", None)
    return str(model) if model else fallback
