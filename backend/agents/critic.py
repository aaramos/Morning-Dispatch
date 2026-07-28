from __future__ import annotations

import json
import re
from dataclasses import replace
from time import perf_counter
from collections.abc import Callable
from typing import Any, Iterable

from backend.agents.agentic import AgentDecision
from backend.agents.digestor.base import NormalizedPayload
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

MAX_CRITIC_ARTICLES = 250
MAX_NEWSLETTER_RECORDS = 20
MAX_CRITIC_SUMMARY_CHARS = 280
MAX_CRITIC_REASON_CHARS = 280
MIN_REQUIRED_CRITIC_MAX_TOKENS = 1400
MAX_REQUIRED_CRITIC_MAX_TOKENS = 8000
REQUIRED_CRITIC_BASE_TOKENS = 400
REQUIRED_CRITIC_TOKENS_PER_FINDING = 180
AUTO_REPAIR_ACTIONS = {"drop_article", "demote_article", "replace_lead", "clean_text"}
CRITIC_FINDING_TYPES = {
    "duplicate",
    "promotional",
    "weak_lead",
    "raw_newsletter_junk",
    "thin_context",
    "broken_link_noise",
    "low_value",
}
CRITIC_SEVERITIES = {"low", "medium", "high"}
DROP_FINDING_TYPES = {"duplicate", "promotional", "broken_link_noise", "low_value"}
DEMOTE_FINDING_TYPES = {"weak_lead", "thin_context", "low_confidence"}


async def apply_critic_repairs(
    digest: dict[str, Any],
    payloads: list[NormalizedPayload],
    results: Iterable[ArticleFetchResult],
    *,
    model_client: ModelClient | None = None,
    reasoning_callback: Callable[[str], None] | None = None,
    inference_run_id: str | None = None,
    max_articles: int | None = None,
    max_newsletter_records: int | None = None,
    required_inference: bool = False,
) -> tuple[list[ArticleFetchResult], list[AgentDecision]]:
    result_list = _deterministic_repairs(list(results))
    active_count = sum(1 for result in result_list if result.tier != "dropped")
    settings = get_settings()
    if active_count < 2:
        return result_list, [
            AgentDecision(
                agent="critic",
                target="issue",
                decision="skipped",
                action="single_candidate",
                reason="Only one active article was available, so no critic model call was needed.",
                model_name=settings.librarian_model,
                metadata={"active_count": active_count},
            )
        ]

    client = model_client if model_client is not None else ModelClient.from_settings(settings)
    model_name = _client_model_name(client, settings.librarian_model) if client is not None else settings.librarian_model
    if client is None or not result_list:
        if required_inference and result_list:
            raise required_model_unavailable("critic")
        return result_list, [
            AgentDecision(
                agent="critic",
                target="issue",
                decision="fallback",
                action="deterministic_repairs",
                reason="No model client was available, so deterministic critic repairs were applied.",
                model_name=model_name,
            )
        ]

    prompt = _critic_prompt(
        digest,
        payloads,
        result_list,
        max_articles=max_articles,
        max_newsletter_records=max_newsletter_records,
    )
    active_indexes = _critic_article_indexes(
        result_list,
        max_articles=max_articles,
    )
    response_schema = _critic_response_schema(active_indexes)
    max_tokens = (
        _required_critic_max_tokens(len(active_indexes))
        if required_inference
        else 1400
    )
    started_at = perf_counter()
    system_prompt = load_prompt("critic")
    payload: dict[str, Any] = {}
    for schema_attempt in range(1, 3 if required_inference else 2):
        attempt_prompt = (
            prompt
            if schema_attempt == 1
            else (
                f"{prompt}\n\nYour previous response failed the required response "
                "schema. Return publishable, summary, and a findings array using "
                "only the supplied article indexes. Return JSON only."
            )
        )
        try:
            request_kwargs: dict[str, Any] = {
                "system": system_prompt,
                "prompt": attempt_prompt,
                "max_tokens": max_tokens,
                "on_token": reasoning_callback,
            }
            if required_inference:
                request_kwargs["response_schema"] = response_schema
            if hasattr(client, "complete_json_with_metrics"):
                response, payload = await client.complete_json_with_metrics(
                    **request_kwargs
                )
                valid = _valid_critic_payload(payload, active_indexes)
                record_model_response_metric(
                    run_id=inference_run_id,
                    article_id=(
                        "critic_batch"
                        if schema_attempt == 1
                        else "critic_schema_repair"
                    ),
                    mode="critic",
                    model_client=client,
                    response=response,
                    system_prompt=system_prompt,
                    prompt=attempt_prompt,
                    status="success" if valid else "schema_error",
                    schema_valid=valid,
                    fallback_triggered=False,
                    error_detail=(
                        None if valid else "Critic response failed schema validation"
                    ),
                )
            else:
                payload = await client.complete_json(**request_kwargs)
                valid = _valid_critic_payload(payload, active_indexes)
        except TimeoutError as exc:
            if required_inference:
                raise required_timeout("critic") from exc
            raise
        except ModelClientError as exc:
            if required_inference:
                record_model_error_metric(
                    run_id=inference_run_id,
                    article_id="critic_batch",
                    mode="critic",
                    model_client=client,
                    system_prompt=system_prompt,
                    prompt=attempt_prompt,
                    status=exc.status,
                    error_detail=f"Critic inference failed ({exc.status})",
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
                    "critic",
                    exc,
                    attempts=schema_attempt,
                ) from exc
            return result_list, [
                AgentDecision(
                    agent="critic",
                    target="issue",
                    decision="fallback",
                    action="deterministic_repairs",
                    reason=f"Critic model failed, so deterministic repairs were used: {exc.status}",
                    model_name=model_name,
                    metadata={"status": exc.status, "elapsed_ms": _elapsed_ms(started_at)},
                )
            ]
        if valid:
            break
        if not required_inference:
            break
    else:  # pragma: no cover - loop always exits through break or exception.
        raise required_invalid_response("critic")
    if required_inference and not _valid_critic_payload(
        payload,
        active_indexes,
    ):
        raise required_invalid_response("critic")

    updated, decisions = _apply_critic_payload(result_list, payload, model_name=model_name)
    decisions.append(
        AgentDecision(
            agent="critic",
            target="issue",
            decision="publishable" if payload.get("publishable", True) else "needs_repair",
            action="critic_review",
            reason=str(payload.get("summary") or "Critic reviewed the draft issue.")[:280],
            model_name=model_name,
            metadata={"elapsed_ms": _elapsed_ms(started_at)},
        )
    )
    return _normalize_lead(updated), decisions


def _valid_critic_payload(
    payload: object,
    active_indexes: list[int],
) -> bool:
    if not isinstance(payload, dict):
        return False
    if set(payload) != {"publishable", "summary", "findings"}:
        return False
    summary = payload.get("summary")
    if (
        not isinstance(payload.get("publishable"), bool)
        or not isinstance(summary, str)
        or not summary.strip()
        or len(summary) > MAX_CRITIC_SUMMARY_CHARS
    ):
        return False
    findings = payload.get("findings")
    if not isinstance(findings, list) or len(findings) > len(active_indexes):
        return False
    allowed_indexes = set(active_indexes)
    required_fields = {
        "type",
        "target_index",
        "severity",
        "recommended_action",
        "reason",
    }
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != required_fields:
            return False
        target_index = finding.get("target_index")
        if (
            target_index is not None
            and (
                isinstance(target_index, bool)
                or not isinstance(target_index, int)
                or target_index not in allowed_indexes
            )
        ):
            return False
        reason = finding.get("reason")
        if (
            finding.get("type") not in CRITIC_FINDING_TYPES
            or finding.get("severity") not in CRITIC_SEVERITIES
            or finding.get("recommended_action")
            not in AUTO_REPAIR_ACTIONS | {"none"}
            or not isinstance(reason, str)
            or not reason.strip()
            or len(reason) > MAX_CRITIC_REASON_CHARS
        ):
            return False
    return True


def _critic_article_indexes(
    results: list[ArticleFetchResult],
    *,
    max_articles: int | None,
) -> list[int]:
    article_limit = _prompt_limit(
        max_articles,
        MAX_CRITIC_ARTICLES,
        minimum=1,
    )
    return [
        index
        for index, result in enumerate(results[:article_limit])
        if result.tier != "dropped"
    ]


def _critic_response_schema(active_indexes: list[int]) -> dict[str, Any]:
    finding_schema = {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": sorted(CRITIC_FINDING_TYPES),
            },
            "target_index": {
                "anyOf": [
                    {
                        "type": "integer",
                        "enum": active_indexes,
                    },
                    {"type": "null"},
                ]
            },
            "severity": {
                "type": "string",
                "enum": sorted(CRITIC_SEVERITIES),
            },
            "recommended_action": {
                "type": "string",
                "enum": sorted(AUTO_REPAIR_ACTIONS | {"none"}),
            },
            "reason": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_CRITIC_REASON_CHARS,
            },
        },
        "required": [
            "type",
            "target_index",
            "severity",
            "recommended_action",
            "reason",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "publishable": {"type": "boolean"},
            "summary": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_CRITIC_SUMMARY_CHARS,
            },
            "findings": {
                "type": "array",
                "minItems": 0,
                "maxItems": len(active_indexes),
                "items": finding_schema,
            },
        },
        "required": ["publishable", "summary", "findings"],
        "additionalProperties": False,
    }


def _required_critic_max_tokens(active_article_count: int) -> int:
    return min(
        MAX_REQUIRED_CRITIC_MAX_TOKENS,
        max(
            MIN_REQUIRED_CRITIC_MAX_TOKENS,
            REQUIRED_CRITIC_BASE_TOKENS
            + (
                max(0, int(active_article_count))
                * REQUIRED_CRITIC_TOKENS_PER_FINDING
            ),
        ),
    )


def _deterministic_repairs(results: list[ArticleFetchResult]) -> list[ArticleFetchResult]:
    repaired: list[ArticleFetchResult] = []
    seen_titles: set[str] = set()
    for result in results:
        normalized_title = _normalized_title(result.title)
        if normalized_title and normalized_title in seen_titles:
            repaired.append(replace(result, tier="dropped"))
            continue
        if normalized_title:
            seen_titles.add(normalized_title)
        repaired.append(result)
    return _normalize_lead(repaired)


def _critic_prompt(
    digest: dict[str, Any],
    payloads: list[NormalizedPayload],
    results: list[ArticleFetchResult],
    *,
    max_articles: int | None = None,
    max_newsletter_records: int | None = None,
) -> str:
    article_limit = _prompt_limit(max_articles, MAX_CRITIC_ARTICLES, minimum=1)
    newsletter_limit = _prompt_limit(max_newsletter_records, MAX_NEWSLETTER_RECORDS, minimum=0)
    newsletter_records = [
        {
            "sender": payload.source_name,
            "subject": str((payload.metadata or {}).get("subject") or "")[:140],
            "text_sample": " ".join(payload.raw_text.split())[:420],
        }
        for payload in payloads
        if payload.source_type == "gmail"
    ][:newsletter_limit]
    active_indexes = set(
        _critic_article_indexes(
            results,
            max_articles=max_articles,
        )
    )
    article_records = [
        {
            "index": index,
            "title": result.title,
            "domain": result.domain,
            "tier": result.tier,
            "section": result.section,
            "summary": (result.editor_summary or result.excerpt)[:520],
            "status": result.status,
            "score": result.relevance_score,
        }
        for index, result in enumerate(results[:article_limit])
        if index in active_indexes
    ]
    return json.dumps(
        {
            "digest_name": digest.get("name"),
            "digest_interest": digest.get("interest"),
            "instructions": (
                "Review this draft Morning Dispatch issue for quality. "
                "Prefer safe repairs only: drop duplicate/promotional/low-value stories, demote weak stories, "
                "replace the lead with a stronger existing article, or request text cleanup. "
                "Do not ask for new sources or broad web research."
            ),
            "auto_repair_actions": sorted(AUTO_REPAIR_ACTIONS),
            "articles": article_records,
            "newsletter_samples": newsletter_records,
            "schema": {
                "publishable": "boolean",
                "summary": "short overall critique",
                "findings": [
                    {
                        "type": "duplicate|promotional|weak_lead|raw_newsletter_junk|thin_context|broken_link_noise|low_value",
                        "target_index": "optional integer article index",
                        "severity": "low|medium|high",
                        "recommended_action": "drop_article|demote_article|replace_lead|clean_text|none",
                        "reason": "short reason",
                    }
                ],
            },
        },
        ensure_ascii=False,
    )


def _prompt_limit(value: int | None, maximum: int, *, minimum: int) -> int:
    if value is None:
        return maximum
    try:
        return max(minimum, min(int(value), maximum))
    except (TypeError, ValueError):
        return maximum


def _apply_critic_payload(
    results: list[ArticleFetchResult],
    payload: dict[str, Any],
    *,
    model_name: str,
) -> tuple[list[ArticleFetchResult], list[AgentDecision]]:
    updated = list(results)
    decisions: list[AgentDecision] = []
    raw_findings = payload.get("findings", [])
    if not isinstance(raw_findings, list):
        return updated, decisions

    for raw in raw_findings:
        if not isinstance(raw, dict):
            continue
        finding_type = str(raw.get("type") or "quality").strip().lower()
        action = str(raw.get("recommended_action") or "none").strip().lower()
        severity = str(raw.get("severity") or "low").strip().lower()
        reason = str(raw.get("reason") or "").strip()[:280]
        index = _safe_int(raw.get("target_index"))
        target = "issue" if index is None or not (0 <= index < len(updated)) else _target_for(updated[index])
        applied_action = "none"

        if action in AUTO_REPAIR_ACTIONS and index is not None and 0 <= index < len(updated):
            result = updated[index]
            if action == "drop_article" and finding_type in DROP_FINDING_TYPES and result.payload.source_type != "market_snapshot":
                updated[index] = replace(result, tier="dropped")
                applied_action = "drop_article"
            elif action == "demote_article" and finding_type in DEMOTE_FINDING_TYPES | DROP_FINDING_TYPES:
                updated[index] = replace(result, tier="lower_confidence")
                applied_action = "demote_article"
            elif action == "replace_lead" and result.fetched and result.tier != "dropped":
                updated = _set_lead(updated, index)
                applied_action = "replace_lead"
            elif action == "clean_text":
                applied_action = "clean_text"
        elif action == "clean_text":
            applied_action = "clean_text"

        decisions.append(
            AgentDecision(
                agent="critic",
                target=target,
                decision=finding_type,
                action=applied_action,
                reason=reason,
                model_name=model_name,
                metadata={"severity": severity, "recommended_action": action, "target_index": index},
            )
        )

    return updated, decisions


def _normalize_lead(results: list[ArticleFetchResult]) -> list[ArticleFetchResult]:
    lead_index = next(
        (index for index, result in enumerate(results) if result.tier == "lead" and result.fetched),
        None,
    )
    if lead_index is None:
        lead_index = next(
            (index for index, result in enumerate(results) if result.tier != "dropped" and result.fetched),
            None,
        )
    if lead_index is None:
        return results
    return _set_lead(results, lead_index)


def _set_lead(results: list[ArticleFetchResult], lead_index: int) -> list[ArticleFetchResult]:
    updated: list[ArticleFetchResult] = []
    for index, result in enumerate(results):
        if result.tier == "dropped":
            updated.append(result)
        elif index == lead_index:
            updated.append(replace(result, tier="lead"))
        elif result.tier == "lead":
            updated.append(replace(result, tier="main"))
        else:
            updated.append(result)
    return updated


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _target_for(result: ArticleFetchResult) -> str:
    return result.canonical_url or result.final_url or result.original_url or result.title


def _normalized_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _elapsed_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def _client_model_name(client: Any, fallback: str | None) -> str | None:
    config = getattr(client, "config", None)
    model = getattr(config, "model", None)
    return str(model) if model else fallback
