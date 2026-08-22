from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from dataclasses import replace
from time import perf_counter
from typing import Iterable
from urllib.parse import urlparse

from backend.agents.discovery.language_support import trusted_script_language_patterns
from backend.agents.inference_contract import (
    RequiredInferenceError,
    required_budget_exhausted,
    required_invalid_response,
    required_model_failure,
    required_model_unavailable,
)
from backend.agents.librarian.articles import ArticleFetchResult
from backend.agents.model import MODEL_CAPACITY_STATUS, ModelClient, ModelClientConfig, ModelClientError
from backend.app.core.config import get_settings
from backend.app.core.prompt_loader import load_prompt
from backend.app.db import database


MAX_SUMMARY_CHARS = 620
MAX_MODEL_TITLE_CHARS = 180
MAX_MODEL_SUMMARY_WORDS = 45
MAX_MODEL_SUMMARY_CHARS = 500
MAX_MODEL_KEYWORDS = 5
MAX_MODEL_KEYWORD_CHARS = 48
MAX_BATCH_EVIDENCE_CHARS = 1000
MAX_REPAIR_EVIDENCE_CHARS = 1000
MAX_BATCH_USER_PROMPT_CHARS = 20_000
# Per-article enrichment input clip: how much of the article body the librarian model
# sees when writing the title/summary/keywords. Larger windows improve summary
# faithfulness and entity coverage; sized for 32k+ context models (Qwen3.6-35B, Gemma-4).
MAX_MODEL_TEXT_CHARS = 12500
# Foreign full-article translation: translate the whole body, not a clipped lead,
# so a selected article is delivered in full English rather than a partial pass.
FOREIGN_TRANSLATION_BODY_CHARS = 16000
FOREIGN_TRANSLATION_MAX_TOKENS = 4000
# Cap how many foreign-language articles get a full (body-in, up to 4000-token-out)
# translation per build. Translation is the dominant per-article model cost and is
# serialized by the model server's concurrency=1, so an uncapped foreign-heavy run
# can stretch the rank stage to an hour+. The cap keeps the top-ranked foreign items;
# lower-ranked foreign articles are kept untranslated (demoted) rather than blocking
# the build. The rank stage also has an overall wall-clock budget as a final backstop.
MAX_FOREIGN_TRANSLATIONS_PER_RUN = 12
LIBRARIAN_BATCH_SYSTEM_PROMPT = """
You are a content librarian processing a bounded batch of independent articles.
Return exactly one JSON object with a single top-level field named "items".
"items" must be an array with exactly one object for every supplied input id,
in the same order. Copy each id exactly. Every item must contain:
- id: string
- title: non-empty canonical clean title, at most 180 characters
- summary: non-empty concise summary, at most 45 words and 500 characters
- keywords: at most 5 non-empty string labels, each at most 48 characters
- content_type: one of article, opinion, tutorial, podcast,
  newsletter_fallback, or discussion
Do not add prose, markdown, array elements that are not objects, or top-level
article fields. Do not omit or combine input ids.
""".strip()
logger = logging.getLogger(__name__)
MODEL_ENRICHED_SOURCES = {"model", "model_cache", "model_fallback"}


async def enrich_articles(
    results: Iterable[ArticleFetchResult],
    *,
    model_client: ModelClient | None = None,
    translation_client: ModelClient | None = None,
    model_max_items: int | None = None,
    defer_foreign_translation: bool = False,
) -> list[ArticleFetchResult]:
    """Enrich fetched article results without using digest-specific interests."""
    result_list = list(results)
    settings = get_settings()
    client = model_client if model_client is not None else ModelClient.from_settings(settings)
    max_items = settings.librarian_model_max_items if model_max_items is None else max(0, model_max_items)
    model_result_ids = _model_candidate_ids(result_list, max_items) if client is not None else set()
    enriched: list[ArticleFetchResult] = []
    tasks = []
    for result in result_list:
        if defer_foreign_translation and _needs_metadata_translation(result):
            tasks.append(_defer_foreign_translation(result))
            continue
        tasks.append(
            enrich_article_with_model(
                result,
                model_client=(
                    client
                    if id(result) in model_result_ids
                    or _needs_metadata_translation(result)
                    else None
                ),
                translation_client=translation_client,
            )
        )
    for enriched_result in await asyncio.gather(*tasks):
        if enriched_result.tier == "dropped":
            continue
        enriched.append(enriched_result)
    return enriched


async def _defer_foreign_translation(
    result: ArticleFetchResult,
) -> ArticleFetchResult:
    """Preserve a foreign candidate until V2 early rank selects survivors."""
    deterministic = enrich_article(result)
    return replace(
        deterministic,
        metadata={
            **dict(deterministic.metadata or {}),
            "translation": {
                "translated": False,
                "mode": "deferred_until_early_rank",
                "stage": "pre_rank",
            },
        },
    )


def enrich_article(result: ArticleFetchResult) -> ArticleFetchResult:
    if result.payload.source_type == "market_snapshot":
        source_text = _market_snapshot_text(result)
        keywords = extract_keywords(source_text, result.title)
        return replace(
            result,
            text=source_text,
            excerpt=source_text,
            editor_summary=source_text,
            keywords=tuple(keywords),
            content_type="market",
            enrichment_source="deterministic",
        )

    source_text = _clean_article_text(result.title, result.text or result.excerpt or fallback_text(result))
    keywords = extract_keywords(source_text, result.title)
    summary = summarize(result.title, source_text, set(keywords))
    content_type = classify_content_type(result, source_text, keywords)

    if not result.fetched:
        content_type = "fallback_snippet"
        summary = fallback_summary(result)

    quality_tier = "dropped" if should_drop_result(result, source_text) else result.tier
    return replace(
        result,
        text=source_text if result.fetched else result.text,
        excerpt=summary or result.excerpt,
        editor_summary=summary or result.excerpt,
        keywords=tuple(keywords),
        content_type=content_type,
        tier=quality_tier,
        enrichment_source="deterministic",
    )


async def enrich_article_with_model(
    result: ArticleFetchResult,
    *,
    model_client: ModelClient | None = None,
    translation_client: ModelClient | None = None,
    metrics_context: dict[str, object] | None = None,
) -> ArticleFetchResult:
    if result.enrichment_source in MODEL_ENRICHED_SOURCES:
        return result

    deterministic = enrich_article(result)
    if _needs_metadata_translation(deterministic):
        # Foreign translation runs on the dedicated translation route when one is
        # supplied, falling back to the librarian/default client otherwise.
        return await _assess_and_translate_foreign(
            deterministic,
            model_client=translation_client if translation_client is not None else model_client,
        )

    if model_client is None or deterministic.tier == "dropped" or not deterministic.fetched:
        return deterministic

    prompt = _librarian_prompt(deterministic)
    started_at = perf_counter()
    model_response = None
    try:
        if hasattr(model_client, "complete_json_with_metrics"):
            model_response, model_payload = await model_client.complete_json_with_metrics(
                system=load_prompt("librarian"),
                prompt=prompt,
                max_tokens=220,
            )
        else:
            model_payload = await model_client.complete_json(
                system=load_prompt("librarian"),
                prompt=prompt,
                max_tokens=220,
            )
    except ModelClientError as exc:
        logger.info("Librarian model enrichment failed for %s: %s", result.original_url, exc)
        _record_model_metric(
            result=deterministic,
            metrics_context=metrics_context,
            model_client=model_client,
            prompt=prompt,
            status=exc.status,
            schema_valid=False,
            fallback_triggered=True,
            total_ms=exc.total_ms if exc.total_ms is not None else _elapsed_ms(started_at),
            queue_wait_ms=exc.queue_wait_ms,
            ttft_ms=exc.ttft_ms,
            generation_ms=exc.generation_ms,
            prompt_tokens=exc.prompt_tokens,
            completion_tokens=exc.completion_tokens,
            tokens_per_sec=exc.tokens_per_sec,
            summary_word_count=_word_count(deterministic.editor_summary or deterministic.excerpt),
            error_detail=str(exc),
        )
        if exc.status == MODEL_CAPACITY_STATUS:
            fallback = _fallback_model_client(model_client)
            if fallback is not None:
                return await _retry_with_fallback_model(
                    deterministic,
                    prompt=prompt,
                    fallback_client=fallback,
                    metrics_context=metrics_context,
                )
            return replace(deterministic, enrichment_source="model_capacity_fallback")
        return replace(deterministic, enrichment_source="deterministic")

    enriched = _apply_model_payload(deterministic, model_payload)
    _record_model_metric(
        result=enriched,
        metrics_context=metrics_context,
        model_client=model_client,
        prompt=prompt,
        status="success",
        schema_valid=True,
        fallback_triggered=False,
        total_ms=getattr(model_response, "total_ms", None) or _elapsed_ms(started_at),
        queue_wait_ms=getattr(model_response, "queue_wait_ms", None),
        ttft_ms=getattr(model_response, "ttft_ms", None),
        generation_ms=getattr(model_response, "generation_ms", None),
        prompt_tokens=getattr(model_response, "prompt_tokens", None),
        completion_tokens=getattr(model_response, "completion_tokens", None),
        tokens_per_sec=getattr(model_response, "tokens_per_sec", None),
        classification_label=enriched.content_type,
        classification_confidence=_classification_confidence(model_payload),
        summary_word_count=_word_count(enriched.editor_summary or enriched.excerpt),
    )
    return enriched


async def _retry_with_fallback_model(
    result: ArticleFetchResult,
    *,
    prompt: str,
    fallback_client: ModelClient,
    metrics_context: dict[str, object] | None,
) -> ArticleFetchResult:
    started_at = perf_counter()
    model_response = None
    try:
        if hasattr(fallback_client, "complete_json_with_metrics"):
            model_response, model_payload = await fallback_client.complete_json_with_metrics(
                system=load_prompt("librarian"),
                prompt=prompt,
                max_tokens=220,
            )
        else:
            model_payload = await fallback_client.complete_json(
                system=load_prompt("librarian"),
                prompt=prompt,
                max_tokens=220,
            )
    except ModelClientError as exc:
        _record_model_metric(
            result=result,
            metrics_context=metrics_context,
            model_client=fallback_client,
            prompt=prompt,
            status=exc.status,
            schema_valid=False,
            fallback_triggered=True,
            total_ms=exc.total_ms if exc.total_ms is not None else _elapsed_ms(started_at),
            queue_wait_ms=exc.queue_wait_ms,
            ttft_ms=exc.ttft_ms,
            generation_ms=exc.generation_ms,
            prompt_tokens=exc.prompt_tokens,
            completion_tokens=exc.completion_tokens,
            tokens_per_sec=exc.tokens_per_sec,
            summary_word_count=_word_count(result.editor_summary or result.excerpt),
            error_detail=str(exc),
        )
        return replace(result, enrichment_source="model_capacity_fallback")

    enriched = _apply_model_payload(result, model_payload)
    enriched = replace(enriched, enrichment_source="model_fallback")
    _record_model_metric(
        result=enriched,
        metrics_context=metrics_context,
        model_client=fallback_client,
        prompt=prompt,
        status="success",
        schema_valid=True,
        fallback_triggered=True,
        total_ms=getattr(model_response, "total_ms", None) or _elapsed_ms(started_at),
        queue_wait_ms=getattr(model_response, "queue_wait_ms", None),
        ttft_ms=getattr(model_response, "ttft_ms", None),
        generation_ms=getattr(model_response, "generation_ms", None),
        prompt_tokens=getattr(model_response, "prompt_tokens", None),
        completion_tokens=getattr(model_response, "completion_tokens", None),
        tokens_per_sec=getattr(model_response, "tokens_per_sec", None),
        classification_label=enriched.content_type,
        classification_confidence=_classification_confidence(model_payload),
        summary_word_count=_word_count(enriched.editor_summary or enriched.excerpt),
    )
    return enriched


def _fallback_model_client(model_client: object) -> ModelClient | None:
    settings = get_settings()
    config = getattr(model_client, "config", None)
    current_model = str(getattr(config, "model", "") or settings.librarian_model or "")
    # Fall back to the configured default model (settings.librarian_model, currently
    # Qwen3.6-35B-A3B-oQ6-mtp) rather than a hard-coded id, so the retry target follows
    # config and can't go stale. When the librarian route already runs the default,
    # current_model == fallback_model and the guard below returns None (no point retrying
    # the same model — capacity errors then degrade to deterministic enrichment).
    fallback_model = settings.librarian_model
    if not fallback_model or current_model == fallback_model:
        return None
    base_url = str(getattr(config, "base_url", None) or settings.model_base_url or "")
    if not base_url:
        return None
    return ModelClient(
        ModelClientConfig(
            base_url=base_url,
            model=fallback_model,
            api_key=getattr(config, "api_key", None) or settings.model_api_key,
            timeout_seconds=float(getattr(config, "timeout_seconds", None) or settings.model_timeout_seconds),
            concurrency=int(getattr(config, "concurrency", None) or settings.model_concurrency),
        )
    )


async def refine_ranked_articles_with_model(
    results: Iterable[ArticleFetchResult],
    *,
    model_client: ModelClient | None = None,
    translation_client: ModelClient | None = None,
    model_max_items: int | None = None,
    inference_run_id: str | None = None,
    metrics_mode: str = "single",
    batch_size: int = 1,
    required_inference: bool = False,
) -> list[ArticleFetchResult]:
    result_list = list(results)
    settings = get_settings()
    client = model_client if model_client is not None else ModelClient.from_settings(settings)
    # Foreign translation runs on its own route so it can be pointed at a
    # translation-tuned model independently of the librarian. Fall back to the
    # librarian/default client when no dedicated translation client is supplied.
    translator = translation_client if translation_client is not None else client
    max_items = settings.librarian_model_max_items if model_max_items is None else max(0, model_max_items)
    if batch_size > 1:
        return await _refine_ranked_articles_batched(
            result_list,
            model_client=client,
            translation_client=translator,
            model_max_items=max_items,
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_size=max(2, min(int(batch_size), 12)),
            required_inference=required_inference,
        )
    translations_used = 0
    tasks = []
    for index, result in enumerate(result_list):
        needs_translation = _needs_metadata_translation(result)
        if needs_translation:
            # Foreign translation is the dominant per-article cost and is serialized by
            # the model server. Cap how many we run per build (top-ranked first, since
            # result_list is already ranked) so one foreign-heavy run can't grind the
            # rank stage for an hour and jam the queue. Over-budget foreign items are
            # kept untranslated rather than translated.
            use_client = translator is not None and translations_used < MAX_FOREIGN_TRANSLATIONS_PER_RUN
            if use_client:
                translations_used += 1
            tasks.append(
                enrich_article_with_model(
                    result,
                    model_client=client if use_client else None,
                    translation_client=translator if use_client else None,
                    metrics_context=_metrics_context_for_result(result, inference_run_id, metrics_mode)
                    if use_client and inference_run_id
                    else None,
                )
            )
        else:
            use_client = client is not None and index < max_items
            tasks.append(
                enrich_article_with_model(
                    result,
                    model_client=client if use_client else None,
                    metrics_context=_metrics_context_for_result(result, inference_run_id, metrics_mode)
                    if use_client and inference_run_id
                    else None,
                )
            )
    return list(await asyncio.gather(*tasks))


async def _refine_ranked_articles_batched(
    results: list[ArticleFetchResult],
    *,
    model_client: ModelClient | None,
    translation_client: ModelClient | None,
    model_max_items: int,
    inference_run_id: str | None,
    metrics_mode: str,
    batch_size: int,
    required_inference: bool = False,
) -> list[ArticleFetchResult]:
    """Use one Librarian request per bounded item batch, preserving list order."""
    from backend.app.services.pipeline_budget import (
        ModelCallBudgetExceeded,
        active_model_call_budget,
        configure_model_call_stage,
    )

    output = [
        result
        if result.enrichment_source in MODEL_ENRICHED_SOURCES
        else enrich_article(result)
        for result in results
    ]
    translation_candidates: list[int] = []
    model_indexes: list[int] = []
    required_model_indexes = [
        index
        for index, result in enumerate(output)
        if (
            result.enrichment_source not in MODEL_ENRICHED_SOURCES
            and result.tier != "dropped"
            and result.fetched
            and not _needs_metadata_translation(result)
        )
    ]
    if required_inference and required_model_indexes and model_max_items <= 0:
        raise required_budget_exhausted("librarian")
    if required_inference and required_model_indexes and model_client is None:
        raise required_model_unavailable("librarian")
    for index, result in enumerate(output):
        if _needs_metadata_translation(result):
            if translation_client is not None:
                translation_candidates.append(index)
            continue
        if (
            model_client is not None
            and len(model_indexes) < model_max_items
            and result.enrichment_source not in MODEL_ENRICHED_SOURCES
            and result.tier != "dropped"
            and result.fetched
        ):
            model_indexes.append(index)
    if (
        required_inference
        and len(model_indexes) < len(required_model_indexes)
    ):
        raise required_budget_exhausted("librarian")

    planned_batches = (
        (len(model_indexes) + batch_size - 1) // batch_size
        if model_client is not None
        else 0
    )
    audit_candidate_count = sum(
        result.tier != "dropped"
        and (result.fetched or result.link_score >= 0.55)
        for result in output
    )
    if required_inference and planned_batches:
        try:
            configure_model_call_stage(
                "librarian",
                planned_calls=planned_batches,
                repair_calls=1,
                downstream_reservations={
                    "source_audit": (
                        (audit_candidate_count + 3) // 4
                    )
                    + 1,
                    "editorial": 2,
                    "critic": 2,
                },
            )
        except ModelCallBudgetExceeded as error:
            raise required_budget_exhausted("librarian") from error
    active_budget = active_model_call_budget()
    planned_repair_calls = (
        0
        if not required_inference or not planned_batches
        else (
            max(
                0,
                active_budget.stage_model_repair_limits.get("librarian", 0)
                - active_budget.stage_model_repair_claims.get("librarian", 0),
            )
            if active_budget is not None
            else 1
        )
    )
    available_calls = (
        active_budget.remaining_model_calls(stage="translation")
        if active_budget is not None
        else MAX_FOREIGN_TRANSLATIONS_PER_RUN + planned_batches
    )
    translation_limit = min(
        MAX_FOREIGN_TRANSLATIONS_PER_RUN,
        # Preserve capacity for source audit, editorial, and critic after the
        # Librarian stage instead of allowing translation to consume the whole
        # aggregate build budget.
        max(
            0,
            available_calls
            - planned_batches
            - planned_repair_calls,
        ),
    )
    translation_indexes = translation_candidates[:translation_limit]
    if (
        required_inference
        and len(translation_indexes) < len(translation_candidates)
    ):
        raise required_budget_exhausted("librarian")

    # Translation is intentionally downstream of early rank in Agentic V2. It
    # remains per-document because each selected article requests a full body.
    if translation_indexes:
        try:
            translated = await asyncio.gather(
                *[
                    _assess_and_translate_foreign(
                        output[index],
                        model_client=translation_client,
                        required_inference=required_inference,
                    )
                    for index in translation_indexes
                ]
            )
        except ModelCallBudgetExceeded as error:
            if required_inference:
                raise required_budget_exhausted("librarian") from error
            raise
        for index, result in zip(
            translation_indexes,
            translated,
            strict=True,
        ):
            output[index] = result

    batches = [
        model_indexes[offset : offset + batch_size]
        for offset in range(0, len(model_indexes), batch_size)
    ]
    repair_available = required_inference and (
        active_budget is None
        or (
            active_budget.stage_model_repair_claims.get("librarian", 0)
            < active_budget.stage_model_repair_limits.get("librarian", 0)
        )
    )
    for batch_number, indexes in enumerate(batches, start=1):
        active_budget = active_model_call_budget()
        if active_budget is not None:
            if not active_budget.can_make_model_call(stage="librarian"):
                if required_inference:
                    raise required_budget_exhausted("librarian")
                break
        batch_results, repair_used = await _enrich_librarian_batch(
            [output[index] for index in indexes],
            model_client=model_client,
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_number=batch_number,
            required_inference=required_inference,
            allow_repair=repair_available,
        )
        if repair_used:
            repair_available = False
        for index, result in zip(indexes, batch_results, strict=True):
            output[index] = result
    return output


async def _enrich_librarian_batch(
    results: list[ArticleFetchResult],
    *,
    model_client: ModelClient | None,
    inference_run_id: str | None,
    metrics_mode: str,
    batch_number: int,
    required_inference: bool = False,
    allow_repair: bool = True,
) -> tuple[list[ArticleFetchResult], bool]:
    if model_client is None or not results:
        if required_inference and results:
            raise required_model_unavailable("librarian")
        return results, False
    items = [
        _librarian_batch_input(result, index=index)
        for index, result in enumerate(results)
    ]
    prompt = _bounded_librarian_batch_prompt(
        {
            "instruction": (
                "Enrich every article independently. Return one item for every "
                "input id without adding facts."
            ),
            "response_schema": _librarian_batch_response_schema(),
            "items": items,
        },
    )
    response = None
    raw_items: list[object] | None = None
    attempt_prompt = prompt
    repair_used = False
    structural_issue = "not_recorded"
    max_attempts = (
        2 if required_inference and allow_repair else 1
    )
    max_tokens = _librarian_batch_max_tokens(len(results))
    response_schema = _librarian_batch_json_schema(len(results))
    for schema_attempt in range(1, max_attempts + 1):
        if schema_attempt == 2:
            from backend.app.services.pipeline_budget import (
                ModelCallBudgetExceeded,
                claim_model_call_repair,
            )

            try:
                claim_model_call_repair("librarian")
            except ModelCallBudgetExceeded as error:
                raise required_budget_exhausted("librarian") from error
            repair_used = True
            attempt_prompt = _librarian_batch_repair_prompt(
                results,
                structural_issue=structural_issue,
            )
        attempt_started_at = perf_counter()
        try:
            if hasattr(model_client, "complete_json_with_metrics"):
                response, payload = await model_client.complete_json_with_metrics(
                    system=LIBRARIAN_BATCH_SYSTEM_PROMPT,
                    prompt=attempt_prompt,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
            else:
                payload = await model_client.complete_json(
                    system=LIBRARIAN_BATCH_SYSTEM_PROMPT,
                    prompt=attempt_prompt,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
        except TimeoutError as exc:
            if required_inference:
                raise RequiredInferenceError(
                    stage="librarian",
                    code="model_timeout",
                    status="timeout",
                    attempts=schema_attempt,
                ) from exc
            raise
        except ModelClientError as exc:
            logger.info(
                "Librarian batch %s failed for %d articles: %s",
                batch_number,
                len(results),
                exc.status,
            )
            invalid_output = exc.status in {
                "empty_output",
                "parse_error",
                "schema_error",
                "invalid_response",
            }
            structural_issue = f"model_{exc.status}"
            if (
                required_inference
                and invalid_output
                and schema_attempt < max_attempts
            ):
                _record_librarian_batch_failure(
                    results[0],
                    model_client=model_client,
                    inference_run_id=inference_run_id,
                    metrics_mode=metrics_mode,
                    batch_number=batch_number,
                    schema_attempt=schema_attempt,
                    prompt=attempt_prompt,
                    started_at=attempt_started_at,
                    error=exc,
                )
                continue
            if required_inference:
                _record_librarian_batch_failure(
                    results[0],
                    model_client=model_client,
                    inference_run_id=inference_run_id,
                    metrics_mode=metrics_mode,
                    batch_number=batch_number,
                    schema_attempt=schema_attempt,
                    prompt=attempt_prompt,
                    started_at=attempt_started_at,
                    error=exc,
                )
                raise required_model_failure(
                    "librarian",
                    exc,
                    attempts=schema_attempt,
                ) from exc
            return results, False

        structural_issue = _librarian_batch_payload_issue(
            payload,
            len(results),
        )
        if (
            structural_issue == "summary"
            and schema_attempt == max_attempts
        ):
            normalized_payload = _normalize_librarian_summary_word_limits(
                payload,
            )
            normalized_issue = _librarian_batch_payload_issue(
                normalized_payload,
                len(results),
            )
            if normalized_issue is None:
                payload = normalized_payload
                structural_issue = None
        if structural_issue is None:
            raw_items = payload["items"]
            break
        if not required_inference:
            logger.warning(
                "Librarian batch %s returned no complete item array; keeping "
                "deterministic artifacts.",
                batch_number,
            )
            return results, False
        _record_librarian_schema_failure(
            results[0],
            model_client=model_client,
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_number=batch_number,
            schema_attempt=schema_attempt,
            structural_issue=structural_issue,
            prompt=attempt_prompt,
            started_at=attempt_started_at,
            response=response,
        )
    if raw_items is None:
        raise required_invalid_response(
            "librarian",
            attempts=max_attempts,
        )
    by_id = {
        str(item.get("id")): item
        for item in raw_items
        if isinstance(item, dict)
    }
    enriched: list[ArticleFetchResult] = []
    for index, result in enumerate(results):
        item = by_id.get(str(index))
        if item is None:
            enriched.append(result)
            continue
        applied = _apply_model_payload(result, item)
        enriched.append(
            replace(
                applied,
                metadata={
                    **dict(applied.metadata or {}),
                    "librarian_batch": {
                        "batch_number": batch_number,
                        "batch_size": len(results),
                    },
                },
            )
        )
    metric_result = next(
        (
            item
            for item in enriched
            if item.enrichment_source == "model"
        ),
        results[0],
    )
    _record_model_metric(
        result=metric_result,
        metrics_context=_batch_metrics_context(
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_number=batch_number,
            suffix=f"attempt-{schema_attempt}",
        ),
        model_client=model_client,
        prompt=attempt_prompt,
        status="success",
        schema_valid=True,
        fallback_triggered=False,
        total_ms=(
            getattr(response, "total_ms", None)
            or _elapsed_ms(attempt_started_at)
        ),
        queue_wait_ms=getattr(response, "queue_wait_ms", None),
        ttft_ms=getattr(response, "ttft_ms", None),
        generation_ms=getattr(response, "generation_ms", None),
        prompt_tokens=getattr(response, "prompt_tokens", None),
        completion_tokens=getattr(response, "completion_tokens", None),
        tokens_per_sec=getattr(response, "tokens_per_sec", None),
        classification_label="batch",
        summary_word_count=sum(
            _word_count(item.editor_summary or item.excerpt)
            for item in enriched
        ),
    )
    return enriched, repair_used


def _librarian_batch_max_tokens(candidate_count: int) -> int:
    return 2400


def _librarian_batch_response_schema() -> dict[str, list[dict[str, object]]]:
    return {
        "items": [
            {
                "id": "input id",
                "title": "concise title, max 180 characters",
                "summary": "summary, max 45 words and 500 characters",
                "keywords": ["1 to 5 labels, each max 48 characters"],
                "content_type": (
                    "article|opinion|tutorial|podcast|"
                    "newsletter_fallback|discussion"
                ),
            }
        ]
    }


def _librarian_batch_json_schema(
    candidate_count: int,
) -> dict[str, object]:
    content_types = [
        "article",
        "opinion",
        "tutorial",
        "podcast",
        "newsletter_fallback",
        "discussion",
    ]
    item_schemas = [
        {
            "type": "object",
            "properties": {
                "id": {"type": "string", "const": str(index)},
                "title": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_MODEL_TITLE_CHARS,
                },
                "summary": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_MODEL_SUMMARY_CHARS,
                    "description": (
                        f"Concise summary with at most "
                        f"{MAX_MODEL_SUMMARY_WORDS} words."
                    ),
                },
                "keywords": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MODEL_KEYWORDS,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_MODEL_KEYWORD_CHARS,
                    },
                },
                "content_type": {
                    "type": "string",
                    "enum": content_types,
                },
            },
            "required": [
                "id",
                "title",
                "summary",
                "keywords",
                "content_type",
            ],
            "additionalProperties": False,
        }
        for index in range(candidate_count)
    ]
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "minItems": candidate_count,
                "maxItems": candidate_count,
                "prefixItems": item_schemas,
                "items": False,
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def _librarian_batch_input(
    result: ArticleFetchResult,
    *,
    index: int,
) -> dict[str, str]:
    evidence = str(
        result.editor_summary
        or result.excerpt
        or result.text
        or result.payload.raw_text
        or ""
    )[:MAX_BATCH_EVIDENCE_CHARS]
    return {
        "id": str(index),
        "title": str(result.title or "")[:240],
        "source": str(
            result.payload.source_name
            or result.domain
            or "unknown"
        )[:160],
        "published_at": str(result.payload.published_at or "")[:64],
        "evidence": evidence,
    }


def _librarian_batch_repair_prompt(
    results: list[ArticleFetchResult],
    *,
    structural_issue: str,
) -> str:
    items = [
        {
            "id": str(index),
            "title": str(result.title or "")[:240],
            "source": str(
                result.payload.source_name
                or result.domain
                or "unknown"
            )[:160],
            "evidence": str(
                result.editor_summary
                or result.excerpt
                or result.text
                or result.payload.raw_text
                or ""
            )[:MAX_REPAIR_EVIDENCE_CHARS],
        }
        for index, result in enumerate(results)
    ]
    return _bounded_librarian_batch_prompt(
        {
            "repair": {
                "issue": structural_issue,
                "required_ids": [
                    str(index) for index in range(len(items))
                ],
                "instruction": (
                    "Return exactly one schema-valid item per required id, "
                    "in order, using only id, title, summary, keywords, and "
                    "content_type. Do not copy source, published_at, evidence, "
                    "or any other input metadata. Return JSON only."
                ),
            },
            "response_schema": _librarian_batch_response_schema(),
            "items": items,
        },
    )


def _bounded_librarian_batch_prompt(payload: dict[str, object]) -> str:
    """Serialize a complete batch while bounding only its evidence fields."""
    prompt = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if len(prompt) <= MAX_BATCH_USER_PROMPT_CHARS:
        return prompt

    compact_payload = dict(payload)
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        return prompt
    compact_items = [
        dict(item) if isinstance(item, dict) else item
        for item in raw_items
    ]
    compact_payload["items"] = compact_items
    while len(prompt) > MAX_BATCH_USER_PROMPT_CHARS:
        evidence_items = [
            item
            for item in compact_items
            if isinstance(item, dict) and str(item.get("evidence") or "")
        ]
        if not evidence_items:
            break
        excess = len(prompt) - MAX_BATCH_USER_PROMPT_CHARS
        reduction = max(1, (excess + len(evidence_items) - 1) // len(evidence_items))
        for item in evidence_items:
            evidence = str(item.get("evidence") or "")
            item["evidence"] = evidence[: max(0, len(evidence) - reduction)]
        prompt = json.dumps(
            compact_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    return prompt


def _librarian_batch_payload_issue(
    payload: object,
    expected_items: int,
) -> str | None:
    if not isinstance(payload, dict):
        return "payload_not_object"
    if set(payload) != {"items"}:
        return "top_level_fields"
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        return "items_not_array"
    if len(raw_items) != expected_items:
        return "item_count"
    expected_ids = [str(index) for index in range(expected_items)]
    actual_ids: list[str] = []
    allowed_content_types = {
        "article",
        "opinion",
        "tutorial",
        "podcast",
        "newsletter_fallback",
        "discussion",
    }
    required_item_fields = {
        "id",
        "title",
        "summary",
        "keywords",
        "content_type",
    }
    for item in raw_items:
        if not isinstance(item, dict):
            return "item_not_object"
        if not required_item_fields <= set(item):
            return "item_fields"
        if not isinstance(item.get("id"), str):
            return "id_not_string"
        title = item.get("title")
        summary = item.get("summary")
        keywords = item.get("keywords")
        content_type = item.get("content_type")
        if (
            not isinstance(title, str)
            or not title.strip()
            or len(title.strip()) > MAX_MODEL_TITLE_CHARS
        ):
            return "title"
        if (
            not isinstance(summary, str)
            or not summary.strip()
            or _word_count(summary) > MAX_MODEL_SUMMARY_WORDS
            or len(summary.strip()) > MAX_MODEL_SUMMARY_CHARS
        ):
            return "summary"
        if (
            not isinstance(keywords, list)
            or not keywords
            or len(keywords) > MAX_MODEL_KEYWORDS
            or not all(isinstance(keyword, str) for keyword in keywords)
            or any(
                not keyword.strip()
                or len(keyword.strip()) > MAX_MODEL_KEYWORD_CHARS
                for keyword in keywords
            )
        ):
            return "keywords"
        if (
            not isinstance(content_type, str)
            or content_type.strip().casefold() not in allowed_content_types
        ):
            return "content_type"
        actual_ids.append(item["id"])
    if actual_ids != expected_ids:
        return "id_order"
    return None


def _normalize_librarian_summary_word_limits(
    payload: object,
) -> object:
    """Bound model-authored summaries after the single structured repair.

    JSON Schema enforces summary type and character length, but cannot express
    a word limit. If the repaired response's only remaining defect is verbosity,
    preserve the model's words in order and clip them to the published contract
    instead of treating a formatting violation as a model outage.
    """
    if not isinstance(payload, dict):
        return payload
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        return payload
    normalized_items: list[object] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            return payload
        summary = raw_item.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            return payload
        matches = list(re.finditer(r"\b\w+\b", summary))
        if len(matches) <= MAX_MODEL_SUMMARY_WORDS:
            normalized_items.append(dict(raw_item))
            continue
        clipped = summary[: matches[MAX_MODEL_SUMMARY_WORDS - 1].end()]
        clipped = clipped.rstrip(" ,;:-")
        if clipped and clipped[-1] not in ".!?…":
            clipped = f"{clipped}…"
        normalized_items.append(
            {
                **raw_item,
                "summary": clipped,
            }
        )
    return {
        **payload,
        "items": normalized_items,
    }


def _valid_librarian_batch_payload(
    payload: object,
    expected_items: int,
) -> bool:
    return _librarian_batch_payload_issue(payload, expected_items) is None


def _batch_metrics_context(
    *,
    inference_run_id: str | None,
    metrics_mode: str,
    batch_number: int,
    suffix: str | None = None,
) -> dict[str, object] | None:
    if not inference_run_id:
        return None
    article_id = f"librarian-batch-{batch_number}"
    if suffix:
        article_id = f"{article_id}-{suffix}"
    return {
        "run_id": inference_run_id,
        "article_id": article_id,
        "mode": f"{metrics_mode}_batch",
    }


def _record_librarian_batch_failure(
    result: ArticleFetchResult,
    *,
    model_client: ModelClient,
    inference_run_id: str | None,
    metrics_mode: str,
    batch_number: int,
    schema_attempt: int,
    prompt: str,
    started_at: float,
    error: ModelClientError,
) -> None:
    _record_model_metric(
        result=result,
        metrics_context=_batch_metrics_context(
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_number=batch_number,
            suffix=f"attempt-{schema_attempt}",
        ),
        model_client=model_client,
        prompt=prompt,
        status=error.status,
        schema_valid=False,
        fallback_triggered=False,
        total_ms=(
            error.total_ms
            if error.total_ms is not None
            else _elapsed_ms(started_at)
        ),
        queue_wait_ms=error.queue_wait_ms,
        ttft_ms=error.ttft_ms,
        generation_ms=error.generation_ms,
        prompt_tokens=error.prompt_tokens,
        completion_tokens=error.completion_tokens,
        tokens_per_sec=error.tokens_per_sec,
        error_detail=f"Librarian inference failed ({error.status})",
    )


def _record_librarian_schema_failure(
    result: ArticleFetchResult,
    *,
    model_client: ModelClient,
    inference_run_id: str | None,
    metrics_mode: str,
    batch_number: int,
    schema_attempt: int,
    structural_issue: str,
    prompt: str,
    started_at: float,
    response: object | None,
) -> None:
    _record_model_metric(
        result=result,
        metrics_context=_batch_metrics_context(
            inference_run_id=inference_run_id,
            metrics_mode=metrics_mode,
            batch_number=batch_number,
            suffix=f"attempt-{schema_attempt}",
        ),
        model_client=model_client,
        prompt=prompt,
        status="schema_error",
        schema_valid=False,
        fallback_triggered=False,
        total_ms=getattr(response, "total_ms", None) or _elapsed_ms(started_at),
        queue_wait_ms=getattr(response, "queue_wait_ms", None),
        ttft_ms=getattr(response, "ttft_ms", None),
        generation_ms=getattr(response, "generation_ms", None),
        prompt_tokens=getattr(response, "prompt_tokens", None),
        completion_tokens=getattr(response, "completion_tokens", None),
        tokens_per_sec=getattr(response, "tokens_per_sec", None),
        error_detail=(
            "Librarian response schema issue: "
            f"{structural_issue}"
        ),
    )


async def _assess_and_translate_foreign(
    result: ArticleFetchResult,
    *,
    model_client: ModelClient | None,
    required_inference: bool = False,
) -> ArticleFetchResult:
    """Assess translatability of a foreign article and fully translate it if confident.

    Drops the article (tier='dropped') when the model reports low confidence or
    cannot parse the content.  Fully translates title + body when confidence is
    medium or high, replacing the article text so it enters the brief in English.
    """
    source_language = _source_language(result)
    source_language_name = _source_language_name(result)
    original_title = _original_title(result)
    original_summary = _original_summary(result)

    # Best available body — prefer a fully fetched body over snippet
    body = result.text or ""
    if len(body) < 200:
        body = result.excerpt or result.editor_summary or original_summary or body
    clipped_body = body[:FOREIGN_TRANSLATION_BODY_CHARS]

    if model_client is None:
        if required_inference:
            raise required_model_unavailable("librarian")
        # No model — cannot assess; demote rather than silently drop
        return _mark_translation_unavailable(
            result,
            {
                "translated": False,
                "source_language": source_language,
                "source_language_name": source_language_name,
                "translator": None,
                "mode": "unavailable",
                "stage": "assess_and_translate",
                "original_title": original_title,
                "original_summary": original_summary,
                "error": "translation model unavailable",
            },
        )

    prompt = json.dumps(
        {
            "task": (
                "Assess whether you can translate this foreign-language article to English "
                "with sufficient confidence. If yes, translate it fully."
            ),
            "source_language_hint": source_language_name or source_language or "unknown",
            "url": result.final_url or result.original_url,
            "title": original_title,
            "body": clipped_body,
            "rules": [
                "Set can_translate to true only if you can produce an accurate, fluent English translation.",
                "Set confidence to 'low' if the text is under 30 words, mostly garbled, "
                "or in a script you cannot reliably parse.",
                "If can_translate is true: translate the full body faithfully — do not summarize "
                "unless the source is repetitive boilerplate or navigation text.",
                "Preserve company names, tickers, product names, numbers, dates, and quoted claims.",
                "If can_translate is false or confidence is low, leave title_en and body_en empty "
                "and set drop_reason to a short explanation.",
            ],
            "schema": {
                "can_translate": "boolean",
                "confidence": "high|medium|low",
                "detected_language": "ISO 639-1 code if identifiable, else empty string",
                "title_en": "English title (empty string if cannot translate)",
                "body_en": "full English translation (empty string if cannot translate)",
                "drop_reason": "brief reason if dropping, else empty string",
            },
        },
        ensure_ascii=False,
    )

    system_prompt = (
        "You evaluate whether foreign-language content can be reliably translated "
        "to English, then translate it in full when possible. Return strict JSON only."
    )
    attempt_prompt = prompt
    payload: dict[str, object] = {}
    max_attempts = 2 if required_inference else 1
    for attempt in range(1, max_attempts + 1):
        try:
            response_payload = await model_client.complete_json(
                system=system_prompt,
                prompt=attempt_prompt,
                max_tokens=FOREIGN_TRANSLATION_MAX_TOKENS,
            )
        except ModelClientError as exc:
            logger.info(
                "Foreign translation assessment failed for %s: %s",
                result.original_url,
                exc.status,
            )
            is_invalid = exc.status in {
                "parse_error",
                "schema_error",
                "invalid_response",
            }
            if required_inference and is_invalid and attempt == 1:
                attempt_prompt = _translation_schema_repair_prompt(prompt, None)
                continue
            if required_inference:
                raise required_model_failure(
                    "librarian",
                    exc,
                    attempts=attempt,
                ) from exc
            return _mark_translation_unavailable(
                result,
                {
                    "translated": False,
                    "source_language": source_language,
                    "source_language_name": source_language_name,
                    "translator": _model_name(model_client),
                    "mode": "assess_failed",
                    "stage": "assess_and_translate",
                    "original_title": original_title,
                    "original_summary": original_summary,
                    "error": str(exc)[:220],
                },
            )
        except Exception as exc:
            logger.info(
                "Foreign translation assessment failed for %s: %s",
                result.original_url,
                type(exc).__name__,
            )
            if required_inference:
                raise RequiredInferenceError(
                    stage="librarian",
                    code="model_failure",
                    status=type(exc).__name__,
                    attempts=attempt,
                ) from exc
            return _mark_translation_unavailable(
                result,
                {
                    "translated": False,
                    "source_language": source_language,
                    "source_language_name": source_language_name,
                    "translator": _model_name(model_client),
                    "mode": "assess_failed",
                    "stage": "assess_and_translate",
                    "original_title": original_title,
                    "original_summary": original_summary,
                    "error": type(exc).__name__,
                },
            )

        payload = response_payload if isinstance(response_payload, dict) else {}
        if not required_inference or _valid_required_translation_payload(payload):
            break
        if attempt == 1:
            attempt_prompt = _translation_schema_repair_prompt(
                prompt,
                payload,
            )
            continue
        raise required_invalid_response("librarian")
    else:  # pragma: no cover - bounded loop exits or raises.
        raise required_invalid_response("librarian")

    can_translate = bool(payload.get("can_translate"))
    confidence = str(payload.get("confidence") or "").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium" if can_translate else "low"

    # Drop when model signals it cannot translate or confidence is low
    if not can_translate or confidence == "low":
        drop_reason = (
            str(payload.get("drop_reason") or "").strip()
            or "Content could not be translated with sufficient confidence."
        )
        logger.info("Foreign article dropped (untranslatable): %s — %s", result.original_url, drop_reason)
        return replace(
            result,
            tier="dropped",
            metadata={
                **dict(result.metadata or {}),
                "translation": {
                    "translated": False,
                    "source_language": source_language,
                    "source_language_name": source_language_name,
                    "translator": _model_name(model_client),
                    "confidence": confidence,
                    "drop_reason": drop_reason,
                    "mode": "dropped",
                },
            },
        )

    # Translation succeeded — build fully English article
    translated_title = _clean_model_text(str(payload.get("title_en") or ""), max_chars=220)
    translated_body = str(payload.get("body_en") or "").strip()
    detected_language = str(payload.get("detected_language") or source_language or "").strip()

    if not translated_title and not translated_body:
        # Model claimed it could translate but returned nothing — demote rather than drop
        return _mark_translation_unavailable(
            result,
            {
                "translated": False,
                "source_language": source_language,
                "source_language_name": source_language_name,
                "translator": _model_name(model_client),
                "mode": "empty_output",
                "stage": "assess_and_translate",
                "original_title": original_title,
                "original_summary": original_summary,
            },
        )

    title_for_enrichment = translated_title or original_title or result.title
    cleaned_body = _clean_article_text(title_for_enrichment, translated_body)
    kw_text = f"{title_for_enrichment} {cleaned_body}"
    keywords = extract_keywords(kw_text, title_for_enrichment)
    summary = summarize(title_for_enrichment, cleaned_body, set(keywords))

    return replace(
        result,
        title=translated_title or result.title,
        text=cleaned_body or result.text,
        excerpt=summary or _truncate(translated_body, MAX_SUMMARY_CHARS) or result.excerpt,
        editor_summary=summary or _truncate(translated_body, MAX_SUMMARY_CHARS) or result.editor_summary,
        keywords=tuple(keywords),
        content_type="article" if result.content_type == "fallback_snippet" else result.content_type,
        metadata={
            **dict(result.metadata or {}),
            "translation": {
                "translated": True,
                "source_language": detected_language or source_language,
                "source_language_name": source_language_name,
                "translator": _model_name(model_client),
                "confidence": confidence,
                "mode": "assess_and_translate",
                "stage": "full",
                "original_title": original_title,
                "original_summary": original_summary,
                "original_body": clipped_body,
            },
        },
        enrichment_source="model",
    )


def _valid_required_translation_payload(payload: object) -> bool:
    """Validate the complete semantic contract before V2 uses model output."""
    if not isinstance(payload, dict):
        return False
    if not isinstance(payload.get("can_translate"), bool):
        return False
    confidence = payload.get("confidence")
    if not isinstance(confidence, str) or confidence not in {
        "high",
        "medium",
        "low",
    }:
        return False
    for field in ("detected_language", "title_en", "body_en", "drop_reason"):
        if not isinstance(payload.get(field), str):
            return False
    if payload["can_translate"]:
        return (
            confidence in {"high", "medium"}
            and bool(str(payload["title_en"]).strip())
            and bool(str(payload["body_en"]).strip())
        )
    return (
        confidence == "low"
        and not str(payload["title_en"]).strip()
        and not str(payload["body_en"]).strip()
        and bool(str(payload["drop_reason"]).strip())
    )


def _translation_schema_repair_prompt(
    original_prompt: str,
    invalid_payload: dict[str, object] | None,
) -> str:
    previous = (
        json.dumps(invalid_payload, ensure_ascii=False, sort_keys=True)[:4000]
        if invalid_payload
        else "The previous response was not parseable JSON."
    )
    return (
        f"{original_prompt}\n\n"
        "STRUCTURED REPAIR TURN (one attempt only): the previous response failed "
        "the required schema. Return all six fields with exact JSON types. When "
        "can_translate is true, provide non-empty title_en and body_en with high "
        "or medium confidence. When false, use low confidence, empty title_en and "
        "body_en, and a non-empty drop_reason. Return JSON only.\n"
        f"Previous response: {previous}"
    )


def _mark_translation_unavailable(
    result: ArticleFetchResult,
    translation: dict[str, object],
) -> ArticleFetchResult:
    return replace(
        result,
        tier="dropped",
        metadata={**dict(result.metadata or {}), "translation": translation},
    )


def summarize(title: str, text: str, signal_words: set[str]) -> str:
    sentences = _sentences(text)
    if not sentences:
        return ""
    ranked = sorted(
        enumerate(sentences[:18]),
        key=lambda item: (_sentence_score(item[1], signal_words), -item[0]),
        reverse=True,
    )
    chosen_indexes = sorted(index for index, sentence in ranked[:3] if _sentence_score(sentence, signal_words) > 0)
    if not chosen_indexes:
        chosen_indexes = [0]

    summary_parts: list[str] = []
    for index in chosen_indexes:
        sentence = sentences[index]
        if sentence.lower().strip() == title.lower().strip():
            continue
        summary_parts.append(sentence)
        if len(" ".join(summary_parts)) >= MAX_SUMMARY_CHARS:
            break
    summary = " ".join(summary_parts).strip()
    if not summary:
        summary = sentences[0]
    return _truncate(summary, MAX_SUMMARY_CHARS)


def extract_keywords(text: str, title: str) -> list[str]:
    words = tokens(f"{title} {title} {text}")
    counts = Counter(word for word in words if word not in STOPWORDS and len(word) > 3)
    return [word for word, _count in counts.most_common(8)]


def classify_content_type(result: ArticleFetchResult, text: str, keywords: list[str]) -> str:
    haystack = " ".join([result.title, text, " ".join(keywords)]).lower()
    if not result.fetched:
        return "fallback_snippet"
    if result.payload.source_type == "reddit_thread":
        return "discussion"
    if result.payload.source_type == "podcast_episode":
        return "podcast"
    if any(marker in haystack for marker in ("tutorial", "how to", "guide", "walkthrough")):
        return "tutorial"
    if any(marker in haystack for marker in ("opinion", "column", "i think", "we believe")):
        return "opinion"
    return "article"


def should_drop_result(result: ArticleFetchResult, text: str) -> bool:
    url = (result.final_url or result.original_url or "").lower()
    domain = (result.domain or _domain(result.final_url or result.original_url) or "").lower()
    title = (result.title or "").strip().lower()
    haystack = f"{title} {text[:1600].lower()} {url}"

    if any(domain == blocked or domain.endswith(f".{blocked}") for blocked in NOISY_DOMAINS):
        return True
    if any(marker in url for marker in NOISY_URL_MARKERS):
        return True
    if any(marker in title for marker in NOISY_TITLE_MARKERS):
        return True
    if result.fetched and _looks_like_author_bio(result.title, haystack):
        return True
    if result.fetched and any(marker in haystack for marker in NOISY_FETCHED_TEXT_MARKERS):
        return True
    return False


def keyword_set(text: str) -> set[str]:
    return {word for word in tokens(text) if word not in STOPWORDS and len(word) > 1}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9']+", text.lower())


def fallback_text(result: ArticleFetchResult) -> str:
    metadata = result.payload.metadata or {}
    return " ".join(
        str(value)
        for value in (
            metadata.get("link_text"),
            metadata.get("title"),
            metadata.get("parent_subject"),
            metadata.get("subject"),
            result.original_url,
        )
        if value
    )


def fallback_summary(result: ArticleFetchResult) -> str:
    domain = result.domain or _domain(result.original_url) or "the linked source"
    reason = result.error or result.status
    title = result.title or str((result.payload.metadata or {}).get("link_text") or domain)
    source = result.payload.source_name or "an approved newsletter"
    return f"{title} was surfaced by {source}, but the article page could not be fully read ({reason})."


def _market_snapshot_text(result: ArticleFetchResult) -> str:
    metadata = {**dict(result.payload.metadata or {}), **dict(result.metadata or {})}
    ticker = str(metadata.get("ticker") or "").strip()
    company = str(metadata.get("company_name") or result.title or result.payload.source_name or ticker or "this company").strip()
    if ticker and ticker not in company:
        company = f"{company} ({ticker})"
    parts = [f"Public-market snapshot for {company}."]
    price = _market_number(metadata.get("current_price"))
    currency = str(metadata.get("currency") or "").strip()
    if price is not None:
        parts.append(f"Latest price: {price:.2f}{f' {currency}' if currency else ''}.")
    changes = []
    for label, key in (
        ("1d", "change_1d_pct"),
        ("7d", "change_7d_pct"),
        ("30d", "change_30d_pct"),
        ("3mo", "change_3m_pct"),
    ):
        value = _market_number(metadata.get(key))
        if value is not None:
            changes.append(f"{label}: {value:+.2f}%")
    if changes:
        parts.append(f"Recent movement: {'; '.join(changes)}.")
    market_cap = _market_number(metadata.get("market_cap"))
    if market_cap is not None:
        parts.append(f"Market cap: {_format_market_cap(market_cap)}.")
    analyst_rating = str(metadata.get("analyst_rating") or "").strip()
    if analyst_rating:
        parts.append(f"Analyst rating: {analyst_rating}.")
    sector = str(metadata.get("sector") or "").strip()
    if sector:
        parts.append(f"Sector: {sector}.")
    news = metadata.get("recent_news")
    if isinstance(news, list):
        titles = [
            str(item.get("title") or "").strip()
            for item in news
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ]
        if titles:
            parts.append(f"Recent news: {'; '.join(titles[:3])}.")
    if len(parts) == 1:
        parts.append("Use the linked quote page for live price, valuation, and recent market news.")
    return " ".join(parts)


def _market_number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None


def _format_market_cap(value: float) -> str:
    if value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f}B"
    if value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value:,.0f}"


def _needs_metadata_translation(result: ArticleFetchResult) -> bool:
    metadata = _translation_source_metadata(result)
    if result.payload.source_type == "foreign_web":
        return True
    return bool(metadata.get("needs_translation") and metadata.get("source_language"))


def _source_language(result: ArticleFetchResult) -> str:
    metadata = _translation_source_metadata(result)
    return str(metadata.get("source_language") or "").strip().lower()


def _source_language_name(result: ArticleFetchResult) -> str:
    metadata = _translation_source_metadata(result)
    return str(metadata.get("source_language_name") or _source_language(result)).strip()


def _original_title(result: ArticleFetchResult) -> str:
    metadata = _translation_source_metadata(result)
    return str(metadata.get("original_search_title") or result.title or result.payload.source_name or "").strip()


def _original_summary(result: ArticleFetchResult) -> str:
    metadata = _translation_source_metadata(result)
    return str(
        metadata.get("original_search_summary")
        or result.editor_summary
        or result.excerpt
        or result.text
        or result.payload.raw_text
        or ""
    ).strip()[:1200]


def _translation_source_metadata(result: ArticleFetchResult) -> dict[str, object]:
    metadata = {
        **dict(result.payload.metadata or {}),
        **dict(result.metadata or {}),
    }
    if metadata.get("needs_translation") and metadata.get("source_language"):
        return metadata
    detected = _detect_non_english_script(result)
    if detected is None:
        return metadata
    language_code, language_name = detected
    return {
        **metadata,
        "needs_translation": True,
        "source_language": language_code,
        "source_language_name": language_name,
        "original_search_title": metadata.get("original_search_title") or result.title,
        "original_search_summary": metadata.get("original_search_summary")
        or result.editor_summary
        or result.excerpt
        or result.payload.raw_text
        or result.text,
    }


def _detect_non_english_script(result: ArticleFetchResult) -> tuple[str, str] | None:
    if result.payload.source_type in {"podcast_episode", "youtube_video", "collection_chunk", "market_snapshot", "reddit_post", "reddit_thread"}:
        return None
    text = " ".join(
        str(part or "")
        for part in (
            result.title,
            result.editor_summary,
            result.excerpt,
            result.payload.raw_text,
            result.text[:1200],
        )
    )
    if not text.strip():
        return None
    for code, name, _script, pattern in trusted_script_language_patterns():
        matches = pattern.findall(text)
        if len(matches) >= 4:
            return code, name
    return None


def _librarian_prompt(result: ArticleFetchResult) -> str:
    metadata = result.payload.metadata or {}
    text = (result.text or result.excerpt or fallback_text(result))[:MAX_MODEL_TEXT_CHARS]

    if metadata.get("content_basis") == "youtube_metadata":
        title = metadata.get("youtube_title") or result.title
        channel = metadata.get("channel_name") or result.payload.source_name or "YouTube"
        desc = metadata.get("description") or ""
        return f"""You are summarizing a YouTube video based ONLY on its metadata (title and description) because the transcript is unavailable.
Generate a summary of the video content.
Title: {title}
Channel: {channel}
Metadata Description:
{desc}

Rules:
1. Do NOT imply the video was watched, transcribed, or analyzed directly.
2. Use phrasing that makes it clear the summary is based on metadata/description (e.g. "A video by {channel} titled '{title}' describes...", "According to the description, this video discusses...").
3. Keep the summary under 70 words. Keep keyword labels short. Return compact JSON only.
"""

    if result.payload.source_type == "podcast_episode":
        show_name = metadata.get("podcast_title") or result.payload.source_name or "Podcast"
        episode_title = metadata.get("title") or result.title or "Podcast episode"
        source_basis = str(metadata.get("transcript_source") or "show_notes").strip()
        basis_label = "transcript" if source_basis in {"transcript", "transcript_cache"} else "show notes"
        existing_summary = str(result.excerpt or result.editor_summary or "").strip()
        summary_seed = (
            f"\nExisting summary:\n{existing_summary}\n"
            if existing_summary
            else ""
        )

        return f"""You are summarizing a podcast episode.
Use the most useful source material available and keep the summary concise.
Title: {episode_title}
Podcast: {show_name}
Basis: {basis_label}
{summary_seed}
Text:
{text}

        Rules:
1. Prefer the existing summary when it is accurate and useful.
2. If the provided summary is missing or weak, generate one that is close and practical.
3. Keep the summary under 70 words. Keep keyword labels short. Return compact JSON only.
"""

    if result.payload.source_type in ("reddit_thread", "reddit_post"):
        source_label = "Reddit Post"
    elif result.payload.source_type == "podcast_episode":
        source_label = "Podcast"
    elif result.payload.source_type == "youtube_video":
        source_label = "YouTube Video"
    else:
        source_label = "Source newsletter"
    return f"""Title: {result.title}
URL: {result.final_url or result.original_url}
{source_label}: {result.payload.source_name}

Text:
{text}

Keep the summary under 70 words. Keep keyword labels short. Return compact JSON only.
"""


def _apply_model_payload(result: ArticleFetchResult, payload: dict[str, object]) -> ArticleFetchResult:
    title = _clean_model_text(str(payload.get("title") or result.title), max_chars=180) or result.title
    summary = _clean_model_text(str(payload.get("summary") or result.editor_summary or result.excerpt), max_chars=900)
    keywords = _model_keywords(payload.get("keywords"), fallback=list(result.keywords))
    content_type = _model_content_type(str(payload.get("content_type") or result.content_type))

    if not summary:
        summary = result.editor_summary or result.excerpt
    return replace(
        result,
        title=title,
        excerpt=summary,
        editor_summary=summary,
        keywords=tuple(keywords),
        content_type=content_type,
        enrichment_source="model",
    )


def _model_keywords(value: object, *, fallback: list[str]) -> list[str]:
    if not isinstance(value, list):
        return fallback
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        keyword = _clean_model_text(str(item), max_chars=48)
        key = keyword.lower()
        if not keyword or key in seen:
            continue
        cleaned.append(keyword)
        seen.add(key)
        if len(cleaned) >= 10:
            break
    return cleaned or fallback


def _model_content_type(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized == "newsletter_fallback":
        return "fallback_snippet"
    allowed = {"article", "opinion", "tutorial", "podcast", "discussion", "fallback_snippet"}
    return normalized if normalized in allowed else "article"


def _model_candidate_ids(results: list[ArticleFetchResult], max_items: int) -> set[int]:
    if max_items <= 0:
        return set()
    candidates = [result for result in results if result.fetched and result.tier != "dropped"]
    ranked = sorted(candidates, key=lambda result: result.link_score, reverse=True)
    return {id(result) for result in ranked[:max_items]}


def _clean_model_text(value: str, *, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip().strip('"')
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 1].rstrip()}..."


def _clean_article_text(title: str, text: str) -> str:
    cleaned = " ".join(text.split())
    normalized_title = " ".join(title.split())
    if normalized_title and cleaned.lower().startswith(normalized_title.lower()):
        cleaned = cleaned[len(normalized_title) :].lstrip(" :-")
    return cleaned


def _sentences(text: str) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
    return [part.strip() for part in parts if len(part.strip()) >= 35]


def _sentence_score(sentence: str, signal_words: set[str]) -> int:
    sentence_tokens = keyword_set(sentence)
    return len(sentence_tokens & signal_words)


def _looks_like_author_bio(title: str, haystack: str) -> bool:
    words = [word for word in re.findall(r"[A-Z][a-z]+", title) if word]
    if len(words) not in {2, 3}:
        return False
    author_markers = (
        "is a senior reporter",
        "is the chief content officer",
        "is an award-winning journalist",
        "previously led",
        "reach out to",
    )
    return any(marker in haystack for marker in author_markers)


def _truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return f"{value[: max_chars - 1].rstrip()}..."


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    return urlparse(url).netloc.removeprefix("www.") or None


def _metrics_context_for_result(
    result: ArticleFetchResult,
    inference_run_id: str | None,
    metrics_mode: str,
) -> dict[str, object] | None:
    if not inference_run_id:
        return None
    return {
        "run_id": inference_run_id,
        "article_id": _article_metric_id(result),
        "mode": metrics_mode,
    }


def _record_model_metric(
    *,
    result: ArticleFetchResult,
    metrics_context: dict[str, object] | None,
    model_client: object,
    prompt: str,
    status: str,
    schema_valid: bool,
    fallback_triggered: bool,
    total_ms: int,
    queue_wait_ms: int | None = None,
    ttft_ms: int | None = None,
    generation_ms: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    tokens_per_sec: float | None = None,
    classification_label: str | None = None,
    classification_confidence: float | None = None,
    summary_word_count: int | None = None,
    error_detail: str | None = None,
) -> None:
    if metrics_context is None:
        return

    model_name = _model_name(model_client)
    database.record_inference_metric(
        {
            "run_id": metrics_context.get("run_id"),
            "article_id": metrics_context.get("article_id") or _article_metric_id(result),
            "model": model_name,
            "model_tag": _model_tag(model_name),
            "quantization": _quantization(model_name),
            "backend": metrics_context.get("backend") or _backend_name(model_client),
            "route_name": getattr(getattr(model_client, "config", None), "route_name", None),
            "mode": metrics_context.get("mode") or "single",
            "queue_wait_ms": queue_wait_ms,
            "ttft_ms": ttft_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
            "prompt_tokens": prompt_tokens if prompt_tokens is not None else _estimate_tokens(load_prompt("librarian"), prompt),
            "completion_tokens": completion_tokens,
            "tokens_per_sec": tokens_per_sec,
            "classification_label": classification_label,
            "classification_confidence": classification_confidence,
            "schema_valid": schema_valid,
            "summary_word_count": summary_word_count,
            "fallback_triggered": fallback_triggered or bool(getattr(model_client, "fallback_triggered", False)),
            "status": status,
            "error_detail": _truncate(error_detail, 600) if error_detail else None,
        }
    )


def _model_name(model_client: object) -> str:
    config = getattr(model_client, "config", None)
    model = getattr(config, "model", None)
    return str(model or get_settings().librarian_model or "unknown")


def _backend_name(model_client: object) -> str:
    config = getattr(model_client, "config", None)
    provider = str(getattr(config, "provider", "") or "")
    if provider:
        return provider
    base_url = str(getattr(config, "base_url", None) or get_settings().model_base_url or "").lower()
    if "ollama" in base_url or ":11434" in base_url:
        return "ollama"
    if "llama" in base_url:
        return "llamacpp"
    if ":1234" in base_url or "omlx" in base_url or "127.0.0.1" in base_url:
        return "omlx"
    return "openai-compatible"


def _model_tag(model_name: str) -> str | None:
    lowered = model_name.lower()
    match = re.search(r"(oq\d+|q\d(?:_[a-z0-9]+)*|[468]bit|fp16|bf16)", lowered)
    return match.group(1) if match else None


def _quantization(model_name: str) -> str | None:
    lowered = model_name.lower()
    if "fp16" in lowered:
        return "fp16"
    if "bf16" in lowered:
        return "bf16"
    match = re.search(r"(?:oq|q)(\d+)", lowered)
    if match:
        return f"Q{match.group(1)}"
    match = re.search(r"([468])bit", lowered)
    if match:
        return f"Q{match.group(1)}"
    return None


def _article_metric_id(result: ArticleFetchResult) -> str:
    metadata = result.payload.metadata or {}
    return str(
        metadata.get("article_id")
        or result.canonical_url
        or result.final_url
        or result.original_url
        or result.payload.id
    )


def _classification_confidence(payload: dict[str, object]) -> float | None:
    value = payload.get("classification_confidence") or payload.get("confidence")
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def _word_count(value: str | None) -> int:
    if not value:
        return 0
    return len(re.findall(r"\b\w+\b", value))


def _elapsed_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


def _estimate_tokens(*parts: str) -> int:
    text = " ".join(part for part in parts if part)
    if not text:
        return 0
    return max(1, round(len(text) / 4))


NOISY_DOMAINS = {
    "chatgpt.com",
    "email.beehiivstatus.com",
    "facebook.com",
    "instagram.com",
    "jobs.ashbyhq.com",
    "metacareers.com",
    "passionfroot.me",
    "tiktok.com",
    "unsplash.com",
    "x.com",
}

NOISY_URL_MARKERS = (
    "/author/",
    "/authors/",
    "/careers/",
    "/jobs/",
    "/polls/",
    "/profile/job_details",
    "/response?",
    "externalleadpage",
)

NOISY_TITLE_MARKERS = (
    "check out this image",
    "download this free",
    "instagram photos and videos",
    "make your day",
    "option a",
    "option b",
    "photo by ",
    "yes,",
)

NOISY_FETCHED_TEXT_MARKERS = (
    "download this free hd photo",
    "logo treatment at masthead",
    "we're one of the fastest-growing ai newsletters",
)

# LIBRARIAN_SYSTEM_PROMPT is loaded dynamically via load_prompt("librarian")

STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "are",
    "because",
    "been",
    "being",
    "but",
    "can",
    "could",
    "from",
    "had",
    "has",
    "have",
    "how",
    "into",
    "its",
    "more",
    "new",
    "not",
    "now",
    "only",
    "our",
    "out",
    "over",
    "said",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "through",
    "today",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "you",
    "your",
}
