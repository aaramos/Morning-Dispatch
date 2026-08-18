from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

from backend.agents.digestor.base import NormalizedPayload
from backend.agents.librarian.date_text import normalize_date_string
from backend.app.core.config import get_settings
from backend.app.core.http_pool import shared_async_client

logger = logging.getLogger(__name__)

# lxml is ~3-5x faster than the pure-Python parser on large article pages and
# produces equivalent extraction (validated for parity on real pages). Falls back
# to the stdlib parser if lxml is unavailable.
try:  # pragma: no cover - import-time capability probe
    import lxml  # noqa: F401

    _HTML_PARSER = "lxml"
except ImportError:  # pragma: no cover
    _HTML_PARSER = "html.parser"

MAX_ARTICLE_FETCHES = 1000
MIN_ARTICLE_TEXT_CHARS = 450
MIN_CONTEXT_FALLBACK_CHARS = 180
# Router scrape renders pages in a headless browser (Firecrawl → playwright),
# so it is deliberately much slower than a plain GET. The router's own
# scrape_timeout_seconds governs the provider call; this is the client-side cap.
ROUTER_SCRAPE_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ArticleFetchResult:
    payload: NormalizedPayload
    original_url: str
    final_url: str | None
    title: str
    text: str
    excerpt: str
    domain: str | None
    status: str
    error: str | None = None
    canonical_url: str | None = None
    link_score: float = 0.0
    relevance_score: float | None = None
    tier: str = "main"
    section: str = "Fetched Articles"
    editor_summary: str = ""
    keywords: tuple[str, ...] = ()
    content_type: str = "article"
    enrichment_source: str = "raw"
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def fetched(self) -> bool:
        return self.status == "fetched"


async def fetch_articles_for_payloads(
    payloads: Iterable[NormalizedPayload],
    *,
    max_articles: int = MAX_ARTICLE_FETCHES,
    concurrency: int = 10,
    force_refresh: bool = False,
) -> list[ArticleFetchResult]:
    payload_list = list(payloads)
    selected_payloads = select_article_payloads(payload_list, max_articles=max_articles)
    selected_hacker_news_ids = {
        payload.id
        for payload in selected_payloads
        if payload.source_type == "hacker_news_story"
    }
    direct_results = direct_article_results(payload_list)
    self_post_hacker_news_results = [
        result
        for payload in payload_list
        if (
            payload.source_type == "hacker_news_story"
            and payload.id not in selected_hacker_news_ids
            and _is_hacker_news_self_post(
                payload,
                canonicalize_url(
                    unwrap_redirect_url(str(payload.original_url or ""))
                ),
            )
        )
        if (
            result := _hacker_news_fallback_result(
                payload,
                failure_category="self_post",
            )
        )
        is not None
    ]
    if not selected_payloads:
        return _dedupe_article_results(
            [*direct_results, *self_post_hacker_news_results]
        )

    from backend.app.core.config import get_settings

    cache_ttl = max(0, int(get_settings().article_fetch_cache_ttl_seconds))
    global_semaphore = asyncio.Semaphore(concurrency)
    domain_semaphores: dict[str, asyncio.Semaphore] = {}

    def get_domain_semaphore(url: str) -> asyncio.Semaphore | None:
        domain = _domain(url)
        if not domain:
            return None
        domain = domain.lower()
        if domain not in domain_semaphores:
            domain_semaphores[domain] = asyncio.Semaphore(3)
        return domain_semaphores[domain]

    tasks = [
        _fetch_one(
            global_semaphore,
            payload,
            domain_semaphore=get_domain_semaphore(str(payload.original_url or "")),
            cache_ttl=cache_ttl,
            force_refresh=force_refresh,
        )
        for payload in selected_payloads
    ]
    fetched_results = await asyncio.gather(*tasks)

    resolved_results: list[ArticleFetchResult] = []
    for result in fetched_results:
        if result.payload.source_type != "hacker_news_story":
            resolved_results.append(result)
            continue
        if _hacker_news_linked_article_succeeded(result):
            resolved_results.append(
                replace(
                    result,
                    status="fetched",
                    error=None,
                    enrichment_source="raw",
                    metadata={
                        **dict(result.payload.metadata or {}),
                        **dict(result.metadata or {}),
                        "adapter": "hacker_news",
                        "hacker_news_ingestion": "linked_article",
                    },
                )
            )
            continue
        fallback = _hacker_news_fallback_result(
            result.payload,
            failure_category=_hacker_news_failure_category(result),
        )
        if fallback is not None:
            canonical_url = result.canonical_url or fallback.canonical_url
            fallback = replace(
                fallback,
                original_url=result.original_url,
                final_url=result.final_url or fallback.final_url,
                canonical_url=canonical_url,
                domain=_domain(result.final_url or result.original_url),
                metadata={
                    **fallback.metadata,
                    "canonical_url": canonical_url or fallback.original_url,
                },
            )
        resolved_results.append(
            fallback
            if fallback is not None
            else _sanitized_hacker_news_failure(result)
        )

    return _dedupe_article_results(
        [
            *direct_results,
            *self_post_hacker_news_results,
            *resolved_results,
        ]
    )


_DIRECT_SOURCE_META: dict[str, tuple[str, str, float, str]] = {
    # source_type: (section, content_type, default_score, quality_metadata_key)
    "gmail": ("Newsletter Content", "newsletter", 0.80, ""),
    "reddit_thread": ("Legacy Discussion", "reddit_thread", 0.65, "thread_quality_score"),
    "reddit_post": ("Legacy Discussion", "reddit_thread", 0.65, "thread_quality_score"),
    "podcast_episode": ("Podcast Signals", "podcast", 0.65, "episode_quality_score"),
    "youtube_video": ("YouTube Videos", "video", 0.65, "youtube_quality_score"),
    "collection_chunk": ("Collections", "collection", 0.65, "collection_quality_score"),
    "market_snapshot": ("Markets", "market", 0.65, "market_quality_score"),
    "sec_filing": ("SEC Filings", "sec_filing", 0.85, ""),
    "fred_series": ("Macro Indicators", "fred_series", 0.88, ""),
}

# Historical behavior: the quality-score lookup tries every known quality key in
# this order regardless of source_type (not just the type's own key), so a payload
# carrying an unexpected quality key still scores the same as before the table
# refactor. The per-type key in _DIRECT_SOURCE_META documents the intended owner.
_QUALITY_SCORE_KEYS = (
    "episode_quality_score",
    "thread_quality_score",
    "youtube_quality_score",
    "collection_quality_score",
    "market_quality_score",
)


def direct_article_results(payloads: Iterable[NormalizedPayload]) -> list[ArticleFetchResult]:
    results: list[ArticleFetchResult] = []
    for payload in payloads:
        if payload.source_type not in _DIRECT_SOURCE_META or not payload.original_url:
            continue
        section, content_type, default_score, _quality_key = _DIRECT_SOURCE_META[payload.source_type]
        canonical_url = canonicalize_url(payload.original_url)
        title = _payload_title(payload) or payload.source_name or "Direct source"
        text = _clean_text(payload.raw_text)
        payload_metadata = payload.metadata or {}
        link_score = float(
            next(
                (payload_metadata[key] for key in _QUALITY_SCORE_KEYS if payload_metadata.get(key)),
                default_score,
            )
        )
        results.append(
            ArticleFetchResult(
                payload=payload,
                original_url=canonical_url,
                final_url=canonical_url,
                canonical_url=canonical_url,
                title=title,
                text=text,
                excerpt=_truncate(text, 520),
                domain=_domain(canonical_url),
                status="fetched",
                link_score=link_score,
                section=section,
                content_type=content_type,
                metadata=_direct_result_metadata(payload),
            )
        )
    return results


def select_article_payloads(
    payloads: Iterable[NormalizedPayload],
    *,
    max_articles: int = MAX_ARTICLE_FETCHES,
) -> list[NormalizedPayload]:
    candidates: dict[str, tuple[float, NormalizedPayload]] = {}
    for payload in payloads:
        if payload.source_type not in {
            "gmail_link",
            "foreign_web",
            "hacker_news_story",
        } or not payload.original_url:
            continue
        canonical_url = canonicalize_url(unwrap_redirect_url(payload.original_url))
        if (
            payload.source_type == "hacker_news_story"
            and _is_hacker_news_self_post(payload, canonical_url)
        ):
            continue
        metadata = dict(payload.metadata or {})
        raw_text = payload.raw_text
        if payload.source_type == "hacker_news_story":
            metadata = _sanitized_hacker_news_metadata(metadata)
            raw_text = _sanitize_hacker_news_text(raw_text)
        score = score_link_candidate(
            canonical_url,
            str(metadata.get("link_text") or metadata.get("title") or ""),
        )
        if (payload.metadata or {}).get("search_provider") == "google_news_rss":
            score = max(score, 0.55)
        if score <= 0:
            continue
        if payload.source_type == "hacker_news_story":
            score = max(score, _bounded_score(metadata.get("link_quality_score"), 0.65))
        metadata.update(
            {"canonical_url": canonical_url, "link_quality_score": score}
        )
        cleaned_payload = NormalizedPayload(
            id=payload.id,
            source_type=payload.source_type,
            source_name=payload.source_name,
            raw_text=raw_text,
            original_url=canonical_url,
            published_at=payload.published_at,
            fetched_at=payload.fetched_at,
            metadata=metadata,
        )
        existing = candidates.get(canonical_url)
        if existing is None or score > existing[0]:
            candidates[canonical_url] = (score, cleaned_payload)

    ranked = sorted(candidates.values(), key=lambda item: item[0], reverse=True)
    return [payload for _score, payload in ranked[:max_articles]]


def _hacker_news_fallback_text(title: str, snippet: str) -> str:
    if not snippet:
        return title
    if title and title.casefold() not in snippet.casefold():
        return f"{title}\n\n{snippet}"
    return snippet


def _hacker_news_fallback_result(
    payload: NormalizedPayload,
    *,
    failure_category: str,
) -> ArticleFetchResult | None:
    canonical_url = canonicalize_url(
        unwrap_redirect_url(str(payload.original_url or ""))
    )
    metadata = _sanitized_hacker_news_metadata(dict(payload.metadata or {}))
    title = _sanitize_hacker_news_text(
        str(metadata.get("link_text") or metadata.get("title") or "")
    )
    snippet = _sanitize_hacker_news_text(payload.raw_text)
    if not title and not snippet:
        return None
    text = _hacker_news_fallback_text(title, snippet)
    metadata.update(
        {
            "adapter": "hacker_news",
            "canonical_url": canonical_url,
            "hacker_news_ingestion": "metadata_fallback",
            "external_fetch_failure_category": failure_category,
        }
    )
    sanitized_payload = replace(
        payload,
        raw_text=snippet,
        original_url=canonical_url,
        metadata=metadata,
    )
    return ArticleFetchResult(
        payload=sanitized_payload,
        original_url=canonical_url,
        final_url=canonical_url,
        canonical_url=canonical_url,
        title=title,
        text=text,
        excerpt=_truncate(text, 520),
        domain=_domain(canonical_url),
        status="fetched",
        error=None,
        link_score=_bounded_score(metadata.get("link_quality_score"), 0.65),
        section="Hacker News",
        content_type="discussion",
        enrichment_source="hacker_news_metadata",
        metadata=metadata,
    )


def _sanitized_hacker_news_failure(
    result: ArticleFetchResult,
) -> ArticleFetchResult:
    failure_category = _hacker_news_failure_category(result)
    metadata = _sanitized_hacker_news_metadata(
        {
            **dict(result.payload.metadata or {}),
            **dict(result.metadata or {}),
        }
    )
    metadata.update(
        {
            "adapter": "hacker_news",
            "hacker_news_ingestion": "unusable_failure",
            "external_fetch_failure_category": failure_category,
        }
    )
    title = _sanitize_hacker_news_text(result.title)
    text = _sanitize_hacker_news_text(result.text)
    payload = replace(
        result.payload,
        raw_text=_sanitize_hacker_news_text(result.payload.raw_text),
        metadata=metadata,
    )
    return replace(
        result,
        payload=payload,
        title=title,
        text=text,
        excerpt=_truncate(text, 520),
        error=None,
        metadata=metadata,
    )


def _hacker_news_linked_article_succeeded(result: ArticleFetchResult) -> bool:
    if result.fetched and result.enrichment_source != "newsletter_context":
        return True
    return bool(
        result.status == "no_content"
        and result.metadata.get("has_non_title_text") is True
    )


def _hacker_news_failure_category(result: ArticleFetchResult) -> str:
    allowed = {
        "blocked",
        "fetch_error",
        "http_error",
        "no_content",
        "non_html",
        "not_found",
        "rate_limited",
        "site_error",
    }
    return result.status if result.status in allowed else "fetch_failed"


def _is_hacker_news_self_post(
    payload: NormalizedPayload,
    canonical_url: str,
) -> bool:
    parsed = urlparse(canonical_url)
    if parsed.netloc.lower().removeprefix("www.") == "news.ycombinator.com":
        return True
    hn_url = canonicalize_url(str((payload.metadata or {}).get("hn_url") or ""))
    return bool(hn_url and hn_url == canonical_url)


def _sanitize_hacker_news_text(value: object) -> str:
    if value is None:
        return ""
    return _clean_text(
        BeautifulSoup(str(value), "html.parser").get_text(" ", strip=True)
    )


def _sanitized_hacker_news_metadata(
    metadata: dict[str, object],
) -> dict[str, object]:
    allowed_keys = {
        "adapter_reason_code",
        "adaptive_query_attempt_id",
        "canonical_url",
        "comment_text",
        "hn_object_id",
        "hn_url",
        "link_quality_score",
        "link_text",
        "num_comments",
        "points",
        "search_provider",
        "search_query",
        "source_rank",
        "story_id",
        "story_text",
        "story_title",
        "title",
    }
    sanitized = {
        key: value for key, value in metadata.items() if key in allowed_keys
    }
    for key in (
        "comment_text",
        "link_text",
        "story_text",
        "story_title",
        "title",
    ):
        if key in sanitized:
            sanitized[key] = _sanitize_hacker_news_text(sanitized[key])
    return sanitized


def _bounded_score(value: object, default: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    if score != score:
        score = default
    return max(0.0, min(score, 1.0))


def _dedupe_article_results(
    results: Iterable[ArticleFetchResult],
) -> list[ArticleFetchResult]:
    deduped: list[ArticleFetchResult] = []
    aliases: list[set[str]] = []
    for result in results:
        result_aliases = {
            canonicalize_url(value)
            for value in (
                result.original_url,
                result.final_url,
                result.canonical_url,
            )
            if value
        }
        duplicate_index = next(
            (
                index
                for index, existing_aliases in enumerate(aliases)
                if result_aliases & existing_aliases
            ),
            None,
        )
        if duplicate_index is None:
            deduped.append(result)
            aliases.append(result_aliases)
            continue
        aliases[duplicate_index].update(result_aliases)
        if _article_result_preference(result) > _article_result_preference(
            deduped[duplicate_index]
        ):
            deduped[duplicate_index] = result
    return deduped


def _article_result_preference(result: ArticleFetchResult) -> int:
    if not result.fetched:
        return 0
    if result.metadata.get("hacker_news_ingestion") == "metadata_fallback":
        return 2
    if result.metadata.get("hacker_news_ingestion") == "linked_article":
        return 4
    if result.payload.source_type in _DIRECT_SOURCE_META:
        return 3
    return 4


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    query_items = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=False):
        lowered = key.lower()
        if lowered.startswith("utm_") or lowered in TRACKING_QUERY_KEYS:
            continue
        query_items.append((key, value))
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), netloc, path, "", urlencode(query_items, doseq=True), ""))


def unwrap_redirect_url(url: str) -> str:
    current = str(url or "").strip()
    for _attempt in range(3):
        parsed = urlparse(current)
        if parsed.scheme not in {"http", "https"}:
            return current
        query = dict(parse_qsl(parsed.query, keep_blank_values=False))
        next_url = ""
        for key in REDIRECT_QUERY_KEYS:
            raw_value = query.get(key)
            if not raw_value:
                continue
            candidate = unquote(str(raw_value)).strip()
            parsed_candidate = urlparse(candidate)
            if parsed_candidate.scheme in {"http", "https"} and parsed_candidate.netloc:
                next_url = candidate
                break
        if not next_url or next_url == current:
            return current
        current = next_url
    return current


def score_link_candidate(url: str, link_text: str = "") -> float:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return 0.0

    domain = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.lower()
    text = _clean_text(link_text).lower()
    combined = f"{domain} {path} {text}"

    if domain in BLOCKED_DOMAINS or any(domain.endswith(suffix) for suffix in BLOCKED_DOMAIN_SUFFIXES):
        return 0.0
    if path.endswith(NON_ARTICLE_EXTENSIONS):
        return 0.0
    if any(token in combined for token in BLOCKED_URL_TOKENS):
        return 0.0
    if any(phrase in text for phrase in BLOCKED_LINK_TEXT):
        return 0.0

    score = 0.28
    if len(text) >= 14 and text not in GENERIC_LINK_TEXT:
        score += 0.22
    if any(marker in path for marker in ARTICLE_PATH_MARKERS):
        score += 0.26
    if re.search(r"/20\d{2}/\d{1,2}/", path) or re.search(r"/20\d{2}-\d{2}-", path):
        score += 0.12
    if domain in TRUSTED_CONTENT_DOMAINS or any(domain.endswith(suffix) for suffix in TRUSTED_CONTENT_SUFFIXES):
        score += 0.12
    if any(word in combined for word in TOPIC_HINTS):
        score += 0.10
    if text in GENERIC_LINK_TEXT or len(text) <= 3:
        score -= 0.16

    if domain in REDIRECT_DOMAINS or any(domain.endswith(suffix) for suffix in REDIRECT_DOMAIN_SUFFIXES):
        score = max(score, 0.55)

    return max(0.0, min(score, 1.0))


@dataclass(frozen=True)
class RouterScrapeResult:
    """Normalized response from the shared Web Router's scrape endpoint.

    ``html`` is the raw rendered HTML (present when the serving provider
    returned it — Firecrawl with ``formats`` including ``"html"``); ``markdown``
    is the text form. At least one of the two is non-empty on success.
    """

    html: str = ""
    markdown: str = ""
    title: str = ""
    served_by: str = ""


class RouterScrapeError(Exception):
    """The router could not scrape the URL (transport or provider failure)."""


async def router_scrape(url: str) -> RouterScrapeResult:
    """Fetch one URL through the shared Web Router's native HTTP transport.

    This is the SINGLE swappable transport helper for article scraping: every
    router call in this module goes through it. It POSTs to the router's native
    HTTP endpoint (``{base_url}/web_scrape``, default 127.0.0.1:8101) with the
    router-owned bearer token — read from the router's own credential store
    (``~/.firecrawl-router/.env`` via settings, never from Morning Dispatch
    config) — and identifies this client for per-client usage attribution.

    Raises :class:`RouterScrapeError` when the router is unreachable, rejects
    auth, or every provider failed (HTTP 502). A successful response always
    carries at least one of ``html``/``markdown``.
    """
    settings = get_settings()
    base_url = str(settings.web_search_router_base_url or "").strip().rstrip("/")
    if not base_url:
        raise RouterScrapeError("Web search router base URL is not configured")
    if not settings.web_search_router_api_key:
        raise RouterScrapeError("Web search router API key is not configured")

    client = shared_async_client(purpose="router_scrape", timeout=ROUTER_SCRAPE_TIMEOUT_SECONDS)
    try:
        response = await client.post(
            f"{base_url}/web_scrape",
            headers={
                "Authorization": f"Bearer {settings.web_search_router_api_key}",
                "X-Router-Client": str(settings.web_search_router_client_id or "unknown"),
                "Content-Type": "application/json",
            },
            json={"req": {"url": url, "formats": ["html", "markdown"]}},
            timeout=ROUTER_SCRAPE_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise RouterScrapeError(f"web scrape router unreachable: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise RouterScrapeError(f"web scrape router returned HTTP {response.status_code}")
    data = response.json()
    if not isinstance(data, dict):
        raise RouterScrapeError("web scrape router returned a non-object response")
    return RouterScrapeResult(
        html=str(data.get("html") or ""),
        markdown=str(data.get("markdown") or ""),
        title=str(data.get("title") or ""),
        served_by=str(data.get("served_by") or "unknown"),
    )


async def _fetch_one(
    semaphore: asyncio.Semaphore,
    payload: NormalizedPayload,
    *,
    domain_semaphore: asyncio.Semaphore | None = None,
    cache_ttl: int = 0,
    force_refresh: bool = False,
) -> ArticleFetchResult:
    original_url = canonicalize_url(unwrap_redirect_url(str(payload.original_url)))
    link_score = float((payload.metadata or {}).get("link_quality_score") or score_link_candidate(original_url, _payload_title(payload)))
    async with semaphore:
        if domain_semaphore is not None:
            await domain_semaphore.acquire()
        try:
            cached = _read_fetch_cache(original_url, cache_ttl) if cache_ttl > 0 and not force_refresh else None
            if cached is not None:
                final_url, fetched = cached
            else:
                fetched = await router_scrape(original_url)
                final_url = original_url
                if cache_ttl > 0:
                    _write_fetch_cache(original_url, final_url, fetched)

            html = fetched.html
            markdown = fetched.markdown
            if not html and not markdown:
                return _failed(
                    payload,
                    original_url,
                    final_url,
                    "no_content",
                    "Router returned neither html nor markdown",
                    link_score,
                )

            if html:
                # Normal path: extraction always runs on the (possibly cached)
                # HTML, so extraction and date-parsing improvements are never
                # masked by a cache hit.
                article = extract_article(html, final_url, fallback_title=_payload_title(payload))
                payload = _with_published_at(payload, article)
            else:
                # Degradation path: the serving provider returned text only
                # (e.g. Tavily raw_content). Use the markdown as article text
                # and skip extract_article — there is no HTML to run it on.
                logger.info(
                    "Article %s served without html (served_by=%s); degrading to markdown (%d chars)",
                    original_url,
                    fetched.served_by,
                    len(markdown),
                )
                article = ExtractedArticle(
                    title=_clean_text(fetched.title) or _payload_title(payload),
                    text=markdown,
                    excerpt=_truncate(markdown, 520),
                )
            if len(article.text) < MIN_ARTICLE_TEXT_CHARS:
                context = _newsletter_context(payload)
                if _substantial_newsletter_context(context):
                    return ArticleFetchResult(
                        payload=payload,
                        original_url=original_url,
                        final_url=final_url,
                        canonical_url=canonicalize_url(final_url),
                        title=_contextual_title(article.title, payload, context),
                        text=context,
                        excerpt=_truncate(context, 520),
                        domain=_domain(final_url),
                        status="fetched",
                        link_score=link_score,
                        enrichment_source="newsletter_context",
                        metadata=_article_result_metadata(article),
                    )
                text = article.text or context
                excerpt = _truncate(context or article.excerpt or article.text, 520)
                return ArticleFetchResult(
                    payload=payload,
                    original_url=original_url,
                    final_url=final_url,
                    canonical_url=canonicalize_url(final_url),
                    title=article.title,
                    text=text,
                    excerpt=excerpt,
                    domain=_domain(final_url),
                    status="no_content",
                    error=f"Readable article text was too short ({len(article.text)} chars)",
                    link_score=link_score,
                    metadata=_article_result_metadata(article),
                )
            return ArticleFetchResult(
                payload=payload,
                original_url=original_url,
                final_url=final_url,
                canonical_url=canonicalize_url(final_url),
                title=article.title,
                text=article.text,
                excerpt=article.excerpt,
                domain=_domain(final_url),
                status="fetched",
                link_score=link_score,
                metadata=_article_result_metadata(article),
            )
        except Exception as exc:
            logger.info("Article fetch failed for %s: %s", original_url, exc)
            return _failed(payload, original_url, None, "fetch_error", str(exc), link_score)
        finally:
            if domain_semaphore is not None:
                domain_semaphore.release()


def _fetch_cache_dir() -> Path:
    from backend.app.core.config import get_settings

    return get_settings().data_dir / "article-fetch-cache"


def _fetch_cache_path(url: str) -> Path:
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return _fetch_cache_dir() / f"{key}.json"


def _read_fetch_cache(url: str, ttl_seconds: int) -> tuple[str, RouterScrapeResult] | None:
    """Return (final_url, fetched) for a fresh cache entry, else None.

    Cache value shape (v2, since wholesale router routing): the router
    response's ``html``/``markdown``/``title``/``served_by``. v1 entries
    (pre-router, raw HTML only) are still readable: ``markdown``/``served_by``
    default to empty, and extraction runs on the cached ``html`` as before.
    """
    path = _fetch_cache_path(url)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cached_at = float(payload.get("cached_at") or 0)
    if time.time() - cached_at > ttl_seconds:
        return None
    html = payload.get("html")
    final_url = payload.get("final_url") or url
    if not isinstance(html, str) or not html:
        return None
    fetched = RouterScrapeResult(
        html=html,
        markdown=str(payload.get("markdown") or ""),
        title=str(payload.get("title") or ""),
        served_by=str(payload.get("served_by") or "cache"),
    )
    return final_url, fetched


def _write_fetch_cache(url: str, final_url: str, fetched: RouterScrapeResult) -> None:
    path = _fetch_cache_path(url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "cached_at": time.time(),
                    "final_url": final_url,
                    "html": fetched.html,
                    "markdown": fetched.markdown,
                    "title": fetched.title,
                    "served_by": fetched.served_by,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover - disk/permission edge cases
        logger.info("Could not write article fetch cache for %s: %s", url, exc)


@dataclass(frozen=True)
class ExtractedArticle:
    title: str
    text: str
    excerpt: str
    image_url: str = ""
    image_source: str = ""
    published_at: str | None = None


def extract_article(html: str, url: str, *, fallback_title: str = "") -> ExtractedArticle:
    soup = BeautifulSoup(html, _HTML_PARSER)
    image_url, image_source = _extract_image(soup, url)
    # Harvest the publish date before scripts/headers are decomposed — many pages
    # only expose it via <meta>, JSON-LD, or <time> tags, not in visible body text.
    published_at = _extract_published_at(soup)
    for tag in soup(["script", "style", "noscript", "svg", "canvas", "form", "iframe"]):
        tag.decompose()
    for selector in ("nav", "header", "footer", "aside", "[role='navigation']", ".sidebar", ".newsletter"):
        for tag in soup.select(selector):
            tag.decompose()

    title = _extract_title(soup, fallback_title=fallback_title, url=url)
    root = _best_content_root(soup)
    text = _extract_text(root)
    if len(text) < MIN_ARTICLE_TEXT_CHARS and root is not soup.body and soup.body:
        text = _extract_text(soup.body)
    excerpt = _truncate(text, 520)
    return ExtractedArticle(
        title=title,
        text=text,
        excerpt=excerpt,
        image_url=image_url,
        image_source=image_source,
        published_at=published_at,
    )


def _best_content_root(soup: BeautifulSoup):
    candidates = []
    for selector in ("article", "main", "[role='main']", ".post", ".entry-content", ".article-content", ".content"):
        candidates.extend(soup.select(selector))
    if not candidates:
        return soup.body or soup
    return max(candidates, key=lambda tag: len(_extract_text(tag)))


def _extract_title(soup: BeautifulSoup, *, fallback_title: str, url: str) -> str:
    for selector, attr in (
        ("meta[property='og:title']", "content"),
        ("meta[name='twitter:title']", "content"),
        ("meta[name='title']", "content"),
    ):
        tag = soup.select_one(selector)
        value = tag.get(attr) if tag else None
        if value:
            return _clean_text(str(value))
    heading = soup.find("h1")
    if heading:
        text = _clean_text(heading.get_text(" ", strip=True))
        if text:
            return text
    if soup.title and soup.title.string:
        return _clean_text(soup.title.string)
    if fallback_title:
        return fallback_title
    parsed = urlparse(url)
    return parsed.netloc.removeprefix("www.") or "Article"


def _extract_image(soup: BeautifulSoup, url: str) -> tuple[str, str]:
    for selector, attr, source in (
        ("meta[property='og:image']", "content", "og:image"),
        ("meta[property='og:image:url']", "content", "og:image"),
        ("meta[name='twitter:image']", "content", "twitter:image"),
        ("meta[name='twitter:image:src']", "content", "twitter:image"),
    ):
        tag = soup.select_one(selector)
        value = tag.get(attr) if tag else None
        if not value:
            continue
        resolved = urljoin(url, str(value).strip())
        if resolved.startswith(("http://", "https://")):
            return resolved, source
    return "", ""


# Ordered by trust: explicit publish dates first, "modified/updated" only as a
# last resort so a recently-touched old page does not masquerade as fresh.
_DATE_META_SELECTORS = (
    ("meta[property='article:published_time']", "content"),
    ("meta[property='og:article:published_time']", "content"),
    ("meta[name='article:published_time']", "content"),
    ("meta[itemprop='datePublished']", "content"),
    ("meta[name='datePublished']", "content"),
    ("meta[name='parsely-pub-date']", "content"),
    ("meta[name='sailthru.date']", "content"),
    ("meta[name='publish-date']", "content"),
    ("meta[name='publication_date']", "content"),
    ("meta[name='pubdate']", "content"),
    ("meta[name='dc.date.issued']", "content"),
    ("meta[name='dc.date']", "content"),
    ("meta[name='date']", "content"),
    ("meta[name='cxenseparse:recs:publishtime']", "content"),
    ("meta[property='pagefind:date']", "content"),
)
_JSONLD_DATE_KEYS = ("datePublished", "dateCreated", "uploadDate", "dateModified")
# Visible publish-date bylines, in priority order. Many sites expose the date
# only here (not in <meta>/JSON-LD), e.g. <span class="entry-date">May 04, 2026</span>
# or <div class="date">April 23, 2026</div>. The generic ".date" is last because
# it is the least specific.
_DATE_ELEMENT_SELECTORS = (
    "time[datetime]",
    "[itemprop='datePublished']",
    ".entry-date",
    ".published",
    ".post-date",
    ".posted-on",
    ".article-date",
    ".publish-date",
    "time",
    ".date",
)
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _extract_published_at(soup: BeautifulSoup) -> str | None:
    for selector, attr in _DATE_META_SELECTORS:
        tag = soup.select_one(selector)
        value = str(tag.get(attr)).strip() if tag and tag.get(attr) else ""
        if value:
            return value
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        found = _jsonld_date(script.string or script.get_text() or "")
        if found:
            return found
    for selector in _DATE_ELEMENT_SELECTORS:
        for element in soup.select(selector):
            candidate = str(
                element.get("datetime") or element.get("content") or element.get_text(" ", strip=True) or ""
            )
            normalized = _normalize_date_text(candidate)
            if normalized:
                return normalized
    body_text = soup.body.get_text(" ", strip=True) if soup.body else ""
    # Disallow relative phrasing in the broad body scan: "posted 2 days ago" in
    # page chrome must not be mistaken for the article's publish date.
    visible_date = _normalize_date_text(body_text[:5000], allow_relative=False)
    if visible_date:
        return visible_date
    return None


def _normalize_date_text(value: str, *, allow_relative: bool = True) -> str | None:
    """Pull a recognizable date out of byline text and return it as ISO `YYYY-MM-DD`.

    Returns None when no valid date is present, so callers can keep scanning
    lower-priority elements rather than latch onto non-date text.
    """
    text = str(value or "").strip()
    if not text:
        return None
    iso = re.search(r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?", text)
    if iso:
        return iso.group(0)
    iso_date = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", text)
    if iso_date:
        return _iso_or_none(iso_date.group(1), iso_date.group(2), iso_date.group(3))
    slash = re.search(r"\b(20\d{2})/(\d{1,2})/(\d{1,2})\b", text)
    if slash:
        return _iso_or_none(slash.group(1), slash.group(2), slash.group(3))
    # Locale numeric dates: CJK 年/月/日, Korean 년/월/일, and dotted (e.g. 2026.04.25)
    # commonly used by Korean/Japanese/Chinese outlets that never emit ISO meta tags.
    cjk = re.search(r"(20\d{2})\s*[年년]\s*(\d{1,2})\s*[月월]\s*(\d{1,2})\s*[日일]?", text)
    if cjk:
        return _iso_or_none(cjk.group(1), cjk.group(2), cjk.group(3))
    dotted = re.search(r"\b(20\d{2})\.(\d{1,2})\.(\d{1,2})\.?", text)
    if dotted:
        return _iso_or_none(dotted.group(1), dotted.group(2), dotted.group(3))
    month_first = re.search(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(20\d{2})\b", text)
    if month_first and month_first.group(1).lower() in _MONTHS:
        return _iso_or_none(month_first.group(3), _MONTHS[month_first.group(1).lower()], month_first.group(2))
    day_first = re.search(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(20\d{2})\b", text)
    if day_first and day_first.group(2).lower() in _MONTHS:
        return _iso_or_none(day_first.group(3), _MONTHS[day_first.group(2).lower()], day_first.group(1))
    # Fall back to the shared parser for non-English Latin month names and
    # English relative phrasing ("19 ago 2025", "10 months ago").
    return normalize_date_string(text, allow_relative=allow_relative)


def _iso_or_none(year: int | str, month: int | str, day: int | str) -> str | None:
    try:
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def _jsonld_date(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    return _find_jsonld_date(data)


def _find_jsonld_date(obj) -> str | None:
    if isinstance(obj, dict):
        for key in _JSONLD_DATE_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in obj.values():
            found = _find_jsonld_date(value)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_jsonld_date(item)
            if found:
                return found
    return None


def _extract_text(root) -> str:
    chunks: list[str] = []
    for tag in root.find_all(["h1", "h2", "h3", "p", "li", "blockquote"]):
        text = _clean_text(tag.get_text(" ", strip=True))
        if not _useful_chunk(text):
            continue
        if chunks and chunks[-1] == text:
            continue
        chunks.append(text)
    if not chunks:
        text = _clean_text(root.get_text(" ", strip=True))
        return text if _useful_chunk(text) else ""
    return "\n\n".join(chunks)


def _useful_chunk(text: str) -> bool:
    if len(text) < 35:
        return False
    lowered = text.lower()
    boilerplate = (
        "accept cookies",
        "all rights reserved",
        "cookie policy",
        "privacy policy",
        "sign up for our newsletter",
        "subscribe to our newsletter",
        "terms of service",
    )
    return not any(phrase in lowered for phrase in boilerplate)


def _payload_title(payload: NormalizedPayload) -> str:
    metadata = payload.metadata or {}
    return str(
        metadata.get("link_text")
        or metadata.get("title")
        or metadata.get("parent_subject")
        or metadata.get("subject")
        or ""
    )


def _with_published_at(payload: NormalizedPayload, article: ExtractedArticle) -> NormalizedPayload:
    """Prefer a publish date harvested from the article page over provider metadata."""
    if not article.published_at:
        return payload
    return replace(payload, published_at=article.published_at)


def _article_result_metadata(article: ExtractedArticle) -> dict[str, object]:
    title = _clean_text(article.title).casefold()
    non_title_chunks = [
        _clean_text(chunk)
        for chunk in article.text.splitlines()
        if _clean_text(chunk)
        and _clean_text(chunk).casefold() != title
    ]
    metadata: dict[str, object] = {
        "extracted_text_chars": len(article.text),
        "has_non_title_text": any(len(chunk) >= 35 for chunk in non_title_chunks),
    }
    if article.image_url:
        metadata["image_url"] = article.image_url
        metadata["image_source"] = article.image_source
    return metadata


def _direct_result_metadata(payload: NormalizedPayload) -> dict[str, object]:
    metadata = dict(payload.metadata or {})
    if payload.source_type == "youtube_video":
        thumbnail_url = str(metadata.get("thumbnail_url") or "").strip()
        if thumbnail_url:
            metadata.setdefault("image_url", thumbnail_url)
            metadata.setdefault("image_source", "youtube")
    elif payload.source_type == "podcast_episode":
        image_url = str(metadata.get("image_url") or "").strip()
        if image_url:
            metadata.setdefault("image_source", "podcast")
    return metadata


def _failed(
    payload: NormalizedPayload,
    original_url: str,
    final_url: str | None,
    status: str,
    error: str,
    link_score: float = 0.0,
) -> ArticleFetchResult:
    context = _newsletter_context(payload)
    return ArticleFetchResult(
        payload=payload,
        original_url=original_url,
        final_url=final_url,
        canonical_url=canonicalize_url(final_url or original_url),
        title=_payload_title(payload) or _domain(original_url) or "Article",
        text=context,
        excerpt=_truncate(context, 520),
        domain=_domain(final_url or original_url),
        status=status,
        error=error,
        link_score=link_score,
    )


def _newsletter_context(payload: NormalizedPayload) -> str:
    metadata = payload.metadata or {}
    parts = [
        metadata.get("link_text"),
        metadata.get("title"),
        metadata.get("parent_subject"),
        metadata.get("subject"),
        payload.raw_text,
    ]
    text = " ".join(str(part) for part in parts if part)
    text = re.sub(r"https?://[^\s<>)\"']+", " ", text)
    text = _clean_text(text)
    return _truncate(text, 900)


def _substantial_newsletter_context(context: str) -> bool:
    if len(context) < MIN_CONTEXT_FALLBACK_CHARS:
        return False
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]+", context)
    if len(words) < 18:
        return False
    lowered = context.lower()
    low_value = (
        "unsubscribe",
        "manage preferences",
        "privacy policy",
        "sign up",
        "sponsor",
        "terms of service",
        "view in browser",
    )
    return not any(phrase in lowered for phrase in low_value)


def _contextual_title(article_title: str, payload: NormalizedPayload, context: str) -> str:
    payload_title = _payload_title(payload)
    if payload_title and len(payload_title) >= max(16, len(article_title) + 8):
        return payload_title
    first_sentence = re.split(r"(?<=[.!?])\s+", context, maxsplit=1)[0].strip()
    if 20 <= len(first_sentence) <= 140 and len(first_sentence) >= len(article_title) + 8:
        return first_sentence
    return article_title or payload_title or _domain(str(payload.original_url or "")) or "Article"


def _clean_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _truncate(value: str, max_chars: int) -> str:
    value = " ".join(value.split())
    if len(value) <= max_chars:
        return value
    return f"{value[: max_chars - 1].rstrip()}..."


def _domain(url: str | None) -> str | None:
    if not url:
        return None
    return urlparse(url).netloc.removeprefix("www.") or None


TRACKING_QUERY_KEYS = {
    "_bhlid",
    "amp",
    "ck_subscriber_id",
    "fbclid",
    "gclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "mkt_tok",
    "msclkid",
    "oly_enc_id",
    "ref",
    "ref_src",
    "s",
    "spm",
}

REDIRECT_QUERY_KEYS = (
    "url",
    "u",
    "target",
    "redirect",
    "redirect_url",
    "destination",
    "dest",
    "link",
)

NON_ARTICLE_EXTENSIONS = (
    ".avif",
    ".css",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".pdf",
    ".png",
    ".svg",
    ".webp",
)

BLOCKED_DOMAINS = {
    "apply.careers.microsoft.com",
    "calendar.google.com",
    "danelfin.com",
    "facebook.com",
    "forms.gle",
    "instagram.com",
    "jobs.ashbyhq.com",
    "linkedin.com",
    "media.beehiiv.com",
    "metacareers.com",
    "passionfroot.me",
    "threads.net",
    "tiktok.com",
    "twitter.com",
    "useomnia.com",
    "x.com",
}

BLOCKED_DOMAIN_SUFFIXES = (
    ".extforms.netsuite.com",
    ".list-manage.com",
    ".typeform.com",
)

BLOCKED_URL_TOKENS = (
    "/account",
    "/advertise",
    "/affiliate",
    "/author/",
    "/authors/",
    "/careers",
    "/crm/externalleadpage",
    "/externalleadpage",
    "/jobs/",
    "/login",
    "/preferences",
    "/privacy",
    "/profile/job_details",
    "/polls/",
    "/referral",
    "/register",
    "/response?",
    "/signin",
    "/signup",
    "/sponsor",
    "/subscribe",
    "/terms",
    "/unsubscribe",
    "email-preferences",
    "manage-preferences",
    "unsubscribe=",
)

BLOCKED_LINK_TEXT = (
    "advertise",
    "apply now",
    "become a sponsor",
    "email preferences",
    "follow on",
    "follow us",
    "community ai workflows",
    "highlights: news, guides & events",
    "join the ai university",
    "manage preferences",
    "option a",
    "option b",
    "privacy policy",
    "share on",
    "sign up",
    "subscribe",
    "terms of service",
    "trending ai tools",
    "unsubscribe",
    "update preferences",
    "view in browser",
    "work with us",
)

GENERIC_LINK_TEXT = {
    "",
    "click here",
    "here",
    "learn more",
    "more",
    "read more",
    "read online",
    "source",
    "view",
    "view online",
}

ARTICLE_PATH_MARKERS = (
    "/article",
    "/blog/",
    "/news/",
    "/p/",
    "/posts/",
    "/story/",
)

TRUSTED_CONTENT_DOMAINS = {
    "anthropic.com",
    "blog.google",
    "businessinsider.com",
    "forbes.com",
    "openai.com",
    "thedeepview.com",
}

TRUSTED_CONTENT_SUFFIXES = (
    ".substack.com",
    ".thedeepview.com",
)

TOPIC_HINTS = (
    "agent",
    "ai",
    "anthropic",
    "claude",
    "codex",
    "compute",
    "gemini",
    "gpt",
    "inference",
    "model",
    "openai",
)


REDIRECT_DOMAINS = {
    "bit.ly",
    "buff.ly",
    "clicks.beehiv.com",
    "clicks.substack.com",
    "dest.link",
    "lnkd.in",
    "link.beehiiv.com",
    "ow.ly",
    "t.co",
    "tinyurl.com",
}

REDIRECT_DOMAIN_SUFFIXES = (".beehiiv.com", ".substack.com")
