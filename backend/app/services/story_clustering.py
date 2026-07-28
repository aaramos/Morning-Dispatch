"""Pre-ranking story clustering for duplicate candidate consolidation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Set, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from backend.agents.librarian.articles import ArticleFetchResult

ItemT = TypeVar("ItemT")
_TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
}


@dataclass(frozen=True)
class StoryClusteringEvidence:
    input_count: int
    output_count: int
    duplicate_count: int
    clusters: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_count": self.input_count,
            "output_count": self.output_count,
            "duplicate_count": self.duplicate_count,
            "clusters": [list(cluster) for cluster in self.clusters],
        }


def normalize_title(title: str) -> str:
    """Normalize article title for fuzzy cluster matching."""
    cleaned = re.sub(r"[^\w\s]", "", title.lower())
    return " ".join(cleaned.split())


def cluster_story_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group story candidates by canonical URL or title similarity into single canonical items."""
    seen_urls: Set[str] = set()
    seen_titles: Set[str] = set()
    canonical_items: List[Dict[str, Any]] = []

    for item in candidates:
        url = (item.get("url") or item.get("link") or "").strip().lower()
        title_norm = normalize_title(item.get("title") or "")

        if url and url in seen_urls:
            continue
        if title_norm and title_norm in seen_titles:
            continue

        if url:
            seen_urls.add(url)
        if title_norm:
            seen_titles.add(title_norm)

        canonical_items.append(item)

    return canonical_items


def cluster_article_results(
    results: List[ArticleFetchResult],
) -> tuple[List[ArticleFetchResult], StoryClusteringEvidence]:
    """Deduplicate fetched stories before any editorial model work.

    The winning artifact is returned unchanged. This deliberately avoids merging
    or rewriting successful fetch artifacts, making retry reuse auditable.
    """
    return _cluster_typed_items(
        results,
        url_for=lambda result: (
            result.canonical_url
            or result.final_url
            or result.original_url
            or result.payload.original_url
        ),
        title_for=lambda result: result.title,
        content_for=lambda result: (
            result.text
            or result.editor_summary
            or result.excerpt
        ),
        identity_for=lambda result: str(
            result.payload.id
            or result.canonical_url
            or result.final_url
            or result.original_url
        ),
    )


def _cluster_typed_items(
    items: List[ItemT],
    *,
    url_for: Callable[[ItemT], str | None],
    title_for: Callable[[ItemT], str],
    content_for: Callable[[ItemT], str] | None = None,
    identity_for: Callable[[ItemT], str],
) -> tuple[List[ItemT], StoryClusteringEvidence]:
    survivors: list[ItemT] = []
    cluster_indexes: dict[str, int] = {}
    cluster_ids: list[list[str]] = []
    representative_titles: list[set[str]] = []
    representative_content: list[set[str]] = []
    for item in items:
        url_key = _canonical_story_url(url_for(item))
        title_key = normalize_title(title_for(item))
        title_tokens = _similarity_tokens(title_key)
        content_tokens = _similarity_tokens(
            content_for(item) if content_for is not None else ""
        )
        keys = [
            value
            for value in (
                f"url:{url_key}" if url_key else "",
                f"title:{title_key}" if title_key else "",
            )
            if value
        ]
        existing_index = next(
            (
                cluster_indexes[key]
                for key in keys
                if key in cluster_indexes
            ),
            None,
        )
        if existing_index is None:
            existing_index = next(
                (
                    index
                    for index, representative in enumerate(
                        representative_titles
                    )
                    if _token_similarity(
                        title_tokens,
                        representative,
                        minimum_tokens=4,
                    )
                    >= 0.86
                    or _token_similarity(
                        content_tokens,
                        representative_content[index],
                        minimum_tokens=12,
                    )
                    >= 0.9
                ),
                None,
            )
        item_id = identity_for(item)
        if existing_index is None:
            existing_index = len(survivors)
            survivors.append(item)
            cluster_ids.append([item_id])
            representative_titles.append(title_tokens)
            representative_content.append(content_tokens)
        else:
            cluster_ids[existing_index].append(item_id)
        for key in keys:
            cluster_indexes[key] = existing_index
    evidence = StoryClusteringEvidence(
        input_count=len(items),
        output_count=len(survivors),
        duplicate_count=max(0, len(items) - len(survivors)),
        clusters=tuple(
            tuple(cluster)
            for cluster in cluster_ids
            if len(cluster) > 1
        ),
    )
    return survivors, evidence


def _similarity_tokens(value: str) -> set[str]:
    return {
        token
        for token in normalize_title(str(value or "")).split()
        if len(token) >= 3
    }


def _token_similarity(
    left: set[str],
    right: set[str],
    *,
    minimum_tokens: int,
) -> float:
    if min(len(left), len(right)) < minimum_tokens:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _canonical_story_url(value: str | None) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return raw.casefold()
    filtered_query = urlencode(
        [
            (key, item)
            for key, item in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.casefold().startswith("utm_")
            and key.casefold() not in _TRACKING_QUERY_KEYS
        ],
        doseq=True,
    )
    return urlunsplit(
        (
            parsed.scheme.casefold(),
            parsed.netloc.casefold().removeprefix("www."),
            parsed.path.rstrip("/"),
            filtered_query,
            "",
        )
    )
