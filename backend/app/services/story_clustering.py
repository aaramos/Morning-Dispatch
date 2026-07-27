"""Pre-ranking story clustering for duplicate candidate consolidation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set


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
