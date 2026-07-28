"""Observation module for inspecting per-source probe results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Set

from backend.agents.research.types import SourceObservation


@dataclass(frozen=True)
class ProductionSourceObservation:
    """Measured evidence used to decide whether one source query should change."""

    source: str
    result_count: int
    in_window_count: int
    unique_urls: int
    cluster_count: int
    topic_relevance: float
    duplicate_rate: float
    authority_mix: dict[str, int] = field(default_factory=dict)
    entity_coverage: dict[str, Any] = field(default_factory=dict)
    facet_coverage: dict[str, Any] = field(default_factory=dict)
    regional_fit: dict[str, Any] = field(default_factory=dict)
    elapsed_time_ms: int = 0
    error: str | None = None
    timed_out: bool = False
    budget_consumption: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def observe_source_results(
    source: str,
    candidates: List[Dict[str, Any]],
    elapsed_time_ms: int,
) -> SourceObservation:
    """Analyze raw source probe candidates and return structured metrics."""
    result_count = len(candidates)
    if result_count == 0:
        return SourceObservation(
            source=source,
            result_count=0,
            in_window_count=0,
            unique_urls=0,
            topic_relevance=0.0,
            duplicate_rate=0.0,
            elapsed_time_ms=elapsed_time_ms,
        )

    urls: Set[str] = set()
    scores: List[float] = []
    duplicate_count = 0

    for cand in candidates:
        url = cand.get("url") or cand.get("link") or ""
        if url:
            if url in urls:
                duplicate_count += 1
            else:
                urls.add(url)
        score = float(cand.get("score") or cand.get("relevance_score") or 0.5)
        scores.append(score)

    avg_relevance = sum(scores) / len(scores) if scores else 0.0
    duplicate_rate = duplicate_count / result_count if result_count > 0 else 0.0

    return SourceObservation(
        source=source,
        result_count=result_count,
        in_window_count=result_count,
        unique_urls=len(urls),
        topic_relevance=avg_relevance,
        duplicate_rate=duplicate_rate,
        elapsed_time_ms=elapsed_time_ms,
    )


def observe_production_source_results(
    source: str,
    candidates: List[Dict[str, Any]],
    elapsed_time_ms: int,
    *,
    expected_entities: list[str] | None = None,
    expected_facets: list[str] | None = None,
    expected_regions: list[str] | None = None,
    error: str | None = None,
    timed_out: bool = False,
    budget_consumption: dict[str, int] | None = None,
) -> ProductionSourceObservation:
    """Build a complete, sanitized observation from a real adapter response."""
    urls: set[str] = set()
    clusters: set[str] = set()
    scores: list[float] = []
    authority_mix: dict[str, int] = {}
    entity_hits: set[str] = set()
    facet_hits: set[str] = set()
    region_hits: set[str] = set()
    duplicate_count = 0
    in_window_count = 0

    expected_entities = _clean_expected(expected_entities)
    expected_facets = _clean_expected(expected_facets)
    expected_regions = _clean_expected(expected_regions)
    for candidate in candidates:
        url = str(candidate.get("url") or candidate.get("link") or "").strip()
        if url:
            if url.casefold() in urls:
                duplicate_count += 1
            urls.add(url.casefold())
        cluster_key = str(
            candidate.get("cluster_id")
            or candidate.get("story_cluster_id")
            or candidate.get("canonical_url")
            or url
            or candidate.get("title")
            or ""
        ).strip()
        if cluster_key:
            clusters.add(cluster_key.casefold())
        try:
            scores.append(
                float(
                    candidate.get("score")
                    or candidate.get("relevance_score")
                    or 0.0
                )
            )
        except (TypeError, ValueError):
            scores.append(0.0)
        if candidate.get("in_window", True):
            in_window_count += 1
        authority = str(
            candidate.get("authority")
            or candidate.get("authority_tier")
            or candidate.get("source_type")
            or "unknown"
        ).strip().lower()
        authority_mix[authority or "unknown"] = (
            authority_mix.get(authority or "unknown", 0) + 1
        )
        searchable = " ".join(
            str(candidate.get(key) or "")
            for key in ("title", "summary", "text", "source_name")
        ).casefold()
        supplied_entities = _string_values(candidate.get("entities"))
        supplied_facets = _string_values(
            candidate.get("facets") or candidate.get("tags")
        )
        supplied_regions = _string_values(
            candidate.get("regions")
            or candidate.get("region")
            or candidate.get("country")
        )
        entity_hits.update(
            item
            for item in expected_entities
            if item in searchable or item in supplied_entities
        )
        facet_hits.update(
            item
            for item in expected_facets
            if item in searchable or item in supplied_facets
        )
        region_hits.update(
            item
            for item in expected_regions
            if item in searchable or item in supplied_regions
        )

    count = len(candidates)
    return ProductionSourceObservation(
        source=source,
        result_count=count,
        in_window_count=in_window_count,
        unique_urls=len(urls),
        cluster_count=len(clusters),
        topic_relevance=(sum(scores) / len(scores)) if scores else 0.0,
        duplicate_rate=(duplicate_count / count) if count else 0.0,
        authority_mix=dict(sorted(authority_mix.items())),
        entity_coverage=_coverage(expected_entities, entity_hits),
        facet_coverage=_coverage(expected_facets, facet_hits),
        regional_fit=_coverage(expected_regions, region_hits),
        elapsed_time_ms=max(0, int(elapsed_time_ms)),
        error=_sanitize_error(error),
        timed_out=bool(timed_out),
        budget_consumption={
            str(key): max(0, int(value))
            for key, value in (budget_consumption or {}).items()
        },
    )


def _coverage(expected: list[str], matched: set[str]) -> dict[str, Any]:
    expected_set = set(expected)
    return {
        "expected": sorted(expected_set),
        "matched": sorted(matched),
        "missing": sorted(expected_set - matched),
        "ratio": (
            round(len(matched) / len(expected_set), 4)
            if expected_set
            else 1.0
        ),
    }


def _clean_expected(values: list[str] | None) -> list[str]:
    return sorted(
        {
            str(value).strip().casefold()
            for value in (values or [])
            if str(value).strip()
        }
    )


def _string_values(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value.strip().casefold()} if value.strip() else set()
    if isinstance(value, (list, tuple, set)):
        return {
            str(item).strip().casefold()
            for item in value
            if str(item).strip()
        }
    return set()


def _sanitize_error(value: str | None) -> str | None:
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
