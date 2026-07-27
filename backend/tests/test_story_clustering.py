"""Unit tests for story clustering and deduplication."""

from __future__ import annotations

from backend.app.services.story_clustering import cluster_story_candidates, normalize_title


def test_normalize_title():
    assert normalize_title("Breaking News: AI Model Released!") == "breaking news ai model released"


def test_cluster_story_candidates_dedupes_urls_and_titles():
    items = [
        {"url": "https://example.com/story1", "title": "AI Breakthrough"},
        {"url": "https://example.com/story1", "title": "AI Breakthrough - Copy"},
        {"url": "https://example.com/story2", "title": "AI Breakthrough!"},
        {"url": "https://example.com/story3", "title": "Different News Story"},
    ]

    clustered = cluster_story_candidates(items)
    assert len(clustered) == 2
    urls = {i["url"] for i in clustered}
    assert "https://example.com/story1" in urls
    assert "https://example.com/story3" in urls
