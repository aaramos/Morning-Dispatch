"""Unit tests for source-only retries and global recomputation."""

from __future__ import annotations

from backend.app.services.source_retry import SourceArtifactCache


def test_source_only_retry_reuses_unaffected_sources():
    cache = SourceArtifactCache()
    cache.store_source_results("web_search", [{"url": "http://web1.com", "title": "Web 1"}])
    cache.store_source_results("podcasts", [], status="failed")

    def mock_retry(source: str):
        if source == "podcasts":
            return [{"url": "http://podcast1.com", "title": "Podcast 1"}]
        return []

    clustered = cache.execute_source_retry(failed_sources=["podcasts"], retry_func=mock_retry)

    assert len(clustered) == 2
    urls = {i["url"] for i in clustered}
    assert "http://web1.com" in urls
    assert "http://podcast1.com" in urls
