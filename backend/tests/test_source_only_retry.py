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


def test_source_artifact_cache_records_byte_for_byte_reuse_proof():
    cache = SourceArtifactCache()
    artifact = [{"url": "https://example.com/story", "title": "Story"}]
    cache.store_source_results("google_news", artifact)

    unchanged = cache.verify_reuse("google_news", list(artifact))
    changed = cache.verify_reuse(
        "google_news",
        [{"url": "https://example.com/story", "title": "Changed"}],
    )

    assert unchanged == {
        "source": "google_news",
        "artifact_count": 1,
        "before_sha256": unchanged["before_sha256"],
        "after_sha256": unchanged["before_sha256"],
        "byte_for_byte": True,
    }
    assert changed["before_sha256"] != changed["after_sha256"]
    assert changed["byte_for_byte"] is False
