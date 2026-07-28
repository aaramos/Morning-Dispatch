"""Unit tests for source-only retries and global recomputation."""

from __future__ import annotations

from backend.app.services.source_retry import (
    SourceArtifactCache,
    plan_source_only_retry,
)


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


def test_target_met_preferred_lane_is_not_retry_eligible():
    plan = plan_source_only_retry(
        lane_priorities={"google_news": "preferred"},
        source_statuses={"google_news": ("starved", 0)},
        source_floors={"google_news": 0},
        total_target_met=True,
    )

    assert plan.retry_sources == ()
    assert plan.stop_reason == "target_met_non_required_lane"
    assert plan.retry_eligibility == (
        {
            "source": "google_news",
            "lane_priority": "preferred",
            "required_floor": 0,
            "measured_count": 0,
            "status": "starved",
            "trigger": "source_starvation",
            "eligible": False,
            "reason_code": "target_met_non_required_lane",
        },
    )


def test_target_met_required_floor_remains_retry_eligible():
    plan = plan_source_only_retry(
        lane_priorities={"academic": "required"},
        source_statuses={"academic": ("completed", 0)},
        source_floors={"academic": 1},
        total_target_met=True,
    )

    assert plan.retry_sources == ("academic",)
    assert plan.retry_eligibility[0]["lane_priority"] == "required"
    assert plan.retry_eligibility[0]["required_floor"] == 1
    assert plan.retry_eligibility[0]["trigger"] == "required_floor_unsatisfied"
    assert plan.retry_eligibility[0]["reason_code"] == "required_floor_unsatisfied"


def test_target_unmet_preferred_lane_is_retry_eligible():
    plan = plan_source_only_retry(
        lane_priorities={"google_news": "preferred"},
        source_statuses={"google_news": ("starved", 0)},
        source_floors={"google_news": 0},
        total_target_met=False,
    )

    assert plan.retry_sources == ("google_news",)
    assert plan.retry_eligibility[0]["trigger"] == "total_target_unmet"
    assert plan.retry_eligibility[0]["reason_code"] == "total_target_unmet"
