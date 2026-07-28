"""Tests for Agentic 0.2 benchmark baseline runner."""

from __future__ import annotations

import json

import pytest

from backend.tests.fixtures.agentic_v2.scenarios import load_benchmark_scenarios
from scripts import benchmark_agentic_v2 as benchmark
from scripts.benchmark_agentic_v2 import run_benchmark_suite


def test_load_benchmark_scenarios():
    scenarios = load_benchmark_scenarios()
    assert len(scenarios) == 10
    ids = {s.id for s in scenarios}
    assert "scenario_01_clear_current_events" in ids
    assert "scenario_02_ambiguous_request" in ids
    assert "scenario_10_model_outage" in ids


def test_run_offline_benchmark():
    report = run_benchmark_suite("offline")

    assert report["benchmark_version"] == "0.3.0"
    assert report["mode"] == "offline"
    assert report["summary"]["total_scenarios"] == 10
    assert report["summary"]["zero_question_clear_request_rate_pct"] >= 70.0
    assert report["summary"]["hard_constraint_preservation_pct"] == 100.0
    assert len(report["scenarios"]) == 10
    assert report["provenance"]["synthetic"] is True
    assert (
        report["provenance"]["execution_kind"]
        == "deterministic-production-components"
    )


def test_live_source_summary_is_derived_from_observed_builds():
    builds = [
        {
            "research_version": 1,
            "status": "success",
            "production_orchestration": True,
            "duration_s": 40.0,
            "full_pipeline_retries": 1,
            "quality_score": 0.72,
            "adapters": [
                {"source": "hacker_news", "status": "completed"},
                {"source": "academic", "status": "failed"},
            ],
        },
        {
            "research_version": 2,
            "status": "success",
            "production_orchestration": True,
            "duration_s": 80.0,
            "full_pipeline_retries": 0,
            "quality_score": 0.81,
            "adapters": [
                {"source": "hacker_news", "status": "completed"},
                {"source": "academic", "status": "completed"},
            ],
        },
    ]

    summary = benchmark.summarize_live_source_evidence(
        builds,
        {
            "endpoint": "/api/admin/status",
            "status": "success",
            "bytes": 12_345,
        },
        adapters_requested=2,
    )

    assert summary == {
        "builds_requested": 2,
        "builds_completed": 2,
        "adapters_requested": 2,
        "adapters_succeeded": 2,
        "full_pipeline_retry_rate_pct": 50.0,
        "median_build_duration_s": 60.0,
        "p95_build_duration_s": 80.0,
        "max_admin_payload_bytes": 12_345,
        "v1_quality_score": 0.72,
        "v2_quality_score": 0.81,
    }


def test_live_source_summary_fails_closed_when_builds_are_incomplete():
    summary = benchmark.summarize_live_source_evidence(
        [
            {
                "research_version": 1,
                "status": "failed",
                "production_orchestration": True,
                "duration_s": 3.0,
                "full_pipeline_retries": 0,
            }
        ],
        {
            "endpoint": "/api/admin/status",
            "status": "failed",
            "bytes": None,
        },
        adapters_requested=1,
    )

    assert summary["builds_completed"] == 0
    assert summary["median_build_duration_s"] is None
    assert summary["p95_build_duration_s"] is None
    assert summary["max_admin_payload_bytes"] is None
    assert summary["v1_quality_score"] is None
    assert summary["v2_quality_score"] is None


def test_query_and_error_evidence_do_not_retain_sensitive_text():
    secret = "sk-proj-super-secret"
    query_evidence = benchmark._query_evidence(f"find {secret}")
    error_evidence = benchmark._safe_error(
        RuntimeError(f"Authorization: Bearer {secret}")
    )

    encoded = json.dumps({"query": query_evidence, "error": error_evidence})
    assert secret not in encoded
    assert "Bearer" not in encoded
    assert query_evidence["characters"] > 0
    assert len(query_evidence["sha256"]) == 64
    assert error_evidence == {"error_type": "RuntimeError"}


def test_retry_evidence_discloses_full_pipeline_scope_without_raw_queries():
    evidence = benchmark._strategy_repair_evidence(
        {
            "strategy_repairs": [
                {
                    "attempt": 1,
                    "retry_attempt": 2,
                    "trigger": "source_starvation",
                    "changed": True,
                    "before_search_queries": ["sensitive before query"],
                    "after_search_queries": ["sensitive after query"],
                }
            ]
        }
    )

    assert evidence[0]["retry_scope"] == "full_pipeline"
    assert evidence[0]["source_artifact_reuse_observed"] is False
    assert "sensitive" not in json.dumps(evidence)


def test_atomic_report_write_replaces_destination_without_temp_files(tmp_path):
    output = tmp_path / "benchmark_offline.json"
    output.write_text('{"old": true}\n', encoding="utf-8")

    benchmark._atomic_write_json(output, {"complete": True})

    assert json.loads(output.read_text(encoding="utf-8")) == {"complete": True}
    assert not any(path.suffix == ".tmp" for path in tmp_path.iterdir())


def test_live_evidence_refuses_dirty_source(monkeypatch):
    monkeypatch.setattr(
        benchmark,
        "_source_state",
        lambda: {"git_revision": "abc123", "git_dirty": True},
    )

    with pytest.raises(RuntimeError, match="clean committed source tree"):
        benchmark._require_clean_source("live-sources")
