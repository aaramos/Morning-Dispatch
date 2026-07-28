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

    assert report["benchmark_version"] == "0.5.0"
    assert report["mode"] == "offline"
    assert report["summary"]["total_scenarios"] == 10
    assert report["summary"]["failed_scenarios"] == 0
    assert report["summary"]["zero_question_clear_request_rate_pct"] >= 70.0
    assert report["summary"]["hard_constraint_preservation_pct"] == 100.0
    assert report["summary"]["v2_full_pipeline_retry_count"] == 0
    assert report["summary"]["source_only_retry_count"] >= 1
    assert report["summary"]["source_artifact_reuse_rate_pct"] == 100.0
    assert report["summary"]["max_primary_endpoint_bytes"] < 150 * 1024
    assert report["summary"]["cross_matrix_passed"] == report["summary"]["cross_matrix_total"]
    assert len(report["scenarios"]) == 10
    assert report["provenance"]["synthetic"] is True
    assert (
        report["provenance"]["execution_kind"]
        == "deterministic-production-orchestration"
    )
    assert all(item["scenario_passed"] for item in report["scenarios"])
    assert all(item["passed"] for item in report["cross_matrix"].values())

    by_id = {item["id"]: item for item in report["scenarios"]}
    assert by_id["scenario_04_paraphrased_interview"]["duplicate_replans"] >= 1
    assert by_id["scenario_06_sparse_results"]["retry_scope"] == "source_only"
    assert by_id["scenario_06_sparse_results"]["source_artifact_reuse_observed"] is True
    assert by_id["scenario_01_clear_current_events"]["per_agent_model_calls"] == {
        "critic": 1,
        "editorial": 1,
        "librarian": 1,
        "source_audit": 1,
        "translation": 0,
    }
    assert (
        by_id["scenario_08_foreign_media"]["per_agent_model_calls"]["translation"]
        >= 1
    )
    assert by_id["scenario_10_model_outage"]["status"] == "blocked"
    assert by_id["scenario_10_model_outage"]["production_orchestration"] is False
    for scenario in load_benchmark_scenarios():
        if scenario.mock_model_behavior == "outage":
            continue
        observed_sources = {
            item["source"]
            for item in by_id[scenario.id]["adapters"]
        }
        assert set(scenario.source_names).issubset(observed_sources)


def test_live_source_summary_is_derived_from_observed_builds():
    builds = [
        {
            "research_version": 1,
            "status": "success",
            "production_orchestration": True,
            "duration_s": 40.0,
            "full_pipeline_retries": 1,
            "build_model_call_count": 4,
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
            "build_model_call_count": 7,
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
        "v2_full_pipeline_retry_count": 0,
        "source_only_retry_count": 0,
        "source_artifact_reuse_rate_pct": None,
        "model_call_gate_population": "completed_v2_production_builds",
        "model_call_gate_sample_size": 1,
        "production_build_versions_observed": 2,
        "median_total_model_calls_per_completed_brief": 7.0,
        "median_build_duration_s": 60.0,
        "p95_build_duration_s": 80.0,
        "max_admin_payload_bytes": 12_345,
        "max_primary_endpoint_bytes": None,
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
    assert summary["max_primary_endpoint_bytes"] is None
    assert summary["source_artifact_reuse_rate_pct"] is None
    assert summary["model_call_gate_sample_size"] == 0
    assert summary["production_build_versions_observed"] == 0
    assert summary["median_total_model_calls_per_completed_brief"] is None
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


def test_retry_evidence_uses_executor_scope_and_sanitizes_legacy_queries():
    evidence = benchmark._strategy_repair_evidence(
        {
            "agentic_executor": {
                "retry_scope": "source_only",
                "retried_sources": ["academic"],
                "reused_sources": ["web_search"],
                "reused_artifact_counts": {
                    "fetch": 3,
                    "enrichment": 3,
                    "audit": 3,
                },
                "stop_reason": "target_reached",
                "measured_gain": 3,
                "final_included_gain": 2,
            },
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

    assert evidence[0]["retry_scope"] == "source_only"
    assert evidence[0]["source_artifact_reuse_observed"] is True
    assert evidence[0]["reused_sources"] == ["web_search"]
    assert evidence[1]["retry_scope"] == "full_pipeline"
    assert evidence[1]["source_artifact_reuse_observed"] is False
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
