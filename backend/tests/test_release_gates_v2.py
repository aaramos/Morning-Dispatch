"""Unit tests for release gate verification logic."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from scripts import release_gate_v2 as release_gate
from scripts.benchmark_agentic_v2 import REPORT_VERSION, summarize_live_source_evidence
from scripts.release_gate_v2 import check_release_gates


def _provenance(
    *,
    mode: str,
    execution_kind: str,
    synthetic: bool,
    completed_at: datetime,
) -> dict:
    return {
        "mode": mode,
        "synthetic": synthetic,
        "execution_kind": execution_kind,
        "started_at": (completed_at - timedelta(minutes=1)).isoformat(),
        "completed_at": completed_at.isoformat(),
        "git_revision": "revision-under-test",
        "git_dirty": False,
        "host_execution": "local",
        "run_id": f"run-{mode}",
    }


def _cutover_reports(completed_at: datetime) -> dict[str, dict]:
    offline = {
        "benchmark_version": REPORT_VERSION,
        "mode": "offline",
        "summary": {
            "failed_scenarios": 0,
            "canned_calls": 0,
            "silent_fallbacks": 0,
            "repeated_purposes": 0,
            "hard_constraint_preservation_pct": 100.0,
            "max_sse_event_bytes": 9000,
            "median_build_duration_s": 0.1,
            "v2_full_pipeline_retry_count": 0,
            "source_only_retry_count": 1,
            "source_artifact_reuse_rate_pct": 100.0,
            "max_primary_endpoint_bytes": 12_000,
        },
        "cross_matrix": {
            "production_orchestration": {"passed": True},
        },
        "provenance": _provenance(
            mode="offline",
            execution_kind="deterministic-production-orchestration",
            synthetic=True,
            completed_at=completed_at,
        ),
    }
    inference_scenario = {
        "id": "clear-request",
        "expected_clear": True,
        "action_kind": "start_build",
        "questions_asked": 0,
        "valid": True,
        "model_calls": 1,
        "repairs": 0,
        "duplicate_replans": 0,
        "prompt_tokens": 100,
        "completion_tokens": 25,
        "model_total_ms": 400,
        "wall_clock_s": 0.5,
    }
    inference = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-inference",
        "summary": {
            "total_scenarios": 1,
            "successful_model_actions": 1,
            "total_model_calls": 1,
            "zero_question_clear_request_rate_pct": 100.0,
            "repeated_purposes": 0,
            "median_model_calls": 1,
            "median_inference_duration_s": 0.5,
            "p95_inference_duration_s": 0.5,
            "total_prompt_tokens": 100,
            "total_completion_tokens": 25,
            "total_model_ms": 400,
            "repair_rate_pct": 0.0,
        },
        "scenarios": [inference_scenario],
        "provenance": _provenance(
            mode="live-inference",
            execution_kind="live-model-planner",
            synthetic=False,
            completed_at=completed_at,
        ),
    }
    builds = [
        {
            "research_version": 1,
            "status": "success",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": 40.0,
            "full_pipeline_retries": 0,
            "source_only_retries": 0,
            "source_artifact_reuse_observed": False,
            "included_articles": 6,
            "unresolved_articles": 0,
            "dropped_articles": 1,
            "quality_score": 0.8,
            "build_model_call_count": 1,
            "model_usage": [
                {
                    "model": "benchmark-v1",
                    "mode": "editorial",
                    "call_count": 1,
                    "success_count": 1,
                    "failure_count": 0,
                }
            ],
            "canonical_exploration": True,
            "stage_seconds": {"discovery": 1.0, "editorial": 2.0},
            "query_lineage": [],
            "endpoint_payloads": [
                {
                    "endpoint": "/api/explore/explorations/v1",
                    "status": "success",
                    "bytes": 20_000,
                }
            ],
            "max_primary_endpoint_bytes": 20_000,
            "adapters": [
                {
                    "source": "hacker_news",
                    "status": "completed",
                    "candidate_count": 8,
                    "elapsed_ms": 300,
                }
            ],
        },
        {
            "research_version": 2,
            "status": "success",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": 50.0,
            "full_pipeline_retries": 0,
            "source_only_retries": 0,
            "source_artifact_reuse_observed": False,
            "included_articles": 6,
            "unresolved_articles": 0,
            "dropped_articles": 0,
            "quality_score": 0.85,
            "build_model_call_count": 1,
            "model_usage": [
                {
                    "model": "benchmark-v2",
                    "mode": "editorial",
                    "call_count": 1,
                    "success_count": 1,
                    "failure_count": 0,
                }
            ],
            "canonical_exploration": True,
            "stage_seconds": {"discovery": 1.0, "editorial": 2.0},
            "query_lineage": [],
            "endpoint_payloads": [
                {
                    "endpoint": "/api/explore/explorations/v2",
                    "status": "success",
                    "bytes": 24_000,
                }
            ],
            "max_primary_endpoint_bytes": 24_000,
            "adapters": [
                {
                    "source": "hacker_news",
                    "status": "completed",
                    "candidate_count": 9,
                    "elapsed_ms": 250,
                }
            ],
        },
    ]
    admin = {
        "endpoint": "/api/admin/status",
        "status": "success",
        "bytes": 100_000,
        "duration_s": 0.1,
    }
    sources = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-sources",
        "summary": summarize_live_source_evidence(
            builds,
            admin,
            adapters_requested=1,
        ),
        "builds": builds,
        "admin_payload": admin,
        "provenance": _provenance(
            mode="live-sources",
            execution_kind="live-sources-production-build",
            synthetic=False,
            completed_at=completed_at,
        ),
    }
    return {
        "offline": offline,
        "live-inference": inference,
        "live-sources": sources,
    }


def _write_reports(directory, reports: dict[str, dict]) -> None:
    for mode, payload in reports.items():
        path = directory / release_gate.REPORT_FILENAMES[mode]
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_release_gates_passing_metrics():
    reports = {
        "offline": {"summary": {
            "failed_scenarios": 0,
            "canned_calls": 0,
            "silent_fallbacks": 0,
            "repeated_purposes": 0,
            "hard_constraint_preservation_pct": 100.0,
            "max_sse_event_bytes": 9000,
            "median_build_duration_s": 0.1,
            "v2_full_pipeline_retry_count": 0,
            "source_only_retry_count": 1,
            "source_artifact_reuse_rate_pct": 100.0,
            "max_primary_endpoint_bytes": 12_000,
        }, "cross_matrix": {"all": {"passed": True}}},
        "live-inference": {"summary": {
            "zero_question_clear_request_rate_pct": 80.0,
            "median_model_calls": 2,
            "successful_model_actions": 5,
            "total_model_calls": 10,
        }},
        "live-sources": {"summary": {
            "full_pipeline_retry_rate_pct": 2.0,
            "v2_full_pipeline_retry_count": 0,
            "source_only_retry_count": 0,
            "source_artifact_reuse_rate_pct": None,
            "model_call_gate_population": "completed_v2_production_builds",
            "model_call_gate_sample_size": 1,
            "production_build_versions_observed": 2,
            "median_total_model_calls_per_completed_brief": 12.0,
            "median_build_duration_s": 45.0,
            "p95_build_duration_s": 120.0,
            "max_admin_payload_bytes": 100_000,
            "max_primary_endpoint_bytes": 120_000,
            "v1_quality_score": 0.8,
            "v2_quality_score": 0.82,
            "adapters_succeeded": 2,
        }},
    }

    passed, failures = check_release_gates(reports)
    assert passed is True
    assert len(failures) == 0


def test_release_gates_failing_metrics():
    reports = {
        "offline": {"summary": {
            "failed_scenarios": 0,
            "canned_calls": 1,
            "silent_fallbacks": 0,
            "repeated_purposes": 0,
            "hard_constraint_preservation_pct": 100.0,
            "max_sse_event_bytes": 9000,
            "median_build_duration_s": 0.1,
            "v2_full_pipeline_retry_count": 0,
            "source_only_retry_count": 1,
            "source_artifact_reuse_rate_pct": 100.0,
            "max_primary_endpoint_bytes": 12_000,
        }, "cross_matrix": {"all": {"passed": True}}},
        "live-inference": {"summary": {
            "zero_question_clear_request_rate_pct": 50.0,
            "median_model_calls": 2,
            "successful_model_actions": 5,
            "total_model_calls": 10,
        }},
        "live-sources": {"summary": {
            "full_pipeline_retry_rate_pct": 15.0,
            "v2_full_pipeline_retry_count": 0,
            "source_only_retry_count": 0,
            "source_artifact_reuse_rate_pct": None,
            "model_call_gate_population": "completed_v2_production_builds",
            "model_call_gate_sample_size": 1,
            "production_build_versions_observed": 2,
            "median_total_model_calls_per_completed_brief": 12.0,
            "median_build_duration_s": 300.0,
            "p95_build_duration_s": 500.0,
            "max_admin_payload_bytes": 100_000,
            "max_primary_endpoint_bytes": 120_000,
            "v1_quality_score": 0.8,
            "v2_quality_score": 0.82,
            "adapters_succeeded": 2,
        }},
    }

    passed, failures = check_release_gates(reports)
    assert passed is False
    assert len(failures) == 4


def test_gate7_rejects_high_total_calls_from_completed_v2_build():
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    reports = _cutover_reports(now)
    sources = reports["live-sources"]
    v2 = sources["builds"][1]
    v2["build_model_call_count"] = 99
    v2["model_usage"][0].update(
        {
            "call_count": 99,
            "success_count": 99,
            "failure_count": 0,
        }
    )
    sources["summary"] = summarize_live_source_evidence(
        sources["builds"],
        sources["admin_payload"],
        adapters_requested=1,
    )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert sources["summary"]["median_total_model_calls_per_completed_brief"] == 99
    assert any(
        "Gate 7: median total model calls per completed V2 production brief"
        in failure
        for failure in failures
    )
    assert not any("live-inference" in failure for failure in failures)


def test_gate7_requires_paired_build_sample():
    reports = {
        "offline": {
            "summary": {
                "failed_scenarios": 0,
                "canned_calls": 0,
                "silent_fallbacks": 0,
                "repeated_purposes": 0,
                "hard_constraint_preservation_pct": 100.0,
                "max_sse_event_bytes": 9000,
                "median_build_duration_s": 0.1,
                "v2_full_pipeline_retry_count": 0,
                "source_only_retry_count": 1,
                "source_artifact_reuse_rate_pct": 100.0,
                "max_primary_endpoint_bytes": 12_000,
            },
            "cross_matrix": {"all": {"passed": True}},
        },
        "live-inference": {
            "summary": {
                "zero_question_clear_request_rate_pct": 100.0,
                "median_model_calls": 1,
                "successful_model_actions": 1,
                "total_model_calls": 1,
            }
        },
        "live-sources": {
            "summary": {
                "full_pipeline_retry_rate_pct": 0.0,
                "v2_full_pipeline_retry_count": 0,
                "source_only_retry_count": 0,
                "source_artifact_reuse_rate_pct": None,
                "model_call_gate_population": "completed_v2_production_builds",
                "model_call_gate_sample_size": 0,
                "production_build_versions_observed": 1,
                "median_total_model_calls_per_completed_brief": 0,
                "median_build_duration_s": 45.0,
                "p95_build_duration_s": 120.0,
                "max_admin_payload_bytes": 100_000,
                "max_primary_endpoint_bytes": 120_000,
                "v1_quality_score": 0.8,
                "v2_quality_score": 0.82,
                "adapters_succeeded": 2,
            }
        },
    }

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("at least one completed V2 production brief" in item for item in failures)
    assert any("paired V1 and V2 builds" in item for item in failures)


def test_load_reports_from_configurable_evidence_dir(monkeypatch, tmp_path):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    reports = _cutover_reports(now)
    _write_reports(tmp_path, reports)
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    loaded = {
        mode: release_gate._load_report(
            mode,
            failures,
            evidence_dir=tmp_path,
            max_age=timedelta(hours=24),
            now=now,
        )
        for mode in release_gate.REPORT_FILENAMES
    }

    assert failures == []
    assert loaded == reports
    passed, gate_failures = check_release_gates(loaded)  # type: ignore[arg-type]
    assert passed is True
    assert gate_failures == []


def test_live_report_rejects_stale_dirty_and_synthetic_provenance(
    monkeypatch,
    tmp_path,
):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    report = _cutover_reports(now - timedelta(days=3))["live-inference"]
    report["provenance"]["git_dirty"] = True
    report["provenance"]["synthetic"] = True
    _write_reports(tmp_path, {"live-inference": report})
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    loaded = release_gate._load_report(
        "live-inference",
        failures,
        evidence_dir=tmp_path,
        max_age=timedelta(hours=24),
        now=now,
    )

    assert loaded is not None
    assert any("evidence is stale" in failure for failure in failures)
    assert any("produced from dirty source" in failure for failure in failures)
    assert any("not verified live evidence" in failure for failure in failures)


def test_live_source_summary_tampering_is_rejected(monkeypatch, tmp_path):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    report = _cutover_reports(now)["live-sources"]
    report["summary"]["median_build_duration_s"] = 1.0
    report["summary"]["full_pipeline_retry_rate_pct"] = 9.0
    report["summary"]["median_total_model_calls_per_completed_brief"] = 99.0
    _write_reports(tmp_path, {"live-sources": report})
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    release_gate._load_report(
        "live-sources",
        failures,
        evidence_dir=tmp_path,
        now=now,
    )

    assert any(
        "median_build_duration_s" in failure
        and "does not match observed production builds" in failure
        for failure in failures
    )
    assert any(
        "full_pipeline_retry_rate_pct" in failure
        and "does not match observed production builds" in failure
        for failure in failures
    )
    assert any(
        "median_total_model_calls_per_completed_brief" in failure
        and "does not match observed production builds" in failure
        for failure in failures
    )


def test_live_source_v2_retry_contract_is_fail_closed(monkeypatch, tmp_path):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    report = _cutover_reports(now)["live-sources"]
    v2 = report["builds"][1]
    v2["full_pipeline_retries"] = 1
    v2["source_only_retries"] = 1
    v2["source_artifact_reuse_observed"] = False
    report["summary"] = summarize_live_source_evidence(
        report["builds"],
        report["admin_payload"],
        adapters_requested=1,
    )
    _write_reports(tmp_path, {"live-sources": report})
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    release_gate._load_report(
        "live-sources",
        failures,
        evidence_dir=tmp_path,
        now=now,
    )

    assert any("V2 build used a full-pipeline retry" in failure for failure in failures)


def test_live_inference_summary_tampering_is_rejected(monkeypatch, tmp_path):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    report = _cutover_reports(now)["live-inference"]
    report["summary"]["successful_model_actions"] = 99
    _write_reports(tmp_path, {"live-inference": report})
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    release_gate._load_report(
        "live-inference",
        failures,
        evidence_dir=tmp_path,
        now=now,
    )

    assert any(
        "successful_model_actions" in failure
        and "does not match measured scenarios" in failure
        for failure in failures
    )


def test_malformed_live_source_evidence_is_rejected(monkeypatch, tmp_path):
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    report = _cutover_reports(now)["live-sources"]
    report["admin_payload"] = {
        "endpoint": "/not-admin",
        "status": "success",
        "bytes": "small",
    }
    report["builds"][1]["production_orchestration"] = False
    _write_reports(tmp_path, {"live-sources": report})
    monkeypatch.setattr(release_gate, "_git_revision", lambda: "revision-under-test")

    failures: list[str] = []
    release_gate._load_report(
        "live-sources",
        failures,
        evidence_dir=tmp_path,
        now=now,
    )

    assert any("Admin payload was not measured" in failure for failure in failures)
    assert any("not production orchestration" in failure for failure in failures)
