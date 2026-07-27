"""Unit tests for release gate verification logic."""

from __future__ import annotations

from scripts.release_gate_v2 import check_release_gates


def test_release_gates_passing_metrics():
    reports = {
        "offline": {"summary": {
            "canned_calls": 0,
            "silent_fallbacks": 0,
            "repeated_purposes": 0,
            "hard_constraint_preservation_pct": 100.0,
            "max_sse_event_bytes": 9000,
            "median_build_duration_s": 0.1,
        }},
        "live-inference": {"summary": {
            "zero_question_clear_request_rate_pct": 80.0,
            "median_model_calls": 2,
            "successful_model_actions": 5,
        }},
        "live-sources": {"summary": {
            "full_pipeline_retry_rate_pct": 2.0,
            "median_build_duration_s": 45.0,
            "p95_build_duration_s": 120.0,
            "max_admin_payload_bytes": 100_000,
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
            "canned_calls": 1,
            "silent_fallbacks": 0,
            "repeated_purposes": 0,
            "hard_constraint_preservation_pct": 100.0,
            "max_sse_event_bytes": 9000,
            "median_build_duration_s": 0.1,
        }},
        "live-inference": {"summary": {
            "zero_question_clear_request_rate_pct": 50.0,
            "median_model_calls": 2,
            "successful_model_actions": 5,
        }},
        "live-sources": {"summary": {
            "full_pipeline_retry_rate_pct": 15.0,
            "median_build_duration_s": 300.0,
            "p95_build_duration_s": 500.0,
            "max_admin_payload_bytes": 100_000,
            "v1_quality_score": 0.8,
            "v2_quality_score": 0.82,
            "adapters_succeeded": 2,
        }},
    }

    passed, failures = check_release_gates(reports)
    assert passed is False
    assert len(failures) == 4
