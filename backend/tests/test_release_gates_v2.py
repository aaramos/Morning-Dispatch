"""Unit tests for release gate verification logic."""

from __future__ import annotations

from scripts.release_gate_v2 import check_release_gates


def test_release_gates_passing_metrics():
    results = {
        "zero_question_rate": 0.80,
        "canned_calls": 0,
        "silent_fallbacks": 0,
        "constraint_preservation": 1.0,
        "retry_rate": 0.02,
        "median_duration_s": 45.0,
    }

    passed, failures = check_release_gates(results)
    assert passed is True
    assert len(failures) == 0


def test_release_gates_failing_metrics():
    results = {
        "zero_question_rate": 0.50,  # Fails <70%
        "canned_calls": 1,          # Fails >0
        "silent_fallbacks": 0,
        "constraint_preservation": 1.0,
        "retry_rate": 0.15,         # Fails >=10%
        "median_duration_s": 300.0,  # Fails >240s
    }

    passed, failures = check_release_gates(results)
    assert passed is False
    assert len(failures) == 4
