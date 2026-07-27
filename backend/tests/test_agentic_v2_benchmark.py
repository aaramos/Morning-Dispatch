"""Tests for Agentic 0.2 benchmark baseline runner."""

from __future__ import annotations

from backend.tests.fixtures.agentic_v2.scenarios import load_benchmark_scenarios
from scripts.benchmark_agentic_v2 import run_offline_benchmark, run_live_inference_benchmark, run_live_sources_benchmark


def test_load_benchmark_scenarios():
    scenarios = load_benchmark_scenarios()
    assert len(scenarios) == 10
    ids = {s.id for s in scenarios}
    assert "scenario_01_clear_current_events" in ids
    assert "scenario_02_ambiguous_request" in ids
    assert "scenario_10_model_outage" in ids


def test_run_offline_benchmark():
    scenarios = load_benchmark_scenarios()
    report = run_offline_benchmark(scenarios)

    assert report["benchmark_version"] == "0.2.0"
    assert report["mode"] == "offline"
    assert report["summary"]["total_scenarios"] == 10
    assert report["summary"]["zero_question_clear_request_rate_pct"] >= 70.0
    assert report["summary"]["hard_constraint_preservation_pct"] == 100.0
    assert len(report["scenarios"]) == 10


def test_opt_in_live_inference_benchmark():
    scenarios = load_benchmark_scenarios()
    report = run_live_inference_benchmark(scenarios)
    assert report["mode"] == "live-inference"


def test_opt_in_live_sources_benchmark():
    scenarios = load_benchmark_scenarios()
    report = run_live_sources_benchmark(scenarios)
    assert report["mode"] == "live-sources"
