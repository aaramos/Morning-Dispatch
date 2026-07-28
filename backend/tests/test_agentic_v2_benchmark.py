"""Tests for Agentic 0.2 benchmark baseline runner."""

from __future__ import annotations

import json

import pytest

from backend.app.services.source_retry import plan_source_only_retry
from backend.tests.fixtures.agentic_v2.scenarios import (
    load_benchmark_scenarios,
    load_live_source_scenarios,
)
from scripts import benchmark_agentic_v2 as benchmark
from scripts.benchmark_agentic_v2 import run_benchmark_suite


def _observed_live_build(
    *,
    version: int,
    sample_id: str,
    pair_id: str | None,
    duration_s: float,
    model_calls: int,
    quality_score: float,
    synthetic: bool = False,
    full_pipeline_retries: int = 0,
    required_source_recovery: bool = False,
    required_source_recovery_succeeded: bool = False,
) -> dict:
    build = {
        "research_version": version,
        "scenario_id": "live_ai_agents",
        "sample_id": sample_id,
        "pair_id": pair_id,
        "qualification_profile": "production",
        "required_source_recovery": required_source_recovery,
        "required_source_recovery_succeeded": (required_source_recovery_succeeded),
        "synthetic": synthetic,
        "evidence_kind": ("deterministic-offline" if synthetic else "live-production"),
        "git_revision": "a" * 40,
        "git_dirty": False,
        "status": "success",
        "production_orchestration": True,
        "orchestration": "backend.app.services.explore._run_exploration",
        "duration_s": duration_s,
        "qualifying_output": True,
        "qualification_failure_codes": [],
        "full_pipeline_retries": full_pipeline_retries,
        "source_only_retries": 0,
        "source_artifact_reuse_observed": False,
        "successful_artifact_reuse": False,
        "build_model_call_count": model_calls,
        "included_articles": 3,
        "quality_score": quality_score,
        "max_primary_endpoint_bytes": 10_000,
        "source_coverage": {
            "requested_sources": ["hacker_news", "google_news"],
            "requested_count": 2,
            "completed_count": 2,
            "uncompleted_count": 0,
        },
        "adapters": [
            {
                "source": "hacker_news",
                "status": "completed",
                "reason_code": "productive",
                "candidate_count": 3,
                "lane_priority": "preferred",
            },
            {
                "source": "google_news",
                "status": "completed",
                "reason_code": "productive",
                "candidate_count": 3,
                "lane_priority": "preferred",
            },
        ],
        "constraint_profile_sha256": "b" * 64,
        "query_revisions": [],
        "source_retry_evidence": {
            "retry_scope": "none",
            "retried_sources": [],
            "reused_sources": [],
        },
    }
    if required_source_recovery:
        fingerprint = "c" * 64
        build.update(
            {
                "scenario_id": "live_hn_recovery_drill",
                "source_only_retries": 1,
                "required_source_min_items": {"hacker_news": 2},
                "source_artifact_reuse_observed": True,
                "successful_artifact_reuse": True,
                "query_revisions": [{"retry_scope": "source_only"}],
                "source_retry_evidence": {
                    "retry_scope": "source_only",
                    "retried_sources": ["hacker_news"],
                    "reused_sources": ["google_news"],
                    "attempt_two_source_scope": {
                        "enabled_sources": ["hacker_news"],
                        "excluded_reused_sources": ["google_news"],
                        "disjoint_from_reused_sources": True,
                    },
                    "measured_gain": 3,
                    "final_included_gain": 1,
                    "effective_source_floors": {
                        "google_news": 1,
                        "hacker_news": 2,
                    },
                    "initial_included_by_source": {
                        "google_news": 1,
                        "hacker_news": 1,
                    },
                    "final_included_by_source": {
                        "google_news": 1,
                        "hacker_news": 2,
                    },
                    "initial_floor_deficits": {
                        "google_news": 0,
                        "hacker_news": 1,
                    },
                    "final_floor_deficits": {
                        "google_news": 0,
                        "hacker_news": 0,
                    },
                    "net_included_gain_by_source": {
                        "google_news": 0,
                        "hacker_news": 1,
                    },
                    "recovered_sources": ["hacker_news"],
                    "required_floors_satisfied": True,
                    "stop_reason": "retry_completed",
                    "reused_artifacts": {
                        stage: [
                            {
                                "source": "google_news",
                                "artifact_count": 3,
                                "before_sha256": fingerprint,
                                "after_sha256": fingerprint,
                                "byte_for_byte": True,
                            }
                        ]
                        for stage in ("discovery", "fetch", "enrichment", "audit")
                    },
                },
            }
        )
        build["adapters"][0]["lane_priority"] = "required"
    return build


def test_load_benchmark_scenarios():
    scenarios = load_benchmark_scenarios()
    assert len(scenarios) == 10
    ids = {s.id for s in scenarios}
    assert "scenario_01_clear_current_events" in ids
    assert "scenario_02_ambiguous_request" in ids
    assert "scenario_10_model_outage" in ids


def test_live_source_production_matrix_has_20_v2_builds_and_only_3_v1_pairs():
    scenarios = load_live_source_scenarios()
    v2_count, pair_count = benchmark._resolve_live_source_counts(
        qualification_profile="production",
        v2_build_count=None,
        paired_build_count=None,
    )

    matrix = benchmark._live_source_build_matrix(
        scenarios,
        v2_build_count=v2_count,
        paired_build_count=pair_count,
    )

    assert v2_count == 20
    assert pair_count == 3
    assert benchmark.DEFAULT_PUBLIC_LIVE_SOURCES == ("google_news", "hacker_news")
    assert all(
        scenario.target_items == 3
        for scenario in scenarios
        if not scenario.required_source_recovery
    )
    assert all(
        scenario.required_source_min_items == {}
        for scenario in scenarios
        if not scenario.required_source_recovery
    )
    assert all(scenario.candidate_limit == 8 for scenario in scenarios)
    assert {
        scenario.hacker_news_query
        for scenario in scenarios
        if not scenario.required_source_recovery
    } == {
        "AI agents",
        "small language models",
        "RAG evaluation",
        "coding agents",
        "LLM inference",
        "multimodal models",
        "AI safety",
        "robotics AI",
        "AI chips",
        "cybersecurity agents",
    }
    assert len([item for item in matrix if item.research_version == 2]) == 20
    assert len([item for item in matrix if item.research_version == 1]) == 3
    recovery_drills = [
        item
        for item in matrix
        if item.research_version == 2 and item.scenario.required_source_recovery
    ]
    assert len(recovery_drills) == 1
    assert len(recovery_drills[0].scenario.hacker_news_query.split()) == 6
    assert recovery_drills[0].scenario.statement == (
        "Current open-source AI agent framework releases and evaluations"
    )
    assert recovery_drills[0].scenario.target_items == 3
    assert recovery_drills[0].scenario.required_source_min_items == {
        "hacker_news": 2
    }
    paired = {item.pair_id for item in matrix if item.pair_id is not None}
    assert len(paired) == 3
    for pair_id in paired:
        pair = [item for item in matrix if item.pair_id == pair_id]
        assert {item.research_version for item in pair} == {1, 2}
        assert len({item.scenario.id for item in pair}) == 1
        assert len({item.sample_id for item in pair}) == 1


def test_live_source_smoke_profile_is_bounded():
    assert benchmark._resolve_live_source_counts(
        qualification_profile="smoke",
        v2_build_count=None,
        paired_build_count=None,
    ) == (2, 1)

    with pytest.raises(ValueError, match="smoke runs require"):
        benchmark._resolve_live_source_counts(
            qualification_profile="smoke",
            v2_build_count=4,
            paired_build_count=1,
        )
    with pytest.raises(ValueError, match="at least 20 V2"):
        benchmark._resolve_live_source_counts(
            qualification_profile="production",
            v2_build_count=19,
            paired_build_count=3,
        )


def test_recovery_drill_floor_makes_one_hn_item_retry_eligible():
    plan = plan_source_only_retry(
        lane_priorities={
            "google_news": "preferred",
            "hacker_news": "required",
        },
        source_statuses={
            "google_news": ("completed", 8),
            "hacker_news": ("completed", 1),
        },
        source_floors={"google_news": 0, "hacker_news": 2},
        total_target_met=True,
    )

    assert plan.retry_sources == ("hacker_news",)
    assert plan.retry_eligibility == (
        {
            "source": "hacker_news",
            "lane_priority": "required",
            "required_floor": 2,
            "measured_count": 1,
            "status": "completed",
            "trigger": "required_floor_unsatisfied",
            "eligible": True,
            "reason_code": "required_floor_unsatisfied",
        },
    )


def _valid_required_recovery_build() -> dict:
    return _observed_live_build(
        version=2,
        sample_id="recovery-sample",
        pair_id=None,
        duration_s=20.0,
        model_calls=2,
        quality_score=0.8,
        required_source_recovery=True,
        required_source_recovery_succeeded=True,
    )


def _invalidate_recovery_condition(build: dict, condition: str) -> None:
    retry = build["source_retry_evidence"]
    artifact = retry["reused_artifacts"]["discovery"][0]
    mutations = {
        "scenario": lambda: build.update(scenario_id="other"),
        "constraint_hash": lambda: build.update(constraint_profile_sha256="bad"),
        "hn_required": lambda: build["adapters"][0].update(
            lane_priority="preferred"
        ),
        "hn_status": lambda: build["adapters"][0].update(status="failed"),
        "hn_reason": lambda: build["adapters"][0].update(reason_code="zero_yield"),
        "hn_candidates": lambda: build["adapters"][0].update(candidate_count=0),
        "retry_scope": lambda: retry.update(retry_scope="none"),
        "retried_hn": lambda: retry.update(retried_sources=["google_news"]),
        "retried_unique": lambda: retry.update(
            retried_sources=["hacker_news", "hacker_news"]
        ),
        "reused_nonempty": lambda: retry.update(reused_sources=[]),
        "reused_unique": lambda: retry.update(
            reused_sources=["google_news", "google_news"]
        ),
        "reuse_disjoint": lambda: retry.update(
            reused_sources=["google_news", "hacker_news"]
        ),
        "attempt_enabled": lambda: retry["attempt_two_source_scope"].update(
            enabled_sources=["google_news"]
        ),
        "attempt_excluded": lambda: retry["attempt_two_source_scope"].update(
            excluded_reused_sources=["hacker_news"]
        ),
        "attempt_disjoint": lambda: retry["attempt_two_source_scope"].update(
            disjoint_from_reused_sources=False
        ),
        "proof_source": lambda: artifact.update(source="hacker_news"),
        "proof_before": lambda: artifact.update(before_sha256="bad"),
        "proof_equal": lambda: artifact.update(after_sha256="d" * 64),
        "proof_byte": lambda: artifact.update(byte_for_byte=False),
        "proof_count": lambda: artifact.update(artifact_count=0),
        "proof_stage": lambda: retry["reused_artifacts"].pop("audit"),
        "requested_floor": lambda: build["required_source_min_items"].update(
            hacker_news=1
        ),
        "effective_floor": lambda: retry["effective_source_floors"].update(
            hacker_news=1
        ),
        "floor_bool": lambda: retry["effective_source_floors"].update(
            hacker_news=True
        ),
        "initial_count": lambda: retry["initial_included_by_source"].update(
            hacker_news=2
        ),
        "initial_deficit": lambda: retry["initial_floor_deficits"].update(
            hacker_news=0
        ),
        "final_count": lambda: retry["final_included_by_source"].update(
            hacker_news=1
        ),
        "final_deficit": lambda: retry["final_floor_deficits"].update(
            hacker_news=1
        ),
        "net_gain": lambda: retry["net_included_gain_by_source"].update(
            hacker_news=2
        ),
        "net_gain_bool": lambda: retry["net_included_gain_by_source"].update(
            hacker_news=True
        ),
        "recovered_sources": lambda: retry.update(recovered_sources=[]),
        "floors_satisfied": lambda: retry.update(
            required_floors_satisfied=False
        ),
        "aggregate_gain": lambda: retry.update(final_included_gain=2),
        "measured_gain": lambda: retry.update(measured_gain=0),
        "measured_gain_type": lambda: retry.update(measured_gain=True),
        "final_gain": lambda: retry.update(final_included_gain=0),
        "final_gain_type": lambda: retry.update(final_included_gain="2"),
        "stop_reason": lambda: retry.update(stop_reason="no_measured_gain"),
        "source_retry_scalar": lambda: build.update(source_only_retries=0),
        "full_retry_scalar": lambda: build.update(full_pipeline_retries=1),
        "full_retry_record": lambda: build["query_revisions"].append(
            {"retry_scope": "full_pipeline"}
        ),
    }
    mutations[condition]()


def test_required_recovery_derives_from_strict_raw_evidence():
    build = _valid_required_recovery_build()

    assert benchmark._derive_required_source_recovery_success(
        build,
        ["hacker_news", "google_news"],
    )


@pytest.mark.parametrize(
    "condition",
    [
        "scenario",
        "constraint_hash",
        "hn_required",
        "hn_status",
        "hn_reason",
        "hn_candidates",
        "retry_scope",
        "retried_hn",
        "retried_unique",
        "reused_nonempty",
        "reused_unique",
        "reuse_disjoint",
        "attempt_enabled",
        "attempt_excluded",
        "attempt_disjoint",
        "proof_source",
        "proof_before",
        "proof_equal",
        "proof_byte",
        "proof_count",
        "proof_stage",
        "requested_floor",
        "effective_floor",
        "floor_bool",
        "initial_count",
        "initial_deficit",
        "final_count",
        "final_deficit",
        "net_gain",
        "net_gain_bool",
        "recovered_sources",
        "floors_satisfied",
        "aggregate_gain",
        "measured_gain",
        "measured_gain_type",
        "final_gain",
        "final_gain_type",
        "stop_reason",
        "source_retry_scalar",
        "full_retry_scalar",
        "full_retry_record",
    ],
)
def test_required_recovery_rejects_each_invalid_condition(condition):
    build = _valid_required_recovery_build()
    _invalidate_recovery_condition(build, condition)

    assert not benchmark._derive_required_source_recovery_success(
        build,
        ["hacker_news", "google_news"],
    )


def test_required_recovery_allows_additional_retry_with_third_reused_lane():
    build = _valid_required_recovery_build()
    build["source_coverage"]["requested_sources"].append("academic")
    build["adapters"].append(
        {
            "source": "academic",
            "status": "completed",
            "reason_code": "productive",
            "candidate_count": 2,
            "lane_priority": "preferred",
        }
    )
    build["source_retry_evidence"]["retried_sources"].append("academic")
    build["source_retry_evidence"]["attempt_two_source_scope"][
        "enabled_sources"
    ].append("academic")
    build["source_retry_evidence"]["initial_included_by_source"]["academic"] = 0
    build["source_retry_evidence"]["final_included_by_source"]["academic"] = 0
    build["source_retry_evidence"]["net_included_gain_by_source"]["academic"] = 0

    assert benchmark._derive_required_source_recovery_success(
        build,
        ["hacker_news", "google_news", "academic"],
    )


def test_run_offline_benchmark():
    report = run_benchmark_suite("offline")

    assert report["benchmark_version"] == "0.6.0"
    assert report["mode"] == "offline"
    assert report["summary"]["total_scenarios"] == 10
    assert report["summary"]["failed_scenarios"] == 0
    assert report["summary"]["zero_question_clear_request_rate_pct"] >= 70.0
    assert report["summary"]["hard_constraint_preservation_pct"] == 100.0
    assert report["summary"]["v2_full_pipeline_retry_count"] == 0
    assert report["summary"]["source_only_retry_count"] >= 1
    assert report["summary"]["source_artifact_reuse_rate_pct"] == 100.0
    assert report["summary"]["max_primary_endpoint_bytes"] < 150 * 1024
    assert (
        report["summary"]["cross_matrix_passed"]
        == report["summary"]["cross_matrix_total"]
    )
    assert len(report["scenarios"]) == 10
    assert report["provenance"]["synthetic"] is True
    assert (
        report["provenance"]["execution_kind"]
        == "deterministic-production-orchestration"
    )
    assert all(item["scenario_passed"] for item in report["scenarios"])
    assert all(item["passed"] for item in report["cross_matrix"].values())
    measured_builds = [
        item for item in report["scenarios"] if item.get("status") == "success"
    ]
    for item in measured_builds:
        assert len(item["statement_sha256"]) == 64
        assert item["target_items"] >= 1
        assert item["candidate_limit"] >= 1
        assert item["lookback_hours"] >= 1
        assert len(item["constraint_profile_sha256"]) == 64
        assert all(
            adapter["terminal_status"]
            and adapter["reason_code"]
            in {
                "productive",
                "zero_yield",
                "bounded_exhaustion",
                "timeout",
                "source_error",
            }
            and adapter["lane_priority"] in {"required", "preferred", "optional"}
            for adapter in item["adapters"]
        )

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
        by_id["scenario_08_foreign_media"]["per_agent_model_calls"]["translation"] >= 1
    )
    assert by_id["scenario_10_model_outage"]["status"] == "blocked"
    assert by_id["scenario_10_model_outage"]["production_orchestration"] is False
    for scenario in load_benchmark_scenarios():
        if scenario.mock_model_behavior == "outage":
            continue
        observed_sources = {item["source"] for item in by_id[scenario.id]["adapters"]}
        assert set(scenario.source_names).issubset(observed_sources)


def test_live_source_summary_is_derived_from_observed_builds():
    builds = [
        _observed_live_build(
            version=1,
            sample_id="live-ai-sample-01",
            pair_id="live-pair-001",
            duration_s=40.0,
            model_calls=4,
            quality_score=0.72,
            full_pipeline_retries=1,
        ),
        _observed_live_build(
            version=2,
            sample_id="live-ai-sample-01",
            pair_id="live-pair-001",
            duration_s=80.0,
            model_calls=7,
            quality_score=0.81,
        ),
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

    assert summary["qualification_profile"] == "production"
    assert summary["qualification_eligible"] is False
    assert summary["live_production_evidence"] is True
    assert summary["v2_builds_requested"] == 1
    assert summary["v2_builds_completed"] == 1
    assert summary["paired_builds_requested"] == 1
    assert summary["paired_builds_completed"] == 1
    assert summary["builds_requested"] == 2
    assert summary["builds_completed"] == 2
    assert summary["adapters_requested"] == 2
    assert summary["adapters_succeeded"] == 2
    assert summary["source_completion_rate_pct"] == 100.0
    assert summary["full_pipeline_retry_rate_pct"] == 0.0
    assert summary["v2_full_pipeline_retry_count"] == 0
    assert summary["model_call_gate_sample_size"] == 1
    assert summary["median_total_model_calls_per_completed_brief"] == 7.0
    assert summary["median_build_duration_s"] == 80.0
    assert summary["p95_build_duration_s"] == 80.0
    assert summary["max_admin_payload_bytes"] == 12_345
    assert summary["max_primary_endpoint_bytes"] == 10_000
    assert summary["v1_quality_score"] == 0.72
    assert summary["v2_quality_score"] == 0.81


def test_synthetic_build_cannot_qualify_as_live_source_evidence():
    builds = []
    for index in range(20):
        pair_id = f"live-pair-{index + 1:03d}" if index < 3 else None
        sample_id = f"live-sample-{index + 1:03d}"
        if pair_id:
            builds.append(
                _observed_live_build(
                    version=1,
                    sample_id=sample_id,
                    pair_id=pair_id,
                    duration_s=90.0,
                    model_calls=10,
                    quality_score=0.75,
                )
            )
        builds.append(
            _observed_live_build(
                version=2,
                sample_id=sample_id,
                pair_id=pair_id,
                duration_s=80.0,
                model_calls=8,
                quality_score=0.8,
                synthetic=index == 19,
                required_source_recovery=index == 10,
                required_source_recovery_succeeded=index == 10,
            )
        )

    summary = benchmark.summarize_live_source_evidence(
        builds,
        {"status": "success", "bytes": 12_345},
        adapters_requested=2,
    )

    assert summary["v2_builds_completed"] == 20
    assert summary["paired_builds_completed"] == 3
    assert summary["live_production_evidence"] is False
    assert summary["qualification_eligible"] is False

    builds[-1]["synthetic"] = False
    builds[-1]["evidence_kind"] = "live-production"
    qualified = benchmark.summarize_live_source_evidence(
        builds,
        {"status": "success", "bytes": 12_345},
        adapters_requested=2,
    )
    assert qualified["live_production_evidence"] is True
    assert qualified["qualification_eligible"] is True

    builds[-1]["qualifying_output"] = False
    builds[-1]["qualification_failure_codes"] = ["zero_included_articles"]
    builds[-1]["included_articles"] = 0
    zero_work = benchmark.summarize_live_source_evidence(
        builds,
        {"status": "success", "bytes": 12_345},
        adapters_requested=2,
    )
    assert zero_work["v2_builds_status_completed"] == 20
    assert zero_work["v2_builds_completed"] == 19
    assert zero_work["v2_zero_work_builds"] == 1
    assert zero_work["qualification_eligible"] is False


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


def test_failure_and_source_evidence_are_structured_and_safe():
    stage, code = benchmark._safe_failure_location(
        RuntimeError("sk-proj-super-secret"),
        {
            "agentic_blocker": {
                "stage": "source_audit",
                "code": "model_timeout",
            }
        },
    )
    coverage = benchmark._source_coverage(
        ["hacker_news", "academic", "google_news"],
        [
            {"source": "hacker_news", "status": "completed"},
            {"source": "academic", "status": "partial"},
        ],
    )

    assert (stage, code) == ("source_audit", "model_timeout")
    assert coverage["completed_sources"] == ["hacker_news"]
    assert coverage["partial_sources"] == ["academic"]
    assert coverage["missing_sources"] == ["google_news"]
    assert coverage["uncompleted_count"] == 2
    assert coverage["completion_rate_pct"] == 33.333
    assert "secret" not in json.dumps({"stage": stage, "code": code})
    assert benchmark._adapter_terminal_evidence(
        source="hacker_news",
        status="partial",
        candidate_count=0,
        elapsed_ms=12,
        observed_reason_code="query_budget_exhausted",
        lane_priority="required",
    ) == {
        "source": "hacker_news",
        "status": "partial",
        "terminal_status": "partial",
        "reason_code": "bounded_exhaustion",
        "observed_reason_code": "query_budget_exhausted",
        "lane_priority": "required",
        "candidate_count": 0,
        "elapsed_ms": 12,
    }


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
            ],
        }
    )

    assert evidence[0]["retry_scope"] == "source_only"
    assert evidence[0]["source_artifact_reuse_observed"] is True
    assert evidence[0]["reused_sources"] == ["web_search"]
    assert evidence[1]["retry_scope"] == "full_pipeline"
    assert evidence[1]["source_artifact_reuse_observed"] is False
    assert "sensitive" not in json.dumps(evidence)


def test_source_retry_sanitizer_preserves_floor_and_stage_evidence():
    build = _valid_required_recovery_build()
    executor = build["source_retry_evidence"]

    evidence = benchmark._source_retry_evidence(
        {"agentic_executor": executor}
    )

    for field in (
        "effective_source_floors",
        "initial_included_by_source",
        "final_included_by_source",
        "initial_floor_deficits",
        "final_floor_deficits",
        "net_included_gain_by_source",
        "recovered_sources",
    ):
        assert evidence[field] == executor[field]
    assert set(evidence["reused_artifacts"]) == {
        "discovery",
        "fetch",
        "enrichment",
        "audit",
    }
    executor["net_included_gain_by_source"]["hacker_news"] = True
    malformed = benchmark._source_retry_evidence(
        {"agentic_executor": executor}
    )
    assert malformed["net_included_gain_by_source"]["hacker_news"] is True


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
