"""Unit tests for release gate verification logic."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from scripts import benchmark_agentic_v2 as benchmark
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
        "action_kind": "ask",
        "questions_asked": 1,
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
            "opening_question_rate_pct": 100.0,
            "premature_build_rate_pct": 0.0,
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
            "qualifying_output": True,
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
                    "reason_code": "productive",
                    "lane_priority": "required",
                },
                {
                    "source": "google_news",
                    "status": "completed",
                    "candidate_count": 8,
                    "elapsed_ms": 500,
                    "reason_code": "productive",
                    "lane_priority": "preferred",
                }
            ],
            "query_revisions": [],
        },
        {
            "research_version": 2,
            "status": "success",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "qualifying_output": True,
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
                    "reason_code": "productive",
                    "lane_priority": "required",
                },
                {
                    "source": "google_news",
                    "status": "completed",
                    "candidate_count": 9,
                    "elapsed_ms": 450,
                    "reason_code": "productive",
                    "lane_priority": "preferred",
                }
            ],
            "query_revisions": [],
        },
    ]
    builds[0]["pair_id"] = "pair-0"
    builds[1]["pair_id"] = "pair-0"
    builds[1]["source_only_retries"] = 1
    builds[1]["source_artifact_reuse_observed"] = True
    builds[1]["required_source_recovery"] = True
    builds[1]["required_source_recovery_succeeded"] = True
    builds[1]["required_source_min_items"] = {"hacker_news": 2}
    initial_attempt_id = "hn-initial-attempt"
    retry_attempt_id = "hn-retry-attempt"
    builds[1]["query_lineage"] = [
        {"attempt_id": initial_attempt_id, "source": "hacker_news"},
        {"attempt_id": retry_attempt_id, "source": "hacker_news"},
    ]
    builds[1]["recovery_fault_injection"] = {
        "type": "live_candidate_starvation",
        "scope": "initial_discovery_hacker_news",
        "source": "hacker_news",
        "active": True,
        "candidate_origin": "live_hacker_news_adapter",
        "synthetic_candidates_added": 0,
        "unstable_candidate_count": 0,
        "initial_attempt": {
            "invocation_count": 1,
            "scope_sources": ["google_news", "hacker_news"],
            "adapter_candidate_count": 3,
            "real_candidate_count": 3,
            "candidate_identity_sha256": ["d" * 64, "e" * 64, "f" * 64],
            "query_attempt_id_sha256": [
                hashlib.sha256(initial_attempt_id.encode()).hexdigest()
            ],
            "capped_candidate_count": 1,
            "cap_applied": True,
            "retained_identity_sha256": "d" * 64,
        },
        "retry_release": {
            "invocation_count": 1,
            "scope": "source_only_retry",
            "scope_sources": ["hacker_news"],
            "adapter_candidate_count": 3,
            "real_candidate_count": 3,
            "candidate_identity_sha256": ["1" * 64, "2" * 64, "3" * 64],
            "query_attempt_id_sha256": [
                hashlib.sha256(retry_attempt_id.encode()).hexdigest()
            ],
            "released": True,
            "cap_applied": False,
        },
    }
    fingerprint = "a" * 64
    reused_artifacts = {
        stage: [
            {
                "source": "google_news",
                "artifact_count": 8,
                "before_sha256": fingerprint,
                "after_sha256": fingerprint,
                "byte_for_byte": True,
            }
        ]
        for stage in ("discovery", "fetch", "enrichment", "audit")
    }
    builds[1]["query_revisions"] = [
        {
            "retry_scope": "source_only",
            "retry_attempt": 2,
            "retried_sources": ["hacker_news"],
            "reused_sources": ["google_news"],
            "source_artifact_reuse_observed": True,
            "reused_artifact_counts": {"discovery": 8},
            "reused_artifacts": reused_artifacts,
        }
    ]
    builds[1]["source_retry_evidence"] = {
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
        "reused_artifacts": builds[1]["query_revisions"][0]["reused_artifacts"],
    }
    v1_template = copy.deepcopy(builds[0])
    v2_template = copy.deepcopy(builds[1])
    paired_v1 = []
    for pair_index in range(1, 3):
        build = copy.deepcopy(v1_template)
        build["pair_id"] = f"pair-{pair_index}"
        paired_v1.append(build)
    remaining_v2 = []
    for build_index in range(1, 20):
        build = copy.deepcopy(v2_template)
        build["source_only_retries"] = 0
        build["source_artifact_reuse_observed"] = False
        build["required_source_recovery"] = False
        build["required_source_recovery_succeeded"] = False
        build.pop("recovery_fault_injection", None)
        build["query_revisions"] = []
        build["source_retry_evidence"] = {
            "retry_scope": "none",
            "retried_sources": [],
            "reused_sources": [],
            "attempt_two_source_scope": {},
            "stop_reason": "not_run",
            "reused_artifacts": {},
        }
        if build_index < 3:
            build["pair_id"] = f"pair-{build_index}"
        else:
            build.pop("pair_id", None)
        remaining_v2.append(build)
    builds = [builds[0], builds[1], *paired_v1, *remaining_v2]
    for build_index, build in enumerate(builds):
        pair_id = build.get("pair_id")
        build.update(
            {
                "sample_id": (
                    f"sample-{pair_id}"
                    if isinstance(pair_id, str)
                    else f"sample-{build_index}"
                ),
                "scenario_id": (
                    "live_hn_recovery_drill"
                    if pair_id == "pair-0"
                    else f"scenario-{pair_id}"
                    if isinstance(pair_id, str)
                    else f"scenario-{build_index}"
                ),
                "qualification_profile": "production",
                "synthetic": False,
                "evidence_kind": "live-production",
                "git_dirty": False,
                "git_revision": "revision-under-test",
                "statement_sha256": (
                    f"{build_index:064x}"[-64:]
                    if not isinstance(pair_id, str)
                    else f"{int(pair_id.rsplit('-', 1)[1]):064x}"[-64:]
                ),
                "target_items": 6,
                "candidate_limit": 20,
                "lookback_hours": 8760,
                "constraint_profile_sha256": "b" * 64,
                "source_coverage": {
                    "requested_sources": ["hacker_news", "google_news"],
                    "completed_sources": ["hacker_news", "google_news"],
                    "partial_sources": [],
                    "failed_sources": [],
                    "missing_sources": [],
                    "uncompleted_sources": [],
                    "requested_count": 2,
                    "completed_count": 2,
                    "uncompleted_count": 0,
                },
            }
        )
    admin = {
        "endpoint": "/api/admin/status",
        "status": "success",
        "bytes": 100_000,
        "duration_s": 0.1,
    }
    sources = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-sources",
        "configured_sources": ["hacker_news", "google_news"],
        "summary": summarize_live_source_evidence(
            builds,
            admin,
            adapters_requested=2,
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


def _refresh_live_summary(reports: dict[str, dict]) -> None:
    sources = reports["live-sources"]
    sources["summary"] = summarize_live_source_evidence(
        sources["builds"],
        sources["admin_payload"],
        adapters_requested=len(sources["configured_sources"]),
    )


def test_release_gates_passing_metrics():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))

    passed, failures = check_release_gates(reports)
    assert passed is True
    assert len(failures) == 0


def test_release_gate_rejects_partial_live_source_checkpoint():
    reports = _cutover_reports(
        datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    )
    reports["live-sources"]["partial"] = True
    reports["live-sources"]["summary"]["qualification_eligible"] = False

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "partial checkpoints cannot qualify" in failure
        for failure in failures
    )


def test_release_gates_failing_metrics():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["offline"]["summary"]["canned_calls"] = 1
    reports["live-inference"]["summary"][
        "opening_question_rate_pct"
    ] = 50.0
    reports["live-inference"]["summary"]["premature_build_rate_pct"] = 50.0
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] == 2:
            build["duration_s"] = 300.0
    reports["live-sources"]["builds"][1]["full_pipeline_retries"] = 1

    passed, failures = check_release_gates(reports)
    assert passed is False
    assert any("canned V2 interview references" in item for item in failures)
    assert any("opening-question rate" in item for item in failures)
    assert any("premature opening-turn build rate" in item for item in failures)
    assert any("full-pipeline" in item for item in failures)
    assert any("median build duration" in item for item in failures)


def test_gate7_rejects_high_total_calls_from_completed_v2_build():
    now = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)
    reports = _cutover_reports(now)
    sources = reports["live-sources"]
    for v2 in (
        build for build in sources["builds"] if build["research_version"] == 2
    ):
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
        adapters_requested=2,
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


def test_gate7_requires_twenty_v2_and_three_paired_quality_builds():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    builds = reports["live-sources"]["builds"]
    last_v2 = next(
        build
        for build in reversed(builds)
        if build["research_version"] == 2
    )
    builds.remove(last_v2)
    next(
        build
        for build in builds
        if build.get("pair_id") == "pair-2"
        and build["research_version"] == 1
    ).pop("pair_id")

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("at least 20 completed V2" in item for item in failures)
    assert any("exactly 3 valid paired V1/V2" in item for item in failures)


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
        adapters_requested=2,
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


def test_v1_metrics_cannot_contaminate_v2_production_gates():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] != 1:
            continue
        build["duration_s"] = 9_999.0
        build["full_pipeline_retries"] = 50
        build["build_model_call_count"] = 500
        build["model_usage"][0].update(
            {
                "call_count": 500,
                "success_count": 500,
                "failure_count": 0,
            }
        )

    passed, failures = check_release_gates(reports)

    assert passed is True
    assert failures == []


def test_live_source_pair_metadata_cannot_be_omitted_to_bypass_quality_sample():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    sources = reports["live-sources"]
    for build in sources["builds"]:
        build.pop("pair_id", None)
    sources["summary"] = summarize_live_source_evidence(
        sources["builds"],
        sources["admin_payload"],
        adapters_requested=2,
    )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("exactly 3 canonical pair_id" in item for item in failures)


def test_zero_work_v2_build_cannot_count_as_completed_qualification_evidence():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    sources = reports["live-sources"]
    v2 = next(
        build for build in sources["builds"] if build["research_version"] == 2
    )
    v2["included_articles"] = 0
    v2["build_model_call_count"] = 0
    v2["qualifying_output"] = False
    sources["summary"] = summarize_live_source_evidence(
        sources["builds"],
        sources["admin_payload"],
        adapters_requested=2,
    )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("incomplete V2 production build" in item for item in failures)


def test_hidden_failed_v2_build_cannot_be_masked_by_twenty_successes():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    failed = copy.deepcopy(reports["live-sources"]["builds"][1])
    failed.update(
        {
            "status": "failed",
            "duration_s": 0.01,
            "full_pipeline_retries": 0,
            "source_only_retries": 0,
        }
    )
    reports["live-sources"]["builds"].append(failed)

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("incomplete V2 production build" in item for item in failures)


def test_hidden_dirty_and_wrong_revision_builds_are_both_reported():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["live-sources"]["builds"][1]["git_dirty"] = True
    reports["live-sources"]["builds"][-1]["git_revision"] = "other-revision"

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("build 1 was produced from dirty source" in item for item in failures)
    assert any("has the wrong revision" in item for item in failures)


def test_v2_source_only_retry_with_reuse_is_mandatory():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] == 2:
            build["source_only_retries"] = 0
            build["source_artifact_reuse_observed"] = False
            build["query_revisions"] = []
            build["source_retry_evidence"] = {
                "retry_scope": "none",
                "retried_sources": [],
                "reused_sources": [],
                "attempt_two_source_scope": {},
                "stop_reason": "not_run",
                "reused_artifacts": {},
            }

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "must prove required Hacker News recovery" in item
        for item in failures
    )


def test_summary_cannot_hide_slow_v2_build_population():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] == 2:
            build["duration_s"] = 300.0
    reports["live-sources"]["summary"]["median_build_duration_s"] = 1.0

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("median build duration is 300" in item for item in failures)


def test_configured_source_must_be_canonically_requested_and_observed():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["live-sources"]["configured_sources"] = [
        "hacker_news",
        "arxiv",
    ]
    reports["live-sources"]["summary"]["adapters_requested"] = 2

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "requested_sources does not exactly match configured_sources" in item
        or "exactly one configured adapter observation for arxiv" in item
        for item in failures
    )


def test_top_level_configured_sources_is_mandatory():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["live-sources"].pop("configured_sources")

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("canonical nonempty configured_sources" in item for item in failures)


def test_positive_yield_partial_source_is_valid_per_build_coverage():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    v2 = next(
        build
        for build in reports["live-sources"]["builds"]
        if build["research_version"] == 2 and build.get("pair_id") is None
    )
    google_news = next(
        adapter
        for adapter in v2["adapters"]
        if adapter["source"] == "google_news"
    )
    google_news.update(
        {
            "status": "partial",
            "candidate_count": 5,
            "reason_code": "bounded_exhaustion",
        }
    )

    passed, failures = check_release_gates(reports)

    assert passed is True
    assert failures == []


def test_qualifying_v2_build_requires_a_productive_configured_source():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    v2 = next(
        build
        for build in reports["live-sources"]["builds"]
        if build["research_version"] == 2 and build.get("pair_id") is None
    )
    for adapter in v2["adapters"]:
        adapter.update(
            {
                "status": "partial",
                "candidate_count": 0,
                "reason_code": "zero_yield",
            }
        )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("has no productive configured source" in item for item in failures)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "skipped"])
def test_configured_adapter_observations_fail_closed(mutation: str):
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    v2 = next(
        build
        for build in reports["live-sources"]["builds"]
        if build["research_version"] == 2 and build.get("pair_id") is None
    )
    google_news = next(
        adapter
        for adapter in v2["adapters"]
        if adapter["source"] == "google_news"
    )
    if mutation == "missing":
        v2["adapters"].remove(google_news)
    elif mutation == "duplicate":
        v2["adapters"].append(copy.deepcopy(google_news))
    else:
        google_news.update(
            {
                "status": "skipped",
                "candidate_count": 0,
                "reason_code": "not_selected",
            }
        )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "exactly one configured adapter observation for google_news" in item
        or "nonterminal or skipped status" in item
        for item in failures
    )


def test_configured_source_uses_aggregate_health_and_scenario_gates():
    unhealthy = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    v2_builds = [
        build
        for build in unhealthy["live-sources"]["builds"]
        if build["research_version"] == 2
    ]
    for build in v2_builds[:3]:
        google_news = next(
            adapter
            for adapter in build["adapters"]
            if adapter["source"] == "google_news"
        )
        google_news.update(
            {
                "status": "failed",
                "candidate_count": 0,
                "reason_code": "source_error",
            }
        )

    passed, failures = check_release_gates(unhealthy)

    assert passed is False
    assert any(
        "configured source google_news operational health is 85%" in item
        for item in failures
    )

    sparse = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    v2_builds = [
        build
        for build in sparse["live-sources"]["builds"]
        if build["research_version"] == 2
    ]
    for index, build in enumerate(v2_builds):
        google_news = next(
            adapter
            for adapter in build["adapters"]
            if adapter["source"] == "google_news"
        )
        google_news.update(
            {
                "status": "partial",
                "candidate_count": 1 if index < 2 else 0,
                "reason_code": "bounded_exhaustion",
            }
        )

    passed, failures = check_release_gates(sparse)

    assert passed is False
    assert any(
        "configured source google_news was productive in 2 distinct scenario(s)"
        in item
        for item in failures
    )


def test_canonical_pair_binds_parameters_and_uses_only_paired_quality():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    pair_zero_v2 = next(
        build
        for build in reports["live-sources"]["builds"]
        if build.get("pair_id") == "pair-0"
        and build["research_version"] == 2
    )
    pair_zero_v2["target_items"] = 99

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("pair pair-0 has mismatched build parameters" in item for item in failures)

    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] == 2:
            build["quality_score"] = (
                0.1 if isinstance(build.get("pair_id"), str) else 1.0
            )
    _refresh_live_summary(reports)

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("paired V2 quality" in item for item in failures)


def test_retry_requires_structured_disjoint_fingerprint_proof():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    retry = reports["live-sources"]["builds"][1]["source_retry_evidence"]
    retry["attempt_two_source_scope"]["enabled_sources"] = ["google_news"]
    retry["reused_sources"].append("hacker_news")
    retry["reused_artifacts"]["discovery"][0]["after_sha256"] = "c" * 64

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "attempt-two activity is not limited to retried_sources" in item
        for item in failures
    )
    assert any("retried_sources and reused_sources overlap" in item for item in failures)
    assert any("invalid byte-for-byte proof" in item for item in failures)


def test_required_recovery_success_boolean_cannot_hide_no_gain():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    recovery = next(
        build
        for build in reports["live-sources"]["builds"]
        if build.get("required_source_recovery") is True
    )
    recovery["source_retry_evidence"].update(
        {
            "measured_gain": 0,
            "final_included_gain": 0,
            "stop_reason": "no_measured_gain",
        }
    )
    assert recovery["required_source_recovery_succeeded"] is True
    _refresh_live_summary(reports)
    assert reports["live-sources"]["summary"]["qualification_eligible"] is False
    assert (
        reports["live-sources"]["summary"][
            "required_source_recovery_evidence_mismatches"
        ]
        == 1
    )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "required_source_recovery_succeeded disagrees with raw recovery evidence"
        in item
        for item in failures
    )
    assert any(
        "must prove required Hacker News recovery" in item
        for item in failures
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "inactive",
        "malformed_scope",
        "repeated_initial",
        "unbound_attempt",
        "fault_on_non_drill",
    ],
)
def test_gate_rejects_adversarial_recovery_control_records(mutation):
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    recovery = _required_recovery_build(reports)
    if mutation == "missing":
        recovery.pop("recovery_fault_injection")
    elif mutation == "inactive":
        recovery["recovery_fault_injection"]["active"] = False
    elif mutation == "malformed_scope":
        recovery["recovery_fault_injection"]["initial_attempt"][
            "scope_sources"
        ] = [{"source": "hacker_news"}]
    elif mutation == "repeated_initial":
        recovery["recovery_fault_injection"]["initial_attempt"][
            "invocation_count"
        ] = 2
    elif mutation == "unbound_attempt":
        recovery["recovery_fault_injection"]["retry_release"][
            "query_attempt_id_sha256"
        ] = ["0" * 64]
    else:
        non_drill = next(
            build
            for build in reports["live-sources"]["builds"]
            if build.get("research_version") == 2
            and build.get("required_source_recovery") is not True
        )
        non_drill["recovery_fault_injection"] = copy.deepcopy(
            recovery["recovery_fault_injection"]
        )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("recovery-fault" in failure or "starvation-fault" in failure for failure in failures)


def _required_recovery_build(reports: dict[str, dict]) -> dict:
    return next(
        build
        for build in reports["live-sources"]["builds"]
        if build.get("required_source_recovery") is True
    )


@pytest.mark.parametrize(
    ("condition", "mutate"),
    [
        ("scenario", lambda build: build.update(scenario_id="other")),
        (
            "constraint_hash",
            lambda build: build.update(constraint_profile_sha256="bad"),
        ),
        (
            "hn_required",
            lambda build: build["adapters"][0].update(lane_priority="preferred"),
        ),
        (
            "hn_reason",
            lambda build: build["adapters"][0].update(reason_code="zero_yield"),
        ),
        (
            "hn_candidates",
            lambda build: build["adapters"][0].update(candidate_count=0),
        ),
        (
            "retried_hn",
            lambda build: build["source_retry_evidence"].update(
                retried_sources=["google_news"]
            ),
        ),
        (
            "retried_unique",
            lambda build: build["source_retry_evidence"].update(
                retried_sources=["hacker_news", "hacker_news"]
            ),
        ),
        (
            "reused_nonempty",
            lambda build: build["source_retry_evidence"].update(reused_sources=[]),
        ),
        (
            "reuse_disjoint",
            lambda build: build["source_retry_evidence"].update(
                reused_sources=["google_news", "hacker_news"]
            ),
        ),
        (
            "attempt_scope",
            lambda build: build["source_retry_evidence"][
                "attempt_two_source_scope"
            ].update(enabled_sources=["google_news"]),
        ),
        (
            "artifact_proof",
            lambda build: build["source_retry_evidence"]["reused_artifacts"][
                "discovery"
            ][0].update(after_sha256="d" * 64),
        ),
        (
            "artifact_stage",
            lambda build: build["source_retry_evidence"][
                "reused_artifacts"
            ].pop("audit"),
        ),
        (
            "requested_floor",
            lambda build: build["required_source_min_items"].update(
                hacker_news=1
            ),
        ),
        (
            "effective_floor",
            lambda build: build["source_retry_evidence"][
                "effective_source_floors"
            ].update(hacker_news=True),
        ),
        (
            "initial_count",
            lambda build: build["source_retry_evidence"][
                "initial_included_by_source"
            ].update(hacker_news=2),
        ),
        (
            "final_count",
            lambda build: build["source_retry_evidence"][
                "final_included_by_source"
            ].update(hacker_news=1),
        ),
        (
            "net_gain",
            lambda build: build["source_retry_evidence"][
                "net_included_gain_by_source"
            ].update(hacker_news=2),
        ),
        (
            "recovered_sources",
            lambda build: build["source_retry_evidence"].update(
                recovered_sources=[]
            ),
        ),
        (
            "aggregate_gain",
            lambda build: build["source_retry_evidence"].update(
                final_included_gain=2
            ),
        ),
        (
            "measured_gain",
            lambda build: build["source_retry_evidence"].update(measured_gain=0),
        ),
        (
            "final_gain",
            lambda build: build["source_retry_evidence"].update(
                final_included_gain=0
            ),
        ),
        (
            "stop_reason",
            lambda build: build["source_retry_evidence"].update(
                stop_reason="no_measured_gain"
            ),
        ),
        (
            "source_retry_scalar",
            lambda build: build.update(source_only_retries=0),
        ),
        (
            "full_retry_scalar",
            lambda build: build.update(full_pipeline_retries=1),
        ),
        (
            "full_retry_record",
            lambda build: build["query_revisions"].append(
                {"retry_scope": "full_pipeline"}
            ),
        ),
    ],
)
def test_summary_and_gate_reject_the_same_invalid_recovery_evidence(
    condition,
    mutate,
):
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    recovery = _required_recovery_build(reports)
    configured = reports["live-sources"]["configured_sources"]
    assert benchmark._derive_required_source_recovery_success(
        recovery,
        configured,
    )

    mutate(recovery)

    assert not benchmark._derive_required_source_recovery_success(
        recovery,
        configured,
    ), condition
    _refresh_live_summary(reports)
    assert (
        reports["live-sources"]["summary"][
            "required_source_recovery_builds_completed"
        ]
        == 0
    )
    assert (
        reports["live-sources"]["summary"][
            "required_source_recovery_evidence_mismatches"
        ]
        == 1
    )
    passed, failures = check_release_gates(reports)
    assert passed is False
    assert any(
        "required_source_recovery_succeeded disagrees with raw recovery evidence"
        in failure
        for failure in failures
    )


def test_gate_rejects_additional_lane_in_hn_only_controlled_retry():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    recovery = copy.deepcopy(_required_recovery_build(reports))
    configured = {"hacker_news", "google_news", "academic"}
    recovery["source_retry_evidence"]["retried_sources"].append("academic")
    recovery["source_retry_evidence"]["attempt_two_source_scope"][
        "enabled_sources"
    ].append("academic")
    recovery["source_retry_evidence"]["initial_included_by_source"]["academic"] = 0
    recovery["source_retry_evidence"]["final_included_by_source"]["academic"] = 0
    recovery["source_retry_evidence"]["net_included_gain_by_source"]["academic"] = 0

    assert not benchmark._derive_required_source_recovery_success(
        recovery,
        configured,
    )
    assert not release_gate._valid_live_recovery_control_record(
        recovery,
        configured,
    )


def test_retry_not_applicable_is_excluded_but_incidental_retry_cannot_qualify():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    unpaired = next(
        build
        for build in reports["live-sources"]["builds"]
        if build["research_version"] == 2 and build.get("pair_id") is None
    )
    unpaired["source_only_retries"] = 1
    unpaired["source_artifact_reuse_observed"] = False
    unpaired["required_source_recovery"] = False
    unpaired["required_source_recovery_succeeded"] = False
    unpaired["query_revisions"] = [{"retry_scope": "source_only"}]
    unpaired["source_retry_evidence"] = {
        "retry_scope": "source_only",
        "retried_sources": ["hacker_news", "google_news"],
        "reused_sources": [],
        "attempt_two_source_scope": {
            "enabled_sources": ["hacker_news", "google_news"],
            "excluded_reused_sources": [],
            "disjoint_from_reused_sources": True,
        },
        "stop_reason": "all_configured_sources_retried",
        "reused_artifacts": {},
    }
    _refresh_live_summary(reports)

    passed, failures = check_release_gates(reports)

    assert passed is True
    assert failures == []

    reports["live-sources"]["builds"][1]["required_source_recovery"] = False

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "must prove required Hacker News recovery" in item
        for item in failures
    )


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
