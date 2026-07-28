"""Unit tests for release gate verification logic."""

from __future__ import annotations

import copy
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
                }
            ],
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
                }
            ],
        },
    ]
    builds[0]["pair_id"] = "pair-0"
    builds[1]["pair_id"] = "pair-0"
    builds[1]["source_only_retries"] = 1
    builds[1]["source_artifact_reuse_observed"] = True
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
                    f"scenario-{pair_id}"
                    if isinstance(pair_id, str)
                    else f"scenario-{build_index}"
                ),
                "qualification_profile": "production",
                "synthetic": False,
                "evidence_kind": "live-production",
                "git_dirty": False,
                "git_revision": "revision-under-test",
                "source_coverage": {
                    "requested_sources": ["hacker_news"],
                    "completed_sources": ["hacker_news"],
                    "requested_count": 1,
                    "completed_count": 1,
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
        "configured_sources": ["hacker_news"],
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
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))

    passed, failures = check_release_gates(reports)
    assert passed is True
    assert len(failures) == 0


def test_release_gates_failing_metrics():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["offline"]["summary"]["canned_calls"] = 1
    reports["live-inference"]["summary"][
        "zero_question_clear_request_rate_pct"
    ] = 50.0
    for build in reports["live-sources"]["builds"]:
        if build["research_version"] == 2:
            build["duration_s"] = 300.0
    reports["live-sources"]["builds"][1]["full_pipeline_retries"] = 1

    passed, failures = check_release_gates(reports)
    assert passed is False
    assert any("canned V2 interview references" in item for item in failures)
    assert any("zero-question rate" in item for item in failures)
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
    assert any("at least 3 paired V1/V2" in item for item in failures)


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
        adapters_requested=1,
    )

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any("paired V1/V2 quality comparisons" in item for item in failures)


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
        adapters_requested=1,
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

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "must exercise a source-only retry with artifact reuse" in item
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


def test_configured_source_must_complete_in_every_v2_build():
    reports = _cutover_reports(datetime(2026, 7, 27, 12, 0, tzinfo=UTC))
    reports["live-sources"]["configured_sources"] = [
        "hacker_news",
        "arxiv",
    ]
    reports["live-sources"]["summary"]["adapters_requested"] = 2

    passed, failures = check_release_gates(reports)

    assert passed is False
    assert any(
        "did not complete configured source(s): arxiv" in item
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
