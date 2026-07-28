#!/usr/bin/env python3
"""Fail-closed release qualification for Morning Dispatch Agentic 0.2."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Mapping

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.benchmark_agentic_v2 import (  # noqa: E402
    DEFAULT_EVIDENCE_DIR,
    REPORT_VERSION,
    run_benchmark_suite,
    summarize_live_source_evidence,
)

REPORT_FILENAMES = {
    "offline": "benchmark_offline.json",
    "live-inference": "benchmark_live_inference.json",
    "live-sources": "benchmark_live_sources.json",
}
DEFAULT_MAX_EVIDENCE_AGE_HOURS = 24.0


def _number(
    payload: Dict[str, Any],
    key: str,
    failures: list[str],
    *,
    report: str,
) -> float | None:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        failures.append(f"{report}: missing or malformed numeric metric '{key}'")
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        failures.append(f"{report}: non-finite metric '{key}'")
        return None
    return numeric


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_dirty() -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode != 0 or bool(result.stdout.strip())


def _parse_timestamp(
    value: Any,
    *,
    label: str,
    failures: list[str],
) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        failures.append(f"{label}: missing execution timestamp")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        failures.append(f"{label}: malformed execution timestamp")
        return None
    if parsed.tzinfo is None:
        failures.append(f"{label}: timestamp must include a timezone")
        return None
    return parsed.astimezone(UTC)


def _load_report(
    mode: str,
    failures: list[str],
    *,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    max_age: timedelta = timedelta(hours=DEFAULT_MAX_EVIDENCE_AGE_HOURS),
    now: datetime | None = None,
) -> Dict[str, Any] | None:
    path = evidence_dir / REPORT_FILENAMES[mode]
    if not path.exists():
        failures.append(f"Gate 12: missing {path.name}")
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"Gate 12: unreadable {path.name}: {type(exc).__name__}")
        return None
    if report.get("mode") != mode:
        failures.append(f"Gate 12: {path.name} declares mode {report.get('mode')!r}")
        return None
    if report.get("benchmark_version") != REPORT_VERSION:
        failures.append(
            f"Gate 12: {path.name} uses unsupported benchmark schema "
            f"{report.get('benchmark_version')!r}"
        )
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        failures.append(f"Gate 12: {path.name} lacks execution provenance")
        return None
    if provenance.get("mode") != mode:
        failures.append(f"Gate 12: {path.name} provenance mode mismatch")
    started = _parse_timestamp(
        provenance.get("started_at"),
        label=f"Gate 12: {path.name} started_at",
        failures=failures,
    )
    completed = _parse_timestamp(
        provenance.get("completed_at"),
        label=f"Gate 12: {path.name} completed_at",
        failures=failures,
    )
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    if started is not None and completed is not None:
        if completed < started:
            failures.append(f"Gate 12: {path.name} completed before it started")
        if completed > current_time + timedelta(minutes=5):
            failures.append(f"Gate 12: {path.name} has a future completion timestamp")
        if current_time - completed > max_age:
            failures.append(f"Gate 12: {path.name} evidence is stale")
    if provenance.get("git_revision") != _git_revision():
        failures.append(f"Gate 12: {path.name} was not produced from the current revision")
    if provenance.get("git_dirty") is not False:
        failures.append(f"Gate 12: {path.name} was produced from dirty source")
    if not isinstance(provenance.get("run_id"), str) or not provenance["run_id"]:
        failures.append(f"Gate 12: {path.name} lacks a benchmark run id")
    if provenance.get("host_execution") != "local":
        failures.append(f"Gate 12: {path.name} has unsupported host provenance")
    if mode != "offline" and provenance.get("synthetic") is not False:
        failures.append(f"Gate 12: {path.name} is not verified live evidence")
    if mode == "offline" and provenance.get("synthetic") is not True:
        failures.append(f"Gate 12: {path.name} does not disclose deterministic execution")
    expected_execution = {
        "offline": "deterministic-production-orchestration",
        "live-inference": "live-model-planner",
        "live-sources": "live-sources-production-build",
    }[mode]
    if provenance.get("execution_kind") != expected_execution:
        failures.append(f"Gate 12: {path.name} execution provenance is invalid")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        failures.append(f"Gate 12: {path.name} lacks a summary object")
        return None
    if mode == "live-inference":
        _validate_live_inference_evidence(report, failures)
    elif mode == "live-sources":
        _validate_live_source_evidence(report, failures)
    return report


def _finite_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _metric_matches(left: Any, right: Any) -> bool:
    left_number = _finite_value(left)
    right_number = _finite_value(right)
    if left_number is None or right_number is None:
        return left is None and right is None
    return math.isclose(left_number, right_number, rel_tol=1e-9, abs_tol=1e-6)


def _validate_live_inference_evidence(
    report: Mapping[str, Any],
    failures: list[str],
) -> None:
    scenarios = report.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        failures.append("Gate 12: live-inference has no measured scenario records")
        return
    normalized: list[dict[str, Any]] = []
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario, dict):
            failures.append(
                f"Gate 12: live-inference scenario {index} is malformed"
            )
            continue
        required_numbers = (
            "questions_asked",
            "model_calls",
            "repairs",
            "duplicate_replans",
            "prompt_tokens",
            "completion_tokens",
            "model_total_ms",
            "wall_clock_s",
        )
        if any(_finite_value(scenario.get(key)) is None for key in required_numbers):
            failures.append(
                f"Gate 12: live-inference scenario {index} lacks measured model metrics"
            )
            continue
        if any(float(scenario[key]) < 0 for key in required_numbers):
            failures.append(
                f"Gate 12: live-inference scenario {index} has negative model metrics"
            )
            continue
        if not isinstance(scenario.get("valid"), bool) or not isinstance(
            scenario.get("expected_clear"), bool
        ):
            failures.append(
                f"Gate 12: live-inference scenario {index} has malformed outcome flags"
            )
            continue
        normalized.append(scenario)
    if len(normalized) != len(scenarios):
        return

    clear = [scenario for scenario in normalized if scenario["expected_clear"]]
    expected = {
        "total_scenarios": len(normalized),
        "successful_model_actions": sum(scenario["valid"] for scenario in normalized),
        "total_model_calls": sum(
            int(scenario["model_calls"]) for scenario in normalized
        ),
        "zero_question_clear_request_rate_pct": (
            round(
                100.0
                * sum(scenario["questions_asked"] == 0 for scenario in clear)
                / len(clear),
                3,
            )
            if clear
            else 0.0
        ),
        "repeated_purposes": sum(
            int(scenario["duplicate_replans"]) for scenario in normalized
        ),
        "median_model_calls": statistics.median(
            [int(scenario["model_calls"]) for scenario in normalized]
        ),
        "total_prompt_tokens": sum(
            int(scenario["prompt_tokens"]) for scenario in normalized
        ),
        "total_completion_tokens": sum(
            int(scenario["completion_tokens"]) for scenario in normalized
        ),
        "total_model_ms": sum(
            int(scenario["model_total_ms"]) for scenario in normalized
        ),
        "median_inference_duration_s": statistics.median(
            [float(scenario["wall_clock_s"]) for scenario in normalized]
        ),
        "p95_inference_duration_s": sorted(
            float(scenario["wall_clock_s"]) for scenario in normalized
        )[
            min(
                len(normalized) - 1,
                max(0, int(round((len(normalized) - 1) * 0.95))),
            )
        ],
        "repair_rate_pct": round(
            100.0
            * sum(scenario["repairs"] > 0 for scenario in normalized)
            / len(normalized),
            3,
        ),
    }
    summary = report.get("summary")
    assert isinstance(summary, dict)
    for key, expected_value in expected.items():
        if not _metric_matches(summary.get(key), expected_value):
            failures.append(
                f"Gate 12: live-inference summary metric '{key}' "
                "does not match measured scenarios"
            )


def _validate_live_source_evidence(
    report: Mapping[str, Any],
    failures: list[str],
) -> None:
    builds = report.get("builds")
    admin_measurement = report.get("admin_payload")
    if not isinstance(builds, list) or not builds:
        failures.append("Gate 12: live-sources has no production build records")
        return
    if not isinstance(admin_measurement, dict):
        failures.append("Gate 12: live-sources lacks an Admin payload measurement")
        return
    if (
        admin_measurement.get("endpoint") != "/api/admin/status"
        or admin_measurement.get("status") != "success"
        or _finite_value(admin_measurement.get("bytes")) is None
        or float(admin_measurement.get("bytes") or 0) <= 0
    ):
        failures.append(
            "Gate 12: live-sources Admin payload was not measured from /api/admin/status"
        )

    versions: set[int] = set()
    normalized: list[dict[str, Any]] = []
    for index, build in enumerate(builds):
        if not isinstance(build, dict):
            failures.append(f"Gate 12: live-sources build {index} is malformed")
            continue
        version = build.get("research_version")
        if version not in {1, 2}:
            failures.append(
                f"Gate 12: live-sources build {index} has no valid research version"
            )
            continue
        versions.add(int(version))
        if (
            build.get("production_orchestration") is not True
            or build.get("orchestration")
            != "backend.app.services.explore._run_exploration"
        ):
            failures.append(
                f"Gate 12: live-sources build {index} is not production orchestration"
            )
            continue
        if build.get("status") != "success":
            failures.append(
                f"Gate 12: live-sources V{version} production build did not complete"
            )
            continue
        required_numbers = (
            "duration_s",
            "full_pipeline_retries",
            "source_only_retries",
            "included_articles",
            "unresolved_articles",
            "dropped_articles",
            "quality_score",
            "max_primary_endpoint_bytes",
            "build_model_call_count",
        )
        if any(_finite_value(build.get(key)) is None for key in required_numbers):
            failures.append(
                f"Gate 12: live-sources build {index} lacks measured build metrics"
            )
            continue
        if any(float(build[key]) < 0 for key in required_numbers):
            failures.append(
                f"Gate 12: live-sources build {index} has negative build metrics"
            )
            continue
        if not 0.0 <= float(build["quality_score"]) <= 1.0:
            failures.append(
                f"Gate 12: live-sources build {index} quality score is out of bounds"
            )
            continue
        adapters = build.get("adapters")
        if not isinstance(adapters, list):
            failures.append(
                f"Gate 12: live-sources build {index} lacks adapter observations"
            )
            continue
        model_usage = build.get("model_usage")
        if not isinstance(model_usage, list) or not model_usage:
            failures.append(
                f"Gate 12: live-sources build {index} lacks per-model call evidence"
            )
            continue
        valid_model_usage = all(
            isinstance(item, dict)
            and isinstance(item.get("model"), str)
            and bool(str(item["model"]).strip())
            and isinstance(item.get("mode"), str)
            and _finite_value(item.get("call_count")) is not None
            and _finite_value(item.get("success_count")) is not None
            and _finite_value(item.get("failure_count")) is not None
            and float(item["call_count"]) >= 0
            and float(item["success_count"]) >= 0
            and float(item["failure_count"]) >= 0
            for item in model_usage
        )
        if (
            not valid_model_usage
            or sum(int(item["call_count"]) for item in model_usage)
            != int(build["build_model_call_count"])
        ):
            failures.append(
                f"Gate 12: live-sources build {index} has inconsistent model call evidence"
            )
            continue
        if build.get("canonical_exploration") is not True:
            failures.append(
                f"Gate 12: live-sources build {index} is not canonical exploration state"
            )
            continue
        if not isinstance(build.get("stage_seconds"), dict):
            failures.append(
                f"Gate 12: live-sources build {index} lacks per-stage timing"
            )
            continue
        if not isinstance(build.get("query_lineage"), list):
            failures.append(
                f"Gate 12: live-sources build {index} lacks query lineage"
            )
            continue
        endpoint_payloads = build.get("endpoint_payloads")
        if not isinstance(endpoint_payloads, list) or not endpoint_payloads:
            failures.append(
                f"Gate 12: live-sources build {index} lacks endpoint payload measurements"
            )
            continue
        measured_payload_bytes = [
            int(payload["bytes"])
            for payload in endpoint_payloads
            if isinstance(payload, dict)
            and payload.get("status") == "success"
            and isinstance(payload.get("endpoint"), str)
            and str(payload["endpoint"]).startswith("/api/explore/explorations/")
            and _finite_value(payload.get("bytes")) is not None
            and float(payload["bytes"]) > 0
        ]
        if len(measured_payload_bytes) != len(endpoint_payloads):
            failures.append(
                f"Gate 12: live-sources build {index} has malformed endpoint payload evidence"
            )
            continue
        if max(measured_payload_bytes) != int(build["max_primary_endpoint_bytes"]):
            failures.append(
                f"Gate 12: live-sources build {index} endpoint payload maximum is inconsistent"
            )
            continue
        if (
            version == 2
            and int(build.get("full_pipeline_retries") or 0) != 0
        ):
            failures.append(
                "Gate 6: live-sources V2 build used a full-pipeline retry"
            )
            continue
        if (
            int(build.get("source_only_retries") or 0) > 0
            and build.get("source_artifact_reuse_observed") is not True
        ):
            failures.append(
                f"Gate 6: live-sources build {index} retried without artifact reuse evidence"
            )
            continue
        normalized.append(build)
    if versions != {1, 2}:
        failures.append("Gate 12: live-sources must contain completed V1 and V2 builds")
    if len(normalized) != len(builds):
        return

    summary = report.get("summary")
    assert isinstance(summary, dict)
    adapters_requested = summary.get("adapters_requested")
    if (
        isinstance(adapters_requested, bool)
        or not isinstance(adapters_requested, int)
        or adapters_requested < 1
    ):
        failures.append("Gate 12: live-sources adapters_requested is malformed")
        return
    derived = summarize_live_source_evidence(
        normalized,
        admin_measurement,
        adapters_requested=adapters_requested,
    )
    for key, expected_value in derived.items():
        matches = (
            summary.get(key) == expected_value
            if isinstance(expected_value, str)
            else _metric_matches(summary.get(key), expected_value)
        )
        if not matches:
            failures.append(
                f"Gate 12: live-sources summary metric '{key}' "
                "does not match observed production builds"
            )


def check_offline_qualification(report: Dict[str, Any]) -> list[str]:
    failures: list[str] = []
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return ["offline: missing summary"]

    failed_scenarios = _number(
        summary,
        "failed_scenarios",
        failures,
        report="offline",
    )
    if failed_scenarios is not None and failed_scenarios != 0:
        failures.append(
            "Gate 0: every deterministic production scenario must pass, "
            f"got {failed_scenarios:g} failures"
        )

    canned = _number(summary, "canned_calls", failures, report="offline")
    if canned is not None and canned != 0:
        failures.append(f"Gate 1: canned V2 interview references must be 0, got {canned:g}")

    silent = _number(summary, "silent_fallbacks", failures, report="offline")
    if silent is not None and silent != 0:
        failures.append(f"Gate 2: silent fallback count must be 0, got {silent:g}")

    repeated = _number(summary, "repeated_purposes", failures, report="offline")
    if repeated is not None and repeated != 0:
        failures.append(f"Gate 3: repeated question purposes must be 0, got {repeated:g}")

    preservation = _number(
        summary,
        "hard_constraint_preservation_pct",
        failures,
        report="offline",
    )
    if preservation is not None and preservation != 100.0:
        failures.append(
            f"Gate 5: hard constraint preservation must be 100%, got {preservation:g}%"
        )

    event_bytes = _number(summary, "max_sse_event_bytes", failures, report="offline")
    if event_bytes is not None and event_bytes >= 10 * 1024:
        failures.append(
            f"Gate 11: maximum SSE event must be below 10 KB, got {event_bytes:g} bytes"
        )
    full_v2_retries = _number(
        summary,
        "v2_full_pipeline_retry_count",
        failures,
        report="offline",
    )
    if full_v2_retries is not None and full_v2_retries != 0:
        failures.append(
            "Gate 6: deterministic V2 builds must perform zero full-pipeline "
            f"retries, got {full_v2_retries:g}"
        )
    source_only_retries = _number(
        summary,
        "source_only_retry_count",
        failures,
        report="offline",
    )
    if source_only_retries is not None and source_only_retries < 1:
        failures.append(
            "Gate 6: deterministic evidence must exercise a source-only retry"
        )
    reuse_rate = _number(
        summary,
        "source_artifact_reuse_rate_pct",
        failures,
        report="offline",
    )
    if reuse_rate is not None and reuse_rate != 100.0:
        failures.append(
            "Gate 6: source-only retries must prove artifact reuse at 100%, "
            f"got {reuse_rate:g}%"
        )
    primary_bytes = _number(
        summary,
        "max_primary_endpoint_bytes",
        failures,
        report="offline",
    )
    if primary_bytes is not None and primary_bytes >= 150 * 1024:
        failures.append(
            "Gate 10: deterministic primary endpoint payload is "
            f"{primary_bytes:g} bytes, not below 150 KB"
        )
    matrix = report.get("cross_matrix")
    if not isinstance(matrix, dict) or not matrix:
        failures.append("Gate 12: offline cross-module matrix is missing")
    else:
        for key, evidence in matrix.items():
            if not isinstance(evidence, dict) or evidence.get("passed") is not True:
                failures.append(
                    f"Gate 12: cross-module check '{key}' did not pass"
                )
    return failures


def check_release_gates(
    reports: Dict[str, Dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Validate the twelve approved production gates from measured evidence."""
    failures = check_offline_qualification(reports["offline"])
    offline = reports["offline"]["summary"]
    inference = reports["live-inference"]["summary"]
    sources = reports["live-sources"]["summary"]

    zero_questions = _number(
        inference,
        "zero_question_clear_request_rate_pct",
        failures,
        report="live-inference",
    )
    if zero_questions is not None and zero_questions < 70.0:
        failures.append(
            f"Gate 4: clear-request zero-question rate is {zero_questions:g}%, below 70%"
        )

    retry_rate = _number(
        sources,
        "full_pipeline_retry_rate_pct",
        failures,
        report="live-sources",
    )
    if retry_rate is not None and retry_rate >= 10.0:
        failures.append(f"Gate 6: full-pipeline retry rate is {retry_rate:g}%, not below 10%")
    v2_full_retries = _number(
        sources,
        "v2_full_pipeline_retry_count",
        failures,
        report="live-sources",
    )
    if v2_full_retries is not None and v2_full_retries != 0:
        failures.append(
            "Gate 6: live V2 builds must perform zero full-pipeline retries, "
            f"got {v2_full_retries:g}"
        )
    source_only_retry_count = _number(
        sources,
        "source_only_retry_count",
        failures,
        report="live-sources",
    )
    live_reuse_rate = sources.get("source_artifact_reuse_rate_pct")
    if (
        source_only_retry_count is not None
        and source_only_retry_count > 0
    ):
        reuse = _number(
            sources,
            "source_artifact_reuse_rate_pct",
            failures,
            report="live-sources",
        )
        if reuse is not None and reuse != 100.0:
            failures.append(
                "Gate 6: every live source-only retry must prove artifact reuse"
            )
    elif live_reuse_rate is not None:
        failures.append(
            "Gate 6: live reuse rate must be null when no source-only retry ran"
        )

    if (
        sources.get("model_call_gate_population")
        != "completed_v2_production_builds"
    ):
        failures.append(
            "Gate 7: model-call population must be completed V2 production builds"
        )
    model_call_sample = _number(
        sources,
        "model_call_gate_sample_size",
        failures,
        report="live-sources",
    )
    if model_call_sample is not None and model_call_sample < 1:
        failures.append(
            "Gate 7: at least one completed V2 production brief is required"
        )
    build_versions = _number(
        sources,
        "production_build_versions_observed",
        failures,
        report="live-sources",
    )
    if build_versions is not None and build_versions < 2:
        failures.append(
            "Gate 7: the live harness must include the paired V1 and V2 builds"
        )
    median_calls = _number(
        sources,
        "median_total_model_calls_per_completed_brief",
        failures,
        report="live-sources",
    )
    if median_calls is not None and median_calls > 20:
        failures.append(
            "Gate 7: median total model calls per completed V2 production "
            f"brief is {median_calls:g}, above 20"
        )

    median_build = _number(
        sources,
        "median_build_duration_s",
        failures,
        report="live-sources",
    )
    if median_build is not None and median_build >= 240:
        failures.append(f"Gate 8: median build duration is {median_build:g}s, not below 240s")

    p95_build = _number(
        sources,
        "p95_build_duration_s",
        failures,
        report="live-sources",
    )
    if p95_build is not None and p95_build >= 600:
        failures.append(f"Gate 9: p95 build duration is {p95_build:g}s, not below 600s")

    admin_bytes = _number(
        sources,
        "max_admin_payload_bytes",
        failures,
        report="live-sources",
    )
    if admin_bytes is not None and admin_bytes >= 150 * 1024:
        failures.append(f"Gate 10: Admin payload is {admin_bytes:g} bytes, not below 150 KB")
    primary_bytes = _number(
        sources,
        "max_primary_endpoint_bytes",
        failures,
        report="live-sources",
    )
    if primary_bytes is not None and primary_bytes >= 150 * 1024:
        failures.append(
            "Gate 10: primary exploration endpoint payload is "
            f"{primary_bytes:g} bytes, not below 150 KB"
        )

    v1_quality = _number(sources, "v1_quality_score", failures, report="live-sources")
    v2_quality = _number(sources, "v2_quality_score", failures, report="live-sources")
    if (
        v1_quality is not None
        and v2_quality is not None
        and v2_quality < v1_quality
    ):
        failures.append(
            f"Gate 12: V2 quality {v2_quality:g} is below V1 baseline {v1_quality:g}"
        )

    adapter_successes = _number(
        sources,
        "adapters_succeeded",
        failures,
        report="live-sources",
    )
    if adapter_successes is not None and adapter_successes < 1:
        failures.append("Gate 12: no public source adapter completed a live call")
    model_successes = _number(
        inference,
        "successful_model_actions",
        failures,
        report="live-inference",
    )
    if model_successes is not None and model_successes < 1:
        failures.append("Gate 12: no live refinement model action completed")
    model_calls = _number(
        inference,
        "total_model_calls",
        failures,
        report="live-inference",
    )
    if model_calls is not None and model_calls < 1:
        failures.append("Gate 12: no live refinement model call was measured")

    # Offline duration is intentionally not accepted as production build evidence.
    if offline.get("median_build_duration_s") is None:
        failures.append("offline: missing deterministic build measurement")
    return not failures, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic 0.2 release gate")
    parser.add_argument(
        "--require-cutover",
        action="store_true",
        help="Require current, live, production-cutover evidence",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help=(
            "Directory containing benchmark reports "
            f"(default: {DEFAULT_EVIDENCE_DIR})"
        ),
    )
    parser.add_argument(
        "--max-evidence-age-hours",
        type=float,
        default=DEFAULT_MAX_EVIDENCE_AGE_HOURS,
        help="Maximum age of cutover evidence (default: 24 hours)",
    )
    args = parser.parse_args()

    if not args.require_cutover:
        report = run_benchmark_suite(mode="offline")
        failures = check_offline_qualification(report)
        if failures:
            print("OFFLINE QUALIFICATION FAILED")
            for failure in failures:
                print(f"- {failure}")
            raise SystemExit(1)
        print("OFFLINE QUALIFICATION PASSED")
        print("Production cutover was not evaluated; rerun with --require-cutover.")
        return

    load_failures: list[str] = []
    if args.max_evidence_age_hours <= 0 or not math.isfinite(
        args.max_evidence_age_hours
    ):
        load_failures.append("Gate 12: maximum evidence age must be positive and finite")
    if _git_dirty():
        load_failures.append(
            "Gate 12: production cutover requires a clean committed source tree"
        )
    loaded: Dict[str, Dict[str, Any]] = {}
    for mode in REPORT_FILENAMES:
        report = _load_report(
            mode,
            load_failures,
            evidence_dir=args.evidence_dir,
            max_age=timedelta(hours=max(args.max_evidence_age_hours, 0.001)),
        )
        if report is not None:
            loaded[mode] = report
    if load_failures or len(loaded) != len(REPORT_FILENAMES):
        print("PRODUCTION CUTOVER QUALIFICATION FAILED")
        for failure in load_failures:
            print(f"- {failure}")
        raise SystemExit(1)

    passed, failures = check_release_gates(loaded)
    if not passed:
        print("PRODUCTION CUTOVER QUALIFICATION FAILED")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("PRODUCTION CUTOVER QUALIFICATION PASSED")


if __name__ == "__main__":
    main()
