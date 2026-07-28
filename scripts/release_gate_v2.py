#!/usr/bin/env python3
"""Fail-closed release qualification for Morning Dispatch Agentic 0.2."""

from __future__ import annotations

import argparse
import hashlib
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
    _derive_required_source_recovery_success,
    run_benchmark_suite,
    summarize_live_source_evidence,
)

REPORT_FILENAMES = {
    "offline": "benchmark_offline.json",
    "live-inference": "benchmark_live_inference.json",
    "live-sources": "benchmark_live_sources.json",
}
DEFAULT_MAX_EVIDENCE_AGE_HOURS = 24.0
MIN_COMPLETED_V2_LIVE_BUILDS = 20
MIN_PAIRED_QUALITY_COMPARISONS = 3
MIN_SOURCE_OPERATIONAL_HEALTH_PCT = 90.0
MIN_PRODUCTIVE_SOURCE_SCENARIOS = 3
TERMINAL_ADAPTER_STATUSES = {"completed", "partial", "failed", "timed_out"}
PRODUCTIVE_ADAPTER_STATUSES = {"completed", "partial"}
HEALTHY_PARTIAL_REASON_CODES = {
    "bounded_exhaustion",
    "productive",
    "zero_yield",
}
PAIR_BINDING_FIELDS = (
    "scenario_id",
    "sample_id",
    "statement_sha256",
    "target_items",
    "candidate_limit",
    "lookback_hours",
    "constraint_profile_sha256",
    "git_revision",
)
_REQUIRED_REUSE_STAGES = {"discovery", "fetch", "enrichment", "audit"}


def _sha256_value(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.casefold())
    )


def _unique_sha256_list(
    value: object,
    *,
    expected_count: int | None = None,
) -> tuple[str, ...] | None:
    if (
        not isinstance(value, list)
        or not value
        or any(not _sha256_value(item) for item in value)
        or len(set(value)) != len(value)
        or (
            expected_count is not None
            and len(value) != expected_count
        )
    ):
        return None
    return tuple(value)


def _valid_live_recovery_control_record(
    build: Mapping[str, Any],
    configured_sources: set[str],
) -> bool:
    """Independently validate the disclosed benchmark control and outcome."""
    fault = build.get("recovery_fault_injection")
    if (
        build.get("synthetic") is not False
        or not isinstance(fault, dict)
        or fault.get("type") != "live_candidate_starvation"
        or fault.get("scope") != "initial_discovery_hacker_news"
        or fault.get("source") != "hacker_news"
        or fault.get("active") is not True
        or fault.get("candidate_origin") != "live_hacker_news_adapter"
        or fault.get("synthetic_candidates_added") != 0
        or isinstance(fault.get("synthetic_candidates_added"), bool)
        or fault.get("unstable_candidate_count") != 0
        or isinstance(fault.get("unstable_candidate_count"), bool)
    ):
        return False
    initial = fault.get("initial_attempt")
    retry_release = fault.get("retry_release")
    if not isinstance(initial, dict) or not isinstance(retry_release, dict):
        return False
    initial_count = initial.get("adapter_candidate_count")
    retry_count = retry_release.get("adapter_candidate_count")
    initial_scope = initial.get("scope_sources")
    retry_scope = retry_release.get("scope_sources")
    if (
        initial.get("invocation_count") != 1
        or isinstance(initial.get("invocation_count"), bool)
        or retry_release.get("invocation_count") != 1
        or isinstance(retry_release.get("invocation_count"), bool)
        or not isinstance(initial_scope, list)
        or any(
            not isinstance(source, str) or not source
            for source in initial_scope
        )
        or len(initial_scope) != len(set(initial_scope))
        or set(initial_scope) != configured_sources
        or retry_scope != ["hacker_news"]
        or not isinstance(initial_count, int)
        or isinstance(initial_count, bool)
        or initial_count < 2
        or initial.get("real_candidate_count") != initial_count
        or isinstance(initial.get("real_candidate_count"), bool)
        or initial.get("capped_candidate_count") != 1
        or isinstance(initial.get("capped_candidate_count"), bool)
        or initial.get("cap_applied") is not True
        or not _sha256_value(initial.get("retained_identity_sha256"))
        or retry_release.get("scope") != "source_only_retry"
        or retry_release.get("released") is not True
        or retry_release.get("cap_applied") is not False
        or not isinstance(retry_count, int)
        or isinstance(retry_count, bool)
        or retry_count < 2
        or retry_release.get("real_candidate_count") != retry_count
        or isinstance(retry_release.get("real_candidate_count"), bool)
    ):
        return False
    initial_identities = _unique_sha256_list(
        initial.get("candidate_identity_sha256"),
        expected_count=initial_count,
    )
    retry_identities = _unique_sha256_list(
        retry_release.get("candidate_identity_sha256"),
        expected_count=retry_count,
    )
    initial_attempts = _unique_sha256_list(
        initial.get("query_attempt_id_sha256")
    )
    retry_attempts = _unique_sha256_list(
        retry_release.get("query_attempt_id_sha256")
    )
    retained_identity = initial.get("retained_identity_sha256")
    if (
        initial_identities is None
        or retry_identities is None
        or retained_identity not in initial_identities
        or not any(identity != retained_identity for identity in retry_identities)
        or initial_attempts is None
        or retry_attempts is None
        or set(initial_attempts).intersection(retry_attempts)
    ):
        return False
    lineage = build.get("query_lineage")
    if not isinstance(lineage, list):
        return False
    lineage_hashes = {
        hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
        for item in lineage
        if isinstance(item, dict)
        and item.get("source") == "hacker_news"
        and (attempt_id := str(item.get("attempt_id") or "").strip())
    }
    if not (
        set(initial_attempts) <= lineage_hashes
        and set(retry_attempts) <= lineage_hashes
    ):
        return False

    evidence = build.get("source_retry_evidence")
    reused_sources = (
        evidence.get("reused_sources")
        if isinstance(evidence, dict)
        else None
    )
    if (
        build.get("source_only_retries") != 1
        or isinstance(build.get("source_only_retries"), bool)
        or build.get("full_pipeline_retries") != 0
        or isinstance(build.get("full_pipeline_retries"), bool)
        or not isinstance(evidence, dict)
        or evidence.get("retry_scope") != "source_only"
        or evidence.get("retried_sources") != ["hacker_news"]
        or not isinstance(reused_sources, list)
        or "google_news" not in reused_sources
    ):
        return False
    requested_floors = build.get("required_source_min_items")
    initial_by_source = evidence.get("initial_included_by_source")
    final_by_source = evidence.get("final_included_by_source")
    gain_by_source = evidence.get("net_included_gain_by_source")
    if not all(
        isinstance(value, dict)
        for value in (
            requested_floors,
            initial_by_source,
            final_by_source,
            gain_by_source,
        )
    ):
        return False
    floor = requested_floors.get("hacker_news")
    initial_included = initial_by_source.get("hacker_news")
    final_included = final_by_source.get("hacker_news")
    net_gain = gain_by_source.get("hacker_news")
    if (
        not isinstance(floor, int)
        or isinstance(floor, bool)
        or floor < 2
        or not isinstance(initial_included, int)
        or isinstance(initial_included, bool)
        or initial_included >= floor
        or not isinstance(final_included, int)
        or isinstance(final_included, bool)
        or final_included < floor
        or not isinstance(net_gain, int)
        or isinstance(net_gain, bool)
        or net_gain <= 0
        or net_gain != final_included - initial_included
    ):
        return False
    reused_artifacts = evidence.get("reused_artifacts")
    if not isinstance(reused_artifacts, dict):
        return False
    for stage in _REQUIRED_REUSE_STAGES:
        proofs = reused_artifacts.get(stage)
        if (
            not isinstance(proofs, list)
            or not proofs
            or not any(
                isinstance(proof, dict)
                and proof.get("source") == "google_news"
                and proof.get("byte_for_byte") is True
                and _sha256_value(proof.get("before_sha256"))
                and proof.get("before_sha256") == proof.get("after_sha256")
                for proof in proofs
            )
        ):
            return False
    return True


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
        raw_report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"Gate 12: unreadable {path.name}: {type(exc).__name__}")
        return None
    if not isinstance(raw_report, dict):
        failures.append(f"Gate 12: {path.name} must contain a JSON object")
        return None
    report: Dict[str, Any] = raw_report
    if report.get("partial") is True:
        failures.append(
            f"Gate 12: {path.name} is a non-qualifying partial checkpoint"
        )
    if report.get("mode") != mode:
        failures.append(f"Gate 12: {path.name} declares mode {report.get('mode')!r}")
    if report.get("benchmark_version") != REPORT_VERSION:
        failures.append(
            f"Gate 12: {path.name} uses unsupported benchmark schema "
            f"{report.get('benchmark_version')!r}"
        )
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        failures.append(f"Gate 12: {path.name} lacks execution provenance")
        provenance = {}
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
    elif mode == "live-inference":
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

    expected = {
        "total_scenarios": len(normalized),
        "successful_model_actions": sum(scenario["valid"] for scenario in normalized),
        "total_model_calls": sum(
            int(scenario["model_calls"]) for scenario in normalized
        ),
        "opening_question_rate_pct": (
            round(
                100.0
                * sum(scenario["questions_asked"] == 1 for scenario in normalized)
                / len(normalized),
                3,
            )
            if normalized
            else 0.0
        ),
        "premature_build_rate_pct": (
            round(
                100.0
                * sum(scenario["action_kind"] == "start_build" for scenario in normalized)
                / len(normalized),
                3,
            )
            if normalized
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
    if report.get("partial") is True:
        failures.append(
            "Gate 12: live-sources partial checkpoints cannot qualify"
        )
    builds = report.get("builds")
    admin_measurement = report.get("admin_payload")
    if not isinstance(builds, list) or not builds:
        failures.append("Gate 12: live-sources has no production build records")
        return
    if not isinstance(admin_measurement, dict):
        failures.append("Gate 12: live-sources lacks an Admin payload measurement")
        admin_measurement = {}
    if (
        admin_measurement.get("endpoint") != "/api/admin/status"
        or admin_measurement.get("status") != "success"
        or _finite_value(admin_measurement.get("bytes")) is None
        or float(admin_measurement.get("bytes") or 0) <= 0
    ):
        failures.append(
            "Gate 12: live-sources Admin payload was not measured from /api/admin/status"
        )

    completed_versions: set[int] = set()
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
        completed_versions.add(int(version))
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
        normalized.append(build)
    if completed_versions != {1, 2}:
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
        configured_sources=report.get("configured_sources"),
    )
    for key, expected_value in derived.items():
        matches = (
            summary.get(key) == expected_value
            if isinstance(expected_value, (str, bool)) or expected_value is None
            else _metric_matches(summary.get(key), expected_value)
        )
        if not matches:
            failures.append(
                f"Gate 12: live-sources summary metric '{key}' "
                "does not match observed production builds"
            )


def _quality_pair_id(build: Mapping[str, Any]) -> str | None:
    for key in ("comparison_id", "quality_pair_id", "pair_id"):
        value = build.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _canonical_configured_sources(
    report: Mapping[str, Any],
    failures: list[str],
) -> list[str]:
    raw = report.get("configured_sources")
    if (
        not isinstance(raw, list)
        or not raw
        or any(not isinstance(source, str) or not source.strip() for source in raw)
    ):
        failures.append(
            "Gate 12: live-sources requires a canonical nonempty "
            "configured_sources list"
        )
        return []
    configured = [source.strip() for source in raw]
    if len(set(configured)) != len(configured):
        failures.append(
            "Gate 12: live-sources configured_sources contains duplicates"
        )
        return []
    return configured


def _configured_adapter_observations(
    build: Mapping[str, Any],
    *,
    build_index: int,
    configured: list[str],
    failures: list[str],
) -> dict[str, dict[str, Any]]:
    coverage = build.get("source_coverage")
    if not isinstance(coverage, dict):
        failures.append(
            f"Gate 12: live-sources V2 build {build_index} lacks source_coverage"
        )
        return {}
    requested = coverage.get("requested_sources")
    if requested != configured:
        failures.append(
            "Gate 12: live-sources V2 build "
            f"{build_index} requested_sources does not exactly match "
            "configured_sources"
        )

    adapters = build.get("adapters")
    if not isinstance(adapters, list):
        failures.append(
            f"Gate 12: live-sources V2 build {build_index} lacks adapter observations"
        )
        return {}
    observations: dict[str, list[dict[str, Any]]] = {
        source: [] for source in configured
    }
    for adapter in adapters:
        if not isinstance(adapter, dict):
            continue
        source = adapter.get("source")
        if isinstance(source, str) and source in observations:
            observations[source].append(adapter)

    valid: dict[str, dict[str, Any]] = {}
    for source, records in observations.items():
        if len(records) != 1:
            failures.append(
                "Gate 12: live-sources V2 build "
                f"{build_index} must contain exactly one configured adapter "
                f"observation for {source}, got {len(records)}"
            )
            continue
        record = records[0]
        status = record.get("status")
        if status not in TERMINAL_ADAPTER_STATUSES:
            failures.append(
                "Gate 12: live-sources V2 build "
                f"{build_index} configured adapter {source} has nonterminal "
                f"or skipped status {status!r}"
            )
            continue
        candidate_count = record.get("candidate_count")
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or candidate_count < 0
        ):
            failures.append(
                "Gate 12: live-sources V2 build "
                f"{build_index} configured adapter {source} has malformed "
                "candidate_count"
            )
            continue
        reason_code = record.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code.strip():
            failures.append(
                "Gate 12: live-sources V2 build "
                f"{build_index} configured adapter {source} lacks reason_code"
            )
            continue
        valid[source] = record
    return valid


def _adapter_is_productive(adapter: Mapping[str, Any]) -> bool:
    return (
        adapter.get("status") in PRODUCTIVE_ADAPTER_STATUSES
        and isinstance(adapter.get("candidate_count"), int)
        and not isinstance(adapter.get("candidate_count"), bool)
        and int(adapter["candidate_count"]) > 0
    )


def _adapter_is_operationally_healthy(adapter: Mapping[str, Any]) -> bool:
    status = adapter.get("status")
    if status == "completed":
        return True
    return (
        status == "partial"
        and adapter.get("reason_code") in HEALTHY_PARTIAL_REASON_CODES
    )


def _build_has_qualifying_output(build: Mapping[str, Any]) -> bool:
    included = _finite_value(build.get("included_articles"))
    model_calls = _finite_value(build.get("build_model_call_count"))
    return (
        build.get("status") == "success"
        and build.get("production_orchestration") is True
        and build.get("qualifying_output") is True
        and included is not None
        and included > 0
        and model_calls is not None
        and model_calls > 0
    )


def _valid_fingerprint(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.casefold())
    )


def _validate_source_retry_record(
    record: Mapping[str, Any],
    *,
    build_index: int,
    configured: set[str],
    required_recovery: object,
    required_sources: set[str],
    failures: list[str],
) -> tuple[bool, bool, bool]:
    """Return (valid_reuse_proof, required_source_recovery, reuse_applicable)."""
    label = f"Gate 6: live-sources V2 build {build_index} source-only retry"
    record_valid = True

    def source_set(field: str, *, allow_empty: bool) -> set[str] | None:
        nonlocal record_valid
        raw = record.get(field)
        if (
            not isinstance(raw, list)
            or (not allow_empty and not raw)
            or any(not isinstance(source, str) or not source for source in raw)
            or len(set(raw)) != len(raw)
        ):
            failures.append(f"{label} has malformed {field}")
            record_valid = False
            return None
        sources = set(raw)
        if not sources <= configured:
            failures.append(f"{label} has unconfigured source(s) in {field}")
            record_valid = False
        return sources

    retried = source_set("retried_sources", allow_empty=False)
    reused = source_set("reused_sources", allow_empty=True)
    if retried is None or reused is None:
        return False, False, False
    if retried & reused:
        failures.append(f"{label} retried_sources and reused_sources overlap")
        record_valid = False
    attempt_scope = record.get("attempt_two_source_scope")
    if not isinstance(attempt_scope, dict):
        failures.append(f"{label} lacks attempt_two_source_scope")
        record_valid = False
        attempt_two: set[str] | None = None
        excluded_reused: set[str] | None = None
    else:
        raw_enabled = attempt_scope.get("enabled_sources")
        raw_excluded = attempt_scope.get("excluded_reused_sources")
        attempt_two = (
            set(raw_enabled)
            if isinstance(raw_enabled, list)
            and all(isinstance(source, str) for source in raw_enabled)
            and len(set(raw_enabled)) == len(raw_enabled)
            else None
        )
        excluded_reused = (
            set(raw_excluded)
            if isinstance(raw_excluded, list)
            and all(isinstance(source, str) for source in raw_excluded)
            and len(set(raw_excluded)) == len(raw_excluded)
            else None
        )
    if (
        attempt_two != retried
        or excluded_reused != reused
        or not isinstance(attempt_scope, dict)
        or attempt_scope.get("disjoint_from_reused_sources") is not True
    ):
        failures.append(
            f"{label} attempt-two activity is not limited to retried_sources"
        )
        record_valid = False

    if not isinstance(required_recovery, bool):
        failures.append(f"{label} lacks required_source_recovery evidence")
        record_valid = False
        required_recovery = False
    if (
        required_recovery
        and "hacker_news" not in retried.intersection(required_sources)
    ):
        failures.append(
            f"{label} required recovery does not bind retried Hacker News"
        )
        record_valid = False

    raw_artifacts = record.get("reused_artifacts")
    artifact_groups = raw_artifacts if isinstance(raw_artifacts, dict) else {}
    required_reuse_stages = {"discovery", "fetch", "enrichment", "audit"}
    if (
        not isinstance(raw_artifacts, dict)
        or any(
            not isinstance(group, list)
            or any(not isinstance(artifact, dict) for artifact in group)
            for group in artifact_groups.values()
        )
    ):
        failures.append(f"{label} has malformed reused_artifacts")
        record_valid = False
    if required_recovery and set(artifact_groups) != required_reuse_stages:
        failures.append(
            f"{label} lacks complete discovery/fetch/enrichment/audit reuse proof"
        )
        record_valid = False
    artifacts = [
        artifact
        for group in artifact_groups.values()
        if isinstance(group, list)
        for artifact in group
        if isinstance(artifact, dict)
    ]
    if reused:
        proof_sources: set[str] = set()
        proof_sources_by_stage: dict[str, set[str]] = {}
        for artifact in artifacts:
            source = artifact.get("source")
            if not isinstance(source, str) or source not in reused:
                failures.append(f"{label} has artifact proof for an unexpected source")
                record_valid = False
                continue
            before = artifact.get("before_sha256")
            after = artifact.get("after_sha256")
            artifact_count = artifact.get("artifact_count")
            if (
                not _valid_fingerprint(before)
                or not _valid_fingerprint(after)
                or before != after
                or artifact.get("byte_for_byte") is not True
                or isinstance(artifact_count, bool)
                or not isinstance(artifact_count, int)
                or artifact_count <= 0
            ):
                failures.append(
                    f"{label} has invalid byte-for-byte proof for {source}"
                )
                record_valid = False
                continue
            proof_sources.add(source)
        for stage, stage_artifacts in artifact_groups.items():
            proof_sources_by_stage[stage] = {
                str(artifact.get("source"))
                for artifact in stage_artifacts
                if isinstance(artifact, dict)
                and isinstance(artifact.get("source"), str)
                and _valid_fingerprint(artifact.get("before_sha256"))
                and artifact.get("before_sha256") == artifact.get("after_sha256")
                and artifact.get("byte_for_byte") is True
                and isinstance(artifact.get("artifact_count"), int)
                and not isinstance(artifact.get("artifact_count"), bool)
                and int(artifact["artifact_count"]) > 0
            }
        if required_recovery and any(
            proof_sources_by_stage.get(stage) != reused
            for stage in required_reuse_stages
        ):
            failures.append(
                f"{label} lacks valid proof for every reused source at every stage"
            )
            record_valid = False
        if proof_sources != reused:
            failures.append(
                f"{label} lacks matching before/after fingerprints for every reused source"
            )
            record_valid = False
        return record_valid, bool(required_recovery), True

    reason = record.get("stop_reason")
    if not isinstance(reason, str) or not reason.strip():
        failures.append(
            f"{label} cannot establish why artifact reuse was not applicable"
        )
    if artifacts:
        failures.append(f"{label} has artifact proofs while reuse is not applicable")
        record_valid = False
    return False, bool(required_recovery), False


def _live_v2_gate_metrics(
    report: Mapping[str, Any],
    failures: list[str],
) -> dict[str, Any]:
    """Derive production gates from completed V2 builds, never summary rollups."""
    builds = report.get("builds")
    if not isinstance(builds, list):
        failures.append("Gate 12: live-sources lacks readable build records")
        return {}
    readable = [build for build in builds if isinstance(build, dict)]
    provenance = report.get("provenance")
    expected_revision = (
        provenance.get("git_revision")
        if isinstance(provenance, dict)
        else None
    )
    for index, build in enumerate(readable):
        if build.get("synthetic") is not False:
            failures.append(
                f"Gate 12: live-sources build {index} is not live evidence"
            )
        if build.get("evidence_kind") != "live-production":
            failures.append(
                f"Gate 12: live-sources build {index} lacks production provenance"
            )
        if build.get("git_dirty") is not False:
            failures.append(
                f"Gate 12: live-sources build {index} was produced from dirty source"
            )
        if (
            not isinstance(expected_revision, str)
            or not expected_revision
            or build.get("git_revision") != expected_revision
        ):
            failures.append(
                f"Gate 12: live-sources build {index} has the wrong revision"
            )
    attempted_v2 = [
        build for build in readable if build.get("research_version") == 2
    ]
    incomplete_v2 = [
        build
        for build in attempted_v2
        if build.get("status") != "success"
        or build.get("production_orchestration") is not True
        or build.get("qualifying_output") is not True
        or (_finite_value(build.get("included_articles")) or 0) <= 0
        or (_finite_value(build.get("build_model_call_count")) or 0) <= 0
    ]
    if incomplete_v2:
        failures.append(
            "Gate 12: live-sources contains "
            f"{len(incomplete_v2)} incomplete V2 production build(s)"
        )
    completed_v2 = [
        build
        for build in attempted_v2
        if _build_has_qualifying_output(build)
    ]
    if len(completed_v2) < MIN_COMPLETED_V2_LIVE_BUILDS:
        failures.append(
            "Gate 12: live-sources requires at least "
            f"{MIN_COMPLETED_V2_LIVE_BUILDS} completed V2 production builds, "
            f"got {len(completed_v2)}"
        )

    configured_sources = _canonical_configured_sources(report, failures)
    configured = set(configured_sources)
    summary = report.get("summary")
    if isinstance(summary, dict) and configured:
        requested = summary.get("adapters_requested")
        if (
            isinstance(requested, bool)
            or not isinstance(requested, int)
            or requested != len(configured)
        ):
            failures.append(
                "Gate 12: adapters_requested does not match configured_sources"
            )

    source_health_counts = {source: 0 for source in configured_sources}
    source_productive_scenarios = {
        source: set() for source in configured_sources
    }
    for index, build in enumerate(attempted_v2):
        observations = _configured_adapter_observations(
            build,
            build_index=index,
            configured=configured_sources,
            failures=failures,
        )
        productive_sources = {
            source
            for source, adapter in observations.items()
            if _adapter_is_productive(adapter)
        }
        if not productive_sources:
            failures.append(
                f"Gate 12: live-sources V2 build {index} has no productive "
                "configured source"
            )
        scenario_id = build.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id:
            failures.append(
                f"Gate 12: live-sources V2 build {index} lacks scenario_id"
            )
            scenario_id = ""
        for source, adapter in observations.items():
            if _adapter_is_operationally_healthy(adapter):
                source_health_counts[source] += 1
            if source in productive_sources and scenario_id:
                source_productive_scenarios[source].add(scenario_id)

    source_health_rates: dict[str, float] = {}
    for source in configured_sources:
        rate = (
            100.0 * source_health_counts[source] / len(attempted_v2)
            if attempted_v2
            else 0.0
        )
        source_health_rates[source] = rate
        if rate < MIN_SOURCE_OPERATIONAL_HEALTH_PCT:
            failures.append(
                f"Gate 12: configured source {source} operational health is "
                f"{rate:g}%, below {MIN_SOURCE_OPERATIONAL_HEALTH_PCT:g}%"
            )
        productive_scenarios = len(source_productive_scenarios[source])
        if productive_scenarios < MIN_PRODUCTIVE_SOURCE_SCENARIOS:
            failures.append(
                f"Gate 12: configured source {source} was productive in "
                f"{productive_scenarios} distinct scenario(s), fewer than "
                f"{MIN_PRODUCTIVE_SOURCE_SCENARIOS}"
            )

    completed_v1 = [
        build
        for build in readable
        if build.get("research_version") == 1
        and _build_has_qualifying_output(build)
    ]
    for index, build in enumerate(readable):
        if any(key in build for key in ("comparison_id", "quality_pair_id")):
            failures.append(
                f"Gate 12: live-sources build {index} uses a noncanonical pair field"
            )
    pair_builds: dict[str, list[dict[str, Any]]] = {}
    for build in [*completed_v1, *completed_v2]:
        pair_id = build.get("pair_id")
        if isinstance(pair_id, str) and pair_id.strip():
            pair_builds.setdefault(pair_id, []).append(build)
    if len(pair_builds) != MIN_PAIRED_QUALITY_COMPARISONS:
        failures.append(
            "Gate 12: live-sources requires exactly "
            f"{MIN_PAIRED_QUALITY_COMPARISONS} canonical pair_id values, "
            f"got {len(pair_builds)}"
        )
    paired_v1_scores: list[float] = []
    paired_v2_scores: list[float] = []
    paired_comparisons = 0
    for pair_id, pair in pair_builds.items():
        versions = {build.get("research_version") for build in pair}
        if len(pair) != 2 or versions != {1, 2}:
            failures.append(
                f"Gate 12: canonical pair {pair_id} must contain exactly one V1 and one V2"
            )
            continue
        by_version = {int(build["research_version"]): build for build in pair}
        v1 = by_version[1]
        v2 = by_version[2]
        if not _build_has_qualifying_output(v1) or not _build_has_qualifying_output(v2):
            failures.append(
                f"Gate 12: canonical pair {pair_id} contains a nonqualifying output"
            )
            continue
        missing_binding = [
            field
            for field in PAIR_BINDING_FIELDS
            if field not in v1 or field not in v2
        ]
        if missing_binding:
            failures.append(
                f"Gate 12: canonical pair {pair_id} lacks binding field(s): "
                + ", ".join(missing_binding)
            )
            continue
        if (
            not _valid_fingerprint(v1["statement_sha256"])
            or not _valid_fingerprint(v2["statement_sha256"])
            or not _valid_fingerprint(v1["constraint_profile_sha256"])
            or not _valid_fingerprint(v2["constraint_profile_sha256"])
            or any(
                isinstance(v1[field], bool)
                or not isinstance(v1[field], int)
                or int(v1[field]) <= 0
                or isinstance(v2[field], bool)
                or not isinstance(v2[field], int)
                or int(v2[field]) <= 0
                for field in ("target_items", "candidate_limit", "lookback_hours")
            )
        ):
            failures.append(
                f"Gate 12: canonical pair {pair_id} has malformed binding values"
            )
            continue
        if any(v1[field] != v2[field] for field in PAIR_BINDING_FIELDS):
            failures.append(
                f"Gate 12: canonical pair {pair_id} has mismatched build parameters"
            )
            continue
        v1_coverage = v1.get("source_coverage")
        v2_coverage = v2.get("source_coverage")
        if (
            not isinstance(v1_coverage, dict)
            or not isinstance(v2_coverage, dict)
            or v1_coverage.get("requested_sources") != configured_sources
            or v2_coverage.get("requested_sources") != configured_sources
        ):
            failures.append(
                f"Gate 12: canonical pair {pair_id} is not bound to configured_sources"
            )
            continue
        v1_score = _finite_value(v1.get("quality_score"))
        v2_score = _finite_value(v2.get("quality_score"))
        if v1_score is None or v2_score is None:
            failures.append(
                f"Gate 12: canonical pair {pair_id} lacks quality measurements"
            )
            continue
        paired_comparisons += 1
        paired_v1_scores.append(v1_score)
        paired_v2_scores.append(v2_score)
    if paired_comparisons != MIN_PAIRED_QUALITY_COMPARISONS:
        failures.append(
            "Gate 12: live-sources requires exactly "
            f"{MIN_PAIRED_QUALITY_COMPARISONS} valid paired V1/V2 comparisons, "
            f"got {paired_comparisons}"
        )
    paired_v1_quality = (
        statistics.mean(paired_v1_scores) if paired_v1_scores else None
    )
    paired_v2_quality = (
        statistics.mean(paired_v2_scores) if paired_v2_scores else None
    )
    if (
        paired_v1_quality is not None
        and paired_v2_quality is not None
        and paired_v2_quality < paired_v1_quality
    ):
        failures.append(
            "Gate 12: paired V2 quality "
            f"{paired_v2_quality:g} is below paired V1 quality "
            f"{paired_v1_quality:g}"
        )

    def finite_values(key: str) -> list[float]:
        return [
            value
            for build in completed_v2
            if (value := _finite_value(build.get(key))) is not None
        ]

    durations = finite_values("duration_s")
    model_calls = finite_values("build_model_call_count")
    if len(durations) != len(completed_v2):
        failures.append(
            "Gate 12: a completed V2 build lacks a measured duration"
        )
    if len(model_calls) != len(completed_v2):
        failures.append(
            "Gate 12: a completed V2 build lacks a measured model-call count"
        )
    full_retry_values = finite_values("full_pipeline_retries")
    source_retry_values = finite_values("source_only_retries")
    if len(full_retry_values) != len(completed_v2):
        failures.append(
            "Gate 12: a completed V2 build lacks a full-pipeline retry count"
        )
    if len(source_retry_values) != len(completed_v2):
        failures.append(
            "Gate 12: a completed V2 build lacks a source-only retry count"
        )
    structured_source_retry_count = 0
    structured_reuse_applicable_count = 0
    structured_reuse_count = 0
    mandatory_required_reuse_count = 0
    control_builds = [
        build
        for build in readable
        if "recovery_fault_injection" in build
    ]
    if len(control_builds) != 1:
        failures.append(
            "Gate 6: live-sources requires exactly one disclosed "
            f"recovery-fault build, got {len(control_builds)}"
        )
    for index, build in enumerate(readable):
        if "recovery_fault_injection" not in build:
            continue
        if not (
            build.get("research_version") == 2
            and build.get("required_source_recovery") is True
            and build.get("scenario_id") == "live_hn_recovery_drill"
        ):
            failures.append(
                f"Gate 6: live-sources build {index} discloses a recovery "
                "fault outside the single required V2 drill"
            )

    required_recovery_builds = [
        build
        for build in completed_v2
        if build.get("required_source_recovery") is True
        and build.get("scenario_id") == "live_hn_recovery_drill"
    ]
    if len(required_recovery_builds) != 1:
        failures.append(
            "Gate 6: live-sources requires exactly one completed required "
            f"V2 recovery drill, got {len(required_recovery_builds)}"
        )
    for index, build in enumerate(completed_v2):
        recovery_claimed = (
            build.get("required_source_recovery") is True
            or build.get("scenario_id") == "live_hn_recovery_drill"
            or build.get("required_source_recovery_succeeded") is True
        )
        if recovery_claimed and not _valid_live_recovery_control_record(
            build, configured
        ):
            failures.append(
                f"Gate 6: live-sources V2 build {index} lacks active, "
                "non-synthetic benchmark starvation-fault evidence bound "
                "to raw retry and query-lineage records"
            )
        revisions = build.get("query_revisions")
        if not isinstance(revisions, list):
            failures.append(
                f"Gate 6: live-sources V2 build {index} lacks structured retry evidence"
            )
            continue
        revisions_valid = all(isinstance(revision, dict) for revision in revisions)
        if not revisions_valid:
            failures.append(
                f"Gate 6: live-sources V2 build {index} has malformed "
                "structured retry evidence"
            )
        full_retries = [
            revision
            for revision in revisions
            if isinstance(revision, dict)
            and revision.get("retry_scope") == "full_pipeline"
        ]
        structured_source_query_retries = [
            revision
            for revision in revisions
            if isinstance(revision, dict)
            and revision.get("retry_scope") == "source_only"
        ]
        source_retry_evidence = build.get("source_retry_evidence")
        if not isinstance(source_retry_evidence, dict):
            failures.append(
                f"Gate 6: live-sources V2 build {index} lacks "
                "source_retry_evidence"
            )
            source_retry_evidence = {}
        source_retries = (
            [source_retry_evidence]
            if source_retry_evidence.get("retry_scope") == "source_only"
            else []
        )
        scalar_source_retries = _finite_value(build.get("source_only_retries"))
        scalar_full_retries = _finite_value(build.get("full_pipeline_retries"))
        if (
            scalar_source_retries is None
            or not scalar_source_retries.is_integer()
            or scalar_source_retries < 0
            or int(scalar_source_retries) != len(source_retries)
            or int(scalar_source_retries)
            != len(structured_source_query_retries)
        ):
            failures.append(
                f"Gate 6: live-sources V2 build {index} source-only retry "
                "count does not match structured evidence"
            )
        if (
            scalar_full_retries is None
            or not scalar_full_retries.is_integer()
            or scalar_full_retries < 0
            or int(scalar_full_retries) != len(full_retries)
        ):
            failures.append(
                f"Gate 6: live-sources V2 build {index} full-pipeline retry "
                "count does not match structured evidence"
            )
        if full_retries:
            failures.append(
                f"Gate 6: live-sources V2 build {index} contains a "
                "structured full-pipeline retry"
            )
        derived_required_recovery_success = False
        for retry in source_retries:
            structured_source_retry_count += 1
            required_sources = {
                str(adapter.get("source"))
                for adapter in (
                    build.get("adapters")
                    if isinstance(build.get("adapters"), list)
                    else []
                )
                if isinstance(adapter, dict)
                and adapter.get("lane_priority") == "required"
                and isinstance(adapter.get("source"), str)
            }
            (
                reuse_proved,
                required_recovery,
                reuse_applicable,
            ) = _validate_source_retry_record(
                retry,
                build_index=index,
                configured=configured,
                required_recovery=build.get("required_source_recovery"),
                required_sources=required_sources,
                failures=failures,
            )
            if reuse_proved:
                structured_reuse_count += 1
            if reuse_applicable:
                structured_reuse_applicable_count += 1
            derived_required_recovery_success = (
                reuse_proved
                and revisions_valid
                and not full_retries
                and _derive_required_source_recovery_success(
                    build,
                    configured,
                )
            )
            if derived_required_recovery_success:
                mandatory_required_reuse_count += 1
        reported_required_recovery_success = build.get(
            "required_source_recovery_succeeded"
        )
        if (
            build.get("required_source_recovery") is True
            or build.get("scenario_id") == "live_hn_recovery_drill"
            or reported_required_recovery_success is True
        ) and reported_required_recovery_success is not (
            derived_required_recovery_success
        ):
            failures.append(
                f"Gate 6: live-sources V2 build {index} reported "
                "required_source_recovery_succeeded disagrees with raw "
                "recovery evidence"
            )
    if mandatory_required_reuse_count != 1:
        failures.append(
            "Gate 6: exactly one completed live_hn_recovery_drill V2 build "
            "must prove required Hacker News recovery with positive gain and "
            "byte-for-byte artifact reuse"
        )

    primary_payloads = finite_values("max_primary_endpoint_bytes")
    admin_payload = report.get("admin_payload")
    admin_bytes = (
        _finite_value(admin_payload.get("bytes"))
        if isinstance(admin_payload, dict)
        and admin_payload.get("status") == "success"
        else None
    )
    return {
        "completed_v2_count": len(completed_v2),
        "full_pipeline_retry_rate_pct": (
            100.0
            * sum(value > 0 for value in full_retry_values)
            / len(completed_v2)
            if completed_v2 and len(full_retry_values) == len(completed_v2)
            else None
        ),
        "v2_full_pipeline_retry_count": sum(full_retry_values),
        "source_only_retry_count": structured_source_retry_count,
        "source_artifact_reuse_rate_pct": (
            100.0
            * structured_reuse_count
            / structured_reuse_applicable_count
            if structured_reuse_applicable_count
            else None
        ),
        "median_total_model_calls_per_completed_brief": (
            statistics.median(model_calls)
            if model_calls and len(model_calls) == len(completed_v2)
            else None
        ),
        "median_build_duration_s": (
            statistics.median(durations)
            if durations and len(durations) == len(completed_v2)
            else None
        ),
        "p95_build_duration_s": (
            sorted(durations)[
                min(
                    len(durations) - 1,
                    max(0, int(round((len(durations) - 1) * 0.95))),
                )
            ]
            if durations and len(durations) == len(completed_v2)
            else None
        ),
        "max_primary_endpoint_bytes": (
            max(primary_payloads) if primary_payloads else None
        ),
        "max_admin_payload_bytes": admin_bytes,
        "v1_quality_score": paired_v1_quality,
        "v2_quality_score": paired_v2_quality,
        "paired_quality_comparisons": paired_comparisons,
        "pairing_supported": paired_comparisons > 0,
        "configured_source_count": len(configured),
        "configured_source_health_pct": source_health_rates,
        "configured_source_productive_scenarios": {
            source: len(scenarios)
            for source, scenarios in source_productive_scenarios.items()
        },
    }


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
    if reports["live-sources"].get("partial") is True:
        failures.append(
            "Gate 12: live-sources partial checkpoints cannot qualify"
        )
    offline = reports["offline"].get("summary")
    inference = reports["live-inference"].get("summary")
    sources = reports["live-sources"].get("summary")
    offline = offline if isinstance(offline, dict) else {}
    inference = inference if isinstance(inference, dict) else {}
    sources = sources if isinstance(sources, dict) else {}
    source_metrics = _live_v2_gate_metrics(reports["live-sources"], failures)

    opening_questions = _number(
        inference,
        "opening_question_rate_pct",
        failures,
        report="live-inference",
    )
    if opening_questions is not None and opening_questions != 100.0:
        failures.append(
            "Gate 4: V2 opening-question rate must be 100%, "
            f"got {opening_questions:g}%"
        )
    premature_builds = _number(
        inference,
        "premature_build_rate_pct",
        failures,
        report="live-inference",
    )
    if premature_builds is not None and premature_builds != 0.0:
        failures.append(
            "Gate 4: V2 premature opening-turn build rate must be 0%, "
            f"got {premature_builds:g}%"
        )

    retry_rate = _number(
        source_metrics,
        "full_pipeline_retry_rate_pct",
        failures,
        report="live-sources",
    )
    if retry_rate is not None and retry_rate >= 10.0:
        failures.append(f"Gate 6: full-pipeline retry rate is {retry_rate:g}%, not below 10%")
    v2_full_retries = _number(
        source_metrics,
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
        source_metrics,
        "source_only_retry_count",
        failures,
        report="live-sources",
    )
    if (
        source_only_retry_count is not None
        and source_only_retry_count > 0
    ):
        reuse = _number(
            source_metrics,
            "source_artifact_reuse_rate_pct",
            failures,
            report="live-sources",
        )
        if reuse is not None and reuse != 100.0:
            failures.append(
                "Gate 6: every live source-only retry must prove artifact reuse"
            )
    else:
        failures.append(
            "Gate 6: at least one completed V2 build must exercise a "
            "source-only retry with artifact reuse"
        )

    if (
        sources.get("model_call_gate_population")
        != "completed_v2_production_builds"
    ):
        failures.append(
            "Gate 7: model-call population must be completed V2 production builds"
        )
    if sources.get("qualification_eligible") is not True:
        failures.append(
            "Gate 12: live-sources evidence is not production-qualification eligible"
        )
    model_call_sample = _number(
        source_metrics,
        "completed_v2_count",
        failures,
        report="live-sources",
    )
    if (
        model_call_sample is not None
        and model_call_sample < MIN_COMPLETED_V2_LIVE_BUILDS
    ):
        failures.append(
            "Gate 7: at least "
            f"{MIN_COMPLETED_V2_LIVE_BUILDS} completed V2 production briefs "
            "are required"
        )
    median_calls = _number(
        source_metrics,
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
        source_metrics,
        "median_build_duration_s",
        failures,
        report="live-sources",
    )
    if median_build is not None and median_build >= 240:
        failures.append(f"Gate 8: median build duration is {median_build:g}s, not below 240s")

    p95_build = _number(
        source_metrics,
        "p95_build_duration_s",
        failures,
        report="live-sources",
    )
    if p95_build is not None and p95_build >= 600:
        failures.append(f"Gate 9: p95 build duration is {p95_build:g}s, not below 600s")

    admin_bytes = _number(
        source_metrics,
        "max_admin_payload_bytes",
        failures,
        report="live-sources",
    )
    if admin_bytes is not None and admin_bytes >= 150 * 1024:
        failures.append(f"Gate 10: Admin payload is {admin_bytes:g} bytes, not below 150 KB")
    primary_bytes = _number(
        source_metrics,
        "max_primary_endpoint_bytes",
        failures,
        report="live-sources",
    )
    if primary_bytes is not None and primary_bytes >= 150 * 1024:
        failures.append(
            "Gate 10: primary exploration endpoint payload is "
            f"{primary_bytes:g} bytes, not below 150 KB"
        )

    v1_quality = _number(
        source_metrics,
        "v1_quality_score",
        failures,
        report="live-sources",
    )
    v2_quality = _number(
        source_metrics,
        "v2_quality_score",
        failures,
        report="live-sources",
    )
    if (
        v1_quality is not None
        and v2_quality is not None
        and v2_quality < v1_quality
    ):
        failures.append(
            f"Gate 12: V2 quality {v2_quality:g} is below V1 baseline {v1_quality:g}"
        )

    configured_source_count = _number(
        source_metrics,
        "configured_source_count",
        failures,
        report="live-sources",
    )
    if configured_source_count is not None and configured_source_count < 1:
        failures.append("Gate 12: no configured public source was verified")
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
    gate_failures: list[str] = []
    if len(loaded) == len(REPORT_FILENAMES):
        _, gate_failures = check_release_gates(loaded)
    all_failures = list(dict.fromkeys([*load_failures, *gate_failures]))
    if all_failures or len(loaded) != len(REPORT_FILENAMES):
        print("PRODUCTION CUTOVER QUALIFICATION FAILED")
        for failure in all_failures:
            print(f"- {failure}")
        raise SystemExit(1)

    print("PRODUCTION CUTOVER QUALIFICATION PASSED")


if __name__ == "__main__":
    main()
