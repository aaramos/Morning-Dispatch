#!/usr/bin/env python3
"""Fail-closed release qualification for Morning Dispatch Agentic 0.2."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.benchmark_agentic_v2 import run_benchmark_suite  # noqa: E402

BENCHMARK_DIR = project_root / "artifacts" / "benchmarks"
REQUIRED_REPORTS = {
    "offline": BENCHMARK_DIR / "benchmark_offline.json",
    "live-inference": BENCHMARK_DIR / "benchmark_live_inference.json",
    "live-sources": BENCHMARK_DIR / "benchmark_live_sources.json",
}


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


def _load_report(mode: str, failures: list[str]) -> Dict[str, Any] | None:
    path = REQUIRED_REPORTS[mode]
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
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        failures.append(f"Gate 12: {path.name} lacks execution provenance")
        return None
    if provenance.get("mode") != mode:
        failures.append(f"Gate 12: {path.name} provenance mode mismatch")
    if not provenance.get("started_at") or not provenance.get("completed_at"):
        failures.append(f"Gate 12: {path.name} lacks execution timestamps")
    if provenance.get("git_revision") != _git_revision():
        failures.append(f"Gate 12: {path.name} was not produced from the current revision")
    if mode != "offline" and provenance.get("synthetic") is not False:
        failures.append(f"Gate 12: {path.name} is not verified live evidence")
    if mode == "offline" and provenance.get("synthetic") is not True:
        failures.append(f"Gate 12: {path.name} does not disclose deterministic execution")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        failures.append(f"Gate 12: {path.name} lacks a summary object")
        return None
    return report


def check_offline_qualification(report: Dict[str, Any]) -> list[str]:
    failures: list[str] = []
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return ["offline: missing summary"]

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

    median_calls = _number(
        inference,
        "median_model_calls",
        failures,
        report="live-inference",
    )
    if median_calls is not None and median_calls > 20:
        failures.append(f"Gate 7: median model calls is {median_calls:g}, above 20")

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
    loaded: Dict[str, Dict[str, Any]] = {}
    for mode in REQUIRED_REPORTS:
        report = _load_report(mode, load_failures)
        if report is not None:
            loaded[mode] = report
    if load_failures or len(loaded) != len(REQUIRED_REPORTS):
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
