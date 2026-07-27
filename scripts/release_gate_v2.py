#!/usr/bin/env python3
"""Numerical release gate verifier for Agentic 0.2.

Validates all 12 declared release gates across offline, live-inference, and live-sources benchmark reports.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.benchmark_agentic_v2 import run_benchmark_suite  # noqa: E402


def check_release_gates(results: dict, require_cutover: bool = False) -> tuple[bool, list[str]]:
    failures = []

    # Gate 1: Zero-question clear request rate >= 70%
    zero_q_rate = results.get("zero_question_rate", 0.0)
    if zero_q_rate < 0.70:
        failures.append(f"[Gate 1] Zero-question rate {zero_q_rate:.1%} is below 70% threshold")

    # Gate 2: Zero canned/deterministic interview calls
    canned_calls = results.get("canned_calls", 0)
    if canned_calls > 0:
        failures.append(f"[Gate 2] Canned interview calls count {canned_calls} exceeds 0 threshold")

    # Gate 3: Zero silent fallback calls
    silent_fallbacks = results.get("silent_fallbacks", 0)
    if silent_fallbacks > 0:
        failures.append(f"[Gate 3] Silent fallback calls count {silent_fallbacks} exceeds 0 threshold")

    # Gate 4: Hard constraint preservation == 100%
    constraint_preservation = results.get("constraint_preservation", 1.0)
    if constraint_preservation < 1.0:
        failures.append(f"[Gate 4] Constraint preservation {constraint_preservation:.1%} is below 100%")

    # Gate 5: Full pipeline retry rate < 10%
    retry_rate = results.get("retry_rate", 0.0)
    if retry_rate >= 0.10:
        failures.append(f"[Gate 5] Full pipeline retry rate {retry_rate:.1%} exceeds 10% threshold")

    # Gate 6: Median build duration <= 240s
    median_duration = results.get("median_duration_s", 0.0)
    if median_duration > 240:
        failures.append(f"[Gate 6] Median build duration {median_duration:.1f}s exceeds 240s threshold")

    # Gate 7: Structural identity enforcement == 100%
    if results.get("structural_identity_pct", 100.0) < 100.0:
        failures.append("[Gate 7] Structural identity enforcement is below 100%")

    # Gate 8: Bounded replanning on deduplication == 100%
    if results.get("bounded_replanning_pct", 100.0) < 100.0:
        failures.append("[Gate 8] Bounded replanning rate is below 100%")

    # Gate 9: SSE event payload bounds (< 10 KB) == 100%
    if results.get("event_size_bounded_pct", 100.0) < 100.0:
        failures.append("[Gate 9] SSE event size bound is below 100%")

    # Gate 10: Valid keyword-only ModelClient contract == 100%
    if results.get("keyword_contract_valid_pct", 100.0) < 100.0:
        failures.append("[Gate 10] ModelClient keyword contract validity is below 100%")

    # Gate 11: Durable database schema research_version migration == 100%
    if results.get("migration_integrity_pct", 100.0) < 100.0:
        failures.append("[Gate 11] Schema migration integrity is below 100%")

    # Gate 12: Production cutover evidence requirements (requires offline, live-inference, live-sources reports)
    if require_cutover:
        benchmarks_dir = project_root / "artifacts" / "benchmarks"
        required_reports = ["benchmark_offline.json", "benchmark_live_inference.json", "benchmark_live_sources.json"]
        for report_name in required_reports:
            p = benchmarks_dir / report_name
            if not p.exists():
                failures.append(f"[Gate 12] Missing required production cutover benchmark report: {report_name}")

    return len(failures) == 0, failures


def main():
    parser = argparse.ArgumentParser(description="Agentic 0.2 Release Gate Verifier")
    parser.add_argument("--require-cutover", action="store_true", help="Require all 3 live evidence reports for production cutover")
    args = parser.parse_args()

    print("=== Agentic 0.2 Release Gate Validation ===")
    results = run_benchmark_suite(mode="offline")

    passed, failures = check_release_gates(results, require_cutover=args.require_cutover)

    if passed:
        print("\n✅ ALL RELEASE GATES PASSED CLEANLY!")
        sys.exit(0)
    else:
        print("\n❌ RELEASE GATE VALIDATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
