#!/usr/bin/env python3
"""Numerical release gate verifier for Agentic 0.2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.benchmark_agentic_v2 import run_benchmark_suite  # noqa: E402


def check_release_gates(results: dict) -> tuple[bool, list[str]]:
    failures = []

    zero_q_rate = results.get("zero_question_rate", 0.0)
    if zero_q_rate < 0.70:
        failures.append(f"Zero-question rate {zero_q_rate:.1%} is below 70% threshold")

    canned_calls = results.get("canned_calls", 0)
    if canned_calls > 0:
        failures.append(f"Canned interview calls count {canned_calls} exceeds 0 threshold")

    silent_fallbacks = results.get("silent_fallbacks", 0)
    if silent_fallbacks > 0:
        failures.append(f"Silent fallback calls count {silent_fallbacks} exceeds 0 threshold")

    constraint_preservation = results.get("constraint_preservation", 1.0)
    if constraint_preservation < 1.0:
        failures.append(f"Constraint preservation {constraint_preservation:.1%} is below 100%")

    retry_rate = results.get("retry_rate", 0.0)
    if retry_rate >= 0.10:
        failures.append(f"Full pipeline retry rate {retry_rate:.1%} exceeds 10% threshold")

    median_duration = results.get("median_duration_s", 0.0)
    if median_duration > 240:
        failures.append(f"Median build duration {median_duration:.1f}s exceeds 240s threshold")

    return len(failures) == 0, failures


def main():
    parser = argparse.ArgumentParser(description="Agentic 0.2 Release Gate Verifier")
    parser.parse_args()

    print("=== Agentic 0.2 Release Gate Validation ===")
    results = run_benchmark_suite(mode="offline")

    passed, failures = check_release_gates(results)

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
