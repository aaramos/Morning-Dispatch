#!/usr/bin/env python3
"""Evidence-producing benchmarks for Morning Dispatch Agentic 0.2.

Offline mode executes production orchestration with deterministic injected
dependencies. Live modes make real model or public-source calls. All modes use
an isolated temporary database and disclose provenance in the report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.agents.discovery.registry import default_source_registry  # noqa: E402
from backend.agents.discovery.types import SourceAdapterContext, TopicProfile  # noqa: E402
from backend.agents.research.planner import plan_next_action  # noqa: E402
from backend.agents.research.policy import apply_strategy_delta  # noqa: E402
from backend.agents.research.search_controller import run_adaptive_source_search  # noqa: E402
from backend.agents.research.types import (  # noqa: E402
    ChangeAuthority,
    PlannerActionKind,
    SearchStrategyVersion,
    StrategyDelta,
)
from backend.app.core.config import get_settings, reset_settings_cache  # noqa: E402
from backend.app.db.database import init_database  # noqa: E402
from backend.app.db.research import (  # noqa: E402
    create_research_session,
    list_uncertainties,
)
from backend.app.services.exploration_executor import execute_exploration_build  # noqa: E402
from backend.app.services.research_events import format_sse_message  # noqa: E402
from backend.app.services.research_session import (  # noqa: E402
    start_research_session_service,
    submit_user_response_service,
)
from backend.tests.fixtures.agentic_v2.scenarios import (  # noqa: E402
    BenchmarkScenario,
    load_benchmark_scenarios,
)

REPORT_VERSION = "0.2.1"
PRIVATE_SOURCE_NAMES = {"gmail", "collections", "podcasts"}
DEFAULT_PUBLIC_LIVE_SOURCES = ("hacker_news", "academic")
_FORBIDDEN_V2_INTERVIEW_SYMBOLS = (
    "_QUESTION_VARIANTS",
    "_deterministic_question",
    "_refinement_reply_with_required_question",
    "_astream_fallback",
)


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Could not capture benchmark revision metadata: {' '.join(args)}"
        )
    return result.stdout.strip()


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def _isolated_runtime() -> Iterator[Path]:
    original = {
        name: os.environ.get(name)
        for name in (
            "MORNING_DISPATCH_DATA_DIR",
            "MORNING_DISPATCH_DB_PATH",
            "MORNING_DISPATCH_MODEL_SETTINGS_PATH",
        )
    }
    current_settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="dispatch-agentic-benchmark-") as raw_dir:
        root = Path(raw_dir)
        os.environ["MORNING_DISPATCH_DATA_DIR"] = str(root)
        os.environ["MORNING_DISPATCH_DB_PATH"] = str(root / "benchmark.sqlite3")
        os.environ["MORNING_DISPATCH_MODEL_SETTINGS_PATH"] = str(
            current_settings.model_settings_path
        )
        reset_settings_cache()
        init_database()
        try:
            yield root
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            reset_settings_cache()


def _provenance(*, mode: str, synthetic: bool, started_at: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "synthetic": synthetic,
        "started_at": started_at,
        "completed_at": _timestamp(),
        "git_revision": _git_value("rev-parse", "HEAD"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
        "host_execution": "local",
    }


def _percent(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 3) if denominator else 0.0


def _percentile(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * percentile))))
    return float(ordered[index])


def _scenario_model(scenario: BenchmarkScenario):
    calls = 0

    async def call(_system: str, _prompt: str) -> str:
        nonlocal calls
        calls += 1
        if scenario.mock_model_behavior == "outage":
            raise RuntimeError("synthetic model outage")
        if scenario.expected_questions_count and calls == 1:
            kind = (
                "subtopic_focus"
                if "subtopic" in " ".join(scenario.expected_uncertainty_ids)
                else "depth_preference"
            )
            target = "subtopic" if kind == "subtopic_focus" else "depth"
            return json.dumps(
                {
                    "action": "ask",
                    "uncertainty": {
                        "kind": kind,
                        "target": target,
                        "purpose_key": f"{kind}_benchmark",
                        "question": (
                            "Which subtopic would materially change the search?"
                            if kind == "subtopic_focus"
                            else "Should the brief prioritize technical depth or a concise overview?"
                        ),
                        "reason": "The answer changes retrieval and ranking.",
                        "expected_information_gain": 0.8,
                    },
                    "summary": "One material uncertainty remains.",
                }
            )
        return json.dumps(
            {
                "action": "start_build",
                "profile_patch": {
                    "scope": scenario.request,
                    "search_queries": [scenario.request],
                },
                "summary": "The request is sufficiently clear to build.",
            }
        )

    call.count = lambda: calls  # type: ignore[attr-defined]
    return call


async def _offline_scenario(scenario: BenchmarkScenario) -> Dict[str, Any]:
    started = time.perf_counter()
    model = _scenario_model(scenario)
    response = await start_research_session_service(
        statement=scenario.request,
        profile_override={
            "statement": scenario.request,
            "must_have_terms": ["benchmark-required"],
            "source_selection": {"web_search": True},
            "_explicit_user_fields": ["must_have_terms", "source_selection"],
        },
        llm_call=model,
    )
    session = response["session"]
    action = response["first_action"]
    questions = 1 if action.action_kind == PlannerActionKind.ASK else 0
    if action.uncertainty and scenario.answers:
        response = await submit_user_response_service(
            session_id=session["session_id"],
            user_text=scenario.answers[0],
            uncertainty_id=action.uncertainty.id,
            llm_call=model,
        )
        action = response["action"]
        session = response["session"]

    fixture_results = next(iter(scenario.mock_source_results.values()), None)
    if not isinstance(fixture_results, list):
        fixture_results = [
            {
                "title": f"{scenario.title} result {index}",
                "url": f"https://example.invalid/{scenario.id}/{index}",
                "score": 0.8,
            }
            for index in range(max(3, scenario.expected_min_articles))
        ]
    adapter_calls = 0

    async def adapter(_source: str, query: str) -> List[Dict[str, Any]]:
        nonlocal adapter_calls
        adapter_calls += 1
        return [
            {**dict(item), "query": query}
            for item in fixture_results
            if isinstance(item, dict)
        ]

    async def revise(_source: str, query: str, _observation) -> Dict[str, Any]:
        return {
            "query": f"{query} evidence",
            "mutation_type": "diversify",
            "reason": "Measured source yield requires another evidence angle.",
        }

    observations, attempts = await run_adaptive_source_search(
        session_id=session["session_id"],
        source="web_search",
        initial_query=scenario.request,
        adapter_func=adapter,
        max_rounds=3,
        query_revision_call=revise,
    )
    execution = execute_exploration_build(
        exploration_id=f"offline-{scenario.id}",
        selected_sources={"web_search": True},
        discovery_results={"web_search": fixture_results},
        target_count=max(1, scenario.expected_min_articles),
    )
    uncertainties = list_uncertainties(session["session_id"])
    identities = {
        (uncertainty.kind.value, uncertainty.target, uncertainty.purpose_key)
        for uncertainty in uncertainties
    }
    event = format_sse_message(
        "question_asked",
        session["session_id"],
        {
            "summary": "x" * 20_000,
            "question": "y" * 20_000,
            "reason": "z" * 20_000,
        },
    )
    return {
        "id": scenario.id,
        "status": "blocked" if action.action_kind == PlannerActionKind.REPORT_BLOCKER else "success",
        "terminal_action": action.action_kind.value,
        "questions_asked": questions,
        "repeated_purposes": max(0, len(uncertainties) - len(identities)),
        "model_calls": model.count(),  # type: ignore[attr-defined]
        "source_query_attempts": len(attempts),
        "query_revisions": max(0, len(attempts) - 1),
        "full_pipeline_retries": 0,
        "source_adapter_calls": adapter_calls,
        "fetched_articles": observations[-1].result_count if observations else 0,
        "included_articles": execution["final_included_count"],
        "duration_s": round(time.perf_counter() - started, 6),
        "max_sse_event_bytes": len(event.encode("utf-8")),
    }


def _constraint_preservation_measurement() -> float:
    current = SearchStrategyVersion(
        version_id="benchmark-v1",
        topic_id="benchmark-topic",
        version_number=1,
        created_at=_timestamp(),
        profile_snapshot={
            "keywords": ["benchmark-required"],
            "must_have_terms": ["benchmark-required"],
            "source_selection": {"web_search": True},
            "_explicit_user_fields": ["must_have_terms", "source_selection"],
        },
        is_active=True,
    )
    changed, _ = apply_strategy_delta(
        current,
        StrategyDelta(
            remove_keywords=["benchmark-required"],
            adjust_sources={"web_search": False},
            weight_adjustments={"web_search": 0.0},
        ),
        ChangeAuthority.AGENT,
    )
    preserved = (
        "benchmark-required" in changed.profile_snapshot.get("keywords", [])
        and changed.profile_snapshot.get("source_selection", {}).get("web_search") is True
        and "web_search" not in changed.query_configs.get("source_weights", {})
    )
    return 100.0 if preserved else 0.0


def _canned_interview_reference_count() -> int:
    paths = [
        repo_root / "backend" / "agents" / "research",
        repo_root / "backend" / "app" / "services" / "research_session.py",
        repo_root / "backend" / "app" / "services" / "research_stream.py",
    ]
    count = 0
    for path in paths:
        files = path.rglob("*.py") if path.is_dir() else (path,)
        for file_path in files:
            text = file_path.read_text(encoding="utf-8")
            count += sum(text.count(symbol) for symbol in _FORBIDDEN_V2_INTERVIEW_SYMBOLS)
    return count


async def _run_offline(scenarios: List[BenchmarkScenario]) -> Dict[str, Any]:
    started_at = _timestamp()
    with _isolated_runtime():
        results = [await _offline_scenario(scenario) for scenario in scenarios]
    clear_results = [
        result
        for result, scenario in zip(results, scenarios, strict=True)
        if scenario.expected_questions_count == 0
        and scenario.mock_model_behavior != "outage"
    ]
    durations = [float(result["duration_s"]) for result in results]
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "offline",
        "summary": {
            "total_scenarios": len(results),
            "zero_question_clear_request_rate_pct": _percent(
                sum(result["questions_asked"] == 0 for result in clear_results),
                len(clear_results),
            ),
            "canned_calls": _canned_interview_reference_count(),
            "silent_fallbacks": sum(
                1
                for result, scenario in zip(results, scenarios, strict=True)
                if scenario.mock_model_behavior == "outage"
                and result["terminal_action"] != PlannerActionKind.REPORT_BLOCKER.value
            ),
            "repeated_purposes": sum(result["repeated_purposes"] for result in results),
            "hard_constraint_preservation_pct": _constraint_preservation_measurement(),
            "full_pipeline_retry_rate_pct": _percent(
                sum(int(result.get("full_pipeline_retries", 0)) > 0 for result in results),
                len(results),
            ),
            "median_model_calls": statistics.median(
                [int(result["model_calls"]) for result in results]
            ),
            "median_build_duration_s": statistics.median(durations),
            "p95_build_duration_s": _percentile(durations, 0.95),
            "max_sse_event_bytes": max(result["max_sse_event_bytes"] for result in results),
        },
        "scenarios": results,
    }
    report["provenance"] = _provenance(
        mode="offline",
        synthetic=True,
        started_at=started_at,
    )
    return report


async def _run_live_inference(
    scenarios: List[BenchmarkScenario],
) -> Dict[str, Any]:
    started_at = _timestamp()
    results: List[Dict[str, Any]] = []
    with _isolated_runtime():
        for scenario in scenarios:
            if scenario.mock_model_behavior == "outage":
                continue
            session = create_research_session(
                scenario.request,
                {"statement": scenario.request},
            )
            started = time.perf_counter()
            action = await plan_next_action(
                session_id=session["session_id"],
                statement=scenario.request,
                profile=session["profile"],
                resolved_uncertainty_ids=[],
            )
            elapsed_s = time.perf_counter() - started
            results.append(
                {
                    "id": scenario.id,
                    "expected_clear": scenario.expected_questions_count == 0,
                    "action_kind": action.action_kind.value,
                    "questions_asked": int(action.action_kind == PlannerActionKind.ASK),
                    "valid": action.action_kind != PlannerActionKind.REPORT_BLOCKER,
                    "model_calls": int(action.metrics.get("model_calls", 0)),
                    "repairs": int(action.metrics.get("repairs", 0)),
                    "duplicate_replans": int(action.metrics.get("duplicate_replans", 0)),
                    "prompt_tokens": int(action.metrics.get("prompt_tokens", 0)),
                    "completion_tokens": int(action.metrics.get("completion_tokens", 0)),
                    "model_total_ms": int(action.metrics.get("total_ms", 0)),
                    "wall_clock_s": round(elapsed_s, 3),
                }
            )
    clear = [result for result in results if result["expected_clear"]]
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-inference",
        "summary": {
            "total_scenarios": len(results),
            "successful_model_actions": sum(result["valid"] for result in results),
            "zero_question_clear_request_rate_pct": _percent(
                sum(result["questions_asked"] == 0 for result in clear),
                len(clear),
            ),
            "repeated_purposes": sum(result["duplicate_replans"] for result in results),
            "median_model_calls": statistics.median(
                [result["model_calls"] for result in results]
            ) if results else 0,
            "median_inference_duration_s": statistics.median(
                [result["wall_clock_s"] for result in results]
            ) if results else 0,
            "p95_inference_duration_s": _percentile(
                [result["wall_clock_s"] for result in results],
                0.95,
            ),
            "total_prompt_tokens": sum(result["prompt_tokens"] for result in results),
            "total_completion_tokens": sum(result["completion_tokens"] for result in results),
            "repair_rate_pct": _percent(
                sum(result["repairs"] > 0 for result in results),
                len(results),
            ),
        },
        "scenarios": results,
    }
    report["provenance"] = _provenance(
        mode="live-inference",
        synthetic=False,
        started_at=started_at,
    )
    return report


async def _run_live_sources(source_names: List[str]) -> Dict[str, Any]:
    started_at = _timestamp()
    forbidden = sorted(set(source_names) & PRIVATE_SOURCE_NAMES)
    if forbidden:
        raise ValueError(
            "Private sources require explicit application-level authorization and "
            f"cannot run in this benchmark: {', '.join(forbidden)}"
        )
    registry = default_source_registry()
    adapters = {
        adapter.name: adapter
        for adapter in registry.adapters()
        if adapter.name in source_names
    }
    missing = sorted(set(source_names) - set(adapters))
    if missing:
        raise ValueError(f"Unknown public source adapter(s): {', '.join(missing)}")

    results: List[Dict[str, Any]] = []
    with _isolated_runtime():
        session = create_research_session(
            "Current open-source AI agent research",
            {},
        )
        for source_name in source_names:
            adapter = adapters[source_name]
            profile = TopicProfile.from_dict(
                {
                    "statement": "Current open-source AI agent research",
                    "scope": "Open-source AI agent frameworks and evaluations",
                    "search_queries": ["open source AI agent framework evaluation"],
                    "source_queries": {
                        source_name: ["open source AI agent framework evaluation"]
                    },
                    "source_selection": {source_name: True},
                }
            )
            context = SourceAdapterContext(
                exploration_id=f"live-source-{source_name}",
                lookback_hours=24 * 365,
                candidate_limit=10,
            )

            async def call_adapter(
                _source: str,
                query: str,
                *,
                selected_adapter=adapter,
            ) -> List[Dict[str, Any]]:
                query_profile = TopicProfile.from_dict(
                    {
                        **profile.to_dict(),
                        "search_queries": [query],
                        "source_queries": {source_name: [query]},
                    }
                )
                candidates = await selected_adapter.query(query_profile, context)
                return [
                    {
                        "title": candidate.payload.metadata.get("title")
                        or candidate.payload.raw_text[:160],
                        "url": candidate.payload.original_url,
                        "score": candidate.score,
                    }
                    for candidate in candidates
                ]

            started = time.perf_counter()
            try:
                observations, attempts = await run_adaptive_source_search(
                    session_id=session["session_id"],
                    source=source_name,
                    initial_query=profile.query_for_source(source_name),
                    adapter_func=call_adapter,
                    max_rounds=2,
                )
                results.append(
                    {
                        "source": source_name,
                        "status": "success",
                        "duration_s": round(time.perf_counter() - started, 3),
                        "query_attempts": len(attempts),
                        "query_revisions": max(0, len(attempts) - 1),
                        "result_count": observations[-1].result_count if observations else 0,
                        "unique_urls": observations[-1].unique_urls if observations else 0,
                        "topic_relevance": observations[-1].topic_relevance if observations else 0.0,
                        "lineage": [
                            {
                                "attempt_id": attempt.attempt_id,
                                "parent_attempt_id": attempt.parent_attempt_id,
                                "query": attempt.query,
                                "mutation_type": attempt.mutation_type,
                                "measured_count": attempt.measured_count,
                            }
                            for attempt in attempts
                        ],
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "source": source_name,
                        "status": "failed",
                        "duration_s": round(time.perf_counter() - started, 3),
                        "error_type": type(exc).__name__,
                    }
                )
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-sources",
        "summary": {
            "adapters_requested": len(source_names),
            "adapters_succeeded": sum(result["status"] == "success" for result in results),
            "total_results": sum(int(result.get("result_count", 0)) for result in results),
            "total_query_attempts": sum(int(result.get("query_attempts", 0)) for result in results),
            "total_query_revisions": sum(int(result.get("query_revisions", 0)) for result in results),
            "median_source_duration_s": statistics.median(
                [float(result["duration_s"]) for result in results]
            ) if results else 0,
        },
        "sources": results,
    }
    report["provenance"] = _provenance(
        mode="live-sources",
        synthetic=False,
        started_at=started_at,
    )
    return report


def run_benchmark_suite(mode: str = "offline") -> Dict[str, Any]:
    scenarios = load_benchmark_scenarios()
    if mode == "offline":
        return asyncio.run(_run_offline(scenarios))
    if mode == "live-inference":
        return asyncio.run(_run_live_inference(scenarios))
    if mode == "live-sources":
        return asyncio.run(_run_live_sources(list(DEFAULT_PUBLIC_LIVE_SOURCES)))
    raise ValueError(f"Unsupported benchmark mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Morning Dispatch Agentic 0.2 benchmark")
    parser.add_argument(
        "--mode",
        choices=("offline", "live-inference", "live-sources"),
        default="offline",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--sources",
        default=",".join(DEFAULT_PUBLIC_LIVE_SOURCES),
        help="Comma-separated public adapters for live-sources mode",
    )
    args = parser.parse_args()
    scenarios = load_benchmark_scenarios()
    if args.mode == "offline":
        report = asyncio.run(_run_offline(scenarios))
    elif args.mode == "live-inference":
        report = asyncio.run(_run_live_inference(scenarios))
    else:
        source_names = [
            value.strip()
            for value in args.sources.split(",")
            if value.strip()
        ]
        report = asyncio.run(_run_live_sources(source_names))

    output = args.output or (
        repo_root
        / "artifacts"
        / "benchmarks"
        / f"benchmark_{args.mode.replace('-', '_')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark completed: {args.mode}")
    print(f"Report: {output}")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
