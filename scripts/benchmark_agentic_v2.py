#!/usr/bin/env python3
"""Evidence-producing benchmarks for Morning Dispatch Agentic 0.2.

Offline mode executes production orchestration with deterministic injected
dependencies. Live modes make real model or public-source calls. All modes use
an isolated temporary database and disclose provenance in the report.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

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

REPORT_VERSION = "0.3.0"
PRIVATE_SOURCE_NAMES = {"gmail", "collections", "podcasts"}
DEFAULT_PUBLIC_LIVE_SOURCES = ("hacker_news", "academic")
DEFAULT_EVIDENCE_DIR = repo_root / "runtime" / "release_evidence"
_FORBIDDEN_V2_INTERVIEW_SYMBOLS = (
    "_QUESTION_VARIANTS",
    "_deterministic_question",
    "_refinement_reply_with_required_question",
    "_astream_fallback",
)
_COMPLETED_ADAPTER_STATUSES = {"completed"}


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


def _source_state() -> Dict[str, Any]:
    return {
        "git_revision": _git_value("rev-parse", "HEAD"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
    }


def _require_clean_source(mode: str) -> Dict[str, Any]:
    state = _source_state()
    if state["git_dirty"]:
        raise RuntimeError(
            f"{mode} evidence requires a clean committed source tree; "
            "commit or remove local changes before running it"
        )
    return state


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


def _provenance(
    *,
    mode: str,
    synthetic: bool,
    started_at: str,
    source_state: Mapping[str, Any] | None = None,
    execution_kind: str,
) -> Dict[str, Any]:
    state = dict(source_state or _source_state())
    return {
        "mode": mode,
        "synthetic": synthetic,
        "execution_kind": execution_kind,
        "started_at": started_at,
        "completed_at": _timestamp(),
        "git_revision": state["git_revision"],
        "git_dirty": bool(state["git_dirty"]),
        "host_execution": "local",
        "run_id": str(uuid.uuid4()),
    }


def _percent(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 3) if denominator else 0.0


def _percentile(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * percentile))))
    return float(ordered[index])


def _mean(values: Iterable[float]) -> float | None:
    numbers = list(values)
    if not numbers:
        return None
    return round(statistics.mean(numbers), 6)


def _query_evidence(query: str) -> Dict[str, Any]:
    """Record query lineage without retaining potentially sensitive query text."""
    normalized = " ".join(str(query or "").split())
    return {
        "sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "characters": len(normalized),
    }


def _safe_error(exc: BaseException) -> Dict[str, str]:
    """Return bounded error evidence without messages, paths, tokens, or tracebacks."""
    return {"error_type": type(exc).__name__[:120]}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically publish a complete report in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_temp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(raw_temp_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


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
        execution_kind="deterministic-production-components",
    )
    return report


async def _run_live_inference(
    scenarios: List[BenchmarkScenario],
) -> Dict[str, Any]:
    started_at = _timestamp()
    source_state = _require_clean_source("live-inference")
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
            "total_model_calls": sum(result["model_calls"] for result in results),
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
            "total_model_ms": sum(result["model_total_ms"] for result in results),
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
        source_state=source_state,
        execution_kind="live-model-planner",
    )
    return report


def _build_quality_score(
    *,
    included: int,
    unresolved: int,
    dropped: int,
    requested_sources: int,
    completed_sources: int,
    target_items: int,
) -> tuple[float, Dict[str, float]]:
    """Apply one version-neutral rubric to observed production build statistics."""
    considered = included + unresolved + dropped
    components = {
        "target_coverage": min(1.0, included / max(1, target_items)),
        "resolved_yield": included / max(1, considered),
        "source_completion": completed_sources / max(1, requested_sources),
    }
    return round(statistics.mean(components.values()), 6), {
        key: round(value, 6) for key, value in components.items()
    }


def _strategy_repair_evidence(progress: Mapping[str, Any]) -> List[Dict[str, Any]]:
    evidence: List[Dict[str, Any]] = []
    repairs = progress.get("strategy_repairs")
    if not isinstance(repairs, list):
        return evidence
    for raw_repair in repairs:
        if not isinstance(raw_repair, dict):
            continue
        before = raw_repair.get("before_search_queries")
        after = raw_repair.get("after_search_queries")
        evidence.append(
            {
                "attempt": int(raw_repair.get("attempt") or 0),
                "retry_attempt": int(raw_repair.get("retry_attempt") or 0),
                "retry_scope": "full_pipeline",
                "source_artifact_reuse_observed": False,
                "trigger": str(raw_repair.get("trigger") or "unknown")[:80],
                "changed": bool(raw_repair.get("changed")),
                "before": [
                    _query_evidence(str(query))
                    for query in before
                    if isinstance(query, str)
                ] if isinstance(before, list) else [],
                "after": [
                    _query_evidence(str(query))
                    for query in after
                    if isinstance(query, str)
                ] if isinstance(after, list) else [],
            }
        )
    return evidence


async def _run_production_build(
    *,
    research_version: int,
    source_names: List[str],
) -> Dict[str, Any]:
    """Run the real production exploration orchestration in the isolated database."""
    from backend.agents.discovery.types import TopicProfile
    from backend.app.db import database
    from backend.app.services import explore

    topic_id = f"live-source-v{research_version}-{uuid.uuid4()}"
    source_selection = {name: True for name in source_names}
    target_items = 6
    profile = TopicProfile.from_dict(
        {
            "topic_id": topic_id,
            "statement": "Current open-source AI agent research",
            "scope": "Open-source AI agent frameworks and evaluations",
            "search_queries": ["open source AI agent framework evaluation"],
            "source_queries": {
                name: ["open source AI agent framework evaluation"]
                for name in source_names
            },
            "source_selection": source_selection,
            "content_limits": {"target_items": target_items},
        }
    )
    database.upsert_topic_profile(profile.to_dict())
    exploration = database.create_exploration(
        topic_id=topic_id,
        mode="show_now",
        source_selection=source_selection,
        research_version=research_version,
    )
    exploration_id = str(exploration["exploration_id"])
    started = time.perf_counter()
    try:
        result = await explore._run_exploration(
            topic_id,
            mode="show_now",
            source_selection=source_selection,
            candidate_limit=20,
            lookback_hours=24 * 365,
            existing_exploration=exploration,
        )
        duration_s = round(time.perf_counter() - started, 3)
        persisted = database.get_exploration(exploration_id) or {}
        if result is None or persisted.get("status") != "complete":
            raise RuntimeError("production exploration did not complete")
        progress = persisted.get("progress")
        if not isinstance(progress, dict):
            progress = {}
        brief = result.get("brief")
        stats = brief.get("stats") if isinstance(brief, dict) else None
        if not isinstance(stats, dict):
            raise RuntimeError("production exploration did not produce build statistics")
        discovery = result.get("discovery")
        statuses = discovery.get("statuses") if isinstance(discovery, dict) else None
        if not isinstance(statuses, list):
            statuses = []
        adapter_evidence = [
            {
                "source": str(status.get("name") or "")[:80],
                "status": str(status.get("status") or "unknown")[:80],
                "candidate_count": int(status.get("candidate_count") or 0),
                "elapsed_ms": int(status.get("elapsed_ms") or 0),
            }
            for status in statuses
            if isinstance(status, dict)
        ]
        completed_sources = sum(
            evidence["status"] in _COMPLETED_ADAPTER_STATUSES
            for evidence in adapter_evidence
        )
        included = int(stats.get("included_article_count") or 0)
        unresolved = int(stats.get("unresolved_count") or 0)
        dropped = int(stats.get("dropped_count") or 0)
        quality_score, quality_components = _build_quality_score(
            included=included,
            unresolved=unresolved,
            dropped=dropped,
            requested_sources=len(source_names),
            completed_sources=completed_sources,
            target_items=target_items,
        )
        repairs = _strategy_repair_evidence(progress)
        return {
            "research_version": research_version,
            "status": "success",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": duration_s,
            "full_pipeline_retries": len(repairs),
            "included_articles": included,
            "unresolved_articles": unresolved,
            "dropped_articles": dropped,
            "quality_score": quality_score,
            "quality_components": quality_components,
            "adapters": adapter_evidence,
            "query_revisions": repairs,
        }
    except Exception as exc:
        return {
            "research_version": research_version,
            "status": "failed",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": round(time.perf_counter() - started, 3),
            "full_pipeline_retries": 0,
            **_safe_error(exc),
        }


async def _measure_admin_initial_payload() -> Dict[str, Any]:
    """Measure the serialized response emitted by the real Admin status handler."""
    from starlette.requests import Request

    from backend.app.api.admin import admin_status

    request = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/admin/status",
            "raw_path": b"/api/admin/status",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8000),
            "root_path": "",
        }
    )
    started = time.perf_counter()
    try:
        payload = await admin_status(request)
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        return {
            "endpoint": "/api/admin/status",
            "status": "success",
            "bytes": len(encoded),
            "duration_s": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        return {
            "endpoint": "/api/admin/status",
            "status": "failed",
            "bytes": None,
            "duration_s": round(time.perf_counter() - started, 3),
            **_safe_error(exc),
        }


def summarize_live_source_evidence(
    builds: List[Mapping[str, Any]],
    admin_measurement: Mapping[str, Any],
    *,
    adapters_requested: int,
) -> Dict[str, Any]:
    """Derive every gate metric exclusively from observed build records."""
    completed = [
        build
        for build in builds
        if build.get("status") == "success"
        and build.get("production_orchestration") is True
    ]
    durations = [float(build["duration_s"]) for build in completed]
    version_scores = {
        version: [
            float(build["quality_score"])
            for build in completed
            if build.get("research_version") == version
        ]
        for version in (1, 2)
    }
    completed_adapter_names = {
        str(adapter.get("source"))
        for build in completed
        for adapter in (
            build.get("adapters")
            if isinstance(build.get("adapters"), list)
            else []
        )
        if isinstance(adapter, dict)
        and adapter.get("status") in _COMPLETED_ADAPTER_STATUSES
    }
    return {
        "builds_requested": len(builds),
        "builds_completed": len(completed),
        "adapters_requested": adapters_requested,
        "adapters_succeeded": len(completed_adapter_names),
        "full_pipeline_retry_rate_pct": _percent(
            sum(int(build.get("full_pipeline_retries") or 0) > 0 for build in builds),
            len(builds),
        ),
        "median_build_duration_s": (
            round(float(statistics.median(durations)), 6) if durations else None
        ),
        "p95_build_duration_s": (
            round(_percentile(durations, 0.95), 6) if durations else None
        ),
        "max_admin_payload_bytes": (
            int(admin_measurement["bytes"])
            if admin_measurement.get("status") == "success"
            and isinstance(admin_measurement.get("bytes"), int)
            else None
        ),
        "v1_quality_score": _mean(version_scores[1]),
        "v2_quality_score": _mean(version_scores[2]),
    }


async def _run_live_sources(source_names: List[str]) -> Dict[str, Any]:
    started_at = _timestamp()
    source_state = _require_clean_source("live-sources")
    forbidden = sorted(set(source_names) & PRIVATE_SOURCE_NAMES)
    if forbidden:
        raise ValueError(
            "Private sources require explicit application-level authorization and "
            f"cannot run in this benchmark: {', '.join(forbidden)}"
        )
    if not source_names:
        raise ValueError("At least one public source adapter is required")

    # Validate configured names through the same registry used by production.
    from backend.agents.discovery.registry import default_source_registry

    available = {adapter.name for adapter in default_source_registry().adapters()}
    missing = sorted(set(source_names) - available)
    if missing:
        raise ValueError(f"Unknown public source adapter(s): {', '.join(missing)}")

    with _isolated_runtime():
        builds = [
            await _run_production_build(
                research_version=version,
                source_names=source_names,
            )
            for version in (1, 2)
        ]
        admin_measurement = await _measure_admin_initial_payload()
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-sources",
        "summary": summarize_live_source_evidence(
            builds,
            admin_measurement,
            adapters_requested=len(source_names),
        ),
        "builds": builds,
        "admin_payload": admin_measurement,
    }
    report["provenance"] = _provenance(
        mode="live-sources",
        synthetic=False,
        started_at=started_at,
        source_state=source_state,
        execution_kind="live-sources-production-build",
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
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help=(
            "Directory for reports when --output is omitted "
            f"(default: {DEFAULT_EVIDENCE_DIR})"
        ),
    )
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
        args.evidence_dir
        / f"benchmark_{args.mode.replace('-', '_')}.json"
    )
    _atomic_write_json(output, report)
    print(f"Benchmark completed: {args.mode}")
    print(f"Report: {output}")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
