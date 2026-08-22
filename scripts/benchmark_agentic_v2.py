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
import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Iterator, List, Mapping
from unittest.mock import patch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.agents.research.planner import plan_next_action  # noqa: E402
from backend.agents.research.policy import apply_strategy_delta  # noqa: E402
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
from backend.app.services.research_events import format_sse_message  # noqa: E402
from backend.app.services.research_session import (  # noqa: E402
    start_research_session_service,
    submit_user_response_service,
)
from backend.tests.fixtures.agentic_v2.scenarios import (  # noqa: E402
    BenchmarkScenario,
    LiveSourceScenario,
    load_benchmark_scenarios,
    load_live_source_scenarios,
)

REPORT_VERSION = "0.7.0"
PRIVATE_SOURCE_NAMES = {"gmail", "collections", "podcasts"}
DEFAULT_PUBLIC_LIVE_SOURCES = ("google_news", "hacker_news")
DEFAULT_EVIDENCE_DIR = repo_root / "runtime" / "release_evidence"
PRODUCTION_V2_BUILD_COUNT = 20
PRODUCTION_PAIRED_BUILD_COUNT = 3
SMOKE_V2_BUILD_COUNT = 2
SMOKE_PAIRED_BUILD_COUNT = 1
MAX_SMOKE_V2_BUILD_COUNT = 3
MAX_SMOKE_PAIRED_BUILD_COUNT = 1
_FORBIDDEN_V2_INTERVIEW_SYMBOLS = (
    "_QUESTION_VARIANTS",
    "_deterministic_question",
    "_refinement_reply_with_required_question",
    "_astream_fallback",
)
_COMPLETED_ADAPTER_STATUSES = {"completed"}
_PARTIAL_ADAPTER_STATUSES = {"partial"}
_FAILED_ADAPTER_STATUSES = {"failed", "timed_out", "error", "skipped"}
_LIVE_HN_RECOVERY_SCENARIO = "live_hn_recovery_drill"
_LIVE_HN_FAULT_TYPE = "live_candidate_starvation"
_LIVE_HN_FAULT_SCOPE = "initial_discovery_hacker_news"
_LIBRARIAN_STRUCTURAL_ISSUES = {
    "payload_not_object",
    "top_level_fields",
    "items_not_array",
    "item_count",
    "item_not_object",
    "item_fields",
    "id_not_string",
    "title",
    "summary",
    "keywords",
    "content_type",
    "id_order",
    "parse_error",
    "schema_error",
    "invalid_response",
}


@dataclass(frozen=True)
class LiveSourceBuildSpec:
    research_version: int
    scenario: LiveSourceScenario
    sample_id: str
    pair_id: str | None


@dataclass
class _LiveHnRecoveryFault:
    """Benchmark-only filter over real adapter results; never creates candidates."""

    enabled: bool
    configured_scope_sources: tuple[str, ...] = ()
    initial_invocation_count: int = 0
    initial_scope_sources: tuple[str, ...] = ()
    initial_adapter_candidate_count: int = 0
    initial_stable_real_candidate_count: int = 0
    initial_candidate_identity_sha256: tuple[str, ...] = ()
    initial_query_attempt_id_sha256: tuple[str, ...] = ()
    capped_candidate_count: int = 0
    retained_identity_sha256: str | None = None
    cap_applied: bool = False
    retry_invocation_count: int = 0
    retry_scope_sources: tuple[str, ...] = ()
    retry_adapter_candidate_count: int = 0
    retry_stable_real_candidate_count: int = 0
    retry_candidate_identity_sha256: tuple[str, ...] = ()
    retry_query_attempt_id_sha256: tuple[str, ...] = ()
    retry_released: bool = False
    synthetic_candidates_added: int = 0
    unstable_candidate_count: int = 0

    def evidence(self) -> Dict[str, Any]:
        active = (
            self.enabled
            and self.cap_applied
            and self.initial_adapter_candidate_count >= 2
            and self.initial_invocation_count == 1
            and self.retry_invocation_count == 1
            and self.initial_stable_real_candidate_count
            == self.initial_adapter_candidate_count
            and self.capped_candidate_count == 1
            and _valid_sha256(self.retained_identity_sha256)
        )
        return {
            "type": _LIVE_HN_FAULT_TYPE,
            "scope": _LIVE_HN_FAULT_SCOPE,
            "source": "hacker_news",
            "active": active,
            "candidate_origin": "live_hacker_news_adapter",
            "synthetic_candidates_added": self.synthetic_candidates_added,
            "unstable_candidate_count": self.unstable_candidate_count,
            "initial_attempt": {
                "invocation_count": self.initial_invocation_count,
                "scope_sources": list(self.initial_scope_sources),
                "adapter_candidate_count": self.initial_adapter_candidate_count,
                "real_candidate_count": (
                    self.initial_stable_real_candidate_count
                ),
                "candidate_identity_sha256": list(
                    self.initial_candidate_identity_sha256
                ),
                "query_attempt_id_sha256": list(
                    self.initial_query_attempt_id_sha256
                ),
                "capped_candidate_count": self.capped_candidate_count,
                "cap_applied": self.cap_applied,
                "retained_identity_sha256": self.retained_identity_sha256,
            },
            "retry_release": {
                "invocation_count": self.retry_invocation_count,
                "scope": "source_only_retry",
                "scope_sources": list(self.retry_scope_sources),
                "adapter_candidate_count": self.retry_adapter_candidate_count,
                "real_candidate_count": (
                    self.retry_stable_real_candidate_count
                ),
                "candidate_identity_sha256": list(
                    self.retry_candidate_identity_sha256
                ),
                "query_attempt_id_sha256": list(
                    self.retry_query_attempt_id_sha256
                ),
                "released": self.retry_released,
                "cap_applied": False,
            },
        }

def _stable_live_hn_candidate_identity(
    candidate: object,
) -> tuple[str, str] | None:
    adapter = str(getattr(candidate, "adapter", "") or "")
    payload = getattr(candidate, "payload", None)
    metadata = getattr(payload, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    object_id = str(metadata.get("hn_object_id") or "").strip()
    attempt_id = str(metadata.get("adaptive_query_attempt_id") or "").strip()
    if (
        adapter != "hacker_news"
        or str(getattr(payload, "source_type", "") or "")
        != "hacker_news_story"
        or str(getattr(payload, "source_name", "") or "") != "Hacker News"
        or metadata.get("search_provider") != "hacker_news_algolia"
        or metadata.get("synthetic") is True
        or not object_id
        or not attempt_id
    ):
        return None
    return f"hacker_news:{object_id}", attempt_id


def _apply_live_hn_recovery_fault(
    result: object,
    *,
    source_selection: Mapping[str, bool],
    fault: _LiveHnRecoveryFault,
) -> object:
    """Cap only the initial real HN lane; release it for the HN-only retry."""
    if not fault.enabled:
        return result
    from backend.agents.discovery.types import DiscoveryResult

    if not isinstance(result, DiscoveryResult):
        return result
    enabled_sources = tuple(
        sorted(
            source
            for source, enabled in source_selection.items()
            if enabled
        )
    )
    hn_candidates = [
        candidate
        for candidate in result.candidates
        if candidate.adapter == "hacker_news"
    ]
    stable_candidates = [
        (candidate, identity, attempt_id)
        for candidate in hn_candidates
        if (stable_identity := _stable_live_hn_candidate_identity(candidate))
        is not None
        for identity, attempt_id in (stable_identity,)
    ]
    unstable_count = len(hn_candidates) - len(stable_candidates)
    fault.unstable_candidate_count += unstable_count

    if enabled_sources == ("hacker_news",):
        fault.retry_invocation_count += 1
        if fault.retry_invocation_count != 1:
            return result
        fault.retry_scope_sources = enabled_sources
        fault.retry_adapter_candidate_count = len(hn_candidates)
        fault.retry_stable_real_candidate_count = len(stable_candidates)
        fault.retry_candidate_identity_sha256 = tuple(
            hashlib.sha256(identity.encode("utf-8")).hexdigest()
            for _candidate, identity, _attempt_id in stable_candidates
        )
        fault.retry_query_attempt_id_sha256 = tuple(
            sorted(
                {
                    hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
                    for _candidate, _identity, attempt_id in stable_candidates
                }
            )
        )
        fault.retry_released = fault.cap_applied
        return result

    if (
        enabled_sources != fault.configured_scope_sources
        or "hacker_news" not in enabled_sources
        or "google_news" not in enabled_sources
    ):
        return result
    fault.initial_invocation_count += 1
    if fault.initial_invocation_count != 1:
        return result
    fault.initial_scope_sources = enabled_sources
    fault.initial_adapter_candidate_count = len(hn_candidates)
    fault.initial_stable_real_candidate_count = len(stable_candidates)
    fault.initial_candidate_identity_sha256 = tuple(
        hashlib.sha256(identity.encode("utf-8")).hexdigest()
        for _candidate, identity, _attempt_id in stable_candidates
    )
    fault.initial_query_attempt_id_sha256 = tuple(
        sorted(
            {
                hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
                for _candidate, _identity, attempt_id in stable_candidates
            }
        )
    )
    if len(stable_candidates) < 2:
        return result

    retained, stable_identity, _attempt_id = stable_candidates[0]
    candidates = tuple(
        candidate
        for candidate in result.candidates
        if candidate.adapter != "hacker_news" or candidate is retained
    )
    capped_candidate_count = sum(
        candidate.adapter == "hacker_news" for candidate in candidates
    )
    if (
        capped_candidate_count != 1
        or capped_candidate_count >= len(hn_candidates)
    ):
        return result
    fault.capped_candidate_count = capped_candidate_count
    fault.cap_applied = True
    fault.retained_identity_sha256 = hashlib.sha256(
        stable_identity.encode("utf-8")
    ).hexdigest()
    statuses = tuple(
        replace(status, candidate_count=1)
        if status.name == "hacker_news"
        else status
        for status in result.statuses
    )
    return DiscoveryResult(
        profile=result.profile,
        candidates=candidates,
        statuses=statuses,
        exclusions=result.exclusions,
        notes=result.notes,
    )


@contextmanager
def _live_hn_recovery_fault_context(
    explore: object,
    *,
    enabled: bool,
    configured_sources: Iterable[str],
) -> Iterator[_LiveHnRecoveryFault]:
    """Patch only this benchmark call's DiscoveryRunner output boundary."""
    configured_scope = tuple(
        sorted(
            str(source)
            for source in configured_sources
            if isinstance(source, str) and str(source)
        )
    )
    fault = _LiveHnRecoveryFault(
        enabled=enabled,
        configured_scope_sources=configured_scope,
    )
    if not enabled:
        yield fault
        return
    from backend.agents.discovery.types import DiscoveryResult

    original_runner = getattr(explore, "DiscoveryRunner")

    class _FaultInjectingDiscoveryRunner:
        def __init__(self, registry: object) -> None:
            self._delegate = original_runner(registry)

        async def run(self, profile: object, **kwargs: Any) -> object:
            selection = kwargs.get("source_selection")
            if not isinstance(selection, dict):
                selection = getattr(profile, "source_selection", {})
            enabled_sources = tuple(
                sorted(
                    source
                    for source, selected in selection.items()
                    if selected
                )
            )
            callback = kwargs.get("on_adapter_status")
            if (
                callable(callback)
                and enabled_sources == fault.configured_scope_sources
            ):

                def _capped_callback(status: object) -> None:
                    candidate_count = getattr(status, "candidate_count", 0)
                    if (
                        getattr(status, "name", None) == "hacker_news"
                        and isinstance(candidate_count, int)
                        and candidate_count > 1
                    ):
                        status = replace(status, candidate_count=1)
                    callback(status)

                kwargs["on_adapter_status"] = _capped_callback
            original_adaptive = getattr(
                self._delegate,
                "_run_adapter_adaptive",
                None,
            )
            if not callable(original_adaptive):
                result = await self._delegate.run(profile, **kwargs)
                return _apply_live_hn_recovery_fault(
                    result,
                    source_selection=selection,
                    fault=fault,
                )

            async def _faulting_adaptive(
                adapter: object,
                adapter_profile: object,
                context: object,
                callback: object = None,
                fresh_search: bool = False,
            ) -> object:
                result = await original_adaptive(
                    adapter,
                    adapter_profile,
                    context,
                    callback=callback,
                    fresh_search=fresh_search,
                )
                if getattr(adapter, "name", None) != "hacker_news":
                    return result
                candidates, status, final_query = result
                raw_result = DiscoveryResult(
                    profile=adapter_profile,
                    candidates=tuple(candidates),
                    statuses=(status,),
                )
                observed = _apply_live_hn_recovery_fault(
                    raw_result,
                    source_selection=selection,
                    fault=fault,
                )
                return (
                    list(observed.candidates),
                    observed.statuses[0],
                    final_query,
                )

            setattr(
                self._delegate,
                "_run_adapter_adaptive",
                _faulting_adaptive,
            )
            try:
                return await self._delegate.run(profile, **kwargs)
            finally:
                setattr(
                    self._delegate,
                    "_run_adapter_adaptive",
                    original_adaptive,
                )

    with patch.object(
        explore,
        "DiscoveryRunner",
        _FaultInjectingDiscoveryRunner,
    ):
        yield fault


def _should_enable_live_hn_recovery_fault(
    *,
    research_version: int,
    required_source_recovery: bool,
    scenario_id: str,
    synthetic: bool,
) -> bool:
    return (
        research_version == 2
        and required_source_recovery
        and scenario_id == _LIVE_HN_RECOVERY_SCENARIO
        and synthetic is False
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


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_error(exc: BaseException) -> Dict[str, str]:
    """Return bounded error evidence without messages, paths, tokens, or tracebacks."""
    return {"error_type": type(exc).__name__[:120]}


def _safe_identifier(value: object, fallback: str) -> str:
    normalized = re.sub(
        r"[^a-z0-9_.-]+",
        "_",
        str(value or "").strip().casefold(),
    ).strip("_")
    return normalized[:80] or fallback


def _resolve_live_source_counts(
    *,
    qualification_profile: str,
    v2_build_count: int | None,
    paired_build_count: int | None,
) -> tuple[int, int]:
    if qualification_profile not in {"production", "smoke"}:
        raise ValueError("live-source profile must be 'production' or 'smoke'")
    if qualification_profile == "production":
        v2_count = (
            PRODUCTION_V2_BUILD_COUNT if v2_build_count is None else int(v2_build_count)
        )
        pair_count = (
            PRODUCTION_PAIRED_BUILD_COUNT
            if paired_build_count is None
            else int(paired_build_count)
        )
        if v2_count < PRODUCTION_V2_BUILD_COUNT:
            raise ValueError(
                f"production qualification requires at least "
                f"{PRODUCTION_V2_BUILD_COUNT} V2 builds"
            )
        if pair_count < PRODUCTION_PAIRED_BUILD_COUNT:
            raise ValueError(
                f"production qualification requires at least "
                f"{PRODUCTION_PAIRED_BUILD_COUNT} paired V1/V2 builds"
            )
    else:
        v2_count = (
            SMOKE_V2_BUILD_COUNT if v2_build_count is None else int(v2_build_count)
        )
        pair_count = (
            SMOKE_PAIRED_BUILD_COUNT
            if paired_build_count is None
            else int(paired_build_count)
        )
        if not 1 <= v2_count <= MAX_SMOKE_V2_BUILD_COUNT:
            raise ValueError(
                f"smoke runs require 1-{MAX_SMOKE_V2_BUILD_COUNT} V2 builds"
            )
        if not 0 <= pair_count <= MAX_SMOKE_PAIRED_BUILD_COUNT:
            raise ValueError(
                f"smoke runs allow at most {MAX_SMOKE_PAIRED_BUILD_COUNT} "
                "paired V1/V2 build"
            )
    if pair_count > v2_count:
        raise ValueError("paired build count cannot exceed V2 build count")
    return v2_count, pair_count


def _live_source_build_matrix(
    scenarios: List[LiveSourceScenario],
    *,
    v2_build_count: int,
    paired_build_count: int,
) -> List[LiveSourceBuildSpec]:
    if not scenarios:
        raise ValueError("live-source qualification requires scenarios")
    builds: List[LiveSourceBuildSpec] = []
    seen_by_scenario: Dict[str, int] = {}
    for index in range(v2_build_count):
        scenario = scenarios[index % len(scenarios)]
        sample_number = seen_by_scenario.get(scenario.id, 0) + 1
        seen_by_scenario[scenario.id] = sample_number
        sample_id = f"{scenario.id}-sample-{sample_number:02d}"
        pair_id = f"live-pair-{index + 1:03d}" if index < paired_build_count else None
        if pair_id:
            builds.append(
                LiveSourceBuildSpec(
                    research_version=1,
                    scenario=scenario,
                    sample_id=sample_id,
                    pair_id=pair_id,
                )
            )
        builds.append(
            LiveSourceBuildSpec(
                research_version=2,
                scenario=scenario,
                sample_id=sample_id,
                pair_id=pair_id,
            )
        )
    return builds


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
        if calls == 1:
            kind = (
                "subtopic_focus"
                if "subtopic" in " ".join(scenario.expected_uncertainty_ids)
                else "goal_or_decision"
            )
            target = "subtopic" if kind == "subtopic_focus" else "intended_outcome"
            return json.dumps(
                {
                    "action": "ask",
                    "uncertainty": {
                        "kind": kind,
                        "target": target,
                        "purpose_key": f"{kind}_benchmark",
                        "question": (
                            "Within quantum computing developments, which area would "
                            "make this research most useful to you?"
                            if kind == "subtopic_focus"
                            else (
                                f"What do you want to be able to decide or do after "
                                f"reading research about {scenario.request.rstrip('.')}?"
                            )
                        ),
                        "reason": "The answer changes retrieval and ranking.",
                        "expected_information_gain": 0.8,
                    },
                    "profile_patch": {
                        "search_queries": [scenario.request],
                    },
                    "summary": "I understand the topic and need the intended outcome.",
                }
            )
        if scenario.id == "scenario_04_paraphrased_interview" and calls == 2:
            return json.dumps(
                {
                    "action": "ask",
                    "uncertainty": {
                        "kind": "subtopic_focus",
                        "target": "different-model-key",
                        "purpose_key": "new_key_same_information_need",
                        "question": (
                            "Would hardware qubit progress be the preferred focus?"
                        ),
                        "reason": "The answer changes retrieval and ranking.",
                        "expected_information_gain": 0.8,
                    },
                    "summary": "A follow-up focus question remains.",
                }
            )
        return json.dumps(
            {
                "action": "start_build",
                "profile_patch": {
                    "scope": scenario.request,
                    "search_queries": [
                        scenario.answers[0]
                        if scenario.answers
                        else scenario.request
                    ],
                },
                "summary": "The request is sufficiently clear to build.",
            }
        )

    call.count = lambda: calls  # type: ignore[attr-defined]
    return call


_BENCHMARK_SOURCE_TYPES = {
    "web_search": "web_search",
    "google_news": "gmail_link",
    "foreign_media": "foreign_web",
    "collections": "collection_chunk",
    "academic": "academic_paper",
    "regulatory": "regulatory_filing",
    "hacker_news": "hacker_news_story",
    "reddit": "reddit_post",
}


class _DeterministicSourceAdapter:
    """Offline-only adapter injected into the real DiscoveryRunner."""

    def __init__(
        self,
        *,
        source: str,
        scenario: BenchmarkScenario,
    ) -> None:
        from backend.agents.discovery.types import CostProfile

        self.name = source
        self.scenario = scenario
        self.cost_profile = CostProfile(
            label="deterministic-benchmark",
            timeout_seconds=2.0,
        )
        self.good_for = ("deterministic_qualification",)
        self.calls = 0

    async def query(self, profile, _context):
        from backend.agents.digestor.base import NormalizedPayload
        from backend.agents.discovery.types import Candidate

        self.calls += 1
        behavior = self.scenario.mock_source_results.get(self.name)
        items = _fixture_results_for_call(
            behavior,
            call_number=self.calls,
            query=profile.query_for_source(self.name),
        )
        candidates = []
        for index, raw_item in enumerate(items):
            item = dict(raw_item)
            title = str(item.get("title") or f"{self.name} evidence {index + 1}")
            snippet = str(item.get("snippet") or item.get("summary") or title)
            url = str(
                item.get("url")
                or f"https://{self.name}.example/{self.scenario.id}/{index}"
            )
            source_type = _BENCHMARK_SOURCE_TYPES.get(
                self.name,
                "reddit_post",
            )
            metadata = {
                "title": title,
                "benchmark_adapter": self.name,
                "story_cluster_id": url,
                "authority_tier": "primary" if index < 3 else "secondary",
                "entities": ["benchmark-required"],
                "facets": list(profile.subtopics),
            }
            if self.name == "google_news":
                metadata.update(
                    {
                        "search_query": profile.query_for_source(self.name),
                        "search_provider": "google_news_rss",
                    }
                )
            raw_text_parts = [
                title,
                snippet,
                "benchmark-required",
                snippet,
                "This deterministic evidence is long enough for production "
                "quality and relevance checks.",
            ]
            if float(item.get("score") or 0.0) >= 0.2:
                raw_text_parts.append(self.scenario.request)
            raw_text = " ".join(raw_text_parts)
            payload = NormalizedPayload(
                id=f"{self.scenario.id}-{self.name}-{index}-{hashlib.sha256(url.encode()).hexdigest()[:8]}",
                source_type=source_type,
                source_name=f"{self.name} deterministic fixture",
                original_url=url,
                published_at=datetime.now(UTC).isoformat(),
                raw_text=raw_text,
                metadata=metadata,
            )
            candidates.append(
                Candidate(
                    adapter=self.name,
                    payload=payload,
                    score=float(item.get("score") or 0.0),
                    reason=title,
                )
            )
        return candidates

    async def fetch(self, candidate):
        return candidate.payload


class _DeterministicModelClient:
    """Schema-valid offline inference injected into production agent stages."""

    def __init__(self, agent: str) -> None:
        self.agent = agent
        self.calls = 0
        self.config = SimpleNamespace(model=f"deterministic-{agent}")

    async def complete_json(self, *, system: str, prompt: str, **_kwargs):
        self.calls += 1
        if self.agent == "translation":
            request = json.loads(prompt)
            body = str(request.get("body") or "")
            title = str(request.get("title") or "Translated benchmark evidence")
            return {
                "can_translate": True,
                "confidence": "high",
                "detected_language": (
                    str(request.get("source_language_hint") or "fr")[:2]
                ),
                "title_en": f"Translated: {title}"[:220],
                "body_en": (
                    "English translation of the deterministic foreign-media "
                    f"fixture. {body}"
                ),
                "drop_reason": "",
            }
        if self.agent == "librarian":
            request = json.loads(prompt)
            return {
                "items": [
                    {
                        "id": str(item["id"]),
                        "title": (
                            f"Benchmark evidence: "
                            f"{str(item.get('title') or item['id'])}"
                        )[:180],
                        "summary": (
                            "Grounded deterministic summary preserving the "
                            "benchmark-required evidence."
                        ),
                        "keywords": ["benchmark-required", "evidence"],
                        "content_type": "article",
                    }
                    for item in request.get("items", [])
                    if isinstance(item, dict) and "id" in item
                ]
            }
        if self.agent == "source_audit":
            indexes = sorted(
                {int(value) for value in re.findall(r'"index"\s*:\s*(\d+)', prompt)}
            )
            return {
                "decisions": [
                    {
                        "index": index,
                        "decision": "include",
                        "confidence": 0.99,
                        "constraint_failures": [],
                        "reason": "Deterministic benchmark source passed audit.",
                        "resolved_published_date": "",
                        "date_conflict": False,
                        "date_conflict_reason": "",
                    }
                    for index in indexes
                ],
                "summary": "All deterministic candidates satisfy the source rubric.",
            }
        if self.agent == "editorial":
            indexes = sorted(
                {int(value) for value in re.findall(r'"index"\s*:\s*(\d+)', prompt)}
            )
            return {
                "decisions": [
                    {
                        "index": index,
                        "decision": "lead" if position == 0 else "include",
                        "section": "Noteworthy",
                        "confidence": 0.99,
                        "reason": "Deterministic benchmark editorial selection.",
                    }
                    for position, index in enumerate(indexes)
                ]
            }
        if self.agent == "critic":
            return {
                "publishable": True,
                "summary": "The deterministic brief is publishable.",
                "findings": [],
            }
        raise AssertionError(
            f"Unexpected deterministic model route: {self.agent} ({system[:40]})"
        )


def _fixture_results_for_call(
    behavior: Any,
    *,
    call_number: int,
    query: str,
) -> List[Dict[str, Any]]:
    if isinstance(behavior, list):
        return [dict(item) for item in behavior if isinstance(item, dict)]
    if not isinstance(behavior, dict):
        return []
    empty_until = int(behavior.get("empty_until_call") or 0)
    if call_number <= empty_until:
        return []
    if isinstance(behavior.get("initial"), list):
        key = (
            "revised"
            if "evidence" in query.casefold() or call_number > 1
            else "initial"
        )
        values = behavior.get(key)
    else:
        values = behavior.get("results")
    return [dict(item) for item in (values or []) if isinstance(item, dict)]


async def _deterministic_fetch_articles(
    payloads,
    **_kwargs,
):
    from backend.agents.librarian.articles import ArticleFetchResult

    results = []
    for payload in payloads:
        title = str((payload.metadata or {}).get("title") or payload.source_name)
        results.append(
            ArticleFetchResult(
                payload=payload,
                original_url=payload.original_url,
                final_url=payload.original_url,
                canonical_url=payload.original_url,
                title=title,
                text=payload.raw_text,
                excerpt=payload.raw_text[:620],
                domain=f"{(payload.metadata or {}).get('benchmark_adapter', 'fixture')}.example",
                status="fetched",
                link_score=0.9,
            )
        )
    return results


def _deterministic_select_fetch_payloads(
    candidates,
    **_kwargs,
):
    budgets: Dict[str, int] = {}
    payloads = []
    for candidate in candidates:
        payloads.append(candidate.payload)
        budgets[candidate.adapter] = budgets.get(candidate.adapter, 0) + 1
    return payloads, budgets


def _explicit_source_selection(source_names: Iterable[str]) -> Dict[str, bool]:
    from backend.agents.discovery.types import DEFAULT_EXPLORE_SOURCE_SELECTION

    enabled = set(source_names)
    return {source: source in enabled for source in DEFAULT_EXPLORE_SOURCE_SELECTION}


async def _offline_scenario(scenario: BenchmarkScenario) -> Dict[str, Any]:
    from backend.agents.discovery.registry import SourceRegistry
    from backend.app.services import explore, model_routing

    started = time.perf_counter()
    model = _scenario_model(scenario)
    source_selection = _explicit_source_selection(scenario.source_names)
    response = await start_research_session_service(
        statement=scenario.request,
        profile_override={
            "statement": scenario.request,
            "scope": scenario.request,
            "must_have_terms": ["benchmark-required"],
            "source_selection": source_selection,
            "source_queries": {
                source: [f"{scenario.request} benchmark-required"]
                for source in scenario.source_names
            },
            "content_limits": {
                "target_items": max(1, scenario.expected_min_articles),
                "min_items": {source: 1 for source in scenario.source_names},
            },
            "_explicit_user_fields": [
                "must_have_terms",
                "source_selection",
            ],
        },
        llm_call=model,
    )
    session = response["session"]
    action = response["first_action"]
    opening_action = action.action_kind.value
    questions = 1 if action.action_kind == PlannerActionKind.ASK else 0
    if action.uncertainty:
        response = await submit_user_response_service(
            session_id=session["session_id"],
            user_text=(
                scenario.answers[0]
                if scenario.answers
                else "Use the stated topic to produce decision-ready research."
            ),
            uncertainty_id=action.uncertainty.id,
            llm_call=model,
        )
        action = response["action"]
        session = response["session"]

    uncertainties = list_uncertainties(session["session_id"])
    identities = {uncertainty.kind.value for uncertainty in uncertainties}
    event = format_sse_message(
        "question_asked",
        session["session_id"],
        {
            "summary": "x" * 20_000,
            "question": "y" * 20_000,
            "reason": "z" * 20_000,
        },
    )
    base = {
        "id": scenario.id,
        "opening_action": opening_action,
        "terminal_action": action.action_kind.value,
        "questions_asked": questions,
        "duplicate_replans": int(action.metrics.get("duplicate_replans", 0)),
        "repeated_purposes": max(0, len(uncertainties) - len(identities)),
        "planner_model_calls": model.count(),  # type: ignore[attr-defined]
        "max_sse_event_bytes": len(event.encode("utf-8")),
    }
    if action.action_kind == PlannerActionKind.REPORT_BLOCKER:
        passed = scenario.mock_model_behavior == "outage"
        return {
            **base,
            "status": "blocked",
            "scenario_passed": passed,
            "production_orchestration": False,
            "orchestration": "not_started_due_to_planner_blocker",
            "model_calls": model.count(),  # type: ignore[attr-defined]
            "source_query_attempts": 0,
            "query_revisions": 0,
            "full_pipeline_retries": 0,
            "source_only_retries": 0,
            "source_artifact_reuse_observed": False,
            "source_adapter_calls": 0,
            "fetched_articles": 0,
            "included_articles": 0,
            "duration_s": round(time.perf_counter() - started, 6),
            "endpoint_payloads": [],
        }

    adapters = [
        _DeterministicSourceAdapter(
            source=source,
            scenario=scenario,
        )
        for source in scenario.source_names
    ]
    route_requests: Dict[str, int] = {}
    route_clients: Dict[str, _DeterministicModelClient] = {}
    revision_calls = 0

    def deterministic_route(agent: str, **_kwargs):
        route_requests[agent] = route_requests.get(agent, 0) + 1
        client = route_clients.setdefault(
            agent,
            _DeterministicModelClient(agent),
        )
        return SimpleNamespace(client=client)

    async def deterministic_revision(
        _source,
        query,
        _observation,
        **_kwargs,
    ):
        nonlocal revision_calls
        revision_calls += 1
        suffix = f"benchmark-required evidence-angle-{revision_calls}"
        return {
            "query": f"{query} {suffix}",
            "mutation_type": "diversify",
            "reason": "Measured deterministic evidence requires another angle.",
        }

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                explore,
                "default_source_registry",
                lambda: SourceRegistry(adapters),
            )
        )
        stack.enter_context(
            patch.object(
                explore,
                "fetch_articles_for_payloads",
                _deterministic_fetch_articles,
            )
        )
        stack.enter_context(
            patch.object(
                explore,
                "_select_fetch_payloads_for_budget",
                _deterministic_select_fetch_payloads,
            )
        )
        stack.enter_context(
            patch.object(
                model_routing,
                "client_for_agent",
                deterministic_route,
            )
        )
        stack.enter_context(
            patch(
                "backend.agents.research.search_controller._model_production_query_revision",
                deterministic_revision,
            )
        )
        stack.enter_context(
            patch(
                "backend.agents.librarian.enrichment.ModelClient.from_settings",
                return_value=None,
            )
        )
        build = await _run_production_build(
            research_version=2,
            source_names=scenario.source_names,
            scenario_id=scenario.id,
            sample_id=f"offline-{scenario.id}",
            synthetic=True,
            qualification_profile="offline",
            statement=scenario.request,
            profile_override=dict(session.get("profile") or {}),
            target_items=max(1, scenario.expected_min_articles),
            topic_prefix=f"offline-{scenario.id}",
        )

    adapter_calls = {adapter.name: adapter.calls for adapter in adapters}
    query_revisions = int(build.get("query_revision_count") or 0)
    retry_scope = str(build.get("retry_scope") or "none")
    duplicate_count = int(
        (
            build.get("story_clustering")
            if isinstance(build.get("story_clustering"), dict)
            else {}
        ).get("duplicate_count")
        or 0
    )
    claimed_sources = {
        str(item.get("source"))
        for item in build.get("adapters", [])
        if isinstance(item, dict)
    }
    scenario_passed = all(
        (
            build.get("status") == "success",
            build.get("production_orchestration") is True,
            set(scenario.source_names).issubset(claimed_sources),
            int(build.get("included_articles") or 0) >= scenario.expected_min_articles,
            query_revisions >= scenario.expected_query_revisions,
            retry_scope == scenario.expected_retry_scope,
            duplicate_count >= scenario.expected_duplicate_count,
        )
    )
    return {
        **base,
        **build,
        "scenario_passed": scenario_passed,
        "model_calls": (
            model.count()  # type: ignore[attr-defined]
            + sum(client.calls for client in route_clients.values())
        ),
        "per_agent_route_requests": route_requests,
        "per_agent_model_calls": {
            agent: client.calls for agent, client in sorted(route_clients.items())
        },
        "per_model_calls": {
            str(client.config.model): client.calls
            for client in sorted(
                route_clients.values(),
                key=lambda item: str(item.config.model),
            )
        },
        "query_revision_model_calls": revision_calls,
        "source_adapter_calls": sum(adapter_calls.values()),
        "source_adapter_calls_by_lane": adapter_calls,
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
        and changed.profile_snapshot.get("source_selection", {}).get("web_search")
        is True
        and "web_search" not in changed.query_configs.get("source_weights", {})
    )
    return 100.0 if preserved else 0.0


def _strategy_rollback_next_run_measurement() -> bool:
    from backend.app.db import database
    from backend.app.db.research import save_strategy_version
    from backend.app.services.strategy_learning import (
        apply_active_strategy_overlay,
        rollback_strategy,
    )

    topic_id = f"benchmark-rollback-{uuid.uuid4()}"
    base_profile = {
        "topic_id": topic_id,
        "statement": "Benchmark rollback",
        "scope": "Benchmark rollback",
        "keywords": ["base"],
        "source_selection": _explicit_source_selection(["web_search"]),
    }
    database.upsert_topic_profile(base_profile)
    first = SearchStrategyVersion(
        version_id=f"{topic_id}-v1",
        topic_id=topic_id,
        version_number=1,
        created_at=_timestamp(),
        profile_snapshot={
            **base_profile,
            "keywords": ["champion"],
        },
        is_active=True,
    )
    second = SearchStrategyVersion(
        version_id=f"{topic_id}-v2",
        topic_id=topic_id,
        version_number=2,
        created_at=_timestamp(),
        profile_snapshot={
            **base_profile,
            "keywords": ["challenger"],
        },
        is_active=False,
    )
    save_strategy_version(first)
    save_strategy_version(second)
    activated = rollback_strategy(topic_id, second.version_id)
    next_run = apply_active_strategy_overlay(topic_id, base_profile)
    return bool(
        activated is not None
        and next_run.get("_active_strategy_version_id") == second.version_id
        and next_run.get("keywords") == ["challenger"]
    )


def _offline_cross_matrix(
    results: List[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    by_id = {str(result.get("id")): result for result in results}
    clear = by_id.get("scenario_01_clear_current_events", {})
    paraphrase = by_id.get("scenario_04_paraphrased_interview", {})
    blocker = by_id.get("scenario_10_model_outage", {})
    source_retry = by_id.get("scenario_06_sparse_results", {})
    successful_builds = [
        result for result in results if result.get("production_orchestration") is True
    ]
    max_payload = max(
        (
            int(result.get("max_primary_endpoint_bytes") or 0)
            for result in successful_builds
        ),
        default=0,
    )
    return {
        "opening_interview_question": {
            "passed": (
                clear.get("opening_action") == PlannerActionKind.ASK.value
                and clear.get("questions_asked") == 1
            ),
            "scenario_id": "scenario_01_clear_current_events",
        },
        "different_key_paraphrase_duplicate": {
            "passed": (
                int(paraphrase.get("duplicate_replans") or 0) >= 1
                and int(paraphrase.get("repeated_purposes") or 0) == 0
            ),
            "scenario_id": "scenario_04_paraphrased_interview",
        },
        "model_outage_blocker": {
            "passed": (
                blocker.get("terminal_action") == PlannerActionKind.REPORT_BLOCKER.value
                and blocker.get("production_orchestration") is False
            ),
            "scenario_id": "scenario_10_model_outage",
        },
        "constraints_through_adaptive_build": {
            "passed": all(
                (
                    result.get("constraint_preservation")
                    if isinstance(result.get("constraint_preservation"), dict)
                    else {}
                ).get("preserved")
                is True
                for result in successful_builds
            ),
            "build_count": len(successful_builds),
        },
        "source_only_artifact_reuse": {
            "passed": (
                source_retry.get("retry_scope") == "source_only"
                and source_retry.get("source_artifact_reuse_observed") is True
                and int(source_retry.get("full_pipeline_retries") or 0) == 0
            ),
            "scenario_id": "scenario_06_sparse_results",
        },
        "strategy_rollback_next_run": {
            "passed": _strategy_rollback_next_run_measurement(),
        },
        "canonical_exploration_state": {
            "passed": all(
                result.get("canonical_exploration") is True
                for result in successful_builds
            ),
            "build_count": len(successful_builds),
        },
        "primary_payload_bounds": {
            "passed": max_payload < 150 * 1024,
            "max_bytes": max_payload,
            "limit_bytes": 150 * 1024,
        },
    }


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
            count += sum(
                text.count(symbol) for symbol in _FORBIDDEN_V2_INTERVIEW_SYMBOLS
            )
    return count


async def _run_offline(scenarios: List[BenchmarkScenario]) -> Dict[str, Any]:
    started_at = _timestamp()
    with _isolated_runtime():
        results = [await _offline_scenario(scenario) for scenario in scenarios]
        cross_matrix = _offline_cross_matrix(results)
    interview_results = [
        result
        for result, scenario in zip(results, scenarios, strict=True)
        if scenario.mock_model_behavior != "outage"
    ]
    durations = [float(result["duration_s"]) for result in results]
    source_only = [
        result for result in results if int(result.get("source_only_retries") or 0) > 0
    ]
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "offline",
        "summary": {
            "total_scenarios": len(results),
            "failed_scenarios": sum(
                result.get("scenario_passed") is not True for result in results
            ),
            "opening_question_rate_pct": _percent(
                sum(
                    result["opening_action"] == PlannerActionKind.ASK.value
                    for result in interview_results
                ),
                len(interview_results),
            ),
            "premature_build_rate_pct": _percent(
                sum(
                    result["opening_action"] == PlannerActionKind.START_BUILD.value
                    for result in interview_results
                ),
                len(interview_results),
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
                sum(
                    int(result.get("full_pipeline_retries", 0)) > 0
                    for result in results
                ),
                len(results),
            ),
            "v2_full_pipeline_retry_count": sum(
                int(result.get("full_pipeline_retries") or 0) for result in results
            ),
            "source_only_retry_count": sum(
                int(result.get("source_only_retries") or 0) for result in results
            ),
            "source_artifact_reuse_rate_pct": _percent(
                sum(
                    result.get("source_artifact_reuse_observed") is True
                    for result in source_only
                ),
                len(source_only),
            ),
            "median_model_calls": statistics.median(
                [int(result["model_calls"]) for result in results]
            ),
            "median_build_duration_s": statistics.median(durations),
            "p95_build_duration_s": _percentile(durations, 0.95),
            "max_sse_event_bytes": max(
                result["max_sse_event_bytes"] for result in results
            ),
            "max_primary_endpoint_bytes": max(
                int(result.get("max_primary_endpoint_bytes") or 0) for result in results
            ),
            "cross_matrix_passed": sum(
                item.get("passed") is True for item in cross_matrix.values()
            ),
            "cross_matrix_total": len(cross_matrix),
        },
        "scenarios": results,
        "cross_matrix": cross_matrix,
    }
    report["provenance"] = _provenance(
        mode="offline",
        synthetic=True,
        started_at=started_at,
        execution_kind="deterministic-production-orchestration",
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
                {
                    "statement": scenario.request,
                    "_interview_required": True,
                },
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
                    "expected_clear": True,
                    "action_kind": action.action_kind.value,
                    "questions_asked": int(action.action_kind == PlannerActionKind.ASK),
                    "valid": action.action_kind != PlannerActionKind.REPORT_BLOCKER,
                    "model_calls": int(action.metrics.get("model_calls", 0)),
                    "repairs": int(action.metrics.get("repairs", 0)),
                    "duplicate_replans": int(
                        action.metrics.get("duplicate_replans", 0)
                    ),
                    "prompt_tokens": int(action.metrics.get("prompt_tokens", 0)),
                    "completion_tokens": int(
                        action.metrics.get("completion_tokens", 0)
                    ),
                    "model_total_ms": int(action.metrics.get("total_ms", 0)),
                    "wall_clock_s": round(elapsed_s, 3),
                }
            )
    report = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-inference",
        "summary": {
            "total_scenarios": len(results),
            "successful_model_actions": sum(result["valid"] for result in results),
            "total_model_calls": sum(result["model_calls"] for result in results),
            "opening_question_rate_pct": _percent(
                sum(result["questions_asked"] == 1 for result in results),
                len(results),
            ),
            "premature_build_rate_pct": _percent(
                sum(
                    result["action_kind"] == PlannerActionKind.START_BUILD.value
                    for result in results
                ),
                len(results),
            ),
            "repeated_purposes": sum(result["duplicate_replans"] for result in results),
            "median_model_calls": statistics.median(
                [result["model_calls"] for result in results]
            )
            if results
            else 0,
            "median_inference_duration_s": statistics.median(
                [result["wall_clock_s"] for result in results]
            )
            if results
            else 0,
            "p95_inference_duration_s": _percentile(
                [result["wall_clock_s"] for result in results],
                0.95,
            ),
            "total_prompt_tokens": sum(result["prompt_tokens"] for result in results),
            "total_completion_tokens": sum(
                result["completion_tokens"] for result in results
            ),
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
    executor = progress.get("agentic_executor")
    if isinstance(executor, dict):
        reuse_counts = executor.get("reused_artifact_counts")
        reuse_counts = reuse_counts if isinstance(reuse_counts, dict) else {}
        retry_scope = str(executor.get("retry_scope") or "none")
        evidence.append(
            {
                "attempt": 1,
                "retry_attempt": 2 if retry_scope != "none" else 0,
                "retry_scope": retry_scope,
                "source_artifact_reuse_observed": (
                    retry_scope == "source_only"
                    and any(int(value or 0) > 0 for value in reuse_counts.values())
                ),
                "retried_sources": [
                    str(source)[:80]
                    for source in executor.get("retried_sources", [])
                    if isinstance(source, str)
                ],
                "reused_sources": [
                    str(source)[:80]
                    for source in executor.get("reused_sources", [])
                    if isinstance(source, str)
                ],
                "reused_artifact_counts": {
                    str(key)[:80]: max(0, int(value or 0))
                    for key, value in reuse_counts.items()
                },
                "stop_reason": str(executor.get("stop_reason") or "unknown")[:80],
                "measured_gain": int(executor.get("measured_gain") or 0),
                "final_included_gain": int(executor.get("final_included_gain") or 0),
            }
        )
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
                "retry_scope": str(raw_repair.get("retry_scope") or "full_pipeline")[
                    :80
                ],
                "source_artifact_reuse_observed": bool(
                    raw_repair.get("source_artifact_reuse_observed")
                ),
                "trigger": str(raw_repair.get("trigger") or "unknown")[:80],
                "changed": bool(raw_repair.get("changed")),
                "before": [
                    _query_evidence(str(query))
                    for query in before
                    if isinstance(query, str)
                ]
                if isinstance(before, list)
                else [],
                "after": [
                    _query_evidence(str(query))
                    for query in after
                    if isinstance(query, str)
                ]
                if isinstance(after, list)
                else [],
            }
        )
    return evidence


def _source_retry_evidence(progress: Mapping[str, Any]) -> Dict[str, Any]:
    executor = progress.get("agentic_executor")
    if not isinstance(executor, dict):
        return {
            "retry_scope": "none",
            "retried_sources": [],
            "reused_sources": [],
            "reused_artifacts": {},
            "reused_artifact_counts": {},
            "preserved_retry_sources": [],
            "preserved_retry_artifacts": [],
            "attempt_two_source_scope": {},
            "measured_gain": 0,
            "final_included_gain": 0,
            "effective_source_floors": {},
            "initial_included_by_source": {},
            "final_included_by_source": {},
            "initial_floor_deficits": {},
            "final_floor_deficits": {},
            "net_included_gain_by_source": {},
            "recovered_sources": [],
            "required_floors_satisfied": False,
            "stop_reason": "not_run",
        }
    reused_artifacts = executor.get("reused_artifacts")
    return {
        "retry_scope": str(executor.get("retry_scope") or "none")[:80],
        "retried_sources": [
            str(source)[:80]
            for source in executor.get("retried_sources", [])
            if isinstance(source, str)
        ],
        "reused_sources": [
            str(source)[:80]
            for source in executor.get("reused_sources", [])
            if isinstance(source, str)
        ],
        "reused_artifacts": (
            dict(reused_artifacts)
            if isinstance(reused_artifacts, dict)
            else reused_artifacts
        ),
        "reused_artifact_counts": {
            str(key)[:80]: max(0, int(value or 0))
            for key, value in dict(executor.get("reused_artifact_counts") or {}).items()
        },
        "preserved_retry_sources": [
            str(source)[:80]
            for source in executor.get("preserved_retry_sources", [])
            if isinstance(source, str)
        ],
        "preserved_retry_artifacts": [
            dict(record)
            for record in executor.get("preserved_retry_artifacts", [])
            if isinstance(record, dict)
        ],
        "attempt_two_source_scope": dict(
            executor.get("attempt_two_source_scope") or {}
        ),
        "measured_gain": executor.get("measured_gain", 0),
        "final_included_gain": executor.get("final_included_gain", 0),
        "effective_source_floors": executor.get("effective_source_floors", {}),
        "initial_included_by_source": executor.get(
            "initial_included_by_source",
            {},
        ),
        "final_included_by_source": executor.get(
            "final_included_by_source",
            {},
        ),
        "initial_floor_deficits": executor.get("initial_floor_deficits", {}),
        "final_floor_deficits": executor.get("final_floor_deficits", {}),
        "net_included_gain_by_source": executor.get(
            "net_included_gain_by_source",
            {},
        ),
        "recovered_sources": executor.get("recovered_sources", []),
        "required_floors_satisfied": executor.get(
            "required_floors_satisfied",
            False,
        ),
        "stop_reason": str(executor.get("stop_reason") or "unknown")[:80],
    }


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.casefold())
    )


def _strict_configured_source_list(
    value: object,
    *,
    configured_sources: set[str],
    allow_empty: bool,
) -> set[str] | None:
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or any(not isinstance(source, str) or not source for source in value)
        or len(set(value)) != len(value)
    ):
        return None
    sources = set(value)
    return sources if sources <= configured_sources else None


def _strict_source_int_map(
    value: object,
    *,
    configured_sources: set[str],
    allow_negative: bool,
) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    result: dict[str, int] = {}
    for source, count in value.items():
        if (
            not isinstance(source, str)
            or not source
            or source not in configured_sources
            or not isinstance(count, int)
            or isinstance(count, bool)
            or (not allow_negative and count < 0)
        ):
            return None
        result[source] = count
    return result


def _strict_sha256_list(
    value: object,
    *,
    expected_count: int | None = None,
) -> tuple[str, ...] | None:
    if (
        not isinstance(value, list)
        or not value
        or any(not _valid_sha256(item) for item in value)
        or len(set(value)) != len(value)
        or (
            expected_count is not None
            and len(value) != expected_count
        )
    ):
        return None
    return tuple(value)


def _valid_live_hn_recovery_fault_evidence(
    build: Mapping[str, Any],
    configured_sources: Iterable[str],
) -> bool:
    """Validate the active benchmark-only starvation over real HN candidates."""
    configured = {
        str(source)
        for source in configured_sources
        if isinstance(source, str) and str(source)
    }
    fault = build.get("recovery_fault_injection")
    if (
        build.get("synthetic") is not False
        or not isinstance(fault, dict)
        or fault.get("type") != _LIVE_HN_FAULT_TYPE
        or fault.get("scope") != _LIVE_HN_FAULT_SCOPE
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
    retry = fault.get("retry_release")
    if not isinstance(initial, dict) or not isinstance(retry, dict):
        return False

    initial_scope = _strict_configured_source_list(
        initial.get("scope_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    retry_scope = _strict_configured_source_list(
        retry.get("scope_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    initial_adapter_count = initial.get("adapter_candidate_count")
    initial_real_count = initial.get("real_candidate_count")
    capped_count = initial.get("capped_candidate_count")
    retry_adapter_count = retry.get("adapter_candidate_count")
    retry_real_count = retry.get("real_candidate_count")
    initial_invocations = initial.get("invocation_count")
    retry_invocations = retry.get("invocation_count")
    if (
        initial_scope is None
        or initial_scope != configured
        or retry_scope != {"hacker_news"}
        or initial_invocations != 1
        or isinstance(initial_invocations, bool)
        or retry_invocations != 1
        or isinstance(retry_invocations, bool)
        or isinstance(initial_adapter_count, bool)
        or not isinstance(initial_adapter_count, int)
        or initial_adapter_count < 2
        or isinstance(initial_real_count, bool)
        or not isinstance(initial_real_count, int)
        or initial_real_count != initial_adapter_count
        or isinstance(capped_count, bool)
        or not isinstance(capped_count, int)
        or capped_count != 1
        or initial.get("cap_applied") is not True
        or not _valid_sha256(initial.get("retained_identity_sha256"))
        or retry.get("scope") != "source_only_retry"
        or retry.get("released") is not True
        or retry.get("cap_applied") is not False
        or isinstance(retry_adapter_count, bool)
        or not isinstance(retry_adapter_count, int)
        or retry_adapter_count < 2
        or isinstance(retry_real_count, bool)
        or not isinstance(retry_real_count, int)
        or retry_real_count != retry_adapter_count
    ):
        return False
    initial_identities = _strict_sha256_list(
        initial.get("candidate_identity_sha256"),
        expected_count=initial_adapter_count,
    )
    retry_identities = _strict_sha256_list(
        retry.get("candidate_identity_sha256"),
        expected_count=retry_adapter_count,
    )
    retained_identity = initial.get("retained_identity_sha256")
    initial_attempts = _strict_sha256_list(
        initial.get("query_attempt_id_sha256"),
    )
    retry_attempts = _strict_sha256_list(
        retry.get("query_attempt_id_sha256"),
    )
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

    query_lineage = build.get("query_lineage")
    if not isinstance(query_lineage, list):
        return False
    lineage_attempts = {
        hashlib.sha256(attempt_id.encode("utf-8")).hexdigest()
        for item in query_lineage
        if isinstance(item, dict)
        and item.get("source") == "hacker_news"
        and (attempt_id := str(item.get("attempt_id") or "").strip())
    }
    return (
        set(initial_attempts) <= lineage_attempts
        and set(retry_attempts) <= lineage_attempts
    )


def _derive_required_source_recovery_success(
    build: Mapping[str, Any],
    configured_sources: Iterable[str],
) -> bool:
    """Derive required recovery only from strict, raw per-build evidence."""
    configured = {
        str(source)
        for source in configured_sources
        if isinstance(source, str) and str(source)
    }
    if (
        build.get("research_version") != 2
        or build.get("status") != "success"
        or build.get("production_orchestration") is not True
        or build.get("qualifying_output") is not True
        or build.get("scenario_id") != "live_hn_recovery_drill"
        or build.get("required_source_recovery") is not True
        or not _valid_live_hn_recovery_fault_evidence(
            build,
            configured,
        )
        or not _valid_sha256(build.get("constraint_profile_sha256"))
        or "hacker_news" not in configured
    ):
        return False

    adapters = build.get("adapters")
    hacker_news = (
        [
            adapter
            for adapter in adapters
            if isinstance(adapter, dict)
            and adapter.get("source") == "hacker_news"
        ]
        if isinstance(adapters, list)
        else []
    )
    if len(hacker_news) != 1:
        return False
    hacker_news_adapter = hacker_news[0]
    candidate_count = hacker_news_adapter.get("candidate_count")
    if not (
        hacker_news_adapter.get("lane_priority") == "required"
        and hacker_news_adapter.get("status") in {"completed", "partial"}
        and hacker_news_adapter.get("reason_code") == "productive"
        and isinstance(candidate_count, int)
        and not isinstance(candidate_count, bool)
        and candidate_count > 0
    ):
        return False

    source_only_retries = build.get("source_only_retries")
    full_pipeline_retries = build.get("full_pipeline_retries")
    if not (
        isinstance(source_only_retries, int)
        and not isinstance(source_only_retries, bool)
        and source_only_retries == 1
        and isinstance(full_pipeline_retries, int)
        and not isinstance(full_pipeline_retries, bool)
        and full_pipeline_retries == 0
    ):
        return False
    revisions = build.get("query_revisions")
    if (
        not isinstance(revisions, list)
        or any(not isinstance(revision, dict) for revision in revisions)
        or sum(
            revision.get("retry_scope") == "source_only"
            for revision in revisions
        )
        != source_only_retries
        or any(
            revision.get("retry_scope") == "full_pipeline"
            for revision in revisions
        )
    ):
        return False

    retry = build.get("source_retry_evidence")
    if not isinstance(retry, dict) or retry.get("retry_scope") != "source_only":
        return False
    retried = _strict_configured_source_list(
        retry.get("retried_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    reused = _strict_configured_source_list(
        retry.get("reused_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    if (
        retried is None
        or reused is None
        or "hacker_news" not in retried
        or "google_news" not in reused
        or retried.intersection(reused)
    ):
        return False

    attempt_scope = retry.get("attempt_two_source_scope")
    if not isinstance(attempt_scope, dict):
        return False
    attempt_two = _strict_configured_source_list(
        attempt_scope.get("enabled_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    excluded_reused = _strict_configured_source_list(
        attempt_scope.get("excluded_reused_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    if (
        attempt_two != retried
        or excluded_reused != reused
        or attempt_scope.get("disjoint_from_reused_sources") is not True
    ):
        return False

    requested_floors = _strict_source_int_map(
        build.get("required_source_min_items"),
        configured_sources=configured,
        allow_negative=False,
    )
    effective_floors = _strict_source_int_map(
        retry.get("effective_source_floors"),
        configured_sources=configured,
        allow_negative=False,
    )
    initial_included = _strict_source_int_map(
        retry.get("initial_included_by_source"),
        configured_sources=configured,
        allow_negative=False,
    )
    final_included = _strict_source_int_map(
        retry.get("final_included_by_source"),
        configured_sources=configured,
        allow_negative=False,
    )
    initial_deficits = _strict_source_int_map(
        retry.get("initial_floor_deficits"),
        configured_sources=configured,
        allow_negative=False,
    )
    final_deficits = _strict_source_int_map(
        retry.get("final_floor_deficits"),
        configured_sources=configured,
        allow_negative=False,
    )
    net_gain = _strict_source_int_map(
        retry.get("net_included_gain_by_source"),
        configured_sources=configured,
        allow_negative=True,
    )
    recovered = _strict_configured_source_list(
        retry.get("recovered_sources"),
        configured_sources=configured,
        allow_empty=False,
    )
    if any(
        value is None
        for value in (
            requested_floors,
            effective_floors,
            initial_included,
            final_included,
            initial_deficits,
            final_deficits,
            net_gain,
            recovered,
        )
    ):
        return False
    assert requested_floors is not None
    assert effective_floors is not None
    assert initial_included is not None
    assert final_included is not None
    assert initial_deficits is not None
    assert final_deficits is not None
    assert net_gain is not None
    assert recovered is not None
    if (
        not effective_floors
        or any(floor <= 0 for floor in effective_floors.values())
        or set(initial_included) != set(final_included)
        or set(initial_included) != set(net_gain)
        or set(initial_deficits) != set(effective_floors)
        or set(final_deficits) != set(effective_floors)
    ):
        return False
    floor = effective_floors.get("hacker_news")
    initial_hn = initial_included.get("hacker_news")
    final_hn = final_included.get("hacker_news")
    hn_gain = net_gain.get("hacker_news")
    if not (
        isinstance(floor, int)
        and floor > 0
        and requested_floors.get("hacker_news") == floor
        and isinstance(initial_hn, int)
        and initial_hn < floor
        and isinstance(final_hn, int)
        and final_hn >= floor
        and isinstance(hn_gain, int)
        and hn_gain == final_hn - initial_hn
        and hn_gain > 0
        and initial_deficits.get("hacker_news") == floor - initial_hn
        and final_deficits.get("hacker_news") == 0
        and "hacker_news" in recovered
        and retry.get("required_floors_satisfied") is True
    ):
        return False
    if not retried <= set(initial_included).intersection(final_included, net_gain):
        return False
    for source, source_floor in effective_floors.items():
        if (
            initial_deficits.get(source)
            != max(0, source_floor - initial_included.get(source, 0))
            or final_deficits.get(source)
            != max(0, source_floor - final_included.get(source, 0))
        ):
            return False
    if not all(
        final_included.get(source, 0) >= source_floor
        for source, source_floor in effective_floors.items()
    ):
        return False
    expected_recovered = {
        source
        for source, source_floor in effective_floors.items()
        if initial_deficits.get(source, 0) > 0
        and final_deficits.get(source) == 0
        and net_gain.get(source, 0) > 0
        and final_included.get(source, 0) >= source_floor
    }
    if recovered != expected_recovered:
        return False
    for source in set(initial_included).intersection(final_included, net_gain):
        if net_gain[source] != final_included[source] - initial_included[source]:
            return False

    raw_artifacts = retry.get("reused_artifacts")
    required_stages = {"discovery", "fetch", "enrichment", "audit"}
    if (
        not isinstance(raw_artifacts, dict)
        or set(raw_artifacts) != required_stages
        or any(
            not isinstance(group, list)
            or any(not isinstance(artifact, dict) for artifact in group)
            for group in raw_artifacts.values()
        )
    ):
        return False
    for stage in required_stages:
        proof_sources: set[str] = set()
        for artifact in raw_artifacts[stage]:
            source = artifact.get("source")
            before = artifact.get("before_sha256")
            after = artifact.get("after_sha256")
            artifact_count = artifact.get("artifact_count")
            if not (
                isinstance(source, str)
                and source in reused
                and _valid_sha256(before)
                and _valid_sha256(after)
                and before == after
                and artifact.get("byte_for_byte") is True
                and isinstance(artifact_count, int)
                and not isinstance(artifact_count, bool)
                and artifact_count > 0
            ):
                return False
            proof_sources.add(source)
        if proof_sources != reused:
            return False

    measured_gain = retry.get("measured_gain")
    final_included_gain = retry.get("final_included_gain")
    return (
        isinstance(measured_gain, int)
        and not isinstance(measured_gain, bool)
        and measured_gain > 0
        and isinstance(final_included_gain, int)
        and not isinstance(final_included_gain, bool)
        and final_included_gain > 0
        and final_included_gain
        == sum(net_gain.get(source, 0) for source in retried)
        and retry.get("stop_reason") == "retry_completed"
    )


def _primary_endpoint_payload_sizes(
    *,
    exploration_id: str,
    persisted: Mapping[str, Any],
    result: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    payloads = (
        (
            f"/api/explore/explorations/{exploration_id}",
            persisted,
        ),
        (
            f"/api/explore/explorations/{exploration_id}/discovery",
            result.get("discovery") or {},
        ),
        (
            f"/api/explore/explorations/{exploration_id}/brief",
            result.get("brief") or {},
        ),
    )
    evidence: List[Dict[str, Any]] = []
    for endpoint, payload in payloads:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        evidence.append(
            {
                "endpoint": endpoint,
                "bytes": len(encoded),
                "status": "success",
            }
        )
    return evidence


def _adapter_evidence_from_progress(
    progress: Mapping[str, Any],
    *,
    lane_priorities: Mapping[str, str],
) -> List[Dict[str, Any]]:
    raw_sources = progress.get("sources")
    if not isinstance(raw_sources, dict):
        return []
    return [
        _adapter_terminal_evidence(
            source=str(source),
            status=str(state.get("status") or "unknown"),
            candidate_count=max(0, int(state.get("candidate_count") or 0)),
            elapsed_ms=max(0, int(state.get("elapsed_ms") or 0)),
            observed_reason_code=state.get("reason_code"),
            lane_priority=lane_priorities.get(str(source), "optional"),
        )
        for source, state in sorted(raw_sources.items())
        if isinstance(state, dict)
    ]


def _adapter_terminal_evidence(
    *,
    source: str,
    status: str,
    candidate_count: int,
    elapsed_ms: int,
    observed_reason_code: object,
    lane_priority: str,
) -> Dict[str, Any]:
    normalized_status = str(status or "unknown")[:80]
    observed = str(observed_reason_code or "").strip()[:80] or None
    if normalized_status == "timed_out":
        reason_code = "timeout"
    elif normalized_status in {"failed", "error"} or observed == "source_error":
        reason_code = "source_error"
    elif candidate_count > 0:
        reason_code = "productive"
    elif observed in {
        "query_budget_exhausted",
        "model_budget_exhausted",
        "time_budget_exhausted",
        "query_revision_blocked",
        "constraint_preservation_blocked",
    }:
        reason_code = "bounded_exhaustion"
    else:
        reason_code = "zero_yield"
    return {
        "source": str(source)[:80],
        "status": normalized_status,
        "terminal_status": normalized_status,
        "reason_code": reason_code,
        "observed_reason_code": observed,
        "lane_priority": (
            lane_priority
            if lane_priority in {"required", "preferred", "optional"}
            else "optional"
        ),
        "candidate_count": max(0, int(candidate_count)),
        "elapsed_ms": max(0, int(elapsed_ms)),
    }


def _source_coverage(
    source_names: List[str],
    adapter_evidence: List[Mapping[str, Any]],
) -> Dict[str, Any]:
    requested = list(dict.fromkeys(source_names))
    by_source = {
        str(item.get("source") or ""): str(item.get("status") or "unknown")
        for item in adapter_evidence
        if str(item.get("source") or "") in requested
    }
    completed = [
        source
        for source in requested
        if by_source.get(source) in _COMPLETED_ADAPTER_STATUSES
    ]
    partial = [
        source
        for source in requested
        if by_source.get(source) in _PARTIAL_ADAPTER_STATUSES
    ]
    failed = [
        source
        for source in requested
        if by_source.get(source) in _FAILED_ADAPTER_STATUSES
    ]
    missing = [source for source in requested if source not in by_source]
    uncompleted = [source for source in requested if source not in completed]
    return {
        "requested_sources": requested,
        "completed_sources": completed,
        "partial_sources": partial,
        "failed_sources": failed,
        "missing_sources": missing,
        "uncompleted_sources": uncompleted,
        "requested_count": len(requested),
        "completed_count": len(completed),
        "partial_count": len(partial),
        "failed_count": len(failed),
        "missing_count": len(missing),
        "uncompleted_count": len(uncompleted),
        "completion_rate_pct": _percent(len(completed), len(requested)),
    }


def _safe_failure_location(
    exc: BaseException,
    progress: Mapping[str, Any],
) -> tuple[str, str]:
    build_failure = progress.get("build_failure")
    if isinstance(build_failure, dict):
        return (
            _safe_identifier(
                build_failure.get("stage"),
                "production_build",
            ),
            _safe_identifier(
                build_failure.get("code"),
                "build_failure",
            ),
        )
    blocker = progress.get("agentic_blocker")
    if isinstance(blocker, dict):
        return (
            _safe_identifier(blocker.get("stage"), "production_build"),
            _safe_identifier(blocker.get("code"), "build_failure"),
        )
    pipeline = progress.get("pipeline")
    if isinstance(pipeline, dict):
        for stage, status in pipeline.items():
            if str(status).casefold() == "failed" and str(stage) != "done":
                return (
                    _safe_identifier(stage, "production_build"),
                    _safe_identifier(type(exc).__name__, "build_failure"),
                )
    return (
        "production_build",
        _safe_identifier(type(exc).__name__, "build_failure"),
    )


def _measured_model_calls(progress: Mapping[str, Any]) -> int | None:
    executor = progress.get("agentic_executor")
    budget = executor.get("budget") if isinstance(executor, dict) else None
    model_calls = budget.get("model_calls") if isinstance(budget, dict) else None
    used = model_calls.get("used") if isinstance(model_calls, dict) else None
    if isinstance(used, bool) or not isinstance(used, int):
        return None
    return max(0, used)


_REQUIRED_INFERENCE_DIAGNOSTIC_ROUTES = {
    "librarian",
    "source_audit",
    "editorial",
    "critic",
}


def _sanitized_required_inference_diagnostics(
    inference_run_id: str,
) -> List[Dict[str, Any]]:
    from backend.app.db import database

    summary = database.inference_metrics_summary(limit=5000)
    recent = summary.get("recent")
    if not isinstance(recent, list):
        return []
    diagnostics: List[Dict[str, Any]] = []
    for row in reversed(recent):
        if (
            not isinstance(row, dict)
            or row.get("run_id") != inference_run_id
            or row.get("route_name")
            not in _REQUIRED_INFERENCE_DIAGNOSTIC_ROUTES
        ):
            continue
        route_name = str(row["route_name"])
        status = _safe_identifier(
            row.get("status"),
            "unknown",
        )
        detail = str(row.get("error_detail") or "")
        if detail.startswith("Librarian response schema issue: "):
            candidate_issue = detail.removeprefix(
                "Librarian response schema issue: "
            )
        elif detail.startswith("Librarian inference failed ("):
            candidate_issue = detail.removeprefix(
                "Librarian inference failed ("
            ).removesuffix(")")
        else:
            candidate_issue = ""
        structural_issue = (
            candidate_issue
            if candidate_issue in _LIBRARIAN_STRUCTURAL_ISSUES
            else status
            if status
            in {
                "parse_error",
                "schema_error",
                "invalid_response",
                "output_truncated",
            }
            else None
        )
        diagnostics.append(
            {
                "route_name": route_name,
                "article_id": _safe_identifier(
                    row.get("article_id"),
                    f"{route_name}-call",
                ),
                "status": status,
                "schema_valid": bool(row.get("schema_valid")),
                "prompt_tokens": (
                    int(row["prompt_tokens"])
                    if isinstance(row.get("prompt_tokens"), int)
                    and not isinstance(row.get("prompt_tokens"), bool)
                    else None
                ),
                "completion_tokens": (
                    int(row["completion_tokens"])
                    if isinstance(row.get("completion_tokens"), int)
                    and not isinstance(row.get("completion_tokens"), bool)
                    else None
                ),
                "total_ms": (
                    int(row["total_ms"])
                    if isinstance(row.get("total_ms"), int)
                    and not isinstance(row.get("total_ms"), bool)
                    else None
                ),
                "structural_issue": structural_issue,
            }
        )
    return diagnostics


def _sanitized_librarian_inference_diagnostics(
    inference_run_id: str,
) -> List[Dict[str, Any]]:
    return [
        {
            key: value
            for key, value in diagnostic.items()
            if key != "route_name"
        }
        for diagnostic in _sanitized_required_inference_diagnostics(
            inference_run_id
        )
        if diagnostic.get("route_name") == "librarian"
    ]


async def _run_production_build(
    *,
    research_version: int,
    source_names: List[str],
    scenario_id: str = "unspecified",
    sample_id: str = "unspecified",
    pair_id: str | None = None,
    source_state: Mapping[str, Any] | None = None,
    synthetic: bool = False,
    qualification_profile: str = "production",
    required_source_recovery: bool = False,
    required_source_min_items: Mapping[str, int] | None = None,
    statement: str = "Current open-source AI agent research",
    profile_override: Mapping[str, Any] | None = None,
    source_queries_override: Mapping[str, Iterable[str]] | None = None,
    target_items: int = 6,
    candidate_limit: int = 20,
    lookback_hours: int = 24 * 365,
    topic_prefix: str = "live-source",
) -> Dict[str, Any]:
    """Run the real production exploration orchestration in the isolated database."""
    from backend.agents.discovery.types import TopicProfile
    from backend.app.db import database
    from backend.app.services import explore
    from backend.app.services.exploration_executor import classify_source_lanes

    measured_source_state = dict(source_state or _source_state())
    build_identity = {
        "research_version": research_version,
        "scenario_id": _safe_identifier(scenario_id, "unspecified"),
        "sample_id": _safe_identifier(sample_id, "unspecified"),
        "pair_id": (
            _safe_identifier(pair_id, "unpaired") if pair_id is not None else None
        ),
        "synthetic": bool(synthetic),
        "qualification_profile": _safe_identifier(
            qualification_profile,
            "unknown",
        ),
        "required_source_recovery": bool(required_source_recovery),
        "evidence_kind": ("deterministic-offline" if synthetic else "live-production"),
        "git_revision": str(measured_source_state["git_revision"]),
        "git_dirty": bool(measured_source_state["git_dirty"]),
    }
    topic_id = f"{topic_prefix}-v{research_version}-{uuid.uuid4()}"
    source_selection = _explicit_source_selection(source_names)
    override = dict(profile_override or {})
    override_content_limits = dict(override.get("content_limits") or {})
    minimum_items = dict(override_content_limits.get("min_items") or {})
    requested_minimum_items = {
        str(source): max(0, int(value))
        for source, value in dict(required_source_min_items or {}).items()
        if source_selection.get(str(source)) is True
    }
    if (
        required_source_recovery
        and source_selection.get("hacker_news") is True
        and "hacker_news" not in requested_minimum_items
    ):
        requested_minimum_items["hacker_news"] = 1
    for source, minimum in requested_minimum_items.items():
        minimum_items[source] = max(
            minimum,
            int(minimum_items.get(source) or 0),
        )
    profile = TopicProfile.from_dict(
        {
            **override,
            "topic_id": topic_id,
            "statement": statement,
            "scope": str(override.get("scope") or statement),
            "search_queries": list(override.get("search_queries") or [statement]),
            "source_queries": dict(
                source_queries_override
                or override.get("source_queries")
                or {name: [statement] for name in source_names}
            ),
            "source_selection": source_selection,
            "content_limits": {
                **override_content_limits,
                "target_items": target_items,
                "min_items": minimum_items,
            },
        }
    )
    lane_priorities = classify_source_lanes(profile, source_selection)
    constraint_profile = {
        "source_selection": dict(profile.source_selection),
        "must_have_terms": list(profile.must_have_terms),
        "must_have_aliases": {
            key: list(value) for key, value in profile.must_have_aliases.items()
        },
        "exclusions": list(profile.exclusions),
        "negative_constraints": list(profile.negative_constraints),
        "requested_sources": [dict(item) for item in profile.requested_sources],
        "lane_priorities": dict(lane_priorities),
        "required_source_min_items": dict(sorted(minimum_items.items())),
    }
    build_identity.update(
        {
            "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
            "target_items": max(1, int(target_items)),
            "candidate_limit": max(1, int(candidate_limit)),
            "lookback_hours": max(1, int(lookback_hours)),
            "required_source_min_items": dict(sorted(minimum_items.items())),
            "constraint_profile_sha256": _sha256_json(constraint_profile),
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
    recovery_fault_enabled = _should_enable_live_hn_recovery_fault(
        research_version=research_version,
        required_source_recovery=required_source_recovery,
        scenario_id=scenario_id,
        synthetic=synthetic,
    )
    recovery_fault = _LiveHnRecoveryFault(enabled=recovery_fault_enabled)
    try:
        with _live_hn_recovery_fault_context(
            explore,
            enabled=recovery_fault_enabled,
            configured_sources=source_names,
        ) as recovery_fault:
            result = await explore._run_exploration(
                topic_id,
                mode="show_now",
                source_selection=source_selection,
                candidate_limit=max(1, int(candidate_limit)),
                lookback_hours=max(1, int(lookback_hours)),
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
            raise RuntimeError(
                "production exploration did not produce build statistics"
            )
        discovery = result.get("discovery")
        statuses = discovery.get("statuses") if isinstance(discovery, dict) else None
        if not isinstance(statuses, list):
            statuses = []
        adapter_evidence = [
            _adapter_terminal_evidence(
                source=str(status.get("name") or ""),
                status=str(status.get("status") or "unknown"),
                candidate_count=int(status.get("candidate_count") or 0),
                elapsed_ms=int(status.get("elapsed_ms") or 0),
                observed_reason_code=status.get("reason_code"),
                lane_priority=lane_priorities.get(
                    str(status.get("name") or ""),
                    "optional",
                ),
            )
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
        raw_model_usage = stats.get("model_usage")
        build_model_call_count = int(stats.get("model_call_count") or 0)
        model_usage = [
            {
                "model": str(item.get("model") or "unknown")[:160],
                "mode": str(item.get("mode") or "unknown")[:80],
                "call_count": max(0, int(item.get("call_count") or 0)),
                "success_count": max(0, int(item.get("success_count") or 0)),
                "failure_count": max(0, int(item.get("failure_count") or 0)),
            }
            for item in (raw_model_usage if isinstance(raw_model_usage, list) else [])
            if isinstance(item, dict)
        ]
        repairs = _strategy_repair_evidence(progress)
        source_retry_evidence = _source_retry_evidence(progress)
        executor = (
            progress.get("agentic_executor")
            if isinstance(progress.get("agentic_executor"), dict)
            else {}
        )
        pipeline_budget = (
            executor.get("budget") if isinstance(executor.get("budget"), dict) else {}
        )
        from backend.app.db.research import list_query_attempt_records

        query_attempts = list_query_attempt_records(exploration_id)
        query_lineage = [
            {
                "attempt_id": str(attempt.get("attempt_id") or "")[:80],
                "parent_attempt_id": (
                    str(attempt.get("parent_attempt_id"))[:80]
                    if attempt.get("parent_attempt_id")
                    else None
                ),
                "source": str(attempt.get("source") or "")[:80],
                "query": _query_evidence(str(attempt.get("query") or "")),
                "measured_count": int(attempt.get("measured_count") or 0),
                "included_count": int(attempt.get("included_count") or 0),
                "stop_reason": str(attempt.get("stop_reason") or "")[:80],
                "adopted": bool(attempt.get("adopted")),
                "query_revision_repair_count": max(
                    0,
                    int(
                        dict(attempt.get("budget") or {}).get(
                            "query_revision_repair_count"
                        )
                        or 0
                    ),
                ),
                "query_revision_repair_status": str(
                    dict(attempt.get("budget") or {}).get(
                        "query_revision_repair_status"
                    )
                    or "not_recorded"
                )[:80],
                "query_revision_validation_status": str(
                    dict(attempt.get("budget") or {}).get(
                        "query_revision_validation_status"
                    )
                    or "not_recorded"
                )[:80],
            }
            for attempt in query_attempts
        ]
        endpoint_payloads = _primary_endpoint_payload_sizes(
            exploration_id=exploration_id,
            persisted=persisted,
            result=result,
        )
        full_pipeline_retries = sum(
            item.get("retry_scope") == "full_pipeline" for item in repairs
        )
        source_only_retries = sum(
            item.get("retry_scope") == "source_only" for item in repairs
        )
        source_artifact_reuse = any(
            item.get("retry_scope") == "source_only"
            and item.get("source_artifact_reuse_observed") is True
            for item in repairs
        )
        source_coverage = _source_coverage(source_names, adapter_evidence)
        qualification_failure_codes = []
        if included <= 0:
            qualification_failure_codes.append("zero_included_articles")
        if build_model_call_count <= 0:
            qualification_failure_codes.append("zero_production_model_calls")
        build_failure = progress.get("build_failure")
        build_failure = (
            build_failure if isinstance(build_failure, dict) else {}
        )
        zero_output = research_version == 2 and included <= 0
        discovery_profile = (
            discovery.get("topic_profile")
            if isinstance(discovery, dict)
            and isinstance(discovery.get("topic_profile"), dict)
            else {}
        )
        build_record = {
            **build_identity,
            **(
                {
                    "recovery_fault_injection": recovery_fault.evidence(),
                }
                if recovery_fault.enabled
                else {}
            ),
            "status": "failed" if zero_output else "success",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": duration_s,
            "failure_stage": (
                _safe_identifier(
                    build_failure.get("stage"),
                    "source_selection",
                )
                if zero_output
                else None
            ),
            "failure_code": (
                _safe_identifier(
                    build_failure.get("code"),
                    "zero_included_articles",
                )
                if zero_output
                else None
            ),
            "qualifying_output": not qualification_failure_codes,
            "qualification_failure_codes": qualification_failure_codes,
            "required_source_recovery_succeeded": False,
            "canonical_exploration": (
                str(persisted.get("exploration_id") or "")
                == exploration_id
                == str(result["exploration"].get("exploration_id") or "")
            ),
            "full_pipeline_retries": full_pipeline_retries,
            "source_only_retries": source_only_retries,
            "retry_scope": str(executor.get("retry_scope") or "none"),
            "source_artifact_reuse_observed": source_artifact_reuse,
            "successful_artifact_reuse": source_artifact_reuse,
            "source_completion_count": source_coverage["completed_count"],
            "source_failure_count": source_coverage["uncompleted_count"],
            "source_coverage": source_coverage,
            "included_articles": included,
            "unresolved_articles": unresolved,
            "dropped_articles": dropped,
            "quality_score": quality_score,
            "quality_components": quality_components,
            "build_model_call_count": build_model_call_count,
            "model_calls_measured": True,
            "model_usage": model_usage,
            "adapters": adapter_evidence,
            "query_revisions": repairs,
            "source_retry_evidence": source_retry_evidence,
            "query_revision_count": sum(
                bool(attempt.get("parent_attempt_id")) for attempt in query_attempts
            ),
            "query_lineage": query_lineage,
            "stage_seconds": dict(stats.get("stage_seconds") or {}),
            "attempt_stage_seconds": list(
                pipeline_budget.get("attempt_stage_seconds") or []
            ),
            "pipeline_budget": pipeline_budget,
            "story_clustering": dict(progress.get("story_clustering") or {}),
            "early_rank": dict(progress.get("early_rank") or {}),
            "constraint_preservation": {
                "must_have_terms": list(discovery_profile.get("must_have_terms") or []),
                "source_selection": dict(
                    discovery_profile.get("source_selection") or {}
                ),
                "preserved": (
                    "benchmark-required" in discovery_profile.get("must_have_terms", [])
                    and all(
                        discovery_profile.get("source_selection", {}).get(source)
                        is True
                        for source in source_names
                    )
                )
                if profile_override is not None
                else True,
            },
            "endpoint_payloads": endpoint_payloads,
            "max_primary_endpoint_bytes": max(
                (
                    int(item["bytes"])
                    for item in endpoint_payloads
                    if isinstance(item.get("bytes"), int)
                ),
                default=0,
            ),
        }
        build_record["required_source_recovery_succeeded"] = (
            _derive_required_source_recovery_success(
                build_record,
                source_names,
            )
        )
        return build_record
    except Exception as exc:
        persisted = database.get_exploration(exploration_id) or {}
        progress = persisted.get("progress")
        progress = progress if isinstance(progress, dict) else {}
        repairs = _strategy_repair_evidence(progress)
        source_retry_evidence = _source_retry_evidence(progress)
        executor = (
            progress.get("agentic_executor")
            if isinstance(progress.get("agentic_executor"), dict)
            else {}
        )
        adapter_evidence = _adapter_evidence_from_progress(
            progress,
            lane_priorities=lane_priorities,
        )
        source_coverage = _source_coverage(source_names, adapter_evidence)
        failure_stage, failure_code = _safe_failure_location(exc, progress)
        source_only_retries = sum(
            item.get("retry_scope") == "source_only" for item in repairs
        )
        full_pipeline_retries = sum(
            item.get("retry_scope") == "full_pipeline" for item in repairs
        )
        successful_artifact_reuse = any(
            item.get("retry_scope") == "source_only"
            and item.get("source_artifact_reuse_observed") is True
            for item in repairs
        )
        inference_metrics = database.inference_token_summary(exploration_id)
        inference_metric_calls = int(
            inference_metrics.get("model_call_count") or 0
        )
        budget_model_calls = _measured_model_calls(progress)
        return {
            **build_identity,
            **(
                {
                    "recovery_fault_injection": recovery_fault.evidence(),
                }
                if recovery_fault.enabled
                else {}
            ),
            "status": "failed",
            "production_orchestration": True,
            "orchestration": "backend.app.services.explore._run_exploration",
            "duration_s": round(time.perf_counter() - started, 3),
            "failure_stage": failure_stage,
            "failure_code": failure_code,
            "qualifying_output": False,
            "qualification_failure_codes": ["production_build_failed"],
            "required_source_recovery_succeeded": False,
            "full_pipeline_retries": full_pipeline_retries,
            "source_only_retries": source_only_retries,
            "retry_scope": str(executor.get("retry_scope") or "none"),
            "source_artifact_reuse_observed": successful_artifact_reuse,
            "successful_artifact_reuse": successful_artifact_reuse,
            "source_completion_count": source_coverage["completed_count"],
            "source_failure_count": source_coverage["uncompleted_count"],
            "source_coverage": source_coverage,
            "build_model_call_count": budget_model_calls,
            "model_calls_measured": budget_model_calls is not None,
            "inference_metric_coverage": {
                "instrumented_call_count": inference_metric_calls,
                "budgeted_physical_call_count": budget_model_calls,
                "uninstrumented_call_gap": (
                    max(0, budget_model_calls - inference_metric_calls)
                    if budget_model_calls is not None
                    else None
                ),
                "model_success_count": int(
                    inference_metrics.get("model_success_count") or 0
                ),
                "model_failure_count": int(
                    inference_metrics.get("model_failure_count") or 0
                ),
                "prompt_tokens": int(
                    inference_metrics.get("prompt_tokens") or 0
                ),
                "completion_tokens": int(
                    inference_metrics.get("completion_tokens") or 0
                ),
            },
            "librarian_inference_diagnostics": (
                _sanitized_librarian_inference_diagnostics(
                    exploration_id
                )
            ),
            "required_inference_diagnostics": (
                _sanitized_required_inference_diagnostics(
                    exploration_id
                )
            ),
            "adapters": adapter_evidence,
            "query_revisions": repairs,
            "source_retry_evidence": source_retry_evidence,
            "quality_score": None,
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


def _has_qualifying_production_output(build: Mapping[str, Any]) -> bool:
    included = build.get("included_articles")
    model_calls = build.get("build_model_call_count")
    return (
        build.get("status") == "success"
        and build.get("production_orchestration") is True
        and build.get("qualifying_output") is True
        and isinstance(included, int)
        and not isinstance(included, bool)
        and included > 0
        and isinstance(model_calls, int)
        and not isinstance(model_calls, bool)
        and model_calls > 0
    )


def summarize_live_source_evidence(
    builds: List[Mapping[str, Any]],
    admin_measurement: Mapping[str, Any],
    *,
    adapters_requested: int,
    configured_sources: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Derive every gate metric exclusively from observed build records."""
    completed = [
        build
        for build in builds
        if build.get("status") == "success"
        and build.get("production_orchestration") is True
    ]
    v2_builds = [build for build in builds if build.get("research_version") == 2]
    resolved_configured_sources = {
        str(source)
        for source in (configured_sources or [])
        if isinstance(source, str) and str(source)
    }
    if not resolved_configured_sources:
        resolved_configured_sources = {
            str(source)
            for build in v2_builds
            for source in (
                (build.get("source_coverage") or {}).get("requested_sources", [])
                if isinstance(build.get("source_coverage"), dict)
                else []
            )
            if isinstance(source, str) and source
        }
    if not resolved_configured_sources:
        resolved_configured_sources = {
            str(adapter.get("source"))
            for build in v2_builds
            for adapter in (
                build.get("adapters")
                if isinstance(build.get("adapters"), list)
                else []
            )
            if isinstance(adapter, dict)
            and isinstance(adapter.get("source"), str)
            and adapter.get("source")
        }
    status_completed_v2 = [
        build for build in completed if build.get("research_version") == 2
    ]
    completed_v2 = [
        build
        for build in status_completed_v2
        if _has_qualifying_production_output(build)
    ]
    required_recovery_builds = [
        build for build in v2_builds if build.get("required_source_recovery") is True
    ]
    recovery_evidence_builds = [
        build
        for build in v2_builds
        if build.get("required_source_recovery") is True
        or build.get("scenario_id") == "live_hn_recovery_drill"
        or build.get("required_source_recovery_succeeded") is True
    ]
    required_recovery_evidence_mismatches = sum(
        build.get("required_source_recovery_succeeded")
        is not _derive_required_source_recovery_success(
            build,
            resolved_configured_sources,
        )
        for build in recovery_evidence_builds
    )
    completed_required_recovery_builds = [
        build
        for build in completed_v2
        if build.get("required_source_recovery") is True
        and _derive_required_source_recovery_success(
            build,
            resolved_configured_sources,
        )
    ]
    durations = [float(build["duration_s"]) for build in completed_v2]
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
        for build in completed_v2
        for adapter in (
            build.get("adapters") if isinstance(build.get("adapters"), list) else []
        )
        if isinstance(adapter, dict)
        and adapter.get("status") in _COMPLETED_ADAPTER_STATUSES
    }
    source_only = [
        build for build in v2_builds if int(build.get("source_only_retries") or 0) > 0
    ]
    reuse_applicable = [
        build
        for build in source_only
        if isinstance(build.get("source_retry_evidence"), dict)
        and isinstance(
            build["source_retry_evidence"].get("reused_sources"),
            list,
        )
        and bool(build["source_retry_evidence"]["reused_sources"])
    ]
    primary_payload_sizes = [
        int(build.get("max_primary_endpoint_bytes") or 0)
        for build in completed_v2
        if isinstance(build.get("max_primary_endpoint_bytes"), int)
    ]
    completed_versions = {
        int(build["research_version"])
        for build in completed
        if build.get("research_version") in {1, 2}
    }
    v2_model_call_counts = [
        int(build["build_model_call_count"])
        for build in completed_v2
        if isinstance(build.get("build_model_call_count"), int)
        and not isinstance(build.get("build_model_call_count"), bool)
        and int(build["build_model_call_count"]) >= 0
    ]
    completed_pair_builds: Dict[str, List[Mapping[str, Any]]] = {}
    requested_pair_ids: set[str] = set()
    for build in builds:
        pair_id = build.get("pair_id")
        version = build.get("research_version")
        if not isinstance(pair_id, str) or version not in {1, 2}:
            continue
        requested_pair_ids.add(pair_id)
        if build in completed and _has_qualifying_production_output(build):
            completed_pair_builds.setdefault(pair_id, []).append(build)
    completed_pair_count = sum(
        len(pair_builds) == 2
        and {int(build["research_version"]) for build in pair_builds} == {1, 2}
        and len({str(build.get("scenario_id")) for build in pair_builds}) == 1
        and len({str(build.get("sample_id")) for build in pair_builds}) == 1
        for pair_builds in completed_pair_builds.values()
    )
    profiles = {
        str(build.get("qualification_profile") or "")
        for build in builds
        if build.get("qualification_profile")
    }
    qualification_profile = profiles.pop() if len(profiles) == 1 else "unknown"
    revision_values = {
        str(build.get("git_revision") or "")
        for build in builds
        if build.get("git_revision")
    }
    git_revision = revision_values.pop() if len(revision_values) == 1 else None
    source_requested = sum(
        int((build.get("source_coverage") or {}).get("requested_count") or 0)
        for build in v2_builds
        if isinstance(build.get("source_coverage"), dict)
    )
    source_completed = sum(
        int((build.get("source_coverage") or {}).get("completed_count") or 0)
        for build in v2_builds
        if isinstance(build.get("source_coverage"), dict)
    )
    source_uncompleted = sum(
        int((build.get("source_coverage") or {}).get("uncompleted_count") or 0)
        for build in v2_builds
        if isinstance(build.get("source_coverage"), dict)
    )
    live_production_evidence = bool(builds) and all(
        build.get("synthetic") is False
        and build.get("evidence_kind") == "live-production"
        and build.get("production_orchestration") is True
        and build.get("orchestration")
        == "backend.app.services.explore._run_exploration"
        and build.get("git_dirty") is False
        and isinstance(build.get("git_revision"), str)
        and bool(str(build["git_revision"]).strip())
        for build in builds
    )
    qualification_eligible = (
        qualification_profile == "production"
        and live_production_evidence
        and len(v2_builds) >= PRODUCTION_V2_BUILD_COUNT
        and len(completed_v2) >= PRODUCTION_V2_BUILD_COUNT
        and len(completed_v2) == len(v2_builds)
        and len(required_recovery_builds) == 1
        and len(completed_required_recovery_builds) == 1
        and required_recovery_evidence_mismatches == 0
        and len(requested_pair_ids) >= PRODUCTION_PAIRED_BUILD_COUNT
        and completed_pair_count >= PRODUCTION_PAIRED_BUILD_COUNT
    )
    return {
        "qualification_profile": qualification_profile,
        "qualification_eligible": qualification_eligible,
        "live_production_evidence": live_production_evidence,
        "required_completed_v2_builds": PRODUCTION_V2_BUILD_COUNT,
        "required_completed_pair_count": PRODUCTION_PAIRED_BUILD_COUNT,
        "v2_builds_requested": len(v2_builds),
        "v2_builds_status_completed": len(status_completed_v2),
        "v2_builds_completed": len(completed_v2),
        "v2_zero_work_builds": len(status_completed_v2) - len(completed_v2),
        "required_source_recovery_builds_requested": len(required_recovery_builds),
        "required_source_recovery_builds_completed": len(
            completed_required_recovery_builds
        ),
        "required_source_recovery_evidence_mismatches": (
            required_recovery_evidence_mismatches
        ),
        "paired_builds_requested": len(requested_pair_ids),
        "paired_builds_completed": completed_pair_count,
        "git_revision": git_revision,
        "git_dirty": any(bool(build.get("git_dirty")) for build in builds),
        "builds_requested": len(builds),
        "builds_completed": len(completed),
        "adapters_requested": adapters_requested,
        "adapters_succeeded": len(completed_adapter_names),
        "source_observations_requested": source_requested,
        "source_observations_completed": source_completed,
        "source_observations_uncompleted": source_uncompleted,
        "source_completion_rate_pct": _percent(
            source_completed,
            source_requested,
        ),
        "full_pipeline_retry_rate_pct": _percent(
            sum(
                int(build.get("full_pipeline_retries") or 0) > 0 for build in v2_builds
            ),
            len(v2_builds),
        ),
        "v2_full_pipeline_retry_count": sum(
            int(build.get("full_pipeline_retries") or 0)
            for build in builds
            if build.get("research_version") == 2
        ),
        "source_only_retry_count": sum(
            int(build.get("source_only_retries") or 0) for build in v2_builds
        ),
        "source_artifact_reuse_applicable_count": len(reuse_applicable),
        "source_artifact_reuse_rate_pct": _percent(
            sum(
                build.get("source_artifact_reuse_observed") is True
                for build in reuse_applicable
            ),
            len(reuse_applicable),
        )
        if reuse_applicable
        else None,
        "model_call_gate_population": "completed_v2_production_builds",
        "model_call_gate_sample_size": len(v2_model_call_counts),
        "production_build_versions_observed": len(completed_versions),
        "median_total_model_calls_per_completed_brief": (
            round(float(statistics.median(v2_model_call_counts)), 6)
            if v2_model_call_counts
            else None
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
        "max_primary_endpoint_bytes": (
            max(primary_payload_sizes) if primary_payload_sizes else None
        ),
        "v1_quality_score": _mean(version_scores[1]),
        "v2_quality_score": _mean(version_scores[2]),
    }


def _live_source_report(
    *,
    source_names: List[str],
    qualification_profile: str,
    v2_count: int,
    pair_count: int,
    planned_build_count: int,
    builds: List[Mapping[str, Any]],
    admin_measurement: Mapping[str, Any],
    started_at: str,
    source_state: Mapping[str, Any],
    partial: bool,
    halted_on_failure: bool,
) -> Dict[str, Any]:
    summary = summarize_live_source_evidence(
        builds,
        admin_measurement,
        adapters_requested=len(source_names),
        configured_sources=source_names,
    )
    if partial:
        summary["qualification_eligible"] = False
    report: Dict[str, Any] = {
        "benchmark_version": REPORT_VERSION,
        "mode": "live-sources",
        "partial": partial,
        "configured_sources": list(source_names),
        "qualification": {
            "profile": qualification_profile,
            "qualification_eligible_profile": (
                qualification_profile == "production"
            ),
            "minimum_completed_v2_builds": PRODUCTION_V2_BUILD_COUNT,
            "minimum_completed_pair_count": PRODUCTION_PAIRED_BUILD_COUNT,
            "planned_v2_builds": v2_count,
            "planned_pair_count": pair_count,
            "serial_execution": True,
        },
        "checkpoint": {
            "completed_build_records": len(builds),
            "planned_build_records": planned_build_count,
            "halted_on_failure": halted_on_failure,
            "qualification_eligible": False if partial else bool(
                summary.get("qualification_eligible")
            ),
        },
        "summary": summary,
        "builds": list(builds),
        "admin_payload": dict(admin_measurement),
    }
    report["provenance"] = _provenance(
        mode="live-sources",
        synthetic=False,
        started_at=started_at,
        source_state=source_state,
        execution_kind=(
            "live-sources-partial-checkpoint"
            if partial
            else "live-sources-production-build"
        ),
    )
    report["provenance"]["qualification_profile"] = qualification_profile
    report["provenance"]["qualification_eligible"] = (
        False
        if partial
        else bool(summary.get("qualification_eligible"))
    )
    return report


def _partial_report_path(output: Path) -> Path:
    suffix = output.suffix or ".json"
    return output.with_name(f"{output.stem}.partial{suffix}")


def _live_build_irrevocably_failed(
    build: Mapping[str, Any],
    configured_sources: Iterable[str],
) -> bool:
    if not _has_qualifying_production_output(build):
        return True
    if build.get("research_version") != 2:
        return False
    full_retries = build.get("full_pipeline_retries")
    if (
        isinstance(full_retries, bool)
        or not isinstance(full_retries, int)
        or full_retries != 0
    ):
        return True
    if build.get("required_source_recovery") is True:
        return not _derive_required_source_recovery_success(
            build,
            configured_sources,
        )
    return False


async def _run_live_sources(
    source_names: List[str],
    *,
    qualification_profile: str = "production",
    v2_build_count: int | None = None,
    paired_build_count: int | None = None,
    partial_output: Path | None = None,
) -> Dict[str, Any]:
    started_at = _timestamp()
    v2_count, pair_count = _resolve_live_source_counts(
        qualification_profile=qualification_profile,
        v2_build_count=v2_build_count,
        paired_build_count=paired_build_count,
    )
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

    matrix = _live_source_build_matrix(
        load_live_source_scenarios(),
        v2_build_count=v2_count,
        paired_build_count=pair_count,
    )
    admin_not_measured = {
        "endpoint": "/api/admin/status",
        "status": "not_measured",
        "bytes": None,
        "duration_s": 0.0,
        "reason_code": "matrix_incomplete",
    }
    with _isolated_runtime():
        builds: List[Mapping[str, Any]] = []
        for spec in matrix:
            build = await _run_production_build(
                research_version=spec.research_version,
                source_names=source_names,
                scenario_id=spec.scenario.id,
                sample_id=spec.sample_id,
                pair_id=spec.pair_id,
                source_state=source_state,
                synthetic=False,
                qualification_profile=qualification_profile,
                required_source_recovery=(
                    spec.scenario.required_source_recovery
                ),
                required_source_min_items=(
                    spec.scenario.required_source_min_items
                ),
                statement=spec.scenario.statement,
                source_queries_override={
                    source: [
                        (
                            spec.scenario.hacker_news_query
                            if source == "hacker_news"
                            else spec.scenario.statement
                        )
                    ]
                    for source in source_names
                },
                target_items=spec.scenario.target_items,
                candidate_limit=spec.scenario.candidate_limit,
                topic_prefix=f"live-{spec.sample_id}",
            )
            builds.append(build)
            failed = _live_build_irrevocably_failed(
                build,
                source_names,
            )
            checkpoint = _live_source_report(
                source_names=source_names,
                qualification_profile=qualification_profile,
                v2_count=v2_count,
                pair_count=pair_count,
                planned_build_count=len(matrix),
                builds=builds,
                admin_measurement=admin_not_measured,
                started_at=started_at,
                source_state=source_state,
                partial=True,
                halted_on_failure=failed,
            )
            if partial_output is not None:
                _atomic_write_json(partial_output, checkpoint)
            if failed:
                return checkpoint
        admin_measurement = await _measure_admin_initial_payload()
    return _live_source_report(
        source_names=source_names,
        qualification_profile=qualification_profile,
        v2_count=v2_count,
        pair_count=pair_count,
        planned_build_count=len(matrix),
        builds=builds,
        admin_measurement=admin_measurement,
        started_at=started_at,
        source_state=source_state,
        partial=False,
        halted_on_failure=False,
    )


def run_benchmark_suite(mode: str = "offline") -> Dict[str, Any]:
    scenarios = load_benchmark_scenarios()
    if mode == "offline":
        return asyncio.run(_run_offline(scenarios))
    if mode == "live-inference":
        return asyncio.run(_run_live_inference(scenarios))
    if mode == "live-sources":
        return asyncio.run(_run_live_sources(list(DEFAULT_PUBLIC_LIVE_SOURCES)))
    raise ValueError(f"Unsupported benchmark mode: {mode}")


def _benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Morning Dispatch Agentic 0.2 benchmark"
    )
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
    parser.add_argument(
        "--live-source-profile",
        choices=("production", "smoke"),
        default="production",
        help=(
            "Qualification matrix size for live-sources mode. Production requires "
            "at least 20 V2 builds and 3 paired baselines; smoke is bounded and "
            "never qualification-eligible."
        ),
    )
    parser.add_argument(
        "--v2-build-count",
        type=int,
        help="Override the number of V2 live-source builds within profile bounds",
    )
    parser.add_argument(
        "--paired-build-count",
        type=int,
        help="Override the number of paired V1/V2 baselines within profile bounds",
    )
    return parser


def main() -> None:
    parser = _benchmark_parser()
    args = parser.parse_args()
    default_filename = f"benchmark_{args.mode.replace('-', '_')}.json"
    if args.mode == "live-sources" and args.live_source_profile == "smoke":
        default_filename = "benchmark_live_sources_smoke.json"
    output = args.output or (args.evidence_dir / default_filename)
    canonical_live_output = (
        args.evidence_dir / "benchmark_live_sources.json"
    ).resolve()
    if (
        args.mode == "live-sources"
        and args.live_source_profile == "smoke"
        and output.resolve() == canonical_live_output
    ):
        parser.error(
            "smoke evidence cannot overwrite the canonical production "
            "live-source report"
        )
    scenarios = load_benchmark_scenarios()
    if args.mode == "offline":
        report = asyncio.run(_run_offline(scenarios))
    elif args.mode == "live-inference":
        report = asyncio.run(_run_live_inference(scenarios))
    else:
        source_names = [
            value.strip() for value in args.sources.split(",") if value.strip()
        ]
        try:
            report = asyncio.run(
                _run_live_sources(
                    source_names,
                    qualification_profile=args.live_source_profile,
                    v2_build_count=args.v2_build_count,
                    paired_build_count=args.paired_build_count,
                    partial_output=_partial_report_path(output),
                )
            )
        except ValueError as exc:
            parser.error(str(exc))

    if args.mode == "live-sources" and report.get("partial") is True:
        partial_path = _partial_report_path(output)
        print("Benchmark halted after the first failed production build.")
        print(f"Partial report: {partial_path}")
        print(json.dumps(report["summary"], indent=2))
        raise SystemExit(1)

    _atomic_write_json(output, report)
    if args.mode == "live-sources":
        _partial_report_path(output).unlink(missing_ok=True)
    print(f"Benchmark completed: {args.mode}")
    print(f"Report: {output}")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
