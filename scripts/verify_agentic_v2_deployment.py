#!/usr/bin/env python3
"""Read-only deployment verification for Morning Dispatch Agentic V2.

The default verification path only issues HTTP GET requests. Session creation
and model-backed interview checks are available only through the explicit
``--exercise-sessions`` flag.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
ADMIN_LIBRARY_LIMIT = 150 * 1024
ACTIVITY_LIMIT = 64 * 1024
STATIC_ASSET_LIMIT = 20 * 1024 * 1024
TOGGLE_MARKERS = (
    "V1 Stable",
    "V2 Preview",
    "morning_dispatch_research_version",
)


@dataclass(frozen=True)
class CheckResult:
    target: str
    check: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class VerificationConfig:
    base_url: str = DEFAULT_BASE_URL
    tailscale_url: str | None = None
    expected_revision: str | None = None
    expected_default: int = 1
    exercise_sessions: bool = False
    timeout_seconds: float = 10.0


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    headers: dict[str, str]

    def json(self) -> Any:
        return json.loads(self.body)


class VerificationError(RuntimeError):
    """A safe, operator-facing verification failure."""


class HttpClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout_seconds = timeout_seconds

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> HttpResponse:
        url = urljoin(self.base_url, path.lstrip("/"))
        body = None
        headers = {
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            "User-Agent": "morning-dispatch-agentic-v2-verifier/1",
        }
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(url, data=body, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return HttpResponse(
                    status=response.status,
                    body=response.read(),
                    headers={key.lower(): value for key, value in response.headers.items()},
                )
        except HTTPError as exc:
            safe_body = exc.read(512).decode("utf-8", errors="replace")
            raise VerificationError(
                f"{method} {path} returned HTTP {exc.code}: {safe_body}"
            ) from exc
        except (TimeoutError, URLError) as exc:
            raise VerificationError(f"{method} {path} failed: {exc.reason}") from exc


def _local_revision() -> str | None:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    revision = result.stdout.strip()
    return revision or None


def _revision_matches(actual: str, expected: str) -> bool:
    return actual == expected or actual.startswith(expected) or expected.startswith(actual)


def _enum_values(schema: Any) -> set[int]:
    values: set[int] = set()
    if isinstance(schema, dict):
        enum = schema.get("enum")
        if isinstance(enum, list):
            values.update(value for value in enum if isinstance(value, int))
        const = schema.get("const")
        if isinstance(const, int):
            values.add(const)
        for value in schema.values():
            values.update(_enum_values(value))
    elif isinstance(schema, list):
        for value in schema:
            values.update(_enum_values(value))
    return values


def _read_json(response: HttpResponse, label: str) -> Any:
    try:
        return response.json()
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"{label} did not return valid JSON") from exc


def _record(
    results: list[CheckResult],
    target: str,
    check: str,
    callback: Any,
) -> Any:
    try:
        detail, value = callback()
    except (AssertionError, KeyError, TypeError, ValueError, VerificationError) as exc:
        results.append(CheckResult(target, check, False, str(exc)))
        return None
    results.append(CheckResult(target, check, True, detail))
    return value


def _verify_read_only_target(
    *,
    label: str,
    client: HttpClient,
    expected_revision: str | None,
    expected_default: int,
) -> tuple[list[CheckResult], dict[str, Any]]:
    results: list[CheckResult] = []
    observations: dict[str, Any] = {}

    def health_check() -> tuple[str, None]:
        response = client.request("GET", "/api/health")
        payload = _read_json(response, "health endpoint")
        if response.status != 200 or payload.get("status") != "ok":
            raise VerificationError("health endpoint is not healthy")
        return "HTTP 200 with status=ok", None

    _record(results, label, "health", health_check)

    def admin_status_check() -> tuple[str, dict[str, Any]]:
        response = client.request("GET", "/api/admin/status")
        payload = _read_json(response, "admin status endpoint")
        system = payload["system"]
        actual_default = int(system["research_version"])
        release = system["release"]
        actual_revision = str(release["revision"]).strip()
        identity_source = str(release.get("source") or "").strip()
        if identity_source != "environment":
            raise VerificationError(
                "deployed release identity is not pinned to the process environment"
            )
        if actual_default != expected_default:
            raise VerificationError(
                f"default research version is {actual_default}, expected {expected_default}"
            )
        if not actual_revision:
            raise VerificationError("deployed release revision is empty")
        if expected_revision and not _revision_matches(actual_revision, expected_revision):
            raise VerificationError(
                f"deployed revision {actual_revision} does not match {expected_revision}"
            )
        observations["revision"] = actual_revision
        observations["default_version"] = actual_default
        return (
            f"revision={actual_revision}, identity=environment, "
            f"default research_version={actual_default}",
            payload,
        )

    _record(results, label, "admin release/default", admin_status_check)

    def openapi_check() -> tuple[str, None]:
        response = client.request("GET", "/openapi.json")
        payload = _read_json(response, "OpenAPI endpoint")
        schemas = payload["components"]["schemas"]
        required = ("RefinementStart", "RefinementStreamMessage")
        for schema_name in required:
            schema = schemas.get(schema_name)
            if not isinstance(schema, dict):
                raise VerificationError(f"OpenAPI schema {schema_name} is absent")
            property_schema = schema.get("properties", {}).get("research_version")
            if not isinstance(property_schema, dict):
                raise VerificationError(
                    f"{schema_name}.research_version is absent from OpenAPI"
                )
            if not {1, 2}.issubset(_enum_values(property_schema)):
                raise VerificationError(
                    f"{schema_name}.research_version does not advertise both 1 and 2"
                )
        return "per-request research_version supports 1 and 2", None

    _record(results, label, "OpenAPI version contract", openapi_check)

    def static_bundle_check() -> tuple[str, None]:
        index_response = client.request("GET", "/")
        if index_response.status != 200:
            raise VerificationError("application index did not return HTTP 200")
        html = index_response.body.decode("utf-8", errors="replace")
        sources = re.findall(
            r"""<script[^>]+src=["']([^"']+\.js(?:\?[^"']*)?)["']""",
            html,
            flags=re.IGNORECASE,
        )
        if not sources:
            raise VerificationError("no JavaScript bundle was referenced by the app index")

        total_bytes = 0
        bundle_text = ""
        for source in sources:
            response = client.request("GET", source)
            total_bytes += len(response.body)
            if total_bytes > STATIC_ASSET_LIMIT:
                raise VerificationError(
                    f"JavaScript assets exceed {STATIC_ASSET_LIMIT} byte smoke limit"
                )
            bundle_text += response.body.decode("utf-8", errors="replace")

        missing = [marker for marker in TOGGLE_MARKERS if marker not in bundle_text]
        if missing:
            raise VerificationError(f"static bundle is missing toggle markers: {missing}")
        return f"all toggle markers found across {total_bytes} bytes", None

    _record(results, label, "static V1/V2 toggle bundle", static_bundle_check)

    def library_check() -> tuple[str, None]:
        response = client.request("GET", "/api/admin/library?page=1&page_size=25")
        if len(response.body) >= ADMIN_LIBRARY_LIMIT:
            raise VerificationError(
                f"library payload is {len(response.body)} bytes; must be under "
                f"{ADMIN_LIBRARY_LIMIT}"
            )
        payload = _read_json(response, "admin library endpoint")
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise VerificationError("admin library response is missing meta")
        return f"payload={len(response.body)} bytes", None

    _record(results, label, "compact admin library payload", library_check)

    def activity_check() -> tuple[str, None]:
        response = client.request("GET", "/api/admin/library/activity")
        if len(response.body) >= ACTIVITY_LIMIT:
            raise VerificationError(
                f"activity payload is {len(response.body)} bytes; must be under "
                f"{ACTIVITY_LIMIT}"
            )
        payload = _read_json(response, "admin activity endpoint")
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise VerificationError("admin activity response is missing meta")
        active_count = int(meta.get("active_count", -1))
        if active_count != 0:
            raise VerificationError(
                f"{active_count} active build(s) remain; cutover requires zero"
            )
        observations["active_builds"] = active_count
        return f"payload={len(response.body)} bytes, active builds=0", None

    _record(results, label, "compact activity/no active builds", activity_check)
    return results, observations


def _session_id(payload: dict[str, Any]) -> str:
    direct = payload.get("session_id")
    if isinstance(direct, str) and direct:
        return direct
    session = payload.get("session")
    if isinstance(session, dict):
        nested = session.get("session_id")
        if isinstance(nested, str) and nested:
            return nested
    raise VerificationError("session response did not contain a session_id")


def _assert_session_version(
    payload: dict[str, Any],
    *,
    expected_version: int,
    expected_session_id: str | None = None,
) -> str:
    actual_version = payload.get("research_version")
    if actual_version != expected_version:
        raise VerificationError(
            f"session returned research_version={actual_version}, "
            f"expected {expected_version}"
        )
    session_id = _session_id(payload)
    if expected_session_id and session_id != expected_session_id:
        raise VerificationError(
            f"session identity changed from {expected_session_id} to {session_id}"
        )
    return session_id


def _exercise_session_pinning(
    client: HttpClient,
    label: str,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    for version in (1, 2):

        def check(version: int = version) -> tuple[str, None]:
            start = client.request(
                "POST",
                "/api/explore/refinement-sessions",
                json_body={
                    "statement": (
                        f"Deployment smoke: verify V{version} session version pinning"
                    ),
                    "research_version": version,
                    "source_selection": {},
                },
            )
            start_payload = _read_json(start, f"V{version} session creation")
            if not isinstance(start_payload, dict):
                raise VerificationError("session creation response is not an object")
            session_id = _assert_session_version(
                start_payload,
                expected_version=version,
            )

            follow_up = client.request(
                "POST",
                f"/api/explore/refinement-sessions/{session_id}/messages",
                json_body={
                    "answer": "",
                    "just_go_now": True,
                    "models": {},
                },
            )
            follow_up_payload = _read_json(
                follow_up, f"V{version} session continuation"
            )
            if not isinstance(follow_up_payload, dict):
                raise VerificationError("session continuation response is not an object")
            _assert_session_version(
                follow_up_payload,
                expected_version=version,
                expected_session_id=session_id,
            )
            return f"V{version} remained pinned across session continuation", None

        _record(results, label, f"V{version} session pinning", check)
    return results


def verify_deployment(config: VerificationConfig) -> dict[str, Any]:
    expected_revision = config.expected_revision or _local_revision()
    targets = [("localhost", config.base_url)]
    if config.tailscale_url:
        targets.append(("tailscale", config.tailscale_url))

    results: list[CheckResult] = []
    observations: dict[str, dict[str, Any]] = {}
    for label, url in targets:
        target_results, target_observations = _verify_read_only_target(
            label=label,
            client=HttpClient(url, config.timeout_seconds),
            expected_revision=expected_revision,
            expected_default=config.expected_default,
        )
        results.extend(target_results)
        observations[label] = target_observations

    if len(targets) == 2:

        def parity_check() -> tuple[str, None]:
            local = observations.get("localhost", {})
            remote = observations.get("tailscale", {})
            for key in ("revision", "default_version"):
                if key not in local or key not in remote:
                    raise VerificationError(
                        "cannot compare targets because a release check failed"
                    )
                if local[key] != remote[key]:
                    raise VerificationError(
                        f"localhost and Tailscale differ for {key}: "
                        f"{local[key]} != {remote[key]}"
                    )
            return "localhost and Tailscale expose the same release/default", None

        _record(results, "cross-target", "release parity", parity_check)

    if config.exercise_sessions:
        results.extend(
            _exercise_session_pinning(
                HttpClient(config.base_url, config.timeout_seconds),
                "localhost",
            )
        )

    passed = sum(result.ok for result in results)
    return {
        "ok": passed == len(results),
        "mode": "session-exercising" if config.exercise_sessions else "read-only",
        "expected_revision": expected_revision,
        "expected_default": config.expected_default,
        "checks_passed": passed,
        "checks_total": len(results),
        "results": [asdict(result) for result in results],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify an Agentic V2 deployment. Defaults to read-only HTTP GET checks; "
            "it never changes configuration, deploys, restarts, or rolls back."
        )
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--tailscale-url",
        help="Optional verified Tailscale URL to check against the same release",
    )
    parser.add_argument(
        "--expected-revision",
        help="Expected deployed git revision (defaults to this checkout's HEAD)",
    )
    parser.add_argument(
        "--expected-default",
        type=int,
        choices=(1, 2),
        default=1,
        help="Expected server default research version (default: 1)",
    )
    parser.add_argument(
        "--exercise-sessions",
        action="store_true",
        help=(
            "EXPLICITLY MUTATING: create V1/V2 sessions and continue them to verify "
            "pinning; this may invoke configured models"
        ),
    )
    parser.add_argument("--timeout-seconds", type=float, default=10.0)
    parser.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = verify_deployment(
        VerificationConfig(
            base_url=args.base_url,
            tailscale_url=args.tailscale_url,
            expected_revision=args.expected_revision,
            expected_default=args.expected_default,
            exercise_sessions=args.exercise_sessions,
            timeout_seconds=args.timeout_seconds,
        )
    )
    if args.json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"Agentic V2 deployment verification "
            f"({report['mode']}): {report['checks_passed']}/"
            f"{report['checks_total']} checks passed"
        )
        for result in report["results"]:
            marker = "PASS" if result["ok"] else "FAIL"
            print(
                f"[{marker}] {result['target']} / {result['check']}: "
                f"{result['detail']}"
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
