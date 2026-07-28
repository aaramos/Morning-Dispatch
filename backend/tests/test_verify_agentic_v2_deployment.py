from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator
from urllib.parse import urlsplit

import pytest

from scripts.verify_agentic_v2_deployment import (
    VerificationConfig,
    verify_deployment,
)


class _FakeDeploymentHandler(BaseHTTPRequestHandler):
    revision = "abc1234"
    default_version = 1
    active_count = 0
    include_openapi_versions = True
    release_source = "environment"
    post_requests: list[tuple[str, dict[str, Any]]] = []
    sessions: dict[str, int] = {}

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, body: str, content_type: str) -> None:
        encoded = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._send_json({"status": "ok"})
        elif path == "/api/admin/status":
            self._send_json(
                {
                    "system": {
                        "research_version": self.default_version,
                        "release": {
                            "revision": self.revision,
                            "source": self.release_source,
                        },
                    }
                }
            )
        elif path == "/openapi.json":
            version_schema: dict[str, Any] = (
                {"anyOf": [{"enum": [1]}, {"enum": [2]}]}
                if self.include_openapi_versions
                else {"enum": [1]}
            )
            self._send_json(
                {
                    "components": {
                        "schemas": {
                            "RefinementStart": {
                                "properties": {"research_version": version_schema}
                            },
                            "RefinementStreamMessage": {
                                "properties": {"research_version": version_schema}
                            },
                        }
                    }
                }
            )
        elif path == "/":
            self._send_text(
                '<html><script type="module" src="/assets/app.js"></script></html>',
                "text/html",
            )
        elif path == "/assets/app.js":
            self._send_text(
                'const labels=["V1 Stable","V2 Preview",'
                '"morning_dispatch_research_version"];',
                "application/javascript",
            )
        elif path == "/api/admin/library":
            self._send_json({"items": [], "meta": {"returned": 0}})
        elif path == "/api/admin/library/activity":
            self._send_json(
                {
                    "items": [],
                    "meta": {
                        "active_count": self.active_count,
                        "returned": 0,
                        "truncated": False,
                    },
                }
            )
        else:
            self._send_json({"detail": "not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        path = urlsplit(self.path).path
        self.post_requests.append((path, payload))

        if path == "/api/explore/refinement-sessions":
            version = int(payload["research_version"])
            session_id = f"session-v{version}"
            self.sessions[session_id] = version
            if version == 1:
                self._send_json(
                    {
                        "session_id": session_id,
                        "research_version": 1,
                    }
                )
            else:
                self._send_json(
                    {
                        "session": {"session_id": session_id},
                        "research_version": 2,
                    }
                )
            return

        prefix = "/api/explore/refinement-sessions/"
        suffix = "/messages"
        if path.startswith(prefix) and path.endswith(suffix):
            session_id = path[len(prefix) : -len(suffix)]
            version = self.sessions[session_id]
            if version == 1:
                self._send_json(
                    {
                        "session_id": session_id,
                        "research_version": version,
                    }
                )
            else:
                self._send_json(
                    {
                        "session": {"session_id": session_id},
                        "research_version": version,
                    }
                )
            return

        self._send_json({"detail": "not found"}, status=404)


@contextmanager
def _fake_deployment() -> Iterator[str]:
    handler = type("FakeDeploymentHandler", (_FakeDeploymentHandler,), {})
    handler.post_requests = []
    handler.sessions = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_default_verification_is_read_only() -> None:
    with _fake_deployment() as (base_url, handler):
        report = verify_deployment(
            VerificationConfig(
                base_url=base_url,
                expected_revision="abc1234",
            )
        )

    assert report["ok"] is True
    assert report["mode"] == "read-only"
    assert handler.post_requests == []


def test_explicit_session_exercise_checks_v1_and_v2_pinning() -> None:
    with _fake_deployment() as (base_url, handler):
        report = verify_deployment(
            VerificationConfig(
                base_url=base_url,
                expected_revision="abc1234",
                exercise_sessions=True,
            )
        )

    assert report["ok"] is True
    assert report["mode"] == "session-exercising"
    starts = [
        payload
        for path, payload in handler.post_requests
        if path == "/api/explore/refinement-sessions"
    ]
    assert [payload["research_version"] for payload in starts] == [1, 2]
    assert len(handler.post_requests) == 4


@pytest.mark.parametrize(
    ("attribute", "value", "failed_check"),
    [
        ("active_count", 1, "compact activity/no active builds"),
        ("include_openapi_versions", False, "OpenAPI version contract"),
        ("release_source", "git", "admin release/default"),
    ],
)
def test_verification_fails_closed(
    attribute: str,
    value: object,
    failed_check: str,
) -> None:
    with _fake_deployment() as (base_url, handler):
        setattr(handler, attribute, value)
        report = verify_deployment(
            VerificationConfig(
                base_url=base_url,
                expected_revision="abc1234",
            )
        )

    assert report["ok"] is False
    assert any(
        result["check"] == failed_check and result["ok"] is False
        for result in report["results"]
    )


def test_tailscale_target_must_match_local_release() -> None:
    with _fake_deployment() as (base_url, _handler):
        report = verify_deployment(
            VerificationConfig(
                base_url=base_url,
                tailscale_url=base_url,
                expected_revision="abc1234",
            )
        )

    assert report["ok"] is True
    assert any(
        result["target"] == "cross-target"
        and result["check"] == "release parity"
        and result["ok"] is True
        for result in report["results"]
    )
