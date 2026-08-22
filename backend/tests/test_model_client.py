from __future__ import annotations

import asyncio
import json as json_module
from contextlib import asynccontextmanager

import httpx
import pytest

from backend.agents.model import ModelClient, ModelClientConfig, ModelClientError, ModelResponse
from backend.agents.model import client as model_client_module


class _FakeStreamResponse:
    def __init__(self, lines: list[str]):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _CapturingHttpClient:
    def __init__(self):
        self.payloads: list[dict[str, object]] = []

    async def post(self, url, *, headers, json):
        self.payloads.append(json)
        if url.endswith("/chat"):
            payload = {
                "message": {"content": '{"ok":true}'},
                "eval_count": 3,
                "prompt_eval_count": 4,
            }
        else:
            payload = {
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            }
        return httpx.Response(
            200,
            json=payload,
            request=httpx.Request("POST", url, headers=headers),
        )

    def stream(self, _method, url, *, headers, json):
        self.payloads.append(json)
        content = [
            "data: "
            + json_module.dumps(
                {
                    "choices": [
                        {"delta": {"content": '{"ok":'}},
                    ]
                }
            ),
            "data: "
            + json_module.dumps(
                {
                    "choices": [
                        {"delta": {"content": "true}"}},
                    ],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 3,
                    },
                }
            ),
            "data: [DONE]",
        ]
        return _FakeStreamResponse(content)


def _install_capturing_http_client(monkeypatch):
    transport = _CapturingHttpClient()

    @asynccontextmanager
    async def leased(_config):
        yield transport

    monkeypatch.setattr(model_client_module, "_leased_http_client", leased)
    return transport


def test_model_client_retries_transient_connection_drop(monkeypatch):
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="Gemma4-MTP-26B-BF16",
            provider="local",
        )
    )
    attempts = 0

    async def flaky_once(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelClientError(
                "peer closed connection without sending complete message body (incomplete chunked read)",
                status="model_error",
            )
        return ModelResponse(
            content='{"ok": true}',
            queue_wait_ms=0,
            ttft_ms=None,
            generation_ms=1,
            total_ms=1,
            prompt_tokens=1,
            completion_tokens=1,
            tokens_per_sec=1.0,
        )

    monkeypatch.setattr(client, "_complete_response_once", flaky_once)

    response = asyncio.run(client.complete_response(system="system", prompt="prompt", max_tokens=8))

    assert response.content == '{"ok": true}'
    assert attempts == 2


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ReadTimeout("timed out"), "timeout"),
        (httpx.RemoteProtocolError("incomplete chunked read"), "transport_error"),
        (RuntimeError("peer closed connection"), "transport_error"),
        (RuntimeError("unexpected provider failure"), "model_error"),
    ],
)
def test_model_client_classifies_transport_failures(error, expected):
    assert model_client_module._status_for_transport_exception(error) == expected


def test_model_client_retries_classified_transport_error(monkeypatch):
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="local-model",
            provider="local",
        )
    )
    attempts = 0

    async def transport_failure_once(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelClientError(
                "incomplete response body",
                status="transport_error",
            )
        return ModelResponse(
            content='{"ok": true}',
            queue_wait_ms=0,
            ttft_ms=None,
            generation_ms=1,
            total_ms=1,
            prompt_tokens=1,
            completion_tokens=1,
            tokens_per_sec=1.0,
        )

    async def no_delay(_seconds):
        return None

    monkeypatch.setattr(model_client_module.asyncio, "sleep", no_delay)
    monkeypatch.setattr(client, "_complete_response_once", transport_failure_once)

    response = asyncio.run(
        client.complete_response(system="system", prompt="prompt", max_tokens=8)
    )

    assert response.content == '{"ok": true}'
    assert attempts == 2


def test_model_client_retries_transient_http_service_error(monkeypatch):
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="local-model",
            provider="local",
        )
    )
    attempts = 0

    async def no_delay(_seconds):
        return None

    async def unavailable_once(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelClientError(
                "503 Service Unavailable",
                status="service_unavailable",
            )
        return ModelResponse(
            content='{"ok": true}',
            queue_wait_ms=0,
            ttft_ms=None,
            generation_ms=1,
            total_ms=1,
            prompt_tokens=1,
            completion_tokens=1,
            tokens_per_sec=1.0,
        )

    monkeypatch.setattr(model_client_module.asyncio, "sleep", no_delay)
    monkeypatch.setattr(client, "_complete_response_once", unavailable_once)

    response = asyncio.run(
        client.complete_response(
            system="system",
            prompt="prompt",
            max_tokens=8,
        )
    )

    assert response.content == '{"ok": true}'
    assert attempts == 2


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (429, "rate_limited"),
        (500, "service_unavailable"),
        (503, "service_unavailable"),
        (507, "model_capacity"),
        (401, "http_error"),
    ],
)
def test_model_client_classifies_retryable_http_statuses(
    status_code: int,
    expected: str,
):
    assert model_client_module._status_for_http(status_code) == expected


def test_model_client_does_not_retry_auth_error(monkeypatch):
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="local-model",
            provider="local",
        )
    )
    attempts = 0

    async def unauthorized(**_kwargs):
        nonlocal attempts
        attempts += 1
        raise ModelClientError("401 Unauthorized", status="http_error")

    monkeypatch.setattr(client, "_complete_response_once", unauthorized)

    with pytest.raises(ModelClientError):
        asyncio.run(client.complete_response(system="system", prompt="prompt", max_tokens=8))
    assert attempts == 1


@pytest.mark.anyio
async def test_openai_json_schema_payload_and_legacy_json_object(monkeypatch):
    transport = _install_capturing_http_client(monkeypatch)
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="local-model",
            provider="local",
        )
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    assert await client.complete_json(
        system="system",
        prompt="strict",
        response_schema=schema,
    ) == {"ok": True}
    assert await client.complete_json(
        system="system",
        prompt="legacy",
    ) == {"ok": True}

    assert transport.payloads[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_response",
            "strict": True,
            "schema": schema,
        },
    }
    assert transport.payloads[1]["response_format"] == {
        "type": "json_object"
    }


@pytest.mark.anyio
async def test_openai_streaming_json_schema_payload(monkeypatch):
    transport = _install_capturing_http_client(monkeypatch)
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="local-model",
            provider="local",
        )
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    streamed: list[str] = []

    result = await client.complete_json(
        system="system",
        prompt="stream",
        on_token=streamed.append,
        response_schema=schema,
    )

    assert result == {"ok": True}
    assert "".join(streamed) == '{"ok":true}'
    assert transport.payloads[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_response",
            "strict": True,
            "schema": schema,
        },
    }


@pytest.mark.anyio
async def test_ollama_json_schema_uses_format_object(monkeypatch):
    transport = _install_capturing_http_client(monkeypatch)
    client = ModelClient(
        ModelClientConfig(
            base_url="http://127.0.0.1:11434/api",
            model="local-model",
            provider="local",
            api_mode="ollama",
        )
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    assert await client.complete_json(
        system="system",
        prompt="strict",
        response_schema=schema,
    ) == {"ok": True}
    assert transport.payloads[0]["format"] == schema
