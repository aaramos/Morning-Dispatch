from __future__ import annotations

import asyncio
import json

import httpx
from httpx._content import IteratorByteStream

from backend.agents.model import client as model_client_module
from backend.app.core.config import get_settings, reset_settings_cache
from backend.app.services import model_routing


def configure_runtime(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv("MORNING_DISPATCH_DB_PATH", str(runtime / "data" / "db" / "morning_dispatch.sqlite3"))
    monkeypatch.setenv("MORNING_DISPATCH_MODEL_API_KEY", "local-key")
    monkeypatch.setenv("MORNING_DISPATCH_LIBRARIAN_MODEL", "local-default")
    monkeypatch.setenv("MORNING_DISPATCH_LIBRARIAN_USE_MODEL", "true")
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(runtime / "missing-hermes.env"))
    return runtime


def test_routes_are_local_only(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    settings = get_settings()

    status = model_routing.routes_status(settings)

    assert [provider["id"] for provider in status["providers"]] == ["local", "ollama"]
    assert status["routes"]["editorial"]["provider"] == "local"
    assert status["routes"]["editorial"]["effective_model"] == "local-default"
    assert status["defaults"] == {"local": "local-default", "ollama": None}


def test_routes_can_set_per_agent_local_model(monkeypatch, tmp_path):
    runtime = configure_runtime(monkeypatch, tmp_path)
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"editorial": {"provider": "ollama_cloud", "model": "Gemma4-Fast"}},
    )

    payload = json.loads((runtime / "data" / "model-settings.json").read_text(encoding="utf-8"))
    # Cloud was removed: any saved route is forced to local, but the model choice is kept.
    assert payload["model_routes"]["editorial"]["provider"] == "local"
    assert payload["model_routes"]["editorial"]["model"] == "Gemma4-Fast"

    # Drop the TTL-cached Settings so the saved routes are visible immediately.
    reset_settings_cache()
    resolution = model_routing.client_for_agent("editorial", settings=get_settings(), items=[])
    assert resolution.client is not None
    assert resolution.client.config.provider == "local"
    assert resolution.client.config.model == "Gemma4-Fast"


def test_client_for_agent_uses_local_model(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    settings = get_settings()

    resolution = model_routing.client_for_agent("critic", settings=settings, items=[])

    assert resolution.privacy_forced_local is False
    assert resolution.client is not None
    assert resolution.client.config.provider == "local"
    assert resolution.client.config.api_mode == "openai"
    assert resolution.client.config.model == "local-default"


def test_save_model_api_key_writes_secret(monkeypatch, tmp_path):
    runtime = configure_runtime(monkeypatch, tmp_path)
    # The real key can leak in via the OMLX_API_KEY / LM_API_KEY fallbacks in
    # config.py:298-303, so clear all three to make the assertion hermetic.
    monkeypatch.delenv("MORNING_DISPATCH_MODEL_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.delenv("LM_API_KEY", raising=False)
    settings = get_settings()

    result = model_routing.save_model_api_key(settings, "sk-local-123")

    assert result["configured"] is True
    key_path = runtime / "secrets" / "model" / "api_key"
    assert key_path.read_text(encoding="utf-8") == "sk-local-123"
    # A freshly loaded Settings should pick the key up from disk.
    reset_settings_cache()
    assert get_settings().model_api_key == "sk-local-123"


def test_streaming_http_error_detail_does_not_mask_model_fallback():
    response = httpx.Response(
        401,
        request=httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions"),
        stream=IteratorByteStream(iter([b'{"error":"invalid api key"}'])),
    )

    detail = model_client_module._response_detail(response)

    assert detail == "Unauthorized"


def test_ollama_route_resolves_to_ollama_client(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_API_KEY", "ollama-key")
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_DEFAULT_MODEL", "deepseek-v4-flash")
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"translation": {"provider": "ollama", "model": "glm-5.2"}},
    )
    reset_settings_cache()
    resolution = model_routing.client_for_agent("translation", settings=get_settings(), items=[])

    assert resolution.client is not None
    assert resolution.client.config.provider == "ollama"
    assert resolution.client.config.api_mode == "ollama"
    assert resolution.client.config.model == "glm-5.2"
    assert resolution.client.config.base_url == "https://ollama.com/api"
    assert resolution.privacy_forced_local is False
    # A cloud route with a local fallback target reports fallback_configured so
    # callers know a call-time failover to local is armed.
    assert resolution.fallback_configured is True


def test_ollama_route_falls_back_to_local_when_key_missing(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    monkeypatch.delenv("MORNING_DISPATCH_OLLAMA_API_KEY", raising=False)
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"translation": {"provider": "ollama", "model": "glm-5.2"}},
    )
    reset_settings_cache()
    resolution = model_routing.client_for_agent("translation", settings=get_settings(), items=[])

    assert resolution.client is not None
    assert resolution.client.config.provider == "local"
    assert resolution.fallback_configured is True


def test_ollama_route_privacy_forces_local_for_private_sources(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_API_KEY", "ollama-key")
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_DEFAULT_MODEL", "deepseek-v4-flash")
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"librarian": {"provider": "ollama", "model": "glm-5.2", "allow_private_cloud": False}},
    )
    reset_settings_cache()
    private_items = [{"payload": {"source_type": "gmail"}}]
    resolution = model_routing.client_for_agent("librarian", settings=get_settings(), items=private_items)

    assert resolution.client is not None
    assert resolution.client.config.provider == "local"
    assert resolution.privacy_forced_local is True


def test_ollama_route_allows_private_cloud_when_opted_in(monkeypatch, tmp_path):
    configure_runtime(monkeypatch, tmp_path)
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_API_KEY", "ollama-key")
    monkeypatch.setenv("MORNING_DISPATCH_OLLAMA_DEFAULT_MODEL", "deepseek-v4-flash")
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"librarian": {"provider": "ollama", "model": "glm-5.2", "allow_private_cloud": True}},
    )
    reset_settings_cache()
    private_items = [{"payload": {"source_type": "gmail"}}]
    resolution = model_routing.client_for_agent("librarian", settings=get_settings(), items=private_items)

    assert resolution.client is not None
    assert resolution.client.config.provider == "ollama"
    assert resolution.privacy_forced_local is False


def test_save_routes_round_trips_provider_and_privacy(monkeypatch, tmp_path):
    runtime = configure_runtime(monkeypatch, tmp_path)
    settings = get_settings()

    model_routing.save_routes(
        settings,
        {"editorial": {"provider": "ollama", "model": "kimi-k2.6", "allow_private_cloud": True}},
    )

    payload = json.loads((runtime / "data" / "model-settings.json").read_text(encoding="utf-8"))
    assert payload["model_routes"]["editorial"]["provider"] == "ollama"
    assert payload["model_routes"]["editorial"]["model"] == "kimi-k2.6"
    assert payload["model_routes"]["editorial"]["allow_private_cloud"] is True


def test_save_ollama_api_key_writes_secret(monkeypatch, tmp_path):
    runtime = configure_runtime(monkeypatch, tmp_path)
    monkeypatch.delenv("MORNING_DISPATCH_OLLAMA_API_KEY", raising=False)
    settings = get_settings()

    result = model_routing.save_ollama_api_key(settings, "«redacted:sk-…»")

    assert result["configured"] is True
    key_path = runtime / "secrets" / "ollama" / "api_key"
    assert key_path.read_text(encoding="utf-8") == "«redacted:sk-…»"
    reset_settings_cache()
    assert get_settings().ollama_api_key == "«redacted:sk-…»"


class _FakeClient:
    """Minimal async client standing in for a real ModelClient."""

    def __init__(self, *, provider: str, fail_with: Exception | None = None):
        self.config = model_routing.ModelClientConfig(
            base_url="http://127.0.0.1:1234", model="m", provider=provider
        )
        self.provider = provider
        self.calls: list[str] = []
        self._fail_with = fail_with

    async def complete_json(self, *args, **kwargs):
        self.calls.append("complete_json")
        if self._fail_with is not None:
            raise self._fail_with
        return {"provider": self.provider}


def test_failover_model_client_reroutes_runtime_error_to_local():
    async def _run():
        primary = _FakeClient(provider="ollama", fail_with=model_routing.ModelClientError("boom", status="model_error"))
        local = _FakeClient(provider="local")
        wrapper = model_routing._FailoverModelClient(primary, local, stage="critic")
        result = await wrapper.complete_json(prompt="x")
        return result, primary.calls, local.calls

    result, primary_calls, local_calls = asyncio.run(_run())
    assert result == {"provider": "local"}
    assert primary_calls == ["complete_json"]
    assert local_calls == ["complete_json"]


def test_failover_model_client_propagates_parse_error_without_fallback():
    async def _run():
        primary = _FakeClient(provider="ollama", fail_with=model_routing.ModelClientError("bad schema", status="schema_error"))
        local = _FakeClient(provider="local")
        wrapper = model_routing._FailoverModelClient(primary, local, stage="critic")
        try:
            await wrapper.complete_json(prompt="x")
            return None, primary.calls, local.calls
        except model_routing.ModelClientError:
            return "raised", primary.calls, local.calls

    outcome, primary_calls, local_calls = asyncio.run(_run())
    assert outcome == "raised"
    # Malformed-model-output must NOT degrade to local.
    assert primary_calls == ["complete_json"]
    assert local_calls == []


def test_failover_model_client_passes_through_success_from_primary():
    async def _run():
        primary = _FakeClient(provider="ollama")
        local = _FakeClient(provider="local")
        wrapper = model_routing._FailoverModelClient(primary, local, stage="critic")
        result = await wrapper.complete_json(prompt="x")
        return result, local.calls

    result, local_calls = asyncio.run(_run())
    assert result == {"provider": "ollama"}
    assert local_calls == []


def test_failover_model_client_no_local_means_no_fallback():
    async def _run():
        primary = _FakeClient(provider="ollama", fail_with=model_routing.ModelClientError("boom", status="timeout"))
        wrapper = model_routing._FailoverModelClient(primary, None, stage="critic")
        try:
            await wrapper.complete_json(prompt="x")
            return "no-raise"
        except model_routing.ModelClientError:
            return "raised"

    assert asyncio.run(_run()) == "raised"
