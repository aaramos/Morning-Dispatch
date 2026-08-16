from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.services import model_catalog


def settings(tmp_path: Path) -> Settings:
    return Settings(
        home_dir=tmp_path,
        data_dir=tmp_path / "data",
        secrets_dir=tmp_path / "secrets",
        database_path=tmp_path / "data" / "db.sqlite3",
        gmail_client_secret_path=tmp_path / "secrets" / "gmail" / "client.json",
        gmail_credentials_path=tmp_path / "secrets" / "gmail" / "credentials.json",
        gmail_oauth_state_path=tmp_path / "secrets" / "gmail" / "state.json",
        model_settings_path=tmp_path / "data" / "model-settings.json",
        brief_settings_path=tmp_path / "data" / "brief-settings.json",
        model_base_url="http://omlx.local/v1",
        model_api_key="test-key",
    )


def test_catalog_status_memoizes_within_ttl(monkeypatch, tmp_path):
    calls = []

    async def fake_fetch(_settings):
        calls.append(_settings)
        return [{"id": "model-a", "owned_by": "omlx", "created": None}]

    monkeypatch.setattr(model_catalog, "fetch_available_models", fake_fetch)

    first = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))
    second = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))

    assert len(calls) == 1
    assert first["available"] is True
    assert second == first

    model_catalog.reset_catalog_cache()
    asyncio.run(model_catalog.catalog_status(settings(tmp_path)))
    assert len(calls) == 2


def test_catalog_status_memoizes_errors(monkeypatch, tmp_path):
    calls = []

    async def failing_fetch(_settings):
        calls.append(_settings)
        raise model_catalog.ModelCatalogError("Could not reach the oMLX model catalog.")

    monkeypatch.setattr(model_catalog, "fetch_available_models", failing_fetch)

    first = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))
    second = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))

    assert len(calls) == 1
    assert first["available"] is False
    assert "Could not reach" in first["error"]
    assert second == first


def test_catalog_status_reflects_fresh_settings_despite_cache(monkeypatch, tmp_path):
    calls = []

    async def fake_fetch(_settings):
        calls.append(_settings)
        return [{"id": "model-a", "owned_by": "omlx", "created": None}]

    monkeypatch.setattr(model_catalog, "fetch_available_models", fake_fetch)

    base = settings(tmp_path)
    first = asyncio.run(model_catalog.catalog_status(base))
    updated = replace(base, librarian_model="model-a")
    second = asyncio.run(model_catalog.catalog_status(updated))

    assert len(calls) == 1
    assert first["selected_model"] != "model-a"
    assert second["selected_model"] == "model-a"
    assert second["models"] == first["models"]


def test_catalog_status_changed_base_url_misses_cache(monkeypatch, tmp_path):
    calls = []

    async def fake_fetch(_settings):
        calls.append(_settings)
        return [{"id": "model-a", "owned_by": "omlx", "created": None}]

    monkeypatch.setattr(model_catalog, "fetch_available_models", fake_fetch)

    base = settings(tmp_path)
    asyncio.run(model_catalog.catalog_status(base))
    asyncio.run(model_catalog.catalog_status(replace(base, model_base_url="http://other.local/v1")))

    assert len(calls) == 2


def test_catalog_status_includes_ollama_provider(monkeypatch, tmp_path):
    async def fake_local(_settings):
        return [{"id": "model-a", "owned_by": "omlx", "created": None}]

    async def fake_ollama(_settings):
        return [{"id": "deepseek-v4-flash", "owned_by": "ollama", "created": None}]

    monkeypatch.setattr(model_catalog, "fetch_available_models", fake_local)
    monkeypatch.setattr(model_catalog, "fetch_ollama_models", fake_ollama)

    result = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))

    assert list(result["providers"].keys()) == ["local", "ollama"]
    assert result["providers"]["ollama"]["available"] is True
    assert [m["id"] for m in result["providers"]["ollama"]["models"]] == ["deepseek-v4-flash"]
    # Top-level legacy fields still point at local.
    assert result["available"] is True
    assert [m["id"] for m in result["models"]] == ["model-a"]


def test_ollama_catalog_auth_failure_blames_ollama(monkeypatch, tmp_path):
    async def fake_local(_settings):
        return [{"id": "model-a", "owned_by": "omlx", "created": None}]

    async def fake_ollama(_settings):
        raise model_catalog.ModelCatalogError("Ollama rejected the configured API key.")

    monkeypatch.setattr(model_catalog, "fetch_available_models", fake_local)
    monkeypatch.setattr(model_catalog, "fetch_ollama_models", fake_ollama)

    result = asyncio.run(model_catalog.catalog_status(settings(tmp_path)))

    assert result["providers"]["ollama"]["available"] is False
    assert "Ollama" in result["providers"]["ollama"]["error"]
    # Local is unaffected by the ollama failure.
    assert result["providers"]["local"]["available"] is True


def test_ollama_v1_models_url_maps_api_base():
    assert model_catalog._ollama_v1_models_url("https://ollama.com/api") == "https://ollama.com/v1/models"
    assert model_catalog._ollama_v1_models_url("https://ollama.com/api/") == "https://ollama.com/v1/models"
    assert model_catalog._ollama_v1_models_url("http://127.0.0.1:11434/api") == "http://127.0.0.1:11434/v1/models"


def test_save_selected_model_ollama_writes_ollama_key(monkeypatch, tmp_path):
    base = settings(tmp_path)
    model_catalog.save_selected_model(base, "glm-5.2", provider="ollama")

    payload = json.loads((tmp_path / "data" / "model-settings.json").read_text(encoding="utf-8"))
    assert payload["ollama_model"] == "glm-5.2"
    assert "librarian_model" not in payload


def test_selected_model_source_ollama_unsaved_is_environment(tmp_path):
    base = settings(tmp_path)
    # No ollama_model saved; ollama_default_model is None by default.
    assert model_catalog.selected_model_source(base, provider="ollama") == "environment"


def test_selected_model_source_ollama_saved_is_admin(tmp_path):
    base = replace(settings(tmp_path), ollama_default_model="glm-5.2")
    model_catalog.save_selected_model(base, "glm-5.2", provider="ollama")
    assert model_catalog.selected_model_source(base, provider="ollama") == "admin"


def test_restore_default_models_clears_ollama_model(tmp_path):
    base = settings(tmp_path)
    model_catalog.save_selected_model(base, "glm-5.2", provider="ollama")
    model_catalog.restore_default_models(base)

    payload = json.loads((tmp_path / "data" / "model-settings.json").read_text(encoding="utf-8"))
    assert "ollama_model" not in payload
    assert payload["librarian_model"] == model_catalog.DEFAULT_LIBRARIAN_MODEL
