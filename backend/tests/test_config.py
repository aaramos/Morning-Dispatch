from __future__ import annotations

from backend.app.core import config
from backend.app.core.config import get_settings, reset_settings_cache


def test_production_model_defaults(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.delenv("MORNING_DISPATCH_LIBRARIAN_MODEL", raising=False)
    monkeypatch.delenv("MORNING_DISPATCH_LIBRARIAN_MODEL_MAX_ITEMS", raising=False)
    monkeypatch.delenv("MORNING_DISPATCH_MODEL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(runtime / "missing-hermes.env"))

    settings = get_settings()

    assert settings.librarian_model == "Qwen3.6-27B-MLX-8bit"
    assert settings.librarian_model_max_items == 250
    assert settings.youtube_max_results == 40
    assert settings.collections_max_results == 50
    assert settings.markets_max_core_companies == 10
    assert settings.markets_max_related_companies == 10
    assert settings.model_timeout_seconds == 90.0
    assert settings.scheduler_daily_run_time == "05:00"
    assert settings.scheduler_timezone == "America/Los_Angeles"
    assert settings.v2_shadow_enabled is False
    assert settings.v2_shadow_topic_allowlist == ()
    assert settings.v2_shadow_max_runs_per_tick == 1
    assert settings.v2_shadow_candidate_limit == 50
    assert settings.v2_shadow_max_sources == 2
    assert settings.v2_shadow_max_model_calls == 20


def test_v2_shadow_settings_are_bounded_and_allowlisted(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(runtime / "missing.env"))
    monkeypatch.setenv("MORNING_DISPATCH_V2_SHADOW_ENABLED", "true")
    monkeypatch.setenv(
        "MORNING_DISPATCH_V2_SHADOW_TOPIC_ALLOWLIST",
        "topic-a, topic-b, topic-a",
    )
    monkeypatch.setenv("MORNING_DISPATCH_V2_SHADOW_MAX_RUNS_PER_TICK", "999")
    monkeypatch.setenv("MORNING_DISPATCH_V2_SHADOW_CANDIDATE_LIMIT", "9999")
    monkeypatch.setenv("MORNING_DISPATCH_V2_SHADOW_MAX_SOURCES", "0")
    monkeypatch.setenv("MORNING_DISPATCH_V2_SHADOW_MAX_MODEL_CALLS", "999")

    settings = get_settings()

    assert settings.v2_shadow_enabled is True
    assert settings.v2_shadow_topic_allowlist == ("topic-a", "topic-b")
    assert settings.v2_shadow_max_runs_per_tick == 20
    assert settings.v2_shadow_candidate_limit == 250
    assert settings.v2_shadow_max_sources == 1
    assert settings.v2_shadow_max_model_calls == 100


def test_web_search_reuses_shared_search_keys(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    shared_env = tmp_path / "hermes.env"
    shared_env.write_text(
        "\n".join(
            [
                "BRAVE_SEARCH_API_KEY=shared-brave-key",
                "TAVILY_API_KEY='shared-tavily-key'",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(shared_env))
    monkeypatch.delenv("MORNING_DISPATCH_BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("MORNING_DISPATCH_TAVILY_API_KEY", raising=False)

    settings = get_settings()

    assert settings.web_search_brave_api_key == "shared-brave-key"
    assert settings.web_search_tavily_api_key == "shared-tavily-key"


def test_web_search_saved_key_overrides_shared_search_key(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    secrets_dir = runtime / "secrets"
    shared_env = tmp_path / "hermes.env"
    shared_env.write_text("BRAVE_SEARCH_API_KEY=shared-brave-key\n", encoding="utf-8")
    (secrets_dir / "brave").mkdir(parents=True)
    (secrets_dir / "brave" / "api_key").write_text("saved-brave-key\n", encoding="utf-8")
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(secrets_dir))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(shared_env))
    monkeypatch.delenv("MORNING_DISPATCH_BRAVE_API_KEY", raising=False)

    settings = get_settings()

    assert settings.web_search_brave_api_key == "saved-brave-key"


def test_web_search_uses_tavily_by_default(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(runtime / "missing-hermes.env"))
    monkeypatch.delenv("MORNING_DISPATCH_WEB_SEARCH_PROVIDER", raising=False)

    settings = get_settings()

    # Default provider order is tavily -> serper -> brave (see commit c080201).
    assert settings.web_search_provider == "tavily"


def test_web_search_reuses_serper_shared_search_keys(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    shared_env = tmp_path / "hermes.env"
    shared_env.write_text(
        "\n".join(
            [
                "SERPER_API_KEY=shared-serper-key",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(shared_env))
    monkeypatch.delenv("MORNING_DISPATCH_SERPER_API_KEY", raising=False)

    settings = get_settings()

    assert settings.web_search_serper_api_key == "shared-serper-key"


def _set_runtime_env(monkeypatch, runtime):
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(runtime))
    monkeypatch.setenv("MORNING_DISPATCH_DATA_DIR", str(runtime / "data"))
    monkeypatch.setenv("MORNING_DISPATCH_SECRETS_DIR", str(runtime / "secrets"))
    monkeypatch.setenv(
        "MORNING_DISPATCH_DB_PATH",
        str(runtime / "data" / "db" / "morning_dispatch.sqlite3"),
    )
    monkeypatch.setenv("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH", str(runtime / "missing-hermes.env"))


def test_get_settings_returns_cached_instance_within_ttl(monkeypatch, tmp_path):
    _set_runtime_env(monkeypatch, tmp_path / "runtime")

    first = get_settings()
    monkeypatch.setenv("MORNING_DISPATCH_ENV", "production")
    second = get_settings()

    assert second is first
    assert second.environment == first.environment


def test_reset_settings_cache_forces_rebuild(monkeypatch, tmp_path):
    _set_runtime_env(monkeypatch, tmp_path / "runtime")
    monkeypatch.setenv("MORNING_DISPATCH_ENV", "development")

    first = get_settings()
    monkeypatch.setenv("MORNING_DISPATCH_ENV", "production")
    reset_settings_cache()
    second = get_settings()

    assert second is not first
    assert second.environment == "production"


def test_get_settings_rebuilds_after_ttl_expiry(monkeypatch, tmp_path):
    _set_runtime_env(monkeypatch, tmp_path / "runtime")

    first = get_settings()
    assert config._SETTINGS_CACHE is not None
    cached_at, cached_settings = config._SETTINGS_CACHE
    assert cached_settings is first
    # Backdate the cache entry past the TTL; the next call must rebuild.
    config._SETTINGS_CACHE = (cached_at - config._SETTINGS_TTL_SECONDS - 1.0, cached_settings)
    monkeypatch.setenv("MORNING_DISPATCH_ENV", "production")

    second = get_settings()

    assert second is not first
    assert second.environment == "production"
