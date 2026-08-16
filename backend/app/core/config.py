from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LIBRARIAN_MODEL = "Qwen3.6-27B-MLX-8bit"
DEFAULT_LIBRARIAN_MODEL_MAX_ITEMS = 250
DEFAULT_MODEL_TIMEOUT_SECONDS = 90.0
DEFAULT_SCHEDULER_DAILY_RUN_TIME = "05:00"
DEFAULT_SCHEDULER_TIMEZONE = "America/Los_Angeles"
MODEL_ROUTE_AGENTS = ("refinement", "foreign_media", "librarian", "translation", "source_audit", "editorial", "critic")
# "local" is the on-device OpenAI-compatible server (oMLX/LM Studio). "ollama" is
# the hosted Ollama Cloud API (native /api transport). Cloud routing is opt-in per
# agent route and blocked for private sources unless explicitly allowed.
MODEL_ROUTE_PROVIDERS = ("local", "ollama")
DEFAULT_MODEL_ROUTES: dict[str, dict[str, object]] = {
    agent: {"provider": "local", "model": None, "allow_private_cloud": False}
    for agent in MODEL_ROUTE_AGENTS
}


@dataclass(frozen=True)
class Settings:
    home_dir: Path
    data_dir: Path
    secrets_dir: Path
    database_path: Path
    gmail_client_secret_path: Path
    gmail_credentials_path: Path
    gmail_oauth_state_path: Path
    model_settings_path: Path
    brief_settings_path: Path
    google_cloud_project_id: str | None = None
    gmail_remote_mcp_enabled: bool = False
    public_base_url: str | None = None
    environment: str = "development"
    podcastindex_api_key: str | None = None
    podcastindex_api_secret: str | None = None
    fred_api_key: str | None = None
    podcast_transcribe_command: str | None = None
    # Subscribed podcast shows whose latest episode is older than this are
    # suppressed from the brief (with an honest note) instead of surfacing stale audio.
    podcast_staleness_days: int = 60
    model_base_url: str | None = None
    model_api_key: str | None = None
    ollama_base_url: str = "https://ollama.com/api"
    ollama_api_key: str | None = None
    ollama_default_model: str | None = None
    librarian_model: str | None = DEFAULT_LIBRARIAN_MODEL
    librarian_use_model: bool = False
    librarian_model_max_items: int = DEFAULT_LIBRARIAN_MODEL_MAX_ITEMS
    model_timeout_seconds: float = DEFAULT_MODEL_TIMEOUT_SECONDS
    model_concurrency: int = 1
    # Seconds to reuse a previously fetched article body (keyed by canonical URL).
    # 0 disables the cache. Re-extraction always runs on the cached HTML, so
    # extraction/date improvements are never masked. Kept short so it cannot
    # resurrect content outside a multi-day recency window.
    article_fetch_cache_ttl_seconds: int = 0
    model_routes: dict[str, dict[str, object]] = field(default_factory=lambda: dict(DEFAULT_MODEL_ROUTES))
    web_search_provider: str = "tavily"
    web_search_router_enabled: bool = True
    web_search_router_base_url: str = "http://127.0.0.1:8101"
    web_search_router_api_key: str | None = None
    web_search_router_client_id: str = "morning-dispatch"
    web_search_tavily_api_key: str | None = None
    web_search_brave_api_key: str | None = None
    web_search_serpapi_api_key: str | None = None
    web_search_serper_api_key: str | None = None
    youtube_api_key: str | None = None
    youtube_max_results: int = 40
    youtube_duration_filter: str = "medium"
    collections_root: Path | None = None
    collections_max_results: int = 50
    collections_max_file_bytes: int = 1_000_000
    markets_mode: str = "simple"
    markets_max_core_companies: int = 10
    markets_max_related_companies: int = 10
    scheduler_enabled: bool = False
    scheduler_interval_seconds: int = 300
    scheduler_daily_run_time: str = DEFAULT_SCHEDULER_DAILY_RUN_TIME
    scheduler_timezone: str = DEFAULT_SCHEDULER_TIMEZONE
    # V2 scheduled qualification is opt-in and always runs after the primary
    # scheduled brief.  The independent limits keep a shadow tick from
    # consuming an unbounded number of source/model operations.
    v2_shadow_enabled: bool = False
    v2_shadow_topic_allowlist: tuple[str, ...] = ()
    v2_shadow_max_runs_per_tick: int = 1
    v2_shadow_candidate_limit: int = 50
    v2_shadow_max_sources: int = 2
    v2_shadow_max_model_calls: int = 20
    reddit_min_post_score: int = 10
    reddit_max_subreddits: int = 8
    reddit_fetch_limit_per_source: int = 25
    reddit_fetch_comments: int = 10
    # Max number of posts we fetch comment threads for per run. Comment fetches are
    # the dominant request-volume cost (one paced reddit.com GET each), so capping
    # them keeps the lane inside its time budget at the gentler request velocity.
    reddit_max_comment_fetches: int = 12
    reddit_request_timeout_seconds: float = 15.0
    # Minimum spacing between outbound reddit.com requests. Unauthenticated reddit.com
    # tolerates only ~10 requests/min before returning HTTP 429, so requests are paced
    # well under 60/min. Lower it (or set 0 in tests with mocked HTTP) at your own risk;
    # raise toward 6.0 for strict single-IP compliance. Set to 0 to disable.
    reddit_min_request_interval_seconds: float = 3.0
    google_news_max_queries: int = 5
    google_news_request_delay_seconds: float = 3.0
    google_news_request_timeout_seconds: float = 10.0
    google_news_unfurl_links: bool = True
    google_news_serper_fallback: bool = True
    google_news_locale: str = "en-US:US"
    research_version: int = 1


def _path_from_env(name: str, default: Path) -> Path:
    raw_value = os.environ.get(name)
    if not raw_value:
        return default
    return Path(raw_value).expanduser()


def _secret_text(path: Path) -> str | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _env_file_value(path: Path | None, names: tuple[str, ...]) -> str | None:
    if path is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    wanted = {name.upper() for name in names}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        if key.strip().upper() not in wanted:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        return value or None
    return None


def _shared_search_env_path() -> Path | None:
    raw_value = os.environ.get("MORNING_DISPATCH_SHARED_SEARCH_ENV_PATH")
    if raw_value is not None and not raw_value.strip():
        return None
    if raw_value:
        return Path(raw_value).expanduser()
    return Path.home() / ".hermes" / ".env"


def _router_env_path() -> Path | None:
    raw_value = os.environ.get("MORNING_DISPATCH_WEB_SEARCH_ROUTER_ENV_PATH")
    if raw_value is not None and not raw_value.strip():
        return None
    if raw_value:
        return Path(raw_value).expanduser()
    return Path.home() / ".firecrawl-router" / ".env"


def _float_from_env(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if not raw_value:
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


def _int_from_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if not raw_value:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


def _model_enabled(raw_value: str | None, *, model: str | None, api_key: str | None) -> bool:
    value = (raw_value or "auto").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    # Auto: enable when a model name is configured. Local servers (LM Studio,
    # Ollama) do not require an API key, so we don't gate on api_key here.
    return bool(model)


def _bool_from_env(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _csv_from_env(name: str) -> tuple[str, ...]:
    raw_value = os.environ.get(name, "")
    return tuple(
        dict.fromkeys(
            value.strip()
            for value in raw_value.split(",")
            if value.strip()
        )
    )


def _model_settings_payload(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _runtime_model_value(path: Path, key: str) -> str | None:
    payload = _model_settings_payload(path)
    if not payload:
        return None
    model = payload.get(key)
    if not isinstance(model, str):
        return None
    model = model.strip()
    return model or None


def _librarian_model_from_runtime(path: Path) -> str | None:
    return _runtime_model_value(path, "librarian_model")


def _model_routes_from_runtime(path: Path) -> dict[str, dict[str, object]]:
    payload = _model_settings_payload(path)
    raw_routes = payload.get("model_routes") if isinstance(payload, dict) else None
    if not isinstance(raw_routes, dict):
        return {agent: dict(route) for agent, route in DEFAULT_MODEL_ROUTES.items()}
    routes: dict[str, dict[str, object]] = {}
    for agent in MODEL_ROUTE_AGENTS:
        raw_route = raw_routes.get(agent)
        route = raw_route if isinstance(raw_route, dict) else {}
        provider = str(route.get("provider") or "local").strip().lower()
        if provider not in MODEL_ROUTE_PROVIDERS:
            provider = "local"
        raw_model = route.get("model")
        model = raw_model.strip() if isinstance(raw_model, str) else None
        routes[agent] = {
            "provider": provider,
            "model": model or None,
            "allow_private_cloud": bool(route.get("allow_private_cloud")),
        }
    return routes


def _build_settings() -> Settings:
    home_dir = _path_from_env("MORNING_DISPATCH_HOME", Path.home() / ".morning-dispatch")
    data_dir = _path_from_env("MORNING_DISPATCH_DATA_DIR", home_dir / "data")
    secrets_dir = _path_from_env("MORNING_DISPATCH_SECRETS_DIR", home_dir / "secrets")
    database_path = _path_from_env(
        "MORNING_DISPATCH_DB_PATH",
        data_dir / "db" / "morning_dispatch.sqlite3",
    )
    gmail_client_secret_path = _path_from_env(
        "MORNING_DISPATCH_GMAIL_CLIENT_SECRET_PATH",
        secrets_dir / "gmail" / "gmail_client_secret.json",
    )
    gmail_credentials_path = _path_from_env(
        "MORNING_DISPATCH_GMAIL_CREDENTIALS_PATH",
        secrets_dir / "gmail" / "gmail_credentials.json",
    )
    gmail_oauth_state_path = _path_from_env(
        "MORNING_DISPATCH_GMAIL_OAUTH_STATE_PATH",
        secrets_dir / "gmail" / "oauth_state.json",
    )
    model_settings_path = _path_from_env(
        "MORNING_DISPATCH_MODEL_SETTINGS_PATH",
        data_dir / "model-settings.json",
    )
    brief_settings_path = _path_from_env(
        "MORNING_DISPATCH_BRIEF_SETTINGS_PATH",
        data_dir / "brief-settings.json",
    )
    model_api_key = (
        os.environ.get("MORNING_DISPATCH_MODEL_API_KEY")
        or os.environ.get("OMLX_API_KEY")
        or os.environ.get("LM_API_KEY")
        or _secret_text(secrets_dir / "model" / "api_key")
    )
    ollama_api_key = (
        os.environ.get("MORNING_DISPATCH_OLLAMA_API_KEY")
        or _secret_text(secrets_dir / "ollama" / "api_key")
    )
    ollama_default_model = (
        _runtime_model_value(model_settings_path, "ollama_model")
        or os.environ.get("MORNING_DISPATCH_OLLAMA_DEFAULT_MODEL")
    )
    librarian_model = (
        _librarian_model_from_runtime(model_settings_path)
        or os.environ.get("MORNING_DISPATCH_LIBRARIAN_MODEL", DEFAULT_LIBRARIAN_MODEL)
    )
    podcastindex_api_key = os.environ.get("MORNING_DISPATCH_PODCASTINDEX_API_KEY") or _secret_text(
        secrets_dir / "podcastindex" / "api_key"
    )
    podcastindex_api_secret = os.environ.get("MORNING_DISPATCH_PODCASTINDEX_API_SECRET") or _secret_text(
        secrets_dir / "podcastindex" / "api_secret"
    )
    fred_api_key = os.environ.get("MORNING_DISPATCH_FRED_API_KEY") or _secret_text(
        secrets_dir / "fred" / "api_key"
    )
    web_search_provider = (os.environ.get("MORNING_DISPATCH_WEB_SEARCH_PROVIDER") or "tavily").strip().lower()
    shared_search_env_path = _shared_search_env_path()
    router_env_path = _router_env_path()
    web_search_router_api_key = (
        os.environ.get("MORNING_DISPATCH_WEB_SEARCH_ROUTER_API_KEY")
        or _env_file_value(router_env_path, ("ROUTER_API_KEY",))
    )
    web_search_tavily_api_key = (
        os.environ.get("MORNING_DISPATCH_TAVILY_API_KEY")
        or _secret_text(secrets_dir / "tavily" / "api_key")
        or _env_file_value(
            shared_search_env_path,
            (
                "TAVILY_API_KEY",
                "TAVILY_SEARCH_API_KEY",
                "TAVILY_MCP_API_KEY",
            ),
        )
    )
    web_search_brave_api_key = (
        os.environ.get("MORNING_DISPATCH_BRAVE_API_KEY")
        or _secret_text(secrets_dir / "brave" / "api_key")
        or _env_file_value(
            shared_search_env_path,
            (
                "BRAVE_SEARCH_API_KEY",
                "BRAVE_API_KEY",
            ),
        )
    )
    web_search_serpapi_api_key = (
        os.environ.get("MORNING_DISPATCH_SERPAPI_API_KEY")
        or _secret_text(secrets_dir / "serpapi" / "api_key")
        or _env_file_value(
            shared_search_env_path,
            (
                "SERPAPI_API_KEY",
                "SERP_API_KEY",
            ),
        )
    )
    web_search_serper_api_key = (
        os.environ.get("MORNING_DISPATCH_SERPER_API_KEY")
        or _secret_text(secrets_dir / "serper" / "api_key")
        or _env_file_value(
            shared_search_env_path,
            (
                "SERPER_API_KEY",
                "SERPER_SEARCH_API_KEY",
            ),
        )
    )
    youtube_api_key = os.environ.get("MORNING_DISPATCH_YOUTUBE_API_KEY") or _secret_text(
        secrets_dir / "youtube" / "api_key"
    )
    collections_root = _path_from_env(
        "MORNING_DISPATCH_COLLECTIONS_ROOT",
        Path.home() / "Documents" / "Collections",
    )
    rv = _int_from_env("MORNING_DISPATCH_RESEARCH_VERSION", 1)
    if rv not in (1, 2):
        raise ValueError(f"MORNING_DISPATCH_RESEARCH_VERSION must be 1 or 2, got {rv}")

    return Settings(
        home_dir=home_dir,
        data_dir=data_dir,
        secrets_dir=secrets_dir,
        database_path=database_path,
        gmail_client_secret_path=gmail_client_secret_path,
        gmail_credentials_path=gmail_credentials_path,
        gmail_oauth_state_path=gmail_oauth_state_path,
        google_cloud_project_id=os.environ.get("MORNING_DISPATCH_GOOGLE_CLOUD_PROJECT_ID")
        or os.environ.get("GOOGLE_CLOUD_PROJECT"),
        gmail_remote_mcp_enabled=_bool_from_env("MORNING_DISPATCH_GMAIL_REMOTE_MCP_ENABLED", False),
        model_settings_path=model_settings_path,
        brief_settings_path=brief_settings_path,
        public_base_url=os.environ.get("MORNING_DISPATCH_PUBLIC_BASE_URL"),
        environment=os.environ.get("MORNING_DISPATCH_ENV", "development"),
        podcastindex_api_key=podcastindex_api_key,
        podcastindex_api_secret=podcastindex_api_secret,
        fred_api_key=fred_api_key,
        podcast_transcribe_command=os.environ.get("MORNING_DISPATCH_PODCAST_TRANSCRIBE_COMMAND"),
        podcast_staleness_days=_int_from_env("MORNING_DISPATCH_PODCAST_STALENESS_DAYS", 60),
        model_base_url=os.environ.get("MORNING_DISPATCH_MODEL_BASE_URL", "http://127.0.0.1:1234/v1"),
        model_api_key=model_api_key,
        ollama_base_url=os.environ.get("MORNING_DISPATCH_OLLAMA_BASE_URL", "https://ollama.com/api"),
        ollama_api_key=ollama_api_key,
        ollama_default_model=ollama_default_model,
        librarian_model=librarian_model,
        librarian_use_model=_model_enabled(
            os.environ.get("MORNING_DISPATCH_LIBRARIAN_USE_MODEL"),
            model=librarian_model,
            api_key=model_api_key,
        ),
        librarian_model_max_items=max(
            0,
            _int_from_env("MORNING_DISPATCH_LIBRARIAN_MODEL_MAX_ITEMS", DEFAULT_LIBRARIAN_MODEL_MAX_ITEMS),
        ),
        model_timeout_seconds=_float_from_env("MORNING_DISPATCH_MODEL_TIMEOUT_SECONDS", DEFAULT_MODEL_TIMEOUT_SECONDS),
        model_concurrency=max(1, _int_from_env("MORNING_DISPATCH_MODEL_CONCURRENCY", 1)),
        article_fetch_cache_ttl_seconds=max(0, _int_from_env("MORNING_DISPATCH_ARTICLE_FETCH_CACHE_TTL_SECONDS", 0)),
        model_routes=_model_routes_from_runtime(model_settings_path),
        web_search_provider=web_search_provider,
        web_search_router_base_url=(
            os.environ.get("MORNING_DISPATCH_WEB_SEARCH_ROUTER_BASE_URL") or "http://127.0.0.1:8101"
        ).strip() or None,
        web_search_router_api_key=web_search_router_api_key,
        web_search_router_client_id=(
            os.environ.get("MORNING_DISPATCH_WEB_SEARCH_ROUTER_CLIENT_ID") or "morning-dispatch"
        ).strip() or "morning-dispatch",
        web_search_tavily_api_key=web_search_tavily_api_key,
        web_search_brave_api_key=web_search_brave_api_key,
        web_search_serpapi_api_key=web_search_serpapi_api_key,
        web_search_serper_api_key=web_search_serper_api_key,
        youtube_api_key=youtube_api_key,
        youtube_max_results=max(1, min(_int_from_env("MORNING_DISPATCH_YOUTUBE_MAX_RESULTS", 40), 50)),
        youtube_duration_filter=os.environ.get("MORNING_DISPATCH_YOUTUBE_DURATION_FILTER", "medium"),
        collections_root=collections_root,
        collections_max_results=max(1, min(_int_from_env("MORNING_DISPATCH_COLLECTIONS_MAX_RESULTS", 50), 50)),
        collections_max_file_bytes=max(1_000, _int_from_env("MORNING_DISPATCH_COLLECTIONS_MAX_FILE_BYTES", 1_000_000)),
        markets_mode=os.environ.get("MORNING_DISPATCH_MARKETS_MODE", "simple").strip().lower() or "simple",
        markets_max_core_companies=max(1, min(_int_from_env("MORNING_DISPATCH_MARKETS_MAX_CORE_COMPANIES", 10), 10)),
        markets_max_related_companies=max(0, min(_int_from_env("MORNING_DISPATCH_MARKETS_MAX_RELATED_COMPANIES", 10), 10)),
        scheduler_enabled=_bool_from_env("MORNING_DISPATCH_SCHEDULER_ENABLED", False),
        scheduler_interval_seconds=max(30, _int_from_env("MORNING_DISPATCH_SCHEDULER_INTERVAL_SECONDS", 300)),
        scheduler_daily_run_time=os.environ.get(
            "MORNING_DISPATCH_SCHEDULER_DAILY_RUN_TIME",
            DEFAULT_SCHEDULER_DAILY_RUN_TIME,
        ),
        scheduler_timezone=os.environ.get("MORNING_DISPATCH_SCHEDULER_TIMEZONE", DEFAULT_SCHEDULER_TIMEZONE),
        v2_shadow_enabled=_bool_from_env("MORNING_DISPATCH_V2_SHADOW_ENABLED", False),
        v2_shadow_topic_allowlist=_csv_from_env("MORNING_DISPATCH_V2_SHADOW_TOPIC_ALLOWLIST"),
        v2_shadow_max_runs_per_tick=max(
            0,
            min(_int_from_env("MORNING_DISPATCH_V2_SHADOW_MAX_RUNS_PER_TICK", 1), 20),
        ),
        v2_shadow_candidate_limit=max(
            1,
            min(_int_from_env("MORNING_DISPATCH_V2_SHADOW_CANDIDATE_LIMIT", 50), 250),
        ),
        v2_shadow_max_sources=max(
            1,
            min(_int_from_env("MORNING_DISPATCH_V2_SHADOW_MAX_SOURCES", 2), 10),
        ),
        v2_shadow_max_model_calls=max(
            1,
            min(_int_from_env("MORNING_DISPATCH_V2_SHADOW_MAX_MODEL_CALLS", 20), 100),
        ),
        reddit_min_post_score=_int_from_env("MORNING_DISPATCH_REDDIT_MIN_POST_SCORE", 10),
        reddit_max_subreddits=_int_from_env("MORNING_DISPATCH_REDDIT_MAX_SUBREDDITS", 8),
        reddit_fetch_limit_per_source=_int_from_env("MORNING_DISPATCH_REDDIT_FETCH_LIMIT_PER_SOURCE", 25),
        reddit_fetch_comments=_int_from_env("MORNING_DISPATCH_REDDIT_FETCH_COMMENTS", 10),
        reddit_max_comment_fetches=_int_from_env("MORNING_DISPATCH_REDDIT_MAX_COMMENT_FETCHES", 12),
        reddit_request_timeout_seconds=_float_from_env("MORNING_DISPATCH_REDDIT_REQUEST_TIMEOUT_SECONDS", 15.0),
        reddit_min_request_interval_seconds=_float_from_env("MORNING_DISPATCH_REDDIT_MIN_REQUEST_INTERVAL_SECONDS", 3.0),
        google_news_max_queries=_int_from_env("MORNING_DISPATCH_GOOGLE_NEWS_MAX_QUERIES", 5),
        google_news_request_delay_seconds=_float_from_env("MORNING_DISPATCH_GOOGLE_NEWS_REQUEST_DELAY_SECONDS", 3.0),
        google_news_request_timeout_seconds=_float_from_env("MORNING_DISPATCH_GOOGLE_NEWS_REQUEST_TIMEOUT_SECONDS", 10.0),
        google_news_unfurl_links=_bool_from_env("MORNING_DISPATCH_GOOGLE_NEWS_UNFURL_LINKS", True),
        google_news_serper_fallback=_bool_from_env("MORNING_DISPATCH_GOOGLE_NEWS_SERPER_FALLBACK", True),
        google_news_locale=os.environ.get("MORNING_DISPATCH_GOOGLE_NEWS_LOCALE", "en-US:US").strip(),
        web_search_router_enabled=_bool_from_env("MORNING_DISPATCH_WEB_SEARCH_ROUTER_ENABLED", True),
        research_version=rv,
    )


# Settings construction re-reads env vars, secret files, and model-settings.json.
# A short TTL cache keeps hot paths (per-article loops, polling endpoints) cheap
# while still letting on-disk edits (secret files, model-settings.json) take
# effect within seconds — which the admin UI relies on. Writers in this codebase
# call reset_settings_cache() for immediate visibility.
_SETTINGS_CACHE: tuple[float, Settings] | None = None
_SETTINGS_TTL_SECONDS = 5.0


def get_settings() -> Settings:
    global _SETTINGS_CACHE
    now = time.monotonic()
    if _SETTINGS_CACHE is not None and now - _SETTINGS_CACHE[0] < _SETTINGS_TTL_SECONDS:
        return _SETTINGS_CACHE[1]
    settings = _build_settings()
    _SETTINGS_CACHE = (now, settings)
    return settings


def reset_settings_cache() -> None:
    global _SETTINGS_CACHE
    _SETTINGS_CACHE = None


def ensure_runtime_dirs(settings: Settings) -> None:
    for directory in (
        settings.data_dir,
        settings.data_dir / "db",
        settings.data_dir / "article-cache",
        settings.data_dir / "foreign-article-cache",
        settings.data_dir / "digest-output",
        settings.data_dir / "podcast-audio",
        settings.data_dir / "podcast-transcripts",
        settings.data_dir / "google-news-decode-cache",
        settings.secrets_dir,
        settings.secrets_dir / "gmail",
        settings.secrets_dir / "podcastindex",
        settings.secrets_dir / "tavily",
        settings.secrets_dir / "brave",
        settings.secrets_dir / "serpapi",
        settings.secrets_dir / "serper",
        settings.secrets_dir / "youtube",
        settings.secrets_dir / "fred",
        settings.secrets_dir / "model",
        settings.secrets_dir / "ollama",
    ):
        directory.mkdir(parents=True, exist_ok=True)
        if settings.secrets_dir in (directory, *directory.parents):
            try:
                directory.chmod(0o700)
            except OSError:
                pass
