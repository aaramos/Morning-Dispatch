from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.agents.model import ModelClient, ModelClientConfig, ModelClientError
from backend.app.core.config import (
    MODEL_ROUTE_AGENTS,
    MODEL_ROUTE_PROVIDERS,
    Settings,
    ensure_runtime_dirs,
    get_settings,
)
from backend.app.services.pipeline_budget import (
    active_model_call_budget,
    consume_model_call,
)

logger = logging.getLogger(__name__)

PRIVATE_SOURCE_TYPES = {"gmail", "gmail_link", "collection_chunk"}


@dataclass(frozen=True)
class RouteResolution:
    client: Any | None
    route: dict[str, object]
    privacy_forced_local: bool = False
    fallback_configured: bool = False
    unavailable_reason: str | None = None


class _BudgetedModelClient:
    """Count every public model request against the active shadow budget."""

    def __init__(self, client: Any, *, stage: str) -> None:
        self._client = client
        self._budget_stage = stage

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def complete_json_with_metrics(self, *args: Any, **kwargs: Any) -> Any:
        consume_model_call(stage=self._budget_stage)
        return await self._client.complete_json_with_metrics(*args, **kwargs)

    async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        consume_model_call(stage=self._budget_stage)
        return await self._client.complete_json(*args, **kwargs)

    async def complete_response(self, *args: Any, **kwargs: Any) -> Any:
        consume_model_call(stage=self._budget_stage)
        return await self._client.complete_response(*args, **kwargs)

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        consume_model_call(stage=self._budget_stage)
        return await self._client.complete(*args, **kwargs)


def _apply_active_budget(client: Any | None, *, stage: str) -> Any | None:
    if client is None or active_model_call_budget() is None:
        return client
    return _BudgetedModelClient(client, stage=stage)


class _FailoverModelClient:
    """Fail a required cloud-backed call over to the local model on a runtime error.

    The route resolver only falls back to local when the cloud KEY is missing at
    construction time. A transient cloud model_error/timeout at call time would
    otherwise surface straight to the caller and hard-block a required stage.
    This wrapper re-invokes the local client when the primary (cloud) call raises
    a runtime ModelClientError. Fallbacks are bounded to a single attempt to avoid
    unbounded retries in a failing environment.
    """

    def __init__(
        self,
        primary: Any,
        local: Any,
        *,
        stage: str,
        primary_provider: str = "ollama",
        primary_model: str | None = None,
        local_model: str | None = None,
    ) -> None:
        self._primary = _apply_active_budget(primary, stage=stage)
        self._local = _apply_active_budget(local, stage=stage)
        self._stage = stage
        self._primary_provider = primary_provider
        self._primary_model = primary_model
        self._local_model = local_model

    def _fallback(self, exc: BaseException) -> bool:
        """True when a local fallback should be attempted for this error."""
        if self._local is None:
            return False
        if not isinstance(exc, ModelClientError):
            return False
        status = str(getattr(exc, "status", "") or "")
        if not status or status in {"parse_error", "schema_error", "invalid_response"}:
            # Do not fail over on malformed-model-output; a local model is not more
            # likely to parse correctly. Only transient transport/inference errors.
            return False
        return True

    async def _run(self, method: str, *args: Any, **kwargs: Any) -> Any:
        try:
            return await getattr(self._primary, method)(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - failover must be total
            if not self._fallback(exc):
                raise
            logger.warning(
                "model_routing: %s via %s (%s) failed (%s); failing over to local %s",
                self._stage,
                self._primary_provider,
                self._primary_model,
                type(exc).__name__,
                self._local_model,
            )
            return await getattr(self._local, method)(*args, **kwargs)

    async def complete_json_with_metrics(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete_json_with_metrics", *args, **kwargs)

    async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete_json", *args, **kwargs)

    async def complete_response(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete_response", *args, **kwargs)

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete", *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Non-async passthrough (config, model, etc.) always reads the primary.
        return getattr(self._primary, name)


def routes_status(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    routes = normalized_routes(settings)
    return {
        "agents": [
            {"id": agent, "label": _agent_label(agent), "description": _agent_description(agent)}
            for agent in MODEL_ROUTE_AGENTS
        ],
        "providers": [
            {"id": "local", "label": "Local", "configured": bool(settings.model_api_key), "privacy": "private_ok"},
            {
                "id": "ollama",
                "label": "Ollama Cloud",
                "configured": bool(settings.ollama_api_key),
                "privacy": "private_blocked_by_default",
            },
        ],
        "routes": {
            agent: {
                **route,
                "effective_model": effective_route_model(settings, agent, route),
                "label": _agent_label(agent),
            }
            for agent, route in routes.items()
        },
        "local": {
            "configured": bool(settings.model_api_key),
            "base_url": settings.model_base_url,
            "key_path": str(settings.secrets_dir / "model" / "api_key"),
            "default_model": settings.librarian_model,
        },
        "ollama": {
            "configured": bool(settings.ollama_api_key),
            "base_url": settings.ollama_base_url,
            "key_path": str(settings.secrets_dir / "ollama" / "api_key"),
            "default_model": settings.ollama_default_model,
        },
        "defaults": {
            "local": settings.librarian_model,
            "ollama": settings.ollama_default_model,
        },
    }


def normalized_routes(settings: Settings | None = None) -> dict[str, dict[str, object]]:
    settings = settings or get_settings()
    routes: dict[str, dict[str, object]] = {}
    for agent in MODEL_ROUTE_AGENTS:
        raw_route = settings.model_routes.get(agent) if isinstance(settings.model_routes, dict) else None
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


def client_for_agent(
    agent: str,
    *,
    settings: Settings | None = None,
    items: list[Any] | tuple[Any, ...] | None = None,
    model_override: str | None = None,
) -> RouteResolution:
    settings = settings or get_settings()
    agent = agent if agent in MODEL_ROUTE_AGENTS else "librarian"
    route = normalized_routes(settings)[agent]
    if os.getenv("PLAYWRIGHT_TEST") == "1":
        class _PlaywrightMockClient:
            @staticmethod
            def _payload(prompt: str) -> dict[str, Any]:
                if "uncertainty_answers" not in prompt:
                    return {
                        "action": "ask",
                        "uncertainty": {
                            "kind": "depth_preference",
                            "target": "depth",
                            "purpose_key": "depth_preference",
                            "question": "Should this brief favor technical depth or a concise overview?",
                            "reason": "The answer changes retrieval depth and ranking.",
                            "expected_information_gain": 0.8,
                        },
                        "summary": "One material depth preference remains.",
                    }
                return {
                    "action": "start_build",
                    "profile_patch": {
                        "search_queries": [
                            "production agent framework reliability evaluation harnesses"
                        ],
                    },
                    "summary": "The request is clear after the structural answer.",
                }

            async def complete_json_with_metrics(
                self,
                *,
                system: str,
                prompt: str,
                max_tokens: int = 900,
                response_schema: dict[str, Any] | None = None,
            ):
                payload = self._payload(prompt)
                class _Resp:
                    content = json.dumps(payload)
                    total_ms = 10
                    prompt_tokens = 50
                    completion_tokens = 20
                    tokens_per_sec = 10.0
                return _Resp(), payload

            async def complete_json(self, *args: Any, **kwargs: Any):
                return self._payload(str(kwargs.get("prompt") or ""))

            async def complete_response(self, *args: Any, **kwargs: Any):
                payload = self._payload(str(kwargs.get("prompt") or ""))
                class _Resp:
                    content = json.dumps(payload)
                return _Resp()

            async def complete(self, *args: Any, **kwargs: Any):
                return json.dumps(self._payload(str(kwargs.get("prompt") or "")))

        return RouteResolution(
            client=_apply_active_budget(_PlaywrightMockClient(), stage=agent),
            route={"provider": "local", "model": "mock"},
            unavailable_reason=None,
        )

    route_provider = str(route.get("provider") or "local")
    if route_provider == "ollama":
        # Privacy gate: private mail/collection content must never leave the
        # machine unless the route explicitly opts in to cloud processing.
        if items is not None and contains_private_source(items) and not route.get("allow_private_cloud"):
            local = _local_client(settings, agent=agent, model_override=model_override or _route_model(route))
            return RouteResolution(
                client=_apply_active_budget(local, stage=agent),
                route=route,
                privacy_forced_local=True,
                unavailable_reason=None if local else "Local model is not configured.",
            )
        ollama = _ollama_client(settings, agent=agent, model=model_override or _route_model(route))
        if ollama is not None:
            # Prefer local as a call-time failover target: a transient cloud
            # model_error/timeout on a required stage degrades to local rather
            # than hard-blocking. Local is the proven-reliable default.
            local = _local_client(settings, agent=agent, model_override=model_override or _route_model(route))
            if local is not None:
                return RouteResolution(
                    client=_FailoverModelClient(
                        ollama,
                        local,
                        stage=agent,
                        primary_provider="ollama",
                        primary_model=model_override or _route_model(route),
                        local_model=model_override or _route_model(route),
                    ),
                    route=route,
                    fallback_configured=True,
                    unavailable_reason=None,
                )
            return RouteResolution(
                client=_apply_active_budget(ollama, stage=agent),
                route=route,
                unavailable_reason=None,
            )
        # Missing key or model: fall back to local and surface it.
        local = _local_client(settings, agent=agent, model_override=model_override or _route_model(route))
        return RouteResolution(
            client=_apply_active_budget(local, stage=agent),
            route=route,
            fallback_configured=True,
            unavailable_reason=None if local else "Local model is not configured.",
        )

    local = _local_client(settings, agent=agent, model_override=model_override or _route_model(route))
    return RouteResolution(
        client=_apply_active_budget(local, stage=agent),
        route=route,
        unavailable_reason=None if local else "Local model is not configured.",
    )


def _ollama_client(
    settings: Settings,
    *,
    agent: str,
    model: str | None,
) -> ModelClient | None:
    """Build a native-`/api` Ollama Cloud client for a route.

    Returns None when the Ollama API key is missing (caller falls back to local).
    """
    if not settings.ollama_api_key:
        return None
    model_name = (model or settings.ollama_default_model or "").strip()
    if not model_name:
        return None
    return ModelClient(
        ModelClientConfig(
            base_url=settings.ollama_base_url,
            model=model_name,
            api_key=settings.ollama_api_key,
            timeout_seconds=settings.model_timeout_seconds,
            concurrency=settings.model_concurrency,
            provider="ollama",
            api_mode="ollama",
            route_name=agent,
        )
    )


def contains_private_source(items: list[Any] | tuple[Any, ...]) -> bool:
    for item in items:
        source_type = _source_type(item)
        if source_type in PRIVATE_SOURCE_TYPES:
            return True
    return False


def save_routes(settings: Settings, routes_payload: dict[str, Any]) -> dict[str, Any]:
    ensure_runtime_dirs(settings)
    existing = _read_model_settings(settings.model_settings_path)
    routes = normalized_routes(settings)
    for agent, raw_route in routes_payload.items():
        if agent not in MODEL_ROUTE_AGENTS or not isinstance(raw_route, dict):
            continue
        provider = str(raw_route.get("provider") or "local").strip().lower()
        if provider not in MODEL_ROUTE_PROVIDERS:
            provider = "local"
        raw_model = raw_route.get("model")
        model = raw_model.strip() if isinstance(raw_model, str) else None
        routes[agent] = {
            "provider": provider,
            "model": model or None,
            "allow_private_cloud": bool(raw_route.get("allow_private_cloud")),
        }
    existing["model_routes"] = routes
    existing["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    existing["updated_by"] = "admin"
    _write_json(settings.model_settings_path, existing)
    return routes_status(get_settings())


def save_model_api_key(settings: Settings, api_key: str) -> dict[str, Any]:
    value = api_key.strip()
    if not value:
        raise ValueError("Model API key is required")
    if " " in value or "\n" in value:
        raise ValueError("The API key should be a single token with no spaces or line breaks.")
    path = settings.secrets_dir / "model" / "api_key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError as exc:
        logger.warning("Could not restrict secret directory permissions for %s: %s", path.parent, exc)
    path.write_text(value, encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError as exc:
        logger.warning("Could not restrict secret file permissions for %s: %s", path, exc)
    return {"configured": True, "path": str(path)}


def clear_model_api_key(settings: Settings) -> dict[str, Any]:
    path = settings.secrets_dir / "model" / "api_key"
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove model API key at %s: %s", path, exc)
    return {"configured": False, "path": str(path)}


def save_ollama_api_key(settings: Settings, api_key: str) -> dict[str, Any]:
    value = api_key.strip()
    if not value:
        raise ValueError("Ollama API key is required")
    if " " in value or "\n" in value:
        raise ValueError("The API key should be a single token with no spaces or line breaks.")
    path = settings.secrets_dir / "ollama" / "api_key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError as exc:
        logger.warning("Could not restrict secret directory permissions for %s: %s", path.parent, exc)
    path.write_text(value, encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError as exc:
        logger.warning("Could not restrict secret file permissions for %s: %s", path, exc)
    return {"configured": True, "path": str(path)}


def clear_ollama_api_key(settings: Settings) -> dict[str, Any]:
    path = settings.secrets_dir / "ollama" / "api_key"
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove Ollama API key at %s: %s", path, exc)
    return {"configured": False, "path": str(path)}


def effective_route_model(settings: Settings, agent: str, route: dict[str, object] | None = None) -> str | None:
    route = route or normalized_routes(settings).get(agent) or {}
    model = _route_model(route)
    if model:
        return model
    return settings.librarian_model


def _local_client(settings: Settings, *, agent: str, model_override: str | None = None) -> ModelClient | None:
    if model_override:
        client = _model_client_from_settings(settings, model=model_override, route_name=agent)
    else:
        client = _model_client_from_settings(settings, route_name=agent)
    if client is None:
        return None
    config = getattr(client, "config", None)
    if not getattr(config, "base_url", None) or not getattr(config, "model", None):
        return client
    return client


def _model_client_from_settings(
    settings: Settings,
    *,
    model: str | None = None,
    route_name: str | None = None,
) -> ModelClient | None:
    try:
        return ModelClient.from_settings(settings, model=model, route_name=route_name)
    except TypeError:
        if model:
            try:
                return ModelClient.from_settings(settings, model=model)
            except TypeError:
                pass
        return ModelClient.from_settings(settings)


def _source_type(item: Any) -> str:
    payload = getattr(item, "payload", None)
    if payload is not None:
        return str(getattr(payload, "source_type", "") or "")
    if isinstance(item, dict):
        payload = item.get("payload")
        if isinstance(payload, dict):
            return str(payload.get("source_type") or "")
        return str(item.get("source_type") or "")
    return str(getattr(item, "source_type", "") or "")


def _route_model(route: dict[str, object] | None) -> str | None:
    if not isinstance(route, dict):
        return None
    model = route.get("model")
    if isinstance(model, str):
        model = model.strip()
        return model or None
    return None


def _agent_label(agent: str) -> str:
    labels = {
        "refinement": "Refinement",
        "foreign_media": "Foreign Media",
        "librarian": "Librarian",
        "translation": "Translation",
        "source_audit": "Source Audit",
        "editorial": "Editorial",
        "critic": "Critic",
    }
    return labels.get(agent, agent.replace("_", " ").title())


def _agent_description(agent: str) -> str:
    descriptions = {
        "refinement": "Turns the user's interest into a runnable search strategy.",
        "foreign_media": "Writes native-language search queries for foreign media discovery.",
        "librarian": "Cleans and enriches fetched items.",
        "translation": "Translates foreign-language articles into English.",
        "source_audit": "Checks freshness, fit, source quality, and constraints.",
        "editorial": "Ranks the complete candidate set and picks the lead.",
        "critic": "Reviews the brief and cuts weak or off-scope items.",
    }
    return descriptions.get(agent, "")


def _read_model_settings(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
