from __future__ import annotations

import pytest

from backend.app.core.config import reset_settings_cache
from backend.app.db.database import init_database
from backend.app.services import mcp_status, model_catalog


@pytest.fixture(autouse=True)
def _isolate_runtime_home(monkeypatch, tmp_path_factory) -> None:
    """Point the app at a throwaway home so no test touches ~/.morning-dispatch.

    Tests that need a specific layout still override these variables themselves.
    """
    home = tmp_path_factory.mktemp("morning-dispatch-home")
    monkeypatch.setenv("MORNING_DISPATCH_HOME", str(home))
    for name in ("DATA_DIR", "SECRETS_DIR", "DB_PATH"):
        monkeypatch.delenv(f"MORNING_DISPATCH_{name}", raising=False)


@pytest.fixture
def initialized_database(_isolate_runtime_home, _reset_process_caches) -> None:
    """Create the schema in the isolated database."""
    init_database()


@pytest.fixture(autouse=True)
def _reset_process_caches(_isolate_runtime_home) -> None:
    """Clear process-level TTL caches around every test.

    get_settings() caches the built Settings for a few seconds; tests
    monkeypatch MORNING_DISPATCH_* env vars and expect the next call to
    observe them. Status probes use similar short-lived memos, so keep all of
    them from leaking between tests.
    """
    reset_settings_cache()
    mcp_status.reset_status_cache()
    model_catalog.reset_catalog_cache()
    yield
    reset_settings_cache()
    mcp_status.reset_status_cache()
    model_catalog.reset_catalog_cache()
