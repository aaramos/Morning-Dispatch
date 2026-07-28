from __future__ import annotations

from pathlib import Path

from backend.app.api import admin


def test_release_identity_is_frozen_for_process_lifetime(
    monkeypatch,
) -> None:
    monkeypatch.delenv("MORNING_DISPATCH_RELEASE_REVISION", raising=False)
    monkeypatch.delenv("MORNING_DISPATCH_RELEASE_TIMESTAMP", raising=False)
    values = {
        ("log", "-1", "--format=%cI"): "2026-07-28T00:00:00+00:00",
        ("rev-parse", "--short", "HEAD"): "first123",
    }
    monkeypatch.setattr(
        admin,
        "_git_value",
        lambda _root, args: values[tuple(args)],
    )
    admin._release_info.cache_clear()

    first = admin.capture_release_identity()
    values[("rev-parse", "--short", "HEAD")] = "later456"
    values[("log", "-1", "--format=%cI")] = "2026-07-29T00:00:00+00:00"
    second = admin.capture_release_identity()

    assert first == {
        "timestamp": "2026-07-28T00:00:00+00:00",
        "revision": "first123",
        "source": "git",
    }
    assert second == first
    admin._release_info.cache_clear()


def test_release_identity_prefers_pinned_environment(
    monkeypatch,
) -> None:
    revision = "a" * 40
    timestamp = "2026-07-28T01:02:03+00:00"
    monkeypatch.setenv("MORNING_DISPATCH_RELEASE_REVISION", revision)
    monkeypatch.setenv("MORNING_DISPATCH_RELEASE_TIMESTAMP", timestamp)
    admin._release_info.cache_clear()

    assert admin.capture_release_identity() == {
        "timestamp": timestamp,
        "revision": revision,
        "source": "environment",
    }
    admin._release_info.cache_clear()


def test_partial_release_identity_is_not_reported_as_environment_pinned(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MORNING_DISPATCH_RELEASE_REVISION", "b" * 40)
    monkeypatch.delenv("MORNING_DISPATCH_RELEASE_TIMESTAMP", raising=False)
    monkeypatch.setattr(
        admin,
        "_git_value",
        lambda _root, _args: "2026-07-28T01:02:03+00:00",
    )
    admin._release_info.cache_clear()

    assert admin.capture_release_identity()["source"] == "mixed"
    admin._release_info.cache_clear()


def test_launch_runner_exports_pinned_release_identity() -> None:
    project_root = Path(__file__).resolve().parents[2]
    runner = (project_root / "scripts/run_morning_dispatch.sh").read_text(
        encoding="utf-8"
    )

    assert 'export MORNING_DISPATCH_RESEARCH_VERSION="${' in runner
    assert 'export MORNING_DISPATCH_RELEASE_REVISION="${' in runner
    assert 'export MORNING_DISPATCH_RELEASE_TIMESTAMP="${' in runner
