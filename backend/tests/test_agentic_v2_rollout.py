from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from scripts.agentic_v2_rollout import (
    RolloutError,
    activate_release,
    build_report,
    install_release,
    main,
    prepare_release,
    rollback_release,
)


def _git(project_root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )


def _create_database(path: Path, *, active_status: str = "complete") -> None:
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE refinement_sessions (
              session_id TEXT PRIMARY KEY,
              research_version INTEGER
            );
            CREATE TABLE research_sessions (
              session_id TEXT PRIMARY KEY,
              research_version INTEGER
            );
            CREATE TABLE topic_profiles (
              topic_id TEXT PRIMARY KEY,
              schedule TEXT,
              scheduled_research_version INTEGER
            );
            CREATE TABLE explorations (
              exploration_id TEXT PRIMARY KEY,
              topic_id TEXT,
              status TEXT,
              research_version INTEGER,
              started_at TEXT
            );
            INSERT INTO refinement_sessions VALUES ('legacy-1', 1);
            INSERT INTO refinement_sessions VALUES ('invalid-legacy', 9);
            INSERT INTO research_sessions VALUES ('agentic-1', 2);
            INSERT INTO topic_profiles VALUES ('scheduled-v1', 'daily', 1);
            INSERT INTO topic_profiles VALUES ('scheduled-v2', 'weekly', 2);
            INSERT INTO topic_profiles VALUES ('not-scheduled', NULL, 9);
            INSERT INTO explorations
            VALUES ('exploration-1', 'scheduled-v1', 'complete', 1, '2026-01-01');
            """
        )
        if active_status != "complete":
            connection.execute(
                """
                INSERT INTO explorations
                VALUES ('active-build', 'scheduled-v2', ?, 2, '2026-01-02')
                """,
                (active_status,),
            )


def _create_checkout(
    tmp_path: Path,
    *,
    active_status: str = "complete",
) -> dict[str, Path]:
    project_root = tmp_path / "checkout"
    project_root.mkdir()
    (project_root / ".gitignore").write_text(
        "runtime/\nfrontend/dist/\n",
        encoding="utf-8",
    )
    (project_root / "README.md").write_text("test checkout\n", encoding="utf-8")
    _git(project_root, "init")
    _git(project_root, "config", "user.email", "test@example.com")
    _git(project_root, "config", "user.name", "Test")
    _git(project_root, "add", ".gitignore", "README.md")
    _git(project_root, "commit", "-m", "initial")

    database = project_root / "runtime/data/db/morning_dispatch.sqlite3"
    env_file = project_root / "runtime/local.env"
    frontend_dist = project_root / "frontend/dist"
    candidate_frontend = project_root / "runtime/staged/v2-rc1/frontend_dist"
    evidence_dir = project_root / "runtime/release_evidence"
    release_root = project_root / "runtime/releases"
    _create_database(database, active_status=active_status)
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text(
        "UNCHANGED=yes\n"
        "MORNING_DISPATCH_RESEARCH_VERSION=1\n"
        "ANOTHER=value\n",
        encoding="utf-8",
    )
    frontend_dist.mkdir(parents=True)
    (frontend_dist / "index.html").write_text("old bundle", encoding="utf-8")
    (frontend_dist / "assets").mkdir()
    (frontend_dist / "assets/app.js").write_text("old js", encoding="utf-8")
    candidate_frontend.mkdir(parents=True)
    (candidate_frontend / "index.html").write_text(
        '<script type="module" src="/assets/app.js"></script>',
        encoding="utf-8",
    )
    (candidate_frontend / "assets").mkdir()
    (candidate_frontend / "assets/app.js").write_text(
        'const v=["V1 Stable","V2 Preview",'
        '"morning_dispatch_research_version"];',
        encoding="utf-8",
    )
    evidence_dir.mkdir(parents=True)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    for mode, filename in (
        ("offline", "benchmark_offline.json"),
        ("live-inference", "benchmark_live_inference.json"),
        ("live-sources", "benchmark_live_sources.json"),
    ):
        (evidence_dir / filename).write_text(
            json.dumps(
                {
                    "mode": mode,
                    "provenance": {
                        "git_revision": revision,
                        "git_dirty": False,
                        "completed_at": "2026-01-01T00:00:00+00:00",
                    },
                }
            ),
            encoding="utf-8",
        )
    return {
        "project_root": project_root,
        "database": database,
        "env_file": env_file,
        "frontend_dist": frontend_dist,
        "candidate_frontend": candidate_frontend,
        "evidence_dir": evidence_dir,
        "release_root": release_root,
    }


def _prepare(paths: dict[str, Path], *, apply: bool) -> dict[str, object]:
    return prepare_release(
        project_root=paths["project_root"],
        database_path=paths["database"],
        env_file=paths["env_file"],
        frontend_dist=paths["frontend_dist"],
        candidate_frontend=paths["candidate_frontend"],
        evidence_dir=paths["evidence_dir"],
        release_root=paths["release_root"],
        release_id="v2-rc1",
        apply=apply,
        explicit_pid=4242,
    )


def test_report_is_read_only_and_includes_rollout_evidence(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path, active_status="running")
    before = paths["database"].read_bytes()

    report = build_report(
        project_root=paths["project_root"],
        database_path=paths["database"],
        env_file=paths["env_file"],
        explicit_pid=4242,
    )

    assert report["schema"]["columns"]["refinement_sessions"] == [
        "session_id",
        "research_version",
    ]
    assert report["version_counts"]["refinement_sessions"] == {
        "v1": 1,
        "v2": 0,
        "invalid": 1,
        "total": 2,
    }
    assert report["version_counts"]["research_sessions"]["v2"] == 1
    assert report["scheduled_assignments"] == {
        "v1": 1,
        "v2": 1,
        "invalid": 0,
        "unversioned": 0,
        "scheduled_total": 2,
    }
    assert report["invalid_records"]["refinement_sessions"] == 1
    assert report["active_builds"] == {
        "count": 1,
        "by_status": {"running": 1},
        "exploration_ids": ["active-build"],
    }
    assert report["runtime"]["configured_research_version"] == 1
    assert report["runtime"]["pids"] == [4242]
    assert report["git_revision"]
    assert paths["database"].read_bytes() == before


def test_prepare_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path)

    result = _prepare(paths, apply=False)

    assert result["apply"] is False
    assert result["restart_performed"] is False
    assert result["default_research_version"] == 1
    assert result["ui_selectable_versions"] == [1, 2]
    assert result["ui_selection_requires_activation"] is False
    assert result["candidate"]["code"]["git_revision"] == result["git_revision"]
    assert result["candidate"]["frontend"]["toggle_markers"] == [
        "V1 Stable",
        "V2 Preview",
        "morning_dispatch_research_version",
    ]
    assert sorted(result["candidate"]["qualification_evidence"]["files"]) == [
        "benchmark_live_inference.json",
        "benchmark_live_sources.json",
        "benchmark_offline.json",
    ]
    assert not paths["release_root"].exists()


def test_prepare_plans_then_normalizes_null_schedules_after_verified_backup(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            """
            UPDATE topic_profiles
            SET scheduled_research_version = NULL
            WHERE topic_id = 'scheduled-v1'
            """
        )

    dry_run = _prepare(paths, apply=False)

    assert dry_run["scheduled_normalization"] == {
        "planned": True,
        "from": None,
        "to": 1,
        "count": 1,
        "applied": False,
    }
    with sqlite3.connect(paths["database"]) as connection:
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] is None

    result = _prepare(paths, apply=True)
    manifest_path = Path(str(result["manifest"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert result["scheduled_normalization"]["applied"] is True
    assert manifest["scheduled_normalization"]["count"] == 1
    assert manifest["database"]["backup_verification"] == {
        "integrity_check": "ok",
        "scheduled_assignments": {
            "v1": 0,
            "v2": 1,
            "invalid": 0,
            "unversioned": 1,
            "scheduled_total": 2,
        },
        "matches_preparation_report": True,
    }
    with sqlite3.connect(manifest_path.parent / "database.sqlite3") as connection:
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] is None
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v2'
            """
        ).fetchone()[0] == 2
    with sqlite3.connect(paths["database"]) as connection:
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] == 1
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v2'
            """
        ).fetchone()[0] == 2


def test_prepare_backup_first_adds_missing_schedule_version_column(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            "ALTER TABLE topic_profiles DROP COLUMN scheduled_research_version"
        )
        before_rows = connection.execute(
            """
            SELECT topic_id, schedule
            FROM topic_profiles
            ORDER BY topic_id
            """
        ).fetchall()

    before_database = paths["database"].read_bytes()
    dry_run = _prepare(paths, apply=False)

    assert dry_run["scheduled_schema_migration"] == {
        "planned": True,
        "column": "topic_profiles.scheduled_research_version",
        "operation": (
            "ADD COLUMN INTEGER NOT NULL DEFAULT 1 CHECK(value IN (1, 2))"
        ),
        "existing_topic_rows_default_to_v1": 3,
        "content_sha256_before": dry_run["scheduled_schema_migration"][
            "content_sha256_before"
        ],
        "applied": False,
    }
    assert dry_run["scheduled_normalization"]["count"] == 2
    assert paths["database"].read_bytes() == before_database

    prepared = _prepare(paths, apply=True)
    manifest_path = Path(str(prepared["manifest"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    migration = manifest["scheduled_schema_migration"]
    assert migration["planned"] is True
    assert migration["applied"] is True
    assert migration["existing_topic_rows_default_to_v1"] == 3
    assert migration["content_sha256_before"] == migration["content_sha256_after"]

    with sqlite3.connect(paths["database"]) as connection:
        columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(topic_profiles)")
        ]
        after_rows = connection.execute(
            """
            SELECT topic_id, schedule, scheduled_research_version
            FROM topic_profiles
            ORDER BY topic_id
            """
        ).fetchall()
    assert "scheduled_research_version" in columns
    assert [(row[0], row[1]) for row in after_rows] == before_rows
    assert {row[2] for row in after_rows} == {1}

    with sqlite3.connect(manifest_path.parent / "database.sqlite3") as backup:
        backup_columns = [
            row[1] for row in backup.execute("PRAGMA table_info(topic_profiles)")
        ]
    assert "scheduled_research_version" not in backup_columns


def test_prepare_preserves_verified_backup_if_post_migration_manifest_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _create_checkout(tmp_path)
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            """
            UPDATE topic_profiles
            SET scheduled_research_version = NULL
            WHERE topic_id = 'scheduled-v1'
            """
        )
    monkeypatch.setattr(
        "scripts.agentic_v2_rollout._atomic_json_write",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk failure")),
    )

    with pytest.raises(RolloutError, match="recovery snapshot was preserved"):
        _prepare(paths, apply=True)

    recovery_directories = list(paths["release_root"].glob(".v2-rc1.*"))
    assert len(recovery_directories) == 1
    assert (recovery_directories[0] / "database.sqlite3").is_file()
    with sqlite3.connect(paths["database"]) as connection:
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] == 1


def test_prepare_requires_v1_default_and_rejects_invalid_scheduled_versions(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            """
            UPDATE topic_profiles
            SET scheduled_research_version = 9
            WHERE topic_id = 'scheduled-v1'
            """
        )

    with pytest.raises(RolloutError, match="invalid explicit"):
        _prepare(paths, apply=False)
    with pytest.raises(RolloutError, match="invalid explicit"):
        _prepare(paths, apply=True)
    assert not paths["release_root"].exists()
    with sqlite3.connect(paths["database"]) as connection:
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] == 9

    paths["env_file"].write_text(
        "MORNING_DISPATCH_RESEARCH_VERSION=2\n",
        encoding="utf-8",
    )

    with pytest.raises(RolloutError, match="requires V1"):
        _prepare(paths, apply=False)


@pytest.mark.parametrize("active_status", ["queued", "running"])
def test_prepare_refuses_active_builds(
    tmp_path: Path,
    active_status: str,
) -> None:
    paths = _create_checkout(tmp_path, active_status=active_status)

    with pytest.raises(RolloutError, match="builds are active"):
        _prepare(paths, apply=True)

    assert not paths["release_root"].exists()


def test_prepare_refuses_dirty_worktree(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path)
    (paths["project_root"] / "README.md").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(RolloutError, match="clean Git worktree"):
        _prepare(paths, apply=True)

    assert not paths["release_root"].exists()


def test_prepare_creates_online_backup_and_release_manifest(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path)

    result = _prepare(paths, apply=True)

    manifest_path = Path(str(result["manifest"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    release_path = manifest_path.parent
    assert manifest["restart_performed"] is False
    assert manifest["runtime"]["pids"] == [4242]
    assert manifest["database"]["restore_policy"] == "disaster-recovery-only"
    assert manifest["git_revision"]
    assert manifest["artifacts"]["database.sqlite3"]
    assert manifest["artifacts"]["local.env"]
    assert manifest["artifacts"]["frontend_dist/index.html"]
    assert manifest["artifacts"]["candidate_source.tar"]
    assert manifest["artifacts"]["candidate_frontend_dist/index.html"]
    assert manifest["artifacts"][
        "qualification_evidence/benchmark_live_sources.json"
    ]
    assert manifest["candidate"]["code"]["git_revision"] == manifest["git_revision"]
    assert manifest["candidate"]["runtime_identity"]["revision"] == manifest[
        "git_revision"
    ]
    assert (release_path / "local.env").read_text(encoding="utf-8") == (
        paths["env_file"].read_text(encoding="utf-8")
    )
    assert (release_path / "frontend_dist/index.html").read_text(
        encoding="utf-8"
    ) == "old bundle"
    with sqlite3.connect(release_path / "database.sqlite3") as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM research_sessions"
        ).fetchone()[0] == 1


def test_prepare_wal_database_creates_stable_standalone_backup(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    writer = sqlite3.connect(paths["database"])
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute(
            "INSERT INTO research_sessions VALUES ('wal-agentic', 2)"
        )
        writer.commit()

        prepared = _prepare(paths, apply=True)
    finally:
        writer.close()

    manifest_path = Path(str(prepared["manifest"]))
    release_path = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "database.sqlite3-wal" not in manifest["artifacts"]
    assert "database.sqlite3-shm" not in manifest["artifacts"]
    assert not (release_path / "database.sqlite3-wal").exists()
    assert not (release_path / "database.sqlite3-shm").exists()

    with sqlite3.connect(release_path / "database.sqlite3") as backup:
        assert backup.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert backup.execute(
            """
            SELECT COUNT(*) FROM research_sessions
            WHERE session_id = 'wal-agentic' AND research_version = 2
            """
        ).fetchone()[0] == 1

    assert activate_release(
        manifest_path=manifest_path,
        target=2,
        apply=False,
    )["apply"] is False
    assert install_release(
        manifest_path=manifest_path,
        apply=False,
        service_stopped=False,
    )["apply"] is False
    assert rollback_release(
        manifest_path=manifest_path,
        to_v1=True,
        restore_frontend=True,
        apply=False,
    )["apply"] is False


def test_activate_is_dry_run_then_edits_only_version_assignment(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    prepared = _prepare(paths, apply=True)
    manifest_path = Path(str(prepared["manifest"]))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    before = paths["env_file"].read_text(encoding="utf-8")

    dry_run = activate_release(
        manifest_path=manifest_path,
        target=2,
        apply=False,
    )

    assert dry_run["restart_performed"] is False
    assert paths["env_file"].read_text(encoding="utf-8") == before

    activate_release(manifest_path=manifest_path, target=2, apply=True)
    after = paths["env_file"].read_text(encoding="utf-8")
    assert before.replace(
        "MORNING_DISPATCH_RESEARCH_VERSION=1",
        "MORNING_DISPATCH_RESEARCH_VERSION=2",
    ) in after
    assert f"MORNING_DISPATCH_RELEASE_REVISION={manifest['git_revision']}" in after
    assert "MORNING_DISPATCH_RELEASE_TIMESTAMP=" in after


def test_install_is_dry_run_then_atomically_publishes_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _create_checkout(tmp_path)
    prepared = _prepare(paths, apply=True)
    manifest_path = Path(str(prepared["manifest"]))
    old_index = (paths["frontend_dist"] / "index.html").read_text(encoding="utf-8")

    dry_run = install_release(
        manifest_path=manifest_path,
        apply=False,
        service_stopped=False,
    )

    assert dry_run["apply"] is False
    assert dry_run["restart_performed"] is False
    assert (paths["frontend_dist"] / "index.html").read_text(
        encoding="utf-8"
    ) == old_index

    monkeypatch.setattr(
        "scripts.agentic_v2_rollout._detect_pids",
        lambda **_kwargs: ([], "test"),
    )
    result = install_release(
        manifest_path=manifest_path,
        apply=True,
        service_stopped=True,
    )

    assert result["apply"] is True
    assert (paths["frontend_dist"] / "index.html").read_text(
        encoding="utf-8"
    ) == (paths["candidate_frontend"] / "index.html").read_text(encoding="utf-8")
    env_text = paths["env_file"].read_text(encoding="utf-8")
    assert "MORNING_DISPATCH_RESEARCH_VERSION=1" in env_text
    assert "MORNING_DISPATCH_RELEASE_REVISION=" in env_text


def test_rollback_restores_v1_and_frontend_but_preserves_v2_database_rows(
    tmp_path: Path,
) -> None:
    paths = _create_checkout(tmp_path)
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            """
            UPDATE topic_profiles
            SET scheduled_research_version = NULL
            WHERE topic_id = 'scheduled-v1'
            """
        )
    prepared = _prepare(paths, apply=True)
    manifest_path = Path(str(prepared["manifest"]))
    activate_release(manifest_path=manifest_path, target=2, apply=True)
    (paths["frontend_dist"] / "index.html").write_text(
        "new bundle",
        encoding="utf-8",
    )
    (paths["frontend_dist"] / "assets/app.js").write_text("new js", encoding="utf-8")
    with sqlite3.connect(paths["database"]) as connection:
        connection.execute(
            "INSERT INTO research_sessions VALUES ('post-activate-v2', 2)"
        )

    dry_run = rollback_release(
        manifest_path=manifest_path,
        to_v1=True,
        restore_frontend=True,
        apply=False,
    )
    assert dry_run["database_restore_performed"] is False
    assert "RESEARCH_VERSION=2" in paths["env_file"].read_text(encoding="utf-8")
    assert (paths["frontend_dist"] / "index.html").read_text(
        encoding="utf-8"
    ) == "new bundle"

    result = rollback_release(
        manifest_path=manifest_path,
        to_v1=True,
        restore_frontend=True,
        apply=True,
    )

    assert result["restart_performed"] is False
    assert result["database_restore_performed"] is False
    assert "RESEARCH_VERSION=1" in paths["env_file"].read_text(encoding="utf-8")
    assert (paths["frontend_dist"] / "index.html").read_text(
        encoding="utf-8"
    ) == "old bundle"
    assert (paths["frontend_dist"] / "assets/app.js").read_text(
        encoding="utf-8"
    ) == "old js"
    with sqlite3.connect(paths["database"]) as connection:
        assert connection.execute(
            """
            SELECT COUNT(*) FROM research_sessions
            WHERE session_id = 'post-activate-v2' AND research_version = 2
            """
        ).fetchone()[0] == 1
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v1'
            """
        ).fetchone()[0] == 1
        assert connection.execute(
            """
            SELECT scheduled_research_version
            FROM topic_profiles
            WHERE topic_id = 'scheduled-v2'
            """
        ).fetchone()[0] == 2


def test_rollback_requires_explicit_v1_acknowledgement(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path)
    prepared = _prepare(paths, apply=True)

    with pytest.raises(RolloutError, match="--to-v1"):
        rollback_release(
            manifest_path=Path(str(prepared["manifest"])),
            to_v1=False,
            restore_frontend=False,
            apply=False,
        )


def test_config_drift_and_tampered_artifacts_fail_closed(tmp_path: Path) -> None:
    paths = _create_checkout(tmp_path)
    prepared = _prepare(paths, apply=True)
    manifest_path = Path(str(prepared["manifest"]))
    paths["env_file"].write_text(
        paths["env_file"].read_text(encoding="utf-8") + "NEW_SETTING=yes\n",
        encoding="utf-8",
    )

    with pytest.raises(RolloutError, match="drifted"):
        activate_release(manifest_path=manifest_path, target=2, apply=True)

    paths["env_file"].write_text(
        "UNCHANGED=yes\n"
        "MORNING_DISPATCH_RESEARCH_VERSION=1\n"
        "ANOTHER=value\n",
        encoding="utf-8",
    )
    (manifest_path.parent / "database.sqlite3").write_bytes(b"tampered")
    with pytest.raises(RolloutError, match="checksum mismatch"):
        activate_release(manifest_path=manifest_path, target=2, apply=False)


def test_cli_help_and_rollback_dry_run_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "dry-runs without --apply" in help_text
    assert "no command restarts" in help_text
    assert "never restores the database automatically" in help_text

    paths = _create_checkout(tmp_path)
    prepared = _prepare(paths, apply=True)
    manifest_path = str(prepared["manifest"])

    install_exit = main(
        [
            "--project-root",
            str(paths["project_root"]),
            "install",
            "--manifest",
            manifest_path,
        ]
    )
    install_output = json.loads(capsys.readouterr().out)
    assert install_exit == 0
    assert install_output["command"] == "install"
    assert install_output["apply"] is False

    backend_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=paths["project_root"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    exit_code = main(
        [
            "--project-root",
            str(paths["project_root"]),
            "rollback",
            "--manifest",
            manifest_path,
            "--to-v1",
            "--backend-revision",
            backend_revision,
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["apply"] is False
    assert output["database_restore_performed"] is False
    assert output["runtime_identity"]["revision"] == backend_revision
