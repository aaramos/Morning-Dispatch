#!/usr/bin/env python3
"""Audit and safely stage Morning Dispatch Agentic V2 releases.

All mutating commands are dry-runs unless ``--apply`` is supplied. This tool
never starts, stops, or restarts Morning Dispatch.

Typical safe sequence::

    uv run python scripts/agentic_v2_rollout.py report
    uv run python scripts/agentic_v2_rollout.py prepare \
      --release-id v2-rc1 --candidate-frontend runtime/staged/v2-rc1/frontend_dist

The prepared release keeps V1 as the process default while the UI can select
V2 per request. No ``activate`` command is needed for that posture. A later,
explicit global-default cutover can use::

    uv run python scripts/agentic_v2_rollout.py activate \
      --manifest runtime/releases/v2-rc1/manifest.json --target 2
    uv run python scripts/agentic_v2_rollout.py activate \
      --manifest runtime/releases/v2-rc1/manifest.json --target 2 --apply

Rollback to V1 without touching the database::

    uv run python scripts/agentic_v2_rollout.py rollback \
      --manifest runtime/releases/v2-rc1/manifest.json --to-v1 --apply

Add ``--restore-frontend`` to that rollback only when an actual release-bundle
rollback is intended. The SQLite backup is disaster-recovery evidence; this
tool deliberately has no database-restore command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
VERSION_ENV_KEY = "MORNING_DISPATCH_RESEARCH_VERSION"
RELEASE_REVISION_ENV_KEY = "MORNING_DISPATCH_RELEASE_REVISION"
RELEASE_TIMESTAMP_ENV_KEY = "MORNING_DISPATCH_RELEASE_TIMESTAMP"
VALID_VERSIONS = {1, 2}
ACTIVE_BUILD_STATUSES = ("queued", "running")
QUALIFICATION_FILENAMES = {
    "offline": "benchmark_offline.json",
    "live-inference": "benchmark_live_inference.json",
    "live-sources": "benchmark_live_sources.json",
}
V2_FRONTEND_MARKERS = (
    "V1 Stable",
    "V2 Preview",
    "morning_dispatch_research_version",
)
RELEASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ENV_ASSIGNMENT_PATTERN = re.compile(
    rf"^(?P<prefix>\s*(?:export\s+)?{VERSION_ENV_KEY}\s*=\s*)"
    r"(?P<value>[^#\r\n]*?)"
    r"(?P<suffix>\s*(?:#.*)?)(?P<newline>\r?\n)?$"
)


class RolloutError(RuntimeError):
    """A fail-closed rollout validation error."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _run_git(project_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "git command failed"
        raise RolloutError(detail)
    return result.stdout.strip()


def _git_revision(project_root: Path) -> str:
    return _run_git(project_root, "rev-parse", "HEAD")


def _dirty_paths(project_root: Path) -> list[str]:
    output = _run_git(
        project_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    return [line for line in output.splitlines() if line]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise RolloutError(f"symlinks are not allowed in the frontend bundle: {relative}")
        if path.is_dir():
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _artifact_checksums(root: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.name == "manifest.json" or path.is_dir():
            continue
        if path.is_symlink():
            raise RolloutError(f"release artifacts cannot be symlinks: {path}")
        checksums[path.relative_to(root).as_posix()] = _sha256(path)
    return checksums


def _git_tree(project_root: Path) -> str:
    return _run_git(project_root, "rev-parse", "HEAD^{tree}")


def _candidate_frontend_evidence(candidate_frontend: Path) -> dict[str, Any]:
    if (
        not candidate_frontend.is_dir()
        or candidate_frontend.is_symlink()
        or not (candidate_frontend / "index.html").is_file()
        or not (candidate_frontend / "assets").is_dir()
    ):
        raise RolloutError(
            "candidate frontend must be a real Vite distribution with "
            "index.html and assets/"
        )
    javascript = bytearray()
    for path in sorted((candidate_frontend / "assets").glob("*.js")):
        if path.is_symlink() or not path.is_file():
            raise RolloutError(f"candidate frontend contains an unsafe asset: {path}")
        javascript.extend(path.read_bytes())
    if not javascript:
        raise RolloutError("candidate frontend has no JavaScript bundle")
    decoded = javascript.decode("utf-8", errors="replace")
    missing = [marker for marker in V2_FRONTEND_MARKERS if marker not in decoded]
    if missing:
        raise RolloutError(
            f"candidate frontend is missing V1/V2 toggle markers: {missing}"
        )
    return {
        "source_path": str(candidate_frontend),
        "tree_sha256": _tree_digest(candidate_frontend),
        "toggle_markers": list(V2_FRONTEND_MARKERS),
    }


def _qualification_evidence(
    evidence_dir: Path,
    *,
    git_revision: str,
) -> dict[str, Any]:
    if not evidence_dir.is_dir() or evidence_dir.is_symlink():
        raise RolloutError(
            f"qualification evidence directory is missing or unsafe: {evidence_dir}"
        )
    files: dict[str, dict[str, Any]] = {}
    for mode, filename in QUALIFICATION_FILENAMES.items():
        path = evidence_dir / filename
        if not path.is_file() or path.is_symlink():
            raise RolloutError(f"required qualification evidence is missing: {path}")
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RolloutError(
                f"qualification evidence is unreadable: {path}"
            ) from exc
        if not isinstance(report, dict) or report.get("mode") != mode:
            raise RolloutError(
                f"qualification evidence mode mismatch for {filename}"
            )
        provenance = report.get("provenance")
        if not isinstance(provenance, dict):
            raise RolloutError(
                f"qualification evidence lacks provenance: {filename}"
            )
        if provenance.get("git_revision") != git_revision:
            raise RolloutError(
                f"qualification evidence revision mismatch for {filename}"
            )
        if provenance.get("git_dirty") is not False:
            raise RolloutError(
                f"qualification evidence was produced from dirty source: {filename}"
            )
        files[filename] = {
            "mode": mode,
            "sha256": _sha256(path),
            "completed_at": provenance.get("completed_at"),
        }
    return {
        "source_path": str(evidence_dir),
        "files": files,
    }


def _write_git_archive(project_root: Path, destination: Path) -> None:
    result = subprocess.run(
        [
            "git",
            "archive",
            "--format=tar",
            "--output",
            str(destination),
            "HEAD",
        ],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "git archive failed"
        raise RolloutError(detail)


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, raw_temp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
        text=True,
    )
    temp_path = Path(raw_temp_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _read_env_version(env_file: Path) -> tuple[int, str]:
    if env_file.exists():
        matches: list[str] = []
        for line in env_file.read_text(encoding="utf-8").splitlines():
            match = ENV_ASSIGNMENT_PATTERN.match(line)
            if match:
                matches.append(match.group("value").strip().strip("'\""))
        if len(matches) > 1:
            return 0, f"{env_file}:duplicate"
        if matches:
            try:
                value = int(matches[0])
            except ValueError:
                return 0, str(env_file)
            return value, str(env_file)
    raw_value = os.environ.get(VERSION_ENV_KEY)
    if raw_value is not None:
        try:
            return int(raw_value), "process-environment"
        except ValueError:
            return 0, "process-environment"
    return 1, "application-default"


def _readonly_connection(database_path: Path) -> sqlite3.Connection:
    if not database_path.is_file():
        raise RolloutError(f"database does not exist: {database_path}")
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }


def _columns(connection: sqlite3.Connection, table: str) -> list[str]:
    return [
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    ]


def _version_counts(
    connection: sqlite3.Connection,
    table: str,
    tables: set[str],
) -> dict[str, int]:
    counts = {"v1": 0, "v2": 0, "invalid": 0, "total": 0}
    if table not in tables or "research_version" not in _columns(connection, table):
        counts["invalid"] = -1
        return counts
    rows = connection.execute(
        f"""
        SELECT research_version, COUNT(*) AS count
        FROM {table}
        GROUP BY research_version
        """
    ).fetchall()
    for row in rows:
        count = int(row["count"])
        counts["total"] += count
        version = row["research_version"]
        if version == 1:
            counts["v1"] += count
        elif version == 2:
            counts["v2"] += count
        else:
            counts["invalid"] += count
    return counts


def _scheduled_assignment_counts(
    connection: sqlite3.Connection,
    tables: set[str],
) -> dict[str, int]:
    counts = {
        "v1": 0,
        "v2": 0,
        "invalid": 0,
        "unversioned": 0,
        "scheduled_total": 0,
    }
    if "topic_profiles" not in tables:
        counts["invalid"] = -1
        return counts
    columns = _columns(connection, "topic_profiles")
    scheduled_predicate = "schedule IS NOT NULL AND trim(schedule) <> ''"
    counts["scheduled_total"] = int(
        connection.execute(
            f"SELECT COUNT(*) FROM topic_profiles WHERE {scheduled_predicate}"
        ).fetchone()[0]
    )
    if "scheduled_research_version" not in columns:
        counts["unversioned"] = counts["scheduled_total"]
        return counts
    rows = connection.execute(
        f"""
        SELECT scheduled_research_version, COUNT(*) AS count
        FROM topic_profiles
        WHERE {scheduled_predicate}
        GROUP BY scheduled_research_version
        """
    ).fetchall()
    for row in rows:
        count = int(row["count"])
        version = row["scheduled_research_version"]
        if version == 1:
            counts["v1"] += count
        elif version == 2:
            counts["v2"] += count
        elif version is None:
            counts["unversioned"] += count
        else:
            counts["invalid"] += count
    return counts


def _topic_profile_content_evidence(
    connection: sqlite3.Connection,
    tables: set[str],
) -> dict[str, Any]:
    if "topic_profiles" not in tables:
        return {"row_count": 0, "content_sha256": None}
    columns = [
        column
        for column in _columns(connection, "topic_profiles")
        if column != "scheduled_research_version"
    ]
    if not columns:
        return {"row_count": 0, "content_sha256": hashlib.sha256(b"").hexdigest()}
    quoted_columns = ", ".join(f'"{column}"' for column in columns)
    order_column = '"topic_id"' if "topic_id" in columns else "rowid"
    rows = connection.execute(
        f"SELECT {quoted_columns} FROM topic_profiles ORDER BY {order_column}"
    ).fetchall()
    digest = hashlib.sha256()
    for row in rows:
        payload = [row[column] for column in columns]
        digest.update(
            json.dumps(
                payload,
                sort_keys=False,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return {
        "row_count": len(rows),
        "content_sha256": digest.hexdigest(),
    }


def _active_builds(
    connection: sqlite3.Connection,
    tables: set[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {"count": 0, "by_status": {}, "exploration_ids": []}
    if "explorations" not in tables:
        return result
    placeholders = ",".join("?" for _ in ACTIVE_BUILD_STATUSES)
    rows = connection.execute(
        f"""
        SELECT exploration_id, status
        FROM explorations
        WHERE status IN ({placeholders})
        ORDER BY started_at, exploration_id
        """,
        ACTIVE_BUILD_STATUSES,
    ).fetchall()
    result["count"] = len(rows)
    result["exploration_ids"] = [str(row["exploration_id"]) for row in rows]
    for row in rows:
        status = str(row["status"])
        result["by_status"][status] = int(result["by_status"].get(status, 0)) + 1
    return result


def _detect_pids(
    *,
    explicit_pid: int | None,
    pid_file: Path | None,
) -> tuple[list[int], str]:
    if explicit_pid is not None:
        if explicit_pid <= 0:
            raise RolloutError("PID must be positive")
        return [explicit_pid], "explicit"
    if pid_file is not None and pid_file.exists():
        try:
            value = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError) as exc:
            raise RolloutError(f"invalid PID file: {pid_file}") from exc
        if value <= 0:
            raise RolloutError(f"invalid PID file: {pid_file}")
        return [value], str(pid_file)
    result = subprocess.run(
        ["pgrep", "-f", "uvicorn.*backend\\.app\\.main:create_app"],
        check=False,
        capture_output=True,
        text=True,
    )
    pids: list[int] = []
    if result.returncode in {0, 1}:
        for line in result.stdout.splitlines():
            try:
                value = int(line.strip())
            except ValueError:
                continue
            if value > 0:
                pids.append(value)
    return sorted(set(pids)), "process-scan"


def build_report(
    *,
    project_root: Path,
    database_path: Path,
    env_file: Path,
    explicit_pid: int | None = None,
    pid_file: Path | None = None,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    database_path = database_path.resolve()
    env_file = env_file.resolve()
    with _readonly_connection(database_path) as connection:
        tables = _table_names(connection)
        tracked_tables = (
            "refinement_sessions",
            "research_sessions",
            "explorations",
            "topic_profiles",
        )
        schema = {
            "user_version": int(connection.execute("PRAGMA user_version").fetchone()[0]),
            "schema_version": int(
                connection.execute("PRAGMA schema_version").fetchone()[0]
            ),
            "columns": {
                table: _columns(connection, table) if table in tables else []
                for table in tracked_tables
            },
        }
        version_counts = {
            table: _version_counts(connection, table, tables)
            for table in tracked_tables[:3]
        }
        scheduled_assignments = _scheduled_assignment_counts(connection, tables)
        topic_profile_content = _topic_profile_content_evidence(connection, tables)
        active_builds = _active_builds(connection, tables)

    invalid_records = {
        table: counts["invalid"] for table, counts in version_counts.items()
    }
    invalid_records["scheduled_assignments"] = scheduled_assignments["invalid"]
    runtime_default, runtime_default_source = _read_env_version(env_file)
    pids, pid_source = _detect_pids(explicit_pid=explicit_pid, pid_file=pid_file)
    return {
        "format_version": FORMAT_VERSION,
        "generated_at": _utc_now(),
        "project_root": str(project_root),
        "git_revision": _git_revision(project_root),
        "database_path": str(database_path),
        "schema": schema,
        "version_counts": version_counts,
        "scheduled_assignments": scheduled_assignments,
        "topic_profile_content": topic_profile_content,
        "invalid_records": invalid_records,
        "active_builds": active_builds,
        "runtime": {
            "configured_research_version": runtime_default,
            "configured_research_version_source": runtime_default_source,
            "pids": pids,
            "pid_source": pid_source,
        },
    }


def _backup_database(source_path: Path, destination_path: Path) -> None:
    source_uri = f"{source_path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(source_uri, uri=True) as source:
        with sqlite3.connect(destination_path) as destination:
            source.backup(destination)
            destination.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            journal_mode = destination.execute(
                "PRAGMA journal_mode=DELETE"
            ).fetchone()
            if (
                journal_mode is None
                or str(journal_mode[0]).strip().lower() != "delete"
            ):
                raise RolloutError(
                    "database backup could not be converted to a standalone "
                    "rollback artifact"
                )
    for suffix in ("-wal", "-shm"):
        sidecar = destination_path.with_name(destination_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()


def _verify_database_backup(
    database_snapshot: Path,
    expected_scheduled_assignments: dict[str, int],
) -> dict[str, Any]:
    with _readonly_connection(database_snapshot) as connection:
        integrity_rows = connection.execute("PRAGMA integrity_check").fetchall()
        integrity_check = [str(row[0]) for row in integrity_rows]
        scheduled_assignments = _scheduled_assignment_counts(
            connection,
            _table_names(connection),
        )
    if integrity_check != ["ok"]:
        raise RolloutError(
            "database backup failed SQLite integrity verification: "
            + ", ".join(integrity_check)
        )
    if scheduled_assignments != expected_scheduled_assignments:
        raise RolloutError(
            "database backup does not match the pre-normalization scheduled "
            "assignment audit"
        )
    return {
        "integrity_check": "ok",
        "scheduled_assignments": scheduled_assignments,
        "matches_preparation_report": True,
    }


def _normalize_unversioned_schedules(
    database_path: Path,
    *,
    expected_count: int,
) -> dict[str, Any]:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("BEGIN IMMEDIATE")
        tables = _table_names(connection)
        if "topic_profiles" not in tables:
            raise RolloutError("topic_profiles table is missing")
        content_before = _topic_profile_content_evidence(connection, tables)
        columns = _columns(connection, "topic_profiles")
        column_added = "scheduled_research_version" not in columns
        if column_added:
            before = _scheduled_assignment_counts(connection, tables)
            if int(before["unversioned"]) != expected_count:
                raise RolloutError(
                    "scheduled assignments changed after backup; refusing "
                    "additive migration"
                )
            connection.execute(
                """
                ALTER TABLE topic_profiles
                ADD COLUMN scheduled_research_version INTEGER NOT NULL DEFAULT 1
                CHECK(scheduled_research_version IN (1, 2))
                """
            )
            defaulted_rows = int(content_before["row_count"])
            normalized_count = expected_count
        else:
            before = _scheduled_assignment_counts(connection, tables)
            invalid = int(before["invalid"])
            unversioned = int(before["unversioned"])
            if invalid:
                raise RolloutError(
                    "scheduled topics contain invalid explicit research versions "
                    f"(invalid={invalid})"
                )
            if unversioned != expected_count:
                raise RolloutError(
                    "scheduled assignments changed after backup; refusing "
                    f"normalization (expected={expected_count}, actual={unversioned})"
                )
            cursor = connection.execute(
                """
                UPDATE topic_profiles
                SET scheduled_research_version = 1
                WHERE schedule IS NOT NULL
                  AND trim(schedule) <> ''
                  AND scheduled_research_version IS NULL
                """
            )
            if int(cursor.rowcount) != expected_count:
                raise RolloutError(
                    "scheduled assignment normalization updated an unexpected "
                    f"number of rows (expected={expected_count}, actual={cursor.rowcount})"
                )
            defaulted_rows = 0
            normalized_count = int(cursor.rowcount)
        after = _scheduled_assignment_counts(connection, tables)
        if int(after["invalid"]) or int(after["unversioned"]):
            raise RolloutError(
                "scheduled assignment normalization did not produce explicit "
                "V1/V2 assignments"
            )
        if column_added:
            if (
                int(after["v1"]) != int(after["scheduled_total"])
                or int(after["v2"]) != 0
            ):
                raise RolloutError(
                    "additive schedule-version migration did not preserve all "
                    "existing schedules as V1"
                )
        elif (
            int(after["v1"]) != int(before["v1"]) + expected_count
            or int(after["v2"]) != int(before["v2"])
        ):
            raise RolloutError(
                "scheduled assignment normalization changed explicit V1/V2 "
                "assignments"
            )
        content_after = _topic_profile_content_evidence(connection, tables)
        if content_after != content_before:
            raise RolloutError(
                "additive schedule-version migration changed existing topic content"
            )
        connection.commit()
        return {
            "column_added": column_added,
            "existing_topic_rows_defaulted_to_v1": defaulted_rows,
            "scheduled_rows_normalized_to_v1": normalized_count,
            "preserved_content_sha256": content_after["content_sha256"],
            "row_count": content_after["row_count"],
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _validate_release_id(release_id: str) -> None:
    if not RELEASE_ID_PATTERN.fullmatch(release_id) or ".." in release_id:
        raise RolloutError(
            "release id must use 1-128 letters, digits, dots, underscores, or hyphens"
        )


def _prepare_plan(
    *,
    project_root: Path,
    database_path: Path,
    env_file: Path,
    frontend_dist: Path,
    candidate_frontend: Path,
    evidence_dir: Path,
    release_root: Path,
    release_id: str,
    explicit_pid: int | None,
    pid_file: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_release_id(release_id)
    dirty_paths = _dirty_paths(project_root)
    if dirty_paths:
        preview = ", ".join(dirty_paths[:5])
        raise RolloutError(f"prepare requires a clean Git worktree: {preview}")
    report = build_report(
        project_root=project_root,
        database_path=database_path,
        env_file=env_file,
        explicit_pid=explicit_pid,
        pid_file=pid_file,
    )
    git_revision = str(report["git_revision"])
    git_tree = _git_tree(project_root)
    if candidate_frontend == frontend_dist:
        raise RolloutError(
            "candidate frontend must be built outside the deployed frontend/dist"
        )
    frontend_evidence = _candidate_frontend_evidence(candidate_frontend)
    qualification_evidence = _qualification_evidence(
        evidence_dir,
        git_revision=git_revision,
    )
    unversioned_schedules = _require_ui_selectable_v1_default(
        report,
        allow_unversioned=True,
    )
    if int(report["active_builds"]["count"]) != 0:
        raise RolloutError(
            f"prepare refuses while {report['active_builds']['count']} builds are active"
        )
    release_path = release_root / release_id
    if release_path.exists():
        raise RolloutError(f"release already exists: {release_path}")
    topic_columns = report["schema"]["columns"].get("topic_profiles", [])
    scheduled_column_missing = "scheduled_research_version" not in topic_columns
    topic_row_count = int(report["topic_profile_content"]["row_count"])
    plan = {
        "command": "prepare",
        "apply": False,
        "release_id": release_id,
        "release_path": str(release_path),
        "database_backup": str(release_path / "database.sqlite3"),
        "env_snapshot": str(release_path / "local.env") if env_file.exists() else None,
        "frontend_snapshot": (
            str(release_path / "frontend_dist") if frontend_dist.exists() else None
        ),
        "candidate": {
            "code": {
                "git_revision": git_revision,
                "git_tree": git_tree,
                "snapshot": str(release_path / "candidate_source.tar"),
            },
            "frontend": {
                **frontend_evidence,
                "snapshot": str(release_path / "candidate_frontend_dist"),
            },
            "qualification_evidence": {
                **qualification_evidence,
                "snapshot": str(release_path / "qualification_evidence"),
            },
        },
        "git_revision": git_revision,
        "active_builds": 0,
        "runtime_pids": report["runtime"]["pids"],
        "default_research_version": 1,
        "ui_selectable_versions": [1, 2],
        "ui_selection_requires_activation": False,
        "scheduled_assignments": report["scheduled_assignments"],
        "scheduled_normalization": {
            "planned": unversioned_schedules > 0,
            "from": None,
            "to": 1,
            "count": unversioned_schedules,
            "applied": False,
        },
        "scheduled_schema_migration": {
            "planned": scheduled_column_missing,
            "column": "topic_profiles.scheduled_research_version",
            "operation": (
                "ADD COLUMN INTEGER NOT NULL DEFAULT 1 CHECK(value IN (1, 2))"
                if scheduled_column_missing
                else None
            ),
            "existing_topic_rows_default_to_v1": (
                topic_row_count if scheduled_column_missing else 0
            ),
            "content_sha256_before": report["topic_profile_content"][
                "content_sha256"
            ],
            "applied": False,
        },
        "restart_performed": False,
    }
    return plan, report


def _require_ui_selectable_v1_default(
    report: dict[str, Any],
    *,
    allow_unversioned: bool = False,
) -> int:
    runtime_default = int(
        report.get("runtime", {}).get("configured_research_version") or 0
    )
    if runtime_default != 1:
        raise RolloutError(
            "UI-selectable rollout preparation requires V1 to remain the "
            "configured default"
        )
    scheduled = report.get("scheduled_assignments")
    if not isinstance(scheduled, dict):
        raise RolloutError("scheduled research-version evidence is missing")
    invalid = int(scheduled.get("invalid") or 0)
    unversioned = int(scheduled.get("unversioned") or 0)
    if invalid:
        raise RolloutError(
            "scheduled topics contain invalid explicit research versions "
            f"(invalid={invalid})"
        )
    if unversioned and not allow_unversioned:
        raise RolloutError(
            "scheduled topics must have explicit V1/V2 assignments before "
            f"prepare (unversioned={unversioned})"
        )
    return unversioned


def prepare_release(
    *,
    project_root: Path,
    database_path: Path,
    env_file: Path,
    frontend_dist: Path,
    candidate_frontend: Path,
    evidence_dir: Path,
    release_root: Path,
    release_id: str,
    apply: bool,
    explicit_pid: int | None = None,
    pid_file: Path | None = None,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    database_path = database_path.resolve()
    env_file = env_file.resolve()
    frontend_dist = frontend_dist.resolve()
    candidate_frontend = candidate_frontend.resolve()
    evidence_dir = evidence_dir.resolve()
    release_root = release_root.resolve()
    plan, report = _prepare_plan(
        project_root=project_root,
        database_path=database_path,
        env_file=env_file,
        frontend_dist=frontend_dist,
        candidate_frontend=candidate_frontend,
        evidence_dir=evidence_dir,
        release_root=release_root,
        release_id=release_id,
        explicit_pid=explicit_pid,
        pid_file=pid_file,
    )
    if not apply:
        return plan

    release_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary_path = Path(
        tempfile.mkdtemp(prefix=f".{release_id}.", dir=release_root)
    )
    database_mutated = False
    try:
        database_snapshot = temporary_path / "database.sqlite3"
        _backup_database(database_path, database_snapshot)
        os.chmod(database_snapshot, 0o600)
        backup_verification = _verify_database_backup(
            database_snapshot,
            report["scheduled_assignments"],
        )

        env_snapshot: str | None = None
        if env_file.exists():
            if env_file.is_symlink():
                raise RolloutError(f"environment file cannot be a symlink: {env_file}")
            target = temporary_path / "local.env"
            shutil.copy2(env_file, target)
            os.chmod(target, 0o600)
            env_snapshot = target.name

        frontend_snapshot: str | None = None
        frontend_digest: str | None = None
        if frontend_dist.exists():
            if not frontend_dist.is_dir() or frontend_dist.is_symlink():
                raise RolloutError(
                    f"frontend distribution must be a real directory: {frontend_dist}"
                )
            frontend_digest = _tree_digest(frontend_dist)
            target = temporary_path / "frontend_dist"
            shutil.copytree(frontend_dist, target)
            frontend_snapshot = target.name

        candidate_source_snapshot = temporary_path / "candidate_source.tar"
        _write_git_archive(project_root, candidate_source_snapshot)
        candidate_frontend_snapshot = temporary_path / "candidate_frontend_dist"
        shutil.copytree(candidate_frontend, candidate_frontend_snapshot)
        if (
            _tree_digest(candidate_frontend_snapshot)
            != plan["candidate"]["frontend"]["tree_sha256"]
        ):
            raise RolloutError("candidate frontend changed during preparation")
        qualification_snapshot = temporary_path / "qualification_evidence"
        qualification_snapshot.mkdir(mode=0o700)
        for filename, evidence in plan["candidate"]["qualification_evidence"][
            "files"
        ].items():
            source = evidence_dir / filename
            target = qualification_snapshot / filename
            shutil.copy2(source, target)
            if _sha256(target) != evidence["sha256"]:
                raise RolloutError(
                    f"qualification evidence changed during preparation: {filename}"
                )

        pre_normalization_report = build_report(
            project_root=project_root,
            database_path=database_path,
            env_file=env_file,
            explicit_pid=explicit_pid,
            pid_file=pid_file,
        )
        expected_unversioned = int(plan["scheduled_normalization"]["count"])
        observed_unversioned = _require_ui_selectable_v1_default(
            pre_normalization_report,
            allow_unversioned=True,
        )
        if observed_unversioned != expected_unversioned:
            raise RolloutError(
                "scheduled assignments changed after backup; release was not created"
            )
        if int(pre_normalization_report["active_builds"]["count"]) != 0:
            raise RolloutError("a build became active during prepare; release was not created")
        dirty_paths = _dirty_paths(project_root)
        if dirty_paths:
            raise RolloutError("the Git worktree changed during prepare; release was not created")
        if pre_normalization_report["git_revision"] != report["git_revision"]:
            raise RolloutError("the Git revision changed during prepare; release was not created")
        if _git_tree(project_root) != plan["candidate"]["code"]["git_tree"]:
            raise RolloutError("the Git tree changed during prepare; release was not created")

        migration_evidence = _normalize_unversioned_schedules(
            database_path,
            expected_count=expected_unversioned,
        )
        database_mutated = bool(
            migration_evidence["column_added"]
            or migration_evidence["scheduled_rows_normalized_to_v1"]
        )
        qualification_report = build_report(
            project_root=project_root,
            database_path=database_path,
            env_file=env_file,
            explicit_pid=explicit_pid,
            pid_file=pid_file,
        )
        _require_ui_selectable_v1_default(qualification_report)
        if int(qualification_report["active_builds"]["count"]) != 0:
            raise RolloutError("a build became active during prepare; release was not created")
        scheduled_normalization = {
            **plan["scheduled_normalization"],
            "applied": True,
            "count": migration_evidence["scheduled_rows_normalized_to_v1"],
        }
        scheduled_schema_migration = {
            **plan["scheduled_schema_migration"],
            "applied": bool(migration_evidence["column_added"]),
            "existing_topic_rows_default_to_v1": migration_evidence[
                "existing_topic_rows_defaulted_to_v1"
            ],
            "content_sha256_after": migration_evidence[
                "preserved_content_sha256"
            ],
        }
        if (
            scheduled_schema_migration["content_sha256_before"]
            != scheduled_schema_migration["content_sha256_after"]
        ):
            raise RolloutError(
                "scheduled schema migration did not preserve topic content"
            )
        prepared_at = _utc_now()
        manifest = {
            "format_version": FORMAT_VERSION,
            "release_id": release_id,
            "prepared_at": prepared_at,
            "project_root": str(project_root),
            "git_revision": report["git_revision"],
            "restart_performed": False,
            "runtime": report["runtime"],
            "database": {
                "source_path": str(database_path),
                "snapshot": database_snapshot.name,
                "restore_policy": "disaster-recovery-only",
                "backup_verification": backup_verification,
            },
            "environment": {
                "source_path": str(env_file),
                "source_existed": env_file.exists(),
                "source_sha256": _sha256(env_file) if env_file.exists() else None,
                "snapshot": env_snapshot,
            },
            "frontend": {
                "source_path": str(frontend_dist),
                "source_existed": frontend_dist.exists(),
                "source_tree_sha256": frontend_digest,
                "snapshot": frontend_snapshot,
            },
            "candidate": {
                "code": {
                    "git_revision": plan["candidate"]["code"]["git_revision"],
                    "git_tree": plan["candidate"]["code"]["git_tree"],
                    "snapshot": candidate_source_snapshot.name,
                    "sha256": _sha256(candidate_source_snapshot),
                },
                "frontend": {
                    "tree_sha256": plan["candidate"]["frontend"]["tree_sha256"],
                    "toggle_markers": plan["candidate"]["frontend"][
                        "toggle_markers"
                    ],
                    "snapshot": candidate_frontend_snapshot.name,
                },
                "qualification_evidence": {
                    "files": plan["candidate"]["qualification_evidence"]["files"],
                    "snapshot": qualification_snapshot.name,
                },
                "runtime_identity": {
                    "revision": report["git_revision"],
                    "timestamp": prepared_at,
                },
            },
            "scheduled_normalization": scheduled_normalization,
            "scheduled_schema_migration": scheduled_schema_migration,
            "qualification_report": qualification_report,
        }
        manifest["artifacts"] = _artifact_checksums(temporary_path)
        _atomic_json_write(temporary_path / "manifest.json", manifest)
        final_path = release_root / release_id
        os.replace(temporary_path, final_path)
    except Exception as exc:
        if database_mutated:
            raise RolloutError(
                "prepare failed after database migration; the verified recovery "
                f"snapshot was preserved at {temporary_path}"
            ) from exc
        shutil.rmtree(temporary_path, ignore_errors=True)
        raise

    return {
        **plan,
        "apply": True,
        "scheduled_normalization": scheduled_normalization,
        "scheduled_schema_migration": scheduled_schema_migration,
        "manifest": str(release_root / release_id / "manifest.json"),
    }


def _load_manifest(manifest_path: Path) -> tuple[dict[str, Any], Path]:
    manifest_path = manifest_path.resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RolloutError(f"cannot read release manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION:
        raise RolloutError("unsupported or malformed release manifest")
    release_root = manifest_path.parent
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise RolloutError("release manifest has no artifact checksums")
    for relative, expected in artifacts.items():
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise RolloutError("release manifest has malformed artifact checksums")
        candidate = (release_root / relative).resolve()
        try:
            candidate.relative_to(release_root)
        except ValueError as exc:
            raise RolloutError("release artifact escapes its release directory") from exc
        if not candidate.is_file() or candidate.is_symlink():
            raise RolloutError(f"release artifact is missing or unsafe: {relative}")
        if _sha256(candidate) != expected:
            raise RolloutError(f"release artifact checksum mismatch: {relative}")
    return manifest, release_root


def _env_text_with_version(text: str, target: int) -> str:
    if target not in VALID_VERSIONS:
        raise RolloutError("research version must be 1 or 2")
    lines = text.splitlines(keepends=True)
    matching_indices = [
        index for index, line in enumerate(lines) if ENV_ASSIGNMENT_PATTERN.match(line)
    ]
    if len(matching_indices) > 1:
        raise RolloutError(f"{VERSION_ENV_KEY} appears more than once")
    if matching_indices:
        index = matching_indices[0]
        match = ENV_ASSIGNMENT_PATTERN.match(lines[index])
        assert match is not None
        lines[index] = (
            f"{match.group('prefix')}{target}"
            f"{match.group('suffix')}{match.group('newline') or ''}"
        )
        return "".join(lines)
    if text and not text.endswith(("\n", "\r")):
        text += "\n"
    return f"{text}{VERSION_ENV_KEY}={target}\n"


def _env_text_with_setting(text: str, key: str, value: str) -> str:
    pattern = re.compile(
        rf"^(?P<prefix>\s*(?:export\s+)?{re.escape(key)}\s*=\s*)"
        r"(?P<value>[^#\r\n]*?)"
        r"(?P<suffix>\s*(?:#.*)?)(?P<newline>\r?\n)?$"
    )
    lines = text.splitlines(keepends=True)
    matching_indices = [
        index for index, line in enumerate(lines) if pattern.match(line)
    ]
    if len(matching_indices) > 1:
        raise RolloutError(f"{key} appears more than once")
    if matching_indices:
        index = matching_indices[0]
        match = pattern.match(lines[index])
        assert match is not None
        lines[index] = (
            f"{match.group('prefix')}{value}"
            f"{match.group('suffix')}{match.group('newline') or ''}"
        )
        return "".join(lines)
    if text and not text.endswith(("\n", "\r")):
        text += "\n"
    return f"{text}{key}={value}\n"


def _manifest_runtime_identity(manifest: dict[str, Any]) -> tuple[str, str]:
    candidate = manifest.get("candidate")
    identity = candidate.get("runtime_identity") if isinstance(candidate, dict) else None
    if not isinstance(identity, dict):
        raise RolloutError("release manifest has no candidate runtime identity")
    revision = identity.get("revision")
    timestamp = identity.get("timestamp")
    if (
        not isinstance(revision, str)
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
        or not isinstance(timestamp, str)
        or not timestamp.strip()
    ):
        raise RolloutError("release manifest has malformed candidate runtime identity")
    return revision, timestamp


def _env_text_for_release(
    text: str,
    *,
    target: int,
    revision: str,
    timestamp: str,
) -> str:
    updated = _env_text_with_version(text, target)
    updated = _env_text_with_setting(updated, RELEASE_REVISION_ENV_KEY, revision)
    return _env_text_with_setting(updated, RELEASE_TIMESTAMP_ENV_KEY, timestamp)


def _atomic_env_release_write(
    env_file: Path,
    *,
    target: int,
    revision: str,
    timestamp: str,
) -> None:
    if env_file.exists() and env_file.is_symlink():
        raise RolloutError(f"environment file cannot be a symlink: {env_file}")
    original = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    updated = _env_text_for_release(
        original,
        target=target,
        revision=revision,
        timestamp=timestamp,
    )
    if updated == original:
        return
    env_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, raw_temp_path = tempfile.mkstemp(
        prefix=f".{env_file.name}.",
        dir=env_file.parent,
        text=True,
    )
    temp_path = Path(raw_temp_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        mode = (env_file.stat().st_mode & 0o777) if env_file.exists() else 0o600
        os.chmod(temp_path, mode)
        os.replace(temp_path, env_file)
    finally:
        temp_path.unlink(missing_ok=True)


def _manifest_env_path(manifest: dict[str, Any]) -> Path:
    environment = manifest.get("environment")
    if not isinstance(environment, dict) or not isinstance(
        environment.get("source_path"), str
    ):
        raise RolloutError("release manifest has no environment source path")
    return Path(environment["source_path"]).resolve()


def _validate_config_state(
    *,
    manifest: dict[str, Any],
    release_root: Path,
    env_file: Path,
    allow_config_drift: bool,
) -> None:
    if allow_config_drift:
        return
    environment = manifest["environment"]
    snapshot_name = environment.get("snapshot")
    if snapshot_name:
        snapshot_path = (release_root / str(snapshot_name)).resolve()
        baseline = snapshot_path.read_text(encoding="utf-8")
    else:
        baseline = ""
    current = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    allowed_states = {baseline}
    revision, timestamp = _manifest_runtime_identity(manifest)
    for version in sorted(VALID_VERSIONS):
        allowed_states.add(_env_text_with_version(baseline, version))
        allowed_states.add(
            _env_text_for_release(
                baseline,
                target=version,
                revision=revision,
                timestamp=timestamp,
            )
        )
    if current not in allowed_states:
        raise RolloutError(
            "environment file drifted since prepare; refusing to overwrite unrelated changes"
        )


def activate_release(
    *,
    manifest_path: Path,
    target: int,
    apply: bool,
    env_file: Path | None = None,
    allow_config_drift: bool = False,
) -> dict[str, Any]:
    if target not in VALID_VERSIONS:
        raise RolloutError("research version must be 1 or 2")
    manifest, release_root = _load_manifest(manifest_path)
    expected_env_file = _manifest_env_path(manifest)
    selected_env_file = (env_file or expected_env_file).resolve()
    if selected_env_file != expected_env_file:
        raise RolloutError(
            "specified environment file does not match the prepared release manifest"
        )
    _validate_config_state(
        manifest=manifest,
        release_root=release_root,
        env_file=selected_env_file,
        allow_config_drift=allow_config_drift,
    )
    revision, timestamp = _manifest_runtime_identity(manifest)
    result = {
        "command": "activate",
        "apply": apply,
        "release_id": manifest["release_id"],
        "target_research_version": target,
        "env_file": str(selected_env_file),
        "restart_performed": False,
        "runtime_identity": {
            "revision": revision,
            "timestamp": timestamp,
            "pinned_on_apply": True,
        },
        "note": "A process restart or reload remains a separate operator action.",
    }
    if apply:
        _atomic_env_release_write(
            selected_env_file,
            target=target,
            revision=revision,
            timestamp=timestamp,
        )
    return result


def _assert_safe_frontend_path(frontend_dist: Path, project_root: Path) -> None:
    resolved = frontend_dist.resolve()
    forbidden = {Path("/"), Path.home().resolve(), project_root.resolve()}
    if resolved in forbidden or resolved.name != "dist":
        raise RolloutError(f"unsafe frontend rollback target: {frontend_dist}")
    if frontend_dist.is_symlink():
        raise RolloutError(f"frontend rollback target cannot be a symlink: {frontend_dist}")


def _restore_frontend_snapshot(
    *,
    snapshot: Path,
    destination: Path,
    project_root: Path,
) -> None:
    _assert_safe_frontend_path(destination, project_root)
    if not snapshot.is_dir() or snapshot.is_symlink():
        raise RolloutError("prepared frontend snapshot is missing or unsafe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".agentic-v2-frontend.", dir=destination.parent)
    )
    previous = destination.parent / f".{destination.name}.pre-rollback"
    if previous.exists():
        shutil.rmtree(staging, ignore_errors=True)
        raise RolloutError(f"stale rollback directory must be removed manually: {previous}")
    try:
        shutil.copytree(snapshot, staging / "dist")
        if _tree_digest(staging / "dist") != _tree_digest(snapshot):
            raise RolloutError("staged frontend snapshot checksum mismatch")
        if destination.exists():
            os.replace(destination, previous)
        try:
            os.replace(staging / "dist", destination)
        except Exception:
            if previous.exists() and not destination.exists():
                os.replace(previous, destination)
            raise
        if previous.exists():
            shutil.rmtree(previous)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def install_release(
    *,
    manifest_path: Path,
    apply: bool,
    service_stopped: bool,
    env_file: Path | None = None,
    allow_config_drift: bool = False,
) -> dict[str, Any]:
    manifest, release_root = _load_manifest(manifest_path)
    project_root = Path(str(manifest.get("project_root", ""))).resolve()
    candidate = manifest.get("candidate")
    code = candidate.get("code") if isinstance(candidate, dict) else None
    frontend = candidate.get("frontend") if isinstance(candidate, dict) else None
    if not isinstance(code, dict) or not isinstance(frontend, dict):
        raise RolloutError("release manifest has no complete candidate package")
    revision = code.get("git_revision")
    git_tree = code.get("git_tree")
    if _dirty_paths(project_root):
        raise RolloutError("candidate installation requires a clean Git worktree")
    if _git_revision(project_root) != revision or _git_tree(project_root) != git_tree:
        raise RolloutError(
            "checked-out backend does not match the prepared candidate"
        )

    expected_env_file = _manifest_env_path(manifest)
    selected_env_file = (env_file or expected_env_file).resolve()
    if selected_env_file != expected_env_file:
        raise RolloutError(
            "specified environment file does not match the prepared release manifest"
        )
    _validate_config_state(
        manifest=manifest,
        release_root=release_root,
        env_file=selected_env_file,
        allow_config_drift=allow_config_drift,
    )

    deployed_frontend = manifest.get("frontend")
    if not isinstance(deployed_frontend, dict):
        raise RolloutError("release manifest has no deployed frontend record")
    destination = Path(str(deployed_frontend.get("source_path", ""))).resolve()
    snapshot_name = frontend.get("snapshot")
    if not isinstance(snapshot_name, str) or not snapshot_name:
        raise RolloutError("release manifest has no candidate frontend snapshot")
    snapshot = (release_root / snapshot_name).resolve()
    try:
        snapshot.relative_to(release_root)
    except ValueError as exc:
        raise RolloutError(
            "candidate frontend snapshot escapes the release directory"
        ) from exc
    if not snapshot.is_dir() or snapshot.is_symlink():
        raise RolloutError("candidate frontend snapshot is missing or unsafe")
    _assert_safe_frontend_path(destination, project_root)
    if _tree_digest(snapshot) != frontend.get("tree_sha256"):
        raise RolloutError("candidate frontend tree fingerprint mismatch")

    pids, pid_source = _detect_pids(explicit_pid=None, pid_file=None)
    result = {
        "command": "install",
        "apply": apply,
        "release_id": manifest["release_id"],
        "candidate_revision": revision,
        "candidate_frontend_tree_sha256": frontend["tree_sha256"],
        "frontend_path": str(destination),
        "env_file": str(selected_env_file),
        "default_research_version": 1,
        "runtime_pids": pids,
        "pid_source": pid_source,
        "service_stop_acknowledged": service_stopped,
        "restart_performed": False,
        "note": (
            "Installation never stops or starts the service. An approved operator "
            "must stop it before --apply and start it afterward."
        ),
    }
    if not apply:
        return result
    if not service_stopped:
        raise RolloutError(
            "install --apply requires the explicit --service-stopped acknowledgement"
        )
    if pids:
        raise RolloutError(
            f"install refuses while Morning Dispatch PID(s) are running: {pids}"
        )

    identity_revision, identity_timestamp = _manifest_runtime_identity(manifest)
    _atomic_env_release_write(
        selected_env_file,
        target=1,
        revision=identity_revision,
        timestamp=identity_timestamp,
    )
    _restore_frontend_snapshot(
        snapshot=snapshot,
        destination=destination,
        project_root=project_root,
    )
    return {**result, "apply": True}


def rollback_release(
    *,
    manifest_path: Path,
    to_v1: bool,
    restore_frontend: bool,
    apply: bool,
    env_file: Path | None = None,
    allow_config_drift: bool = False,
    backend_revision: str | None = None,
) -> dict[str, Any]:
    if not to_v1:
        raise RolloutError("rollback requires the explicit --to-v1 acknowledgement")
    manifest, release_root = _load_manifest(manifest_path)
    expected_env_file = _manifest_env_path(manifest)
    selected_env_file = (env_file or expected_env_file).resolve()
    if selected_env_file != expected_env_file:
        raise RolloutError(
            "specified environment file does not match the prepared release manifest"
        )
    _validate_config_state(
        manifest=manifest,
        release_root=release_root,
        env_file=selected_env_file,
        allow_config_drift=allow_config_drift,
    )

    frontend = manifest.get("frontend")
    if not isinstance(frontend, dict):
        raise RolloutError("release manifest has no frontend record")
    frontend_path = Path(str(frontend.get("source_path", ""))).resolve()
    snapshot_name = frontend.get("snapshot")
    if restore_frontend and not snapshot_name:
        raise RolloutError("release has no prepared frontend snapshot to restore")
    project_root = Path(str(manifest.get("project_root", ""))).resolve()
    identity_revision, identity_timestamp = _manifest_runtime_identity(manifest)
    if backend_revision is not None:
        if re.fullmatch(r"[0-9a-f]{40}", backend_revision) is None:
            raise RolloutError("backend rollback revision must be a full Git SHA")
        commit_check = subprocess.run(
            ["git", "cat-file", "-e", f"{backend_revision}^{{commit}}"],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        if commit_check.returncode != 0:
            raise RolloutError("backend rollback revision is not available locally")
        identity_revision = backend_revision
        identity_timestamp = _utc_now()
    if restore_frontend:
        _assert_safe_frontend_path(frontend_path, project_root)

    result = {
        "command": "rollback",
        "apply": apply,
        "release_id": manifest["release_id"],
        "target_research_version": 1,
        "env_file": str(selected_env_file),
        "frontend_restore_requested": restore_frontend,
        "frontend_path": str(frontend_path) if restore_frontend else None,
        "database_restore_performed": False,
        "restart_performed": False,
        "runtime_identity": {
            "revision": identity_revision,
            "timestamp": identity_timestamp,
            "pinned_on_apply": True,
        },
        "note": "V2 database records and the prepared SQLite backup are preserved.",
    }
    if not apply:
        return result

    if restore_frontend:
        _restore_frontend_snapshot(
            snapshot=release_root / str(snapshot_name),
            destination=frontend_path,
            project_root=project_root,
        )
    _atomic_env_release_write(
        selected_env_file,
        target=1,
        revision=identity_revision,
        timestamp=identity_timestamp,
    )
    return result


def _json_print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _default_paths(project_root: Path) -> dict[str, Path]:
    return {
        "database": project_root / "runtime/data/db/morning_dispatch.sqlite3",
        "env_file": project_root / "runtime/local.env",
        "frontend_dist": project_root / "frontend/dist",
        "evidence_dir": project_root / "runtime/release_evidence",
        "release_root": project_root / "runtime/releases",
    }


def _add_common_prepare_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--database", type=Path, help="SQLite database path")
    parser.add_argument("--env-file", type=Path, help="runtime environment file")
    parser.add_argument("--frontend-dist", type=Path, help="deployed frontend dist")
    parser.add_argument(
        "--candidate-frontend",
        required=True,
        type=Path,
        help="isolated, already-built V2 frontend distribution to package",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        help="directory containing current offline, inference, and live-source reports",
    )
    parser.add_argument("--release-root", type=Path, help="release snapshot directory")
    parser.add_argument("--pid", type=int, help="runtime PID to record")
    parser.add_argument("--pid-file", type=Path, help="file containing runtime PID")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and safely stage Agentic V2 without restarting the app.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Mutation policy:\n"
            "  prepare, install, activate, and rollback are dry-runs without --apply.\n"
            "  no command restarts the application.\n"
            "  rollback never restores the database automatically."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Git checkout root",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    report_parser = subparsers.add_parser("report", help="read-only rollout audit")
    report_parser.add_argument("--database", type=Path, help="SQLite database path")
    report_parser.add_argument("--env-file", type=Path, help="runtime environment file")
    report_parser.add_argument("--pid", type=int, help="runtime PID to record")
    report_parser.add_argument("--pid-file", type=Path, help="file containing runtime PID")

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="validate and snapshot a clean release; dry-run by default",
    )
    _add_common_prepare_paths(prepare_parser)
    prepare_parser.add_argument("--release-id", required=True)
    prepare_parser.add_argument(
        "--apply",
        action="store_true",
        help="create the prepared release snapshot",
    )

    install_parser = subparsers.add_parser(
        "install",
        help="atomically publish the prepared candidate; dry-run by default",
    )
    install_parser.add_argument("--manifest", required=True, type=Path)
    install_parser.add_argument(
        "--service-stopped",
        action="store_true",
        help="required acknowledgement that the approved service stop completed",
    )
    install_parser.add_argument("--env-file", type=Path)
    install_parser.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="explicitly permit unrelated env-file changes since prepare",
    )
    install_parser.add_argument("--apply", action="store_true")

    activate_parser = subparsers.add_parser(
        "activate",
        help="set the configured version; dry-run by default and never restart",
    )
    activate_parser.add_argument("--manifest", required=True, type=Path)
    activate_parser.add_argument("--target", required=True, type=int, choices=(1, 2))
    activate_parser.add_argument("--env-file", type=Path)
    activate_parser.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="explicitly permit unrelated env-file changes since prepare",
    )
    activate_parser.add_argument("--apply", action="store_true")

    rollback_parser = subparsers.add_parser(
        "rollback",
        help="return config to V1; dry-run by default and never restore the DB",
    )
    rollback_parser.add_argument("--manifest", required=True, type=Path)
    rollback_parser.add_argument(
        "--to-v1",
        action="store_true",
        help="required acknowledgement of the rollback target",
    )
    rollback_parser.add_argument(
        "--restore-frontend",
        action="store_true",
        help="explicitly replace frontend/dist with its prepared snapshot",
    )
    rollback_parser.add_argument("--env-file", type=Path)
    rollback_parser.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="explicitly permit unrelated env-file changes since prepare",
    )
    rollback_parser.add_argument(
        "--backend-revision",
        help=(
            "full known-good Git SHA to pin when the backend checkout is also "
            "being rolled back"
        ),
    )
    rollback_parser.add_argument("--apply", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    defaults = _default_paths(project_root)
    try:
        if args.command == "report":
            result = build_report(
                project_root=project_root,
                database_path=args.database or defaults["database"],
                env_file=args.env_file or defaults["env_file"],
                explicit_pid=args.pid,
                pid_file=args.pid_file,
            )
        elif args.command == "prepare":
            result = prepare_release(
                project_root=project_root,
                database_path=args.database or defaults["database"],
                env_file=args.env_file or defaults["env_file"],
                frontend_dist=args.frontend_dist or defaults["frontend_dist"],
                candidate_frontend=args.candidate_frontend,
                evidence_dir=args.evidence_dir or defaults["evidence_dir"],
                release_root=args.release_root or defaults["release_root"],
                release_id=args.release_id,
                apply=args.apply,
                explicit_pid=args.pid,
                pid_file=args.pid_file,
            )
        elif args.command == "install":
            result = install_release(
                manifest_path=args.manifest,
                apply=args.apply,
                service_stopped=args.service_stopped,
                env_file=args.env_file,
                allow_config_drift=args.allow_config_drift,
            )
        elif args.command == "activate":
            result = activate_release(
                manifest_path=args.manifest,
                target=args.target,
                apply=args.apply,
                env_file=args.env_file,
                allow_config_drift=args.allow_config_drift,
            )
        else:
            result = rollback_release(
                manifest_path=args.manifest,
                to_v1=args.to_v1,
                restore_frontend=args.restore_frontend,
                apply=args.apply,
                env_file=args.env_file,
                allow_config_drift=args.allow_config_drift,
                backend_revision=args.backend_revision,
            )
    except RolloutError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _json_print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
