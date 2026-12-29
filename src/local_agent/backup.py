"""Backup and restore the agent data directory."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from local_agent.datadir import backups_dir, ensure_data_layout
from local_agent.identity import load_identity
from local_agent.tracing import timestamp_slug, utc_now

BACKUP_FORMAT = "local-agent-backup"
BACKUP_VERSION = 1
INCLUDE_PATHS = (
    "identity.json",
    "agent.db",
    "skills",
    "sessions",
    "scheduler",
    "subagents",
)
OPTIONAL_PATHS = ("workspace", "runs")
EXCLUDE_NAMES = {".env", ".env.local"}


def create_backup(
    data_dir: Path,
    destination: Path | None = None,
    *,
    include_workspace: bool = False,
) -> dict[str, Any]:
    root = ensure_data_layout(data_dir)
    identity = load_identity(root)
    stamp = timestamp_slug()
    target = Path(destination) if destination else backups_dir(root) / f"local-agent-backup-{stamp}.zip"
    if target.is_dir() or str(target).endswith(("/", "\\")):
        target = Path(target) / f"local-agent-backup-{stamp}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)

    includes = ["identity", "memory", "skills", "sessions", "scheduler", "subagents"]
    paths = list(INCLUDE_PATHS)
    if include_workspace:
        paths.extend(OPTIONAL_PATHS)
        includes.extend(["workspace", "runs"])

    manifest = {
        "format": BACKUP_FORMAT,
        "version": BACKUP_VERSION,
        "created_at": utc_now(),
        "agent_id": identity.agent_id,
        "includes": includes,
    }
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        for relative in paths:
            source = root / relative
            if not source.exists():
                continue
            if source.is_file():
                if source.name in EXCLUDE_NAMES:
                    continue
                archive.write(source, relative)
                continue
            for file_path in source.rglob("*"):
                if not file_path.is_file():
                    continue
                if file_path.name in EXCLUDE_NAMES:
                    continue
                archive.write(file_path, str(file_path.relative_to(root)).replace("\\", "/"))
    return {
        "ok": True,
        "path": str(target.resolve()),
        "manifest": manifest,
        "bytes": target.stat().st_size,
    }


def restore_backup(archive_path: Path, target_dir: Path, *, overwrite: bool = True) -> dict[str, Any]:
    source = Path(archive_path)
    if not source.is_file():
        raise FileNotFoundError(f"Backup archive not found: {source}")
    destination = ensure_data_layout(target_dir)
    with zipfile.ZipFile(source, "r") as archive:
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except KeyError as exc:
            raise ValueError("Backup is missing manifest.json.") from exc
        if manifest.get("format") != BACKUP_FORMAT:
            raise ValueError("Archive is not a local-agent backup.")
        if int(manifest.get("version") or 0) > BACKUP_VERSION:
            raise ValueError(f"Backup version {manifest.get('version')} is newer than this app.")
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if name.endswith("/") or name == "manifest.json":
                continue
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Refusing unsafe backup path: {name}")
            out_path = destination / name
            if out_path.exists() and not overwrite:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as handle, out_path.open("wb") as dest:
                shutil.copyfileobj(handle, dest)
    identity = load_identity(destination)
    return {
        "ok": True,
        "data_dir": str(destination),
        "manifest": manifest,
        "agent_id": identity.agent_id,
    }


def inspect_backup(archive_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(archive_path, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        names = archive.namelist()
    return {"ok": True, "manifest": manifest, "files": names}
