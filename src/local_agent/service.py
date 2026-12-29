"""Install or remove a background gateway service for unattended jobs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SERVICE_NAME = "local-agent-gateway"


def service_status() -> dict[str, Any]:
    kind = _kind()
    installed = _installed_path(kind).is_file() if kind != "windows" else _windows_task_exists()
    return {
        "ok": True,
        "platform": kind,
        "installed": installed,
        "path": str(_installed_path(kind)) if kind != "windows" else SERVICE_NAME,
        "command": _gateway_command(),
    }


def install_service() -> dict[str, Any]:
    kind = _kind()
    command = _gateway_command()
    if kind == "linux":
        path = _installed_path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_systemd_unit(command), encoding="utf-8")
        _run(["systemctl", "--user", "daemon-reload"], check=False)
        _run(["systemctl", "--user", "enable", "--now", f"{SERVICE_NAME}.service"], check=False)
        return {"ok": True, "platform": kind, "path": str(path), "installed": True}
    if kind == "darwin":
        path = _installed_path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_launchd_plist(command), encoding="utf-8")
        _run(["launchctl", "unload", str(path)], check=False)
        loaded = _run(["launchctl", "load", str(path)], check=False)
        return {"ok": loaded.returncode == 0, "platform": kind, "path": str(path), "installed": True}
    path = SERVICE_NAME
    created = _run(
        [
            "schtasks",
            "/Create",
            "/TN",
            SERVICE_NAME,
            "/SC",
            "ONLOGON",
            "/TR",
            " ".join(command),
            "/F",
        ],
        check=False,
    )
    return {
        "ok": created.returncode == 0,
        "platform": kind,
        "path": path,
        "installed": created.returncode == 0,
        "detail": (created.stdout or created.stderr or "").strip(),
    }


def uninstall_service() -> dict[str, Any]:
    kind = _kind()
    if kind == "linux":
        _run(["systemctl", "--user", "disable", "--now", f"{SERVICE_NAME}.service"], check=False)
        path = _installed_path(kind)
        if path.is_file():
            path.unlink()
        _run(["systemctl", "--user", "daemon-reload"], check=False)
        return {"ok": True, "platform": kind, "installed": False}
    if kind == "darwin":
        path = _installed_path(kind)
        _run(["launchctl", "unload", str(path)], check=False)
        if path.is_file():
            path.unlink()
        return {"ok": True, "platform": kind, "installed": False}
    deleted = _run(["schtasks", "/Delete", "/TN", SERVICE_NAME, "/F"], check=False)
    return {"ok": deleted.returncode == 0, "platform": kind, "installed": False}


def _kind() -> str:
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _installed_path(kind: str) -> Path:
    if kind == "linux":
        return Path.home() / ".config" / "systemd" / "user" / f"{SERVICE_NAME}.service"
    if kind == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / "com.localagent.gateway.plist"
    return Path(SERVICE_NAME)


def _gateway_command() -> list[str]:
    exe = shutil.which("local-agent")
    if exe:
        return [exe, "gateway"]
    return [sys.executable, "-m", "local_agent", "gateway"]


def _systemd_unit(command: list[str]) -> str:
    joined = " ".join(command)
    return (
        "[Unit]\n"
        "Description=Local LLM Agent gateway and scheduler\n"
        "After=network.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={joined}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _launchd_plist(command: list[str]) -> str:
    args = "\n".join(f"    <string>{item}</string>" for item in command)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        "  <key>Label</key><string>com.localagent.gateway</string>\n"
        "  <key>ProgramArguments</key><array>\n"
        f"{args}\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/>\n"
        "  <key>KeepAlive</key><true/>\n"
        "</dict></plist>\n"
    )


def _windows_task_exists() -> bool:
    result = _run(["schtasks", "/Query", "/TN", SERVICE_NAME], check=False)
    return result.returncode == 0


def _run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20, check=check)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(command, 1, "", str(exc))
