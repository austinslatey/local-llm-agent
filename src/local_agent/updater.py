"""Check GitHub Releases and stage a Windows self-update for the packaged .exe."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from local_agent import __version__
from local_agent.config import is_frozen

GITHUB_REPO = "austinslatey/local-llm-agent"
EXE_ASSET_NAME = "LocalLLMAgent.exe"
CHECKSUM_ASSET_NAME = "LocalLLMAgent-SHA256.txt"
GITHUB_API_LATEST = "https://api.github.com/repos/{repo}/releases/latest"
CHECK_TIMEOUT_SECONDS = 8.0
DOWNLOAD_TIMEOUT_SECONDS = 120.0
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
_PYINSTALLER_ENV_VARS = (
    "_MEIPASS2",
    "_PYI_APPLICATION_HOME_DIR",
    "_PYI_ARCHIVE_FILE",
    "_PYI_PARENT_PROCESS_LEVEL",
    "_PYI_SPLASH_IPC",
    "PYTHONHOME",
    "PYTHONPATH",
    "TCL_LIBRARY",
    "TK_LIBRARY",
)


@dataclass
class UpdateCheckResult:
    current_version: str
    latest_version: str | None = None
    update_available: bool = False
    release_url: str | None = None
    release_notes: str | None = None
    download_url: str | None = None
    checksum_url: str | None = None
    can_self_update: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_release_version(tag: str) -> str:
    """Return a release tag or package version without a leading ``v``."""
    text = (tag or "").strip()
    if text.lower().startswith("v"):
        text = text[1:]
    return text


def parse_version(tag: str) -> tuple[int, ...]:
    """Parse ``v0.1.2`` or ``0.1.2`` into a comparable integer tuple."""
    text = normalize_release_version(tag)
    parts: list[int] = []
    for raw in text.split("."):
        digits = ""
        for char in raw:
            if char.isdigit():
                digits += char
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else (0,)


def versions_equal(left: str, right: str) -> bool:
    """Return True when two dotted versions or tags name the same release."""
    left_parts = parse_version(left)
    right_parts = parse_version(right)
    width = max(len(left_parts), len(right_parts))
    left_parts += (0,) * (width - len(left_parts))
    right_parts += (0,) * (width - len(right_parts))
    return left_parts == right_parts


def release_tag_matches_package_version(tag: str, package_version: str) -> bool:
    """Return True when a GitHub tag such as ``v0.1.12`` matches ``0.1.12``."""
    normalized_tag = normalize_release_version(tag)
    normalized_package = normalize_release_version(package_version)
    return bool(normalized_tag) and bool(normalized_package) and versions_equal(
        normalized_tag, normalized_package
    )


def is_newer_version(latest: str, current: str) -> bool:
    """Return True when ``latest`` is a higher dotted version than ``current``."""
    left = parse_version(latest)
    right = parse_version(current)
    width = max(len(left), len(right))
    left += (0,) * (width - len(left))
    right += (0,) * (width - len(right))
    return left > right


def can_self_update() -> bool:
    """Self-update is only supported for the frozen Windows desktop build."""
    return is_frozen() and sys.platform == "win32"


def _user_agent(version: str) -> str:
    return f"LocalLLMAgent/{version}"


def _http_client(version: str, timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={
            "User-Agent": _user_agent(version),
            "Accept": "application/vnd.github+json",
        },
    )


def _asset_url(assets: list[Any], name: str) -> str | None:
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        if str(asset.get("name") or "") == name:
            url = asset.get("browser_download_url") or asset.get("url")
            return str(url) if url else None
    return None


def parse_release_payload(
    payload: dict[str, Any],
    *,
    current_version: str,
) -> UpdateCheckResult:
    """Turn a GitHub ``/releases/latest`` payload into an update check result."""
    latest_tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
    latest_version = normalize_release_version(latest_tag)
    assets = payload.get("assets") if isinstance(payload.get("assets"), list) else []
    download_url = _asset_url(assets, EXE_ASSET_NAME)
    checksum_url = _asset_url(assets, CHECKSUM_ASSET_NAME)
    update_available = bool(latest_tag) and is_newer_version(latest_tag, current_version)
    return UpdateCheckResult(
        current_version=current_version,
        latest_version=latest_version or None,
        update_available=update_available,
        release_url=str(payload.get("html_url") or "") or None,
        release_notes=str(payload.get("body") or "") or None,
        download_url=download_url,
        checksum_url=checksum_url,
        can_self_update=can_self_update(),
        error=None,
    )


def check_for_update(
    current_version: str | None = None,
    repo: str = GITHUB_REPO,
) -> UpdateCheckResult:
    """Query GitHub Releases for a newer Windows build. Never raises if offline."""
    version = (current_version or __version__).strip() or __version__
    result = UpdateCheckResult(
        current_version=version,
        can_self_update=can_self_update(),
    )
    url = GITHUB_API_LATEST.format(repo=repo)
    try:
        with _http_client(version, CHECK_TIMEOUT_SECONDS) as client:
            response = client.get(
                url,
                headers={
                    "User-Agent": _user_agent(version),
                    "Accept": "application/vnd.github+json",
                },
            )
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            result.error = "GitHub Releases returned an unexpected payload."
            return result
        parsed = parse_release_payload(payload, current_version=version)
        parsed.can_self_update = can_self_update()
        return parsed
    except Exception as exc:  # noqa: BLE001 - update checks must stay non-fatal
        result.error = str(exc)
        return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum_text(text: str) -> str:
    """Return the first SHA-256 hex digest from a checksum file."""
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0].strip().lower()
        if len(token) == 64 and all(char in "0123456789abcdef" for char in token):
            return token
    raise ValueError("Checksum file did not contain a SHA-256 digest.")


def _staging_path(target_exe: Path) -> Path:
    parent = target_exe.parent
    candidate = parent / f"{target_exe.name}.update"
    try:
        parent.mkdir(parents=True, exist_ok=True)
        probe = parent / f".{target_exe.name}.write-test"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        return Path(tempfile.gettempdir()) / f"{target_exe.name}.update"


def download_and_stage_update(
    download_url: str,
    checksum_url: str | None = None,
    target_exe: Path | None = None,
) -> Path:
    """Download a new .exe beside the running binary and verify SHA-256 when given."""
    target = Path(target_exe) if target_exe is not None else Path(sys.executable)
    staged = _staging_path(target)
    if staged.exists():
        staged.unlink()

    version = __version__
    try:
        with _http_client(version, DOWNLOAD_TIMEOUT_SECONDS) as client:
            with client.stream("GET", download_url) as response:
                response.raise_for_status()
                with staged.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        if chunk:
                            handle.write(chunk)
            if checksum_url:
                checksum_response = client.get(checksum_url)
                checksum_response.raise_for_status()
                expected = parse_checksum_text(checksum_response.text)
                actual = sha256_file(staged)
                if actual != expected:
                    staged.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for downloaded update: expected {expected}, got {actual}."
                    )
            _reject_identical_update(staged, target)
    except Exception:
        if staged.exists():
            staged.unlink(missing_ok=True)
        raise
    return staged


def _reject_identical_update(staged: Path, target: Path) -> None:
    """Refuse a staged file that is byte-identical to the running executable.

    A GitHub tag can be newer than the version baked into the published
    ``.exe``. Installing that asset would restart the same build and leave
    the reported version unchanged.
    """
    if not target.is_file() or not staged.is_file():
        return
    if sha256_file(staged) == sha256_file(target):
        raise ValueError(
            "Downloaded update is identical to the running executable. "
            "The GitHub Release asset does not contain a newer build."
        )


def _is_pyinstaller_env_var(key: str, *, case_insensitive: bool) -> bool:
    comparable = key.upper() if case_insensitive else key
    blocked = {name.upper() if case_insensitive else name for name in _PYINSTALLER_ENV_VARS}
    return comparable in blocked or comparable.startswith("_PYI_")


def _path_entry_matches_meipass(entry: str, meipass: str) -> bool:
    left = os.path.normcase(os.path.normpath(entry.strip().strip('"')))
    right = os.path.normcase(os.path.normpath(meipass.strip().strip('"')))
    return bool(left) and left == right


def clean_relaunch_env(
    base_env: dict[str, str] | None = None,
    meipass: str | None = None,
) -> dict[str, str]:
    """Return an environment safe for relaunching a PyInstaller onefile .exe.

    A frozen parent process inherits ``_MEIPASS2`` / ``_PYI_*`` and a ``PATH``
    entry pointing at ``Temp\\_MEI...``. After that process exits, the bootloader
    deletes the unpack folder. A child that still sees those variables tries to
    load ``python312.dll`` from the deleted directory.
    """
    env = dict(base_env if base_env is not None else os.environ)
    case_insensitive = os.name == "nt" or sys.platform == "win32"
    for key in list(env):
        if _is_pyinstaller_env_var(key, case_insensitive=case_insensitive):
            env.pop(key, None)

    bundle_dir = meipass if meipass is not None else getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        bundle_text = str(bundle_dir)
        for key in list(env):
            if key.upper() != "PATH":
                continue
            kept = [
                part
                for part in env[key].split(os.pathsep)
                if part and not _path_entry_matches_meipass(part, bundle_text)
            ]
            env[key] = os.pathsep.join(kept)

    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def render_windows_updater_script(
    staged_exe: Path,
    current_exe: Path,
    pid: int,
) -> str:
    """Return a .cmd script that waits for PID exit, replaces the exe, and relaunches.

    The wait must not pipe into ``find``/``findstr`` without a filename. Those
    tools read stdin when no file is given, and a detached or redirected helper
    can leave ``find.exe`` blocked forever on a console titled ``find "<pid>"``.
    ``tasklist`` output is written to a temp file and searched by filename.
    """
    staged = str(staged_exe)
    current = str(current_exe)
    return "\r\n".join(
        [
            "@echo off",
            "setlocal EnableExtensions",
            f'set "PID={int(pid)}"',
            f'set "CURRENT={current}"',
            f'set "STAGED={staged}"',
            'set "PIDFILE=%TEMP%\\local-llm-agent-wait-%PID%.txt"',
            "set /a TRIES=0",
            ":waitloop",
            'tasklist /FI "PID eq %PID%" /FO CSV /NH > "%PIDFILE%" 2>nul',
            '"%SystemRoot%\\System32\\findstr.exe" /L /C:"\\"%PID%\\"" "%PIDFILE%" >nul',
            "if errorlevel 1 goto replace",
            "set /a TRIES+=1",
            "if %TRIES% GEQ 30 goto replace",
            "ping -n 2 127.0.0.1 >nul",
            "goto waitloop",
            ":replace",
            'if exist "%PIDFILE%" del "%PIDFILE%" >nul 2>nul',
            "set /a RTRIES=0",
            ":retry",
            'move /Y "%STAGED%" "%CURRENT%" >nul',
            "if not errorlevel 1 goto launch",
            "set /a RTRIES+=1",
            "if %RTRIES% GEQ 15 goto launch",
            "ping -n 2 127.0.0.1 >nul",
            "goto retry",
            ":launch",
            'set "_MEIPASS2="',
            'set "_PYI_APPLICATION_HOME_DIR="',
            'set "_PYI_ARCHIVE_FILE="',
            'set "_PYI_PARENT_PROCESS_LEVEL="',
            'set "_PYI_SPLASH_IPC="',
            'set "PYTHONHOME="',
            'set "PYTHONPATH="',
            'set "PYINSTALLER_RESET_ENVIRONMENT=1"',
            'start "" "%CURRENT%"',
            'del "%~f0"',
            "",
        ]
    )


def write_windows_updater_script(
    staged_exe: Path,
    current_exe: Path,
    pid: int,
    script_path: Path | None = None,
) -> Path:
    """Write the updater .cmd next to the current executable."""
    destination = script_path or (current_exe.parent / f"local-llm-agent-update-{int(pid)}.cmd")
    destination.write_text(
        render_windows_updater_script(staged_exe, current_exe, pid),
        encoding="utf-8",
        newline="",
    )
    return destination


def launch_windows_updater(staged_exe: Path, current_exe: Path, pid: int) -> Path:
    """Write and spawn the Windows updater script, then return the script path."""
    script_path = write_windows_updater_script(staged_exe, current_exe, pid)
    if sys.platform == "win32":
        # CREATE_NO_WINDOW is ignored when combined with DETACHED_PROCESS.
        # A detached cmd has no console, so find.exe/tasklist allocate a visible
        # window and find.exe can block on that console's stdin.
        creationflags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        subprocess.Popen(  # noqa: S603 - launches our own generated updater script
            ["cmd.exe", "/c", str(script_path)],
            cwd=str(current_exe.parent),
            env=clean_relaunch_env(),
            creationflags=creationflags,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return script_path


def schedule_process_exit(delay_seconds: float = 0.8) -> None:
    """Exit after a short delay so the HTTP response can reach the browser first."""
    import threading

    def _exit() -> None:
        os._exit(0)

    timer = threading.Timer(delay_seconds, _exit)
    timer.daemon = True
    timer.start()
