"""PyInstaller entrypoint for LocalLLMAgent.exe."""

from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path


def _ensure_stdio(*, log_name: str | None = None) -> None:
    """Windowed PyInstaller builds set stdio to None; keep GUI startup from crashing."""
    log_file = None
    if log_name and (sys.stdout is None or sys.stderr is None):
        log_file = open(Path.cwd() / log_name, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stdin is None:
        sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = log_file or open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = log_file or open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115


def main() -> None:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] in {"--mcp-server", "mcp-server"}:
        from local_agent.mcp_server.server import main as run_mcp_server

        run_mcp_server()
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"--version", "-V", "version"}:
        _ensure_stdio()
        from local_agent import __version__

        # Windowed builds have no console, so always write a file CI can read.
        Path("LocalLLMAgent-version.txt").write_text(f"{__version__}\n", encoding="utf-8")
        print(__version__)
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] in {"--smoke-test", "smoke-test"}:
        _ensure_stdio(log_name="LocalLLMAgent-smoke-test.log")
        from local_agent.desktop import run_smoke_test

        raise SystemExit(run_smoke_test())
    _ensure_stdio()
    from local_agent.desktop import launch_desktop

    launch_desktop()


if __name__ == "__main__":
    main()
