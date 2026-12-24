"""PyInstaller entrypoint for LocalLLMAgent.exe."""

from __future__ import annotations

import multiprocessing
import os
import sys


def _ensure_stdio() -> None:
    """Windowed PyInstaller builds set stdio to None; keep GUI startup from crashing."""
    if sys.stdin is None:
        sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115


def main() -> None:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] in {"--mcp-server", "mcp-server"}:
        from local_agent.mcp_server.server import main as run_mcp_server

        run_mcp_server()
        return
    _ensure_stdio()
    from local_agent.desktop import launch_desktop

    launch_desktop()


if __name__ == "__main__":
    main()
