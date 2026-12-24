"""PyInstaller entrypoint for LocalLLMAgent.exe."""

from __future__ import annotations

import multiprocessing
import sys


def main() -> None:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] in {"--mcp-server", "mcp-server"}:
        from local_agent.mcp_server.server import main as run_mcp_server

        run_mcp_server()
        return
    from local_agent.desktop import launch_desktop

    launch_desktop()


if __name__ == "__main__":
    main()
