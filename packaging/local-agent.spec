# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec that builds a one-file LocalLLMAgent.exe."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

SPECDIR = Path(SPECPATH).resolve()
ROOT = SPECDIR.parent

datas = [
    (str(ROOT / "src" / "local_agent" / "web" / "static"), "local_agent/web/static"),
    (str(ROOT / "src" / "local_agent" / "prompts"), "local_agent/prompts"),
    (str(ROOT / "examples" / "sample_workspace"), "examples/sample_workspace"),
    (str(ROOT / "evals" / "dataset.jsonl"), "evals"),
]
binaries: list = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "fastapi",
    "starlette",
    "mcp",
    "webview",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
    "clr",
    "pythonnet",
    "anyio",
    "httpx",
    "openai",
    "pydantic",
    "PIL",
    "PIL.Image",
    "local_agent",
    "local_agent.reels",
    "local_agent.cli",
    "local_agent.desktop",
    "local_agent.web.app",
    "local_agent.mcp_server",
    "local_agent.mcp_server.server",
    "local_agent.mcp_server.__main__",
]
hiddenimports += collect_submodules("local_agent")
hiddenimports += collect_submodules("uvicorn")
hiddenimports += collect_submodules("webview")

for package in ("fastapi", "starlette", "mcp", "webview", "anyio", "httpx", "openai", "pydantic", "pythonnet", "PIL"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    except Exception:
        hiddenimports += collect_submodules(package)
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

a = Analysis(
    [str(SPECDIR / "desktop_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="LocalLLMAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
