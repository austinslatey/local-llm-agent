"""Shared fixtures for agent, workspace, and MCP tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from local_agent.config import repo_root


@pytest.fixture
def sample_workspace(tmp_path: Path) -> Path:
    source = repo_root() / "examples" / "sample_workspace"
    destination = tmp_path / "workspace"
    shutil.copytree(source, destination)
    return destination
