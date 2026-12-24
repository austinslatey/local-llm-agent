"""Workspace sandbox and path-traversal tests."""

from pathlib import Path

import pytest

from local_agent.mcp_server.fetch import FetchError, validate_public_url
from local_agent.mcp_server.workspace import (
    WorkspaceError,
    add_task,
    complete_task,
    list_files,
    read_file,
    resolve_in_workspace,
    search_notes,
    triage_inbox,
    write_note,
)


def test_resolve_allows_relative_path(sample_workspace: Path) -> None:
    path = resolve_in_workspace(sample_workspace, "notes/project-atlas.md", must_exist=True)
    assert path.name == "project-atlas.md"


@pytest.mark.parametrize(
    "bad",
    ["../README.md", "..\\secrets.txt", "/etc/passwd", "notes/../../outside.md"],
)
def test_path_traversal_is_rejected(sample_workspace: Path, bad: str) -> None:
    with pytest.raises(WorkspaceError, match="outside the workspace sandbox"):
        resolve_in_workspace(sample_workspace, bad)


def test_read_write_search_and_tasks(sample_workspace: Path) -> None:
    listing = list_files(sample_workspace, "notes", "*.md")
    assert any(item["path"].endswith("project-atlas.md") for item in listing["files"])

    content = read_file(sample_workspace, "notes/project-atlas.md")
    assert "API freeze" in content["content"]

    hits = search_notes(sample_workspace, "Ollama")
    assert hits["count"] >= 1

    write_note(sample_workspace, "notes/new.md", "# New\n")
    assert (sample_workspace / "notes/new.md").read_text(encoding="utf-8") == "# New\n"

    created = add_task(sample_workspace, "Test task", priority="low", tags=["eval"])
    assert created["task"]["id"].startswith("t")
    done = complete_task(sample_workspace, created["task"]["id"])
    assert done["task"]["status"] == "done"


def test_write_note_rejects_escape(sample_workspace: Path) -> None:
    with pytest.raises(WorkspaceError):
        write_note(sample_workspace, "../escape.md", "nope")


def test_triage_inbox_reads_markdown(sample_workspace: Path) -> None:
    payload = triage_inbox(sample_workspace)
    assert payload["count"] >= 3
    assert any("export" in item["content"].lower() for item in payload["items"])


def test_fetch_url_blocks_private_targets() -> None:
    with pytest.raises(FetchError):
        validate_public_url("file:///etc/passwd")
    with pytest.raises(FetchError):
        validate_public_url("http://127.0.0.1/")
    with pytest.raises(FetchError):
        validate_public_url("http://localhost/admin")
