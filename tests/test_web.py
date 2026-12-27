"""Web UI API, mock runs, and workspace sandbox tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_agent.config import load_settings
from local_agent.web.app import create_app


@pytest.fixture
def client(sample_workspace: Path, tmp_path: Path) -> TestClient:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_health_returns_ok_without_side_effects(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_status_reports_provider_workspace_and_tools(client: TestClient, sample_workspace: Path) -> None:
    response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["provider"]
    assert payload["workspace"] == str(sample_workspace.resolve())
    assert "models" in payload
    tool_names = {tool["name"] for tool in payload["tools"]}
    assert "list_tasks" in tool_names
    assert "triage_inbox" in tool_names
    assert "email_status" in tool_names
    assert "list_email" in tool_names
    assert payload["email"]["configured"] is False
    assert payload["email"]["source"] == "mailbox"


def test_status_lists_builtin_tools_without_spawning_mcp(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("GET /api/status must not spawn an MCP subprocess")

    monkeypatch.setattr("local_agent.web.app.MCPClientManager", boom)
    response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    tool_names = {tool["name"] for tool in payload["tools"]}
    assert "list_tasks" in tool_names
    assert payload["tools_error"] is None


def test_workspace_lists_files_and_tasks(client: TestClient) -> None:
    response = client.get("/api/workspace")
    assert response.status_code == 200
    payload = response.json()
    paths = {item["path"] for item in payload["files"]}
    assert "notes/project-atlas.md" in paths
    assert "inbox/2026-12-23-customer-bug.md" in paths
    assert payload["tasks"]
    assert any(task["id"] == "t1" for task in payload["tasks"])

    file_response = client.get("/api/workspace/file", params={"path": "notes/project-atlas.md"})
    assert file_response.status_code == 200
    assert "API freeze" in file_response.json()["content"]


@pytest.mark.parametrize(
    "bad_path",
    ["../README.md", "..\\secrets.txt", "/etc/passwd", "notes/../../outside.md"],
)
def test_workspace_file_rejects_path_traversal(client: TestClient, bad_path: str) -> None:
    response = client.get("/api/workspace/file", params={"path": bad_path})
    assert response.status_code == 400
    assert "sandbox" in response.json()["detail"].lower() or "outside" in response.json()["detail"].lower()


def test_run_mock_mode_returns_tool_trace(client: TestClient) -> None:
    response = client.post(
        "/api/run",
        json={"prompt": "List the current open tasks.", "mock": True},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["mock"] is True
    assert payload["trace_id"]
    assert any(event["name"] == "list_tasks" for event in payload["tool_events"])
    assert "vendor" in payload["output"].lower() or "task" in payload["output"].lower()
    assert payload["output"].strip()
    assert payload["history"]
    assert payload["history"][0]["role"] == "user"

    traces = client.get("/api/traces")
    assert traces.status_code == 200
    ids = [row["id"] for row in traces.json()["traces"]]
    assert payload["trace_id"] in ids

    follow = client.post(
        "/api/run",
        json={
            "prompt": "Connect to my email and read anything important for me to do",
            "mock": True,
            "history": payload["history"],
        },
    )
    assert follow.status_code == 200
    follow_payload = follow.json()
    assert follow_payload["status"] == "completed"
    assert "nothing further to add" not in follow_payload["output"].lower()
    assert "not configured" in follow_payload["output"].lower()
    assert "vendor-renewal" not in follow_payload["output"].lower()
    assert "Vendor renewal ping" not in follow_payload["output"]
    assert {event["name"] for event in follow_payload["tool_events"]} == {"email_status"}

    detail = client.get(f"/api/traces/{payload['trace_id']}")
    assert detail.status_code == 200
    types = {event["type"] for event in detail.json()["events"]}
    assert "start" in types
    assert "tool" in types
    assert "final" in types


def test_run_accepts_multi_turn_history(client: TestClient) -> None:
    first = client.post(
        "/api/run",
        json={"prompt": "List the current open tasks.", "mock": True, "history": []},
    )
    assert first.status_code == 200
    history = first.json()["history"]
    follow = client.post(
        "/api/run",
        json={
            "prompt": "Which of those tasks is high priority?",
            "mock": True,
            "history": history,
        },
    )
    assert follow.status_code == 200
    payload = follow.json()
    assert payload["status"] == "completed"
    assert payload["output"].strip()
    roles = [turn["role"] for turn in payload["history"]]
    assert roles.count("user") >= 2
    assert "assistant" in roles


def test_workspace_tasks_can_be_added_and_completed(client: TestClient) -> None:
    created = client.post(
        "/api/workspace/tasks",
        json={"title": "Record the UI demo", "priority": "high", "tags": ["demo"]},
    )
    assert created.status_code == 200
    task_id = created.json()["task"]["id"]
    done = client.post(f"/api/workspace/tasks/{task_id}/complete")
    assert done.status_code == 200
    assert done.json()["task"]["status"] == "done"


def test_eval_run_mock_mode_writes_report(client: TestClient) -> None:
    response = client.post("/api/evals/run", json={"mock": True, "limit": 2})
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["passed"] == 2
    assert "Eval failure analysis" in payload["report"]

    listing = client.get("/api/evals")
    assert listing.status_code == 200
    assert listing.json()["runs"]
    eval_id = payload["id"]
    detail = client.get(f"/api/evals/{eval_id}")
    assert detail.status_code == 200
    assert detail.json()["cases"]
    assert "Eval failure analysis" in detail.json()["report"]


def test_index_serves_ui(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Local LLM Agent" in response.text
    assert "Update" in response.text
    assert "New Chat" in response.text
    assert "thinking" in response.text.lower()
    assert "Mock mode" not in response.text
    assert "Sign in with Google" in response.text
    assert "CONTEXT WINDOW" in response.text
    assert "Settings" in response.text
    assert "Copy prompt" in client.get("/static/app.js").text
    assert "mock-toggle" not in client.get("/static/app.js").text
    assert client.get("/static/app.js").status_code == 200


def test_live_workspace_starts_empty(tmp_path: Path) -> None:
    workspace = tmp_path / "live-workspace"
    settings = load_settings(workspace=workspace, runs_dir=tmp_path / "runs", live=True)
    with TestClient(create_app(settings)) as client:
        payload = client.get("/api/workspace").json()
        paths = {item["path"] for item in payload["files"]}
        assert "inbox/2026-12-23-customer-bug.md" not in paths
        assert "notes/project-atlas.md" not in paths
        assert payload["tasks"] == []
        usage = client.post("/api/context/usage", json={"history": [], "context_window": 8192})
        assert usage.status_code == 200
        assert usage.json()["context_usage"]["window"] == 8192
