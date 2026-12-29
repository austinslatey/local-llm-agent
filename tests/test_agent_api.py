"""Dashboard APIs for memory, jobs, subagents, sandbox, and backup."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from local_agent.config import load_settings
from local_agent.web.app import create_app


def test_agent_foundation_apis(sample_workspace: Path, tmp_path: Path) -> None:
    settings = load_settings(workspace=sample_workspace, runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as client:
        snapshot = client.get("/api/agent")
        assert snapshot.status_code == 200
        payload = snapshot.json()
        assert payload["ok"] is True
        assert payload["identity"]["agent_id"]
        assert payload["data_dir"]

        saved = client.post("/api/memory", json={"content": "Prefers concise briefs", "kind": "preference"})
        assert saved.status_code == 200
        memory_id = saved.json()["item"]["id"]
        found = client.get("/api/memory", params={"q": "concise"})
        assert any(item["id"] == memory_id for item in found.json()["items"])

        job = client.post("/api/jobs", json={"request": "every morning at 8 write a daily brief"})
        assert job.status_code == 200
        assert job.json()["job"]["kind"] == "daily"

        spawned = client.post("/api/subagents", json={"task": "Run a tiny script"})
        sub_id = spawned.json()["subagent"]["id"]
        ran = client.post(
            f"/api/subagents/{sub_id}/script",
            json={"filename": "job.py", "source": "print('ui-subagent')\n"},
        )
        assert ran.status_code == 200
        assert "ui-subagent" in ran.json()["summary"]

        sandbox = client.post(
            "/api/sandbox/run",
            json={"command": [sys.executable, "-c", "print('ui-sandbox')"], "backend": "local"},
        )
        assert sandbox.status_code == 200
        assert "ui-sandbox" in sandbox.json()["stdout"]

        backup = client.post("/api/backup")
        assert backup.status_code == 200
        archive = backup.json()["path"]
        restore_dir = tmp_path / "restored"
        restored = client.post("/api/restore", json={"path": archive, "data_dir": str(restore_dir)})
        assert restored.status_code == 200
        assert restored.json()["ok"] is True

        connectors = client.post(
            "/api/connectors/message",
            json={"text": "Remember that the dashboard shares memory", "connector": "cli", "chat_id": "local"},
        )
        assert connectors.status_code == 200
        recalled = client.get("/api/memory", params={"q": "dashboard shares"})
        assert recalled.json()["items"]

        index = client.get("/")
        assert index.status_code == 200
        assert "view-agent" in index.text
        assert "/static/agent.js" in index.text
