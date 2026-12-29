"""Persistent identity, bounded memory, skills, and backup/restore."""

from __future__ import annotations

from pathlib import Path

from local_agent.backup import create_backup, restore_backup
from local_agent.identity import load_identity
from local_agent.memory import MemoryStore, parse_remember_intent
from local_agent.runtime import AgentRuntime
from local_agent.skills import SkillStore


def test_identity_is_stable_across_loads(tmp_path: Path) -> None:
    first = load_identity(tmp_path)
    second = load_identity(tmp_path)
    assert first.agent_id == second.agent_id
    assert (tmp_path / "identity.json").is_file()


def test_memory_roundtrip_and_search(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    record = store.add("The project codename is Atlas", kind="project", tags="atlas")
    hits = store.search("codename Atlas")
    assert hits
    assert hits[0].id == record.id
    preamble = store.retrieve_preamble("What is the Atlas codename?")
    assert "Atlas" in preamble
    assert store.count() == 1


def test_remember_intent_and_bound(tmp_path: Path) -> None:
    assert parse_remember_intent("Remember that I prefer dark mode") == "I prefer dark mode"
    store = MemoryStore(tmp_path)
    store.extract_from_turn("Remember that I prefer dark mode")
    assert store.search("dark mode")
    for index in range(12):
        store.add(f"fact number {index} about widgets", importance=0.1)
    store.enforce_bound(max_items=8)
    assert store.count() <= 9
    assert any(item.kind == "summary" for item in store.list(limit=50))


def test_skill_extraction_and_retrieval(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    skill = store.extract_from_run(
        "Triage the inbox and create tasks",
        "Created three tasks from unread mail.",
        tool_names=["email_status", "triage_inbox", "add_task"],
    )
    assert skill is not None
    hits = store.retrieve("please triage the inbox")
    assert hits
    assert "triage_inbox" in hits[0].body
    preamble = store.retrieve_preamble("triage inbox")
    assert "Relevant skills" in preamble


def test_backup_restore_into_fresh_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    runtime = AgentRuntime(data_dir=source)
    runtime.memory.add("Restore me on the new machine", kind="fact")
    runtime.skills.extract_from_run(
        "Write a daily brief",
        "Brief written.",
        tool_names=["list_email", "write_note"],
    )
    archive = tmp_path / "agent.zip"
    created = create_backup(source, archive)
    assert Path(created["path"]).is_file()

    target = tmp_path / "fresh"
    restored = restore_backup(archive, target)
    assert restored["ok"] is True
    restored_runtime = AgentRuntime(data_dir=target)
    assert restored_runtime.identity.agent_id == runtime.identity.agent_id
    hits = restored_runtime.memory.search("new machine")
    assert hits
    assert restored_runtime.skills.list()
