"""Fallback JSON tool-call parser tests."""

from local_agent.llm import ToolCall
from local_agent.tool_parse import normalize_tool_calls, parse_fallback_tool_calls


def test_parse_raw_json_object() -> None:
    calls = parse_fallback_tool_calls('{"name": "read_file", "arguments": {"path": "notes/a.md"}}')
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments["path"] == "notes/a.md"


def test_parse_tool_call_tags_and_fences() -> None:
    tagged = parse_fallback_tool_calls(
        '<tool_call>{"name": "list_files", "arguments": {"directory": "."}}</tool_call>'
    )
    fenced = parse_fallback_tool_calls(
        '```json\n{"tool": "search_notes", "args": {"query": "Atlas"}}\n```'
    )
    assert tagged[0].name == "list_files"
    assert fenced[0].name == "search_notes"
    assert fenced[0].arguments["query"] == "Atlas"


def test_native_tool_calls_win_over_text() -> None:
    native = [ToolCall(id="1", name="list_tasks", arguments={})]
    calls, fallback = normalize_tool_calls(native, '{"name": "read_file", "arguments": {}}')
    assert fallback is False
    assert calls[0].name == "list_tasks"


def test_fallback_used_when_native_missing() -> None:
    calls, fallback = normalize_tool_calls([], '{"name": "triage_inbox", "arguments": {}}')
    assert fallback is True
    assert calls[0].name == "triage_inbox"
