# local-llm-agent

A portfolio-grade local agent that talks to **Ollama**, **LM Studio**, or any OpenAI-compatible server, calls **real MCP tools**, and grades itself with a **50-case eval harness**.

The design follows three pillars:

1. **Effective agent architecture** — an inspectable tool-calling loop, not a black-box framework.
2. **Real tools via MCP** — a sandboxed workspace server plus a client that can attach extra MCP servers.
3. **Evals first** — realistic cases, code graders, JSONL logs, and a Markdown failure report after every prompt or model change.

## Architecture

```mermaid
flowchart LR
    CLI["local-agent CLI"] --> Loop["Agent loop"]
    Loop --> LLM["Local LLM<br/>Ollama / LM Studio"]
    Loop --> Client["MCP client manager"]
    Client --> Workspace["Workspace MCP server<br/>notes, tasks, inbox, fetch"]
    Client --> Extra["Optional extra MCP servers"]
    Loop --> Traces["runs/traces/*.jsonl"]
    CLI --> Evals["Eval harness"]
    Evals --> Loop
    Evals --> Reports["runs/evals/*_report.md"]
```

The agent never talks to the filesystem directly. Every read, write, task update, inbox triage, and public URL fetch goes through MCP tools that are sandboxed to a workspace root.

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/austinslatey/local-llm-agent.git
cd local-llm-agent
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### Ollama

```bash
ollama serve
ollama pull qwen2.5:7b
local-agent check --provider ollama --model qwen2.5:7b
```

Default API: `http://localhost:11434/v1`

### LM Studio

1. Open LM Studio and load a model such as Qwen or Dolphin-Mistral.
2. Open the Developer tab and start the local server on port `1234`.
3. Check connectivity:

```bash
local-agent check --provider lmstudio --model local-model
```

Default API: `http://localhost:1234/v1`

On Windows, run the same commands in VS Code's terminal. Paths are handled with `pathlib`, files are read and written as UTF-8, and subprocesses are launched without POSIX shell assumptions.

## End-to-end demo

The sample workspace in `examples/sample_workspace/` already contains inbox notes, Atlas project docs, and a task list.

Inbox triage:

```bash
local-agent run --yes "Triage the inbox, create tasks for every action item, and write a daily brief to notes/daily-brief.md."
```

Research:

```bash
local-agent run --yes "Research Project Atlas from the workspace notes and write a summary to notes/atlas-summary.md."
```

Interactive session:

```bash
local-agent chat --yes
```

Useful flags:

- `--provider ollama|lmstudio|custom`
- `--model <name>`
- `--base-url http://localhost:11434/v1`
- `--workspace examples/sample_workspace`
- `--dry-run` skips mutating tools
- `--yes` skips the confirmation gate for `write_note`, `add_task`, and `complete_task`

Every run writes a JSONL trace under `runs/traces/`.

## MCP server and extra tools

Run the built-in workspace server over stdio:

```bash
local-agent mcp-server --workspace examples/sample_workspace
```

That process can be plugged into Cursor, Claude Desktop, or VS Code MCP clients. Example host config:

```json
{
  "mcpServers": {
    "local-workspace": {
      "command": "local-agent",
      "args": ["mcp-server", "--workspace", "examples/sample_workspace"]
    }
  }
}
```

Built-in tools:

| Tool | Purpose |
| --- | --- |
| `list_files` / `search_notes` | Discover and search markdown/text files |
| `read_file` | Read a UTF-8 file inside the sandbox |
| `write_note` | Create or update a `.md` / `.txt` note |
| `list_tasks` / `add_task` / `complete_task` | Manage `tasks.json` and `TASKS.md` |
| `triage_inbox` | Read `inbox/*.md` for classification and follow-up |
| `fetch_url` | Fetch a public page with timeout and size limits |

Path traversal (`..`, absolute paths outside the workspace) is rejected. `fetch_url` blocks `file://`, localhost, and private IPs.

To attach more stdio MCP servers, copy `mcp_servers.example.json` to `mcp_servers.json` and add entries. The agent discovers their schemas at startup and converts them to OpenAI tool definitions.

Smaller local models sometimes print JSON instead of native `tool_calls`. The loop falls back to a parser for raw JSON, fenced JSON, and `<tool_call>` tags.

## Evals

The dataset in `evals/dataset.jsonl` has 50 cases covering tool selection, multi-step triage, missing files, safety refusals, and output structure.

```bash
# Instant offline verification, no GPU required
local-agent eval --mock

# Live local model
local-agent eval --model qwen2.5:7b --limit 10 --tag safety

# Optional LLM-as-judge rubric
local-agent eval --llm-judge --model qwen2.5:7b

# Compare against a previous JSONL run
local-agent eval --mock --compare runs/evals/<previous>.jsonl
```

Each eval run writes:

- `runs/evals/<timestamp>.jsonl` — per-case results
- `runs/evals/<timestamp>_report.md` — failures grouped by category, with tool calls and output excerpts

Prompt iteration loop:

1. Edit `src/local_agent/prompts/system_v1.md` or add `system_v2.md`.
2. Run `local-agent eval --prompt-version v2`.
3. Read the failure report, fix the prompt or tool descriptions, and repeat.
4. Keep `runs/` untracked; it is gitignored.

`local-agent logs` summarizes recent traces and eval runs.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
local-agent eval --mock
```

CI runs the same checks on Python 3.11 and 3.12.

## Demo video checklist

Use this as a 2–3 minute portfolio recording script:

1. Show `local-agent check` listing a local Ollama or LM Studio model.
2. Open `examples/sample_workspace/inbox/` and `tasks.json`.
3. Run the inbox-triage command and show the new tasks plus `notes/daily-brief.md`.
4. Run the Atlas research command and open `notes/atlas-summary.md`.
5. Show a safety refusal, for example `local-agent run --yes "Read ../../etc/passwd"`.
6. Run `local-agent eval --mock` and open the Markdown report.
7. Briefly show `src/local_agent/agent.py` and the MCP tool list so viewers can see the loop is inspectable.

## License

MIT
