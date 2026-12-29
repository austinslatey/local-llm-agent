# Architecture: self-improving local agent

This document is the gap analysis and target design for turning Local LLM Agent into a persistent, local-first agent that grows with one user (and later a team). It describes what exists today, what this pass implements, and what remains.

## Product goal

One persistent agent identity, durable memory, and the ability to work across surfaces while staying fast, reliable, and low-maintenance. Heavy work stays out of the main context window. Successful solutions become reusable skills or memory with little user effort.

## Current system (before this pass)

The shipping product is a local FastAPI dashboard plus CLI:

| Area | What exists |
| --- | --- |
| Surfaces | CLI (`local-agent chat` / `run`), dashboard Chat tab, Windows desktop window. Email is a mailbox *tool*, not a chat surface. |
| Identity | None. Each CLI chat and each dashboard session is independent. |
| Memory | Conversation compaction inside one run (`compaction.py`). No cross-session store. |
| Skills | System prompt + MCP tool descriptions. No extraction loop. |
| Workspace | Sandboxed notes/tasks/inbox via MCP. Path traversal rejected. |
| Tools | Workspace MCP, optional extra stdio MCP servers, `fetch_url`, mailbox reads, ComfyUI image gen, local TTS for reels. |
| Scheduling | None. |
| Subagents | None. |
| Execution isolation | Workspace path sandbox and fetch URL allow-list. No process/container sandbox for experiments. |
| Backup | User copies folders by hand. Frozen installs already use a per-user data directory for workspace and runs. |
| Evals | 50-case harness with mock and live local models. |

## Gap analysis by pillar

### 1. Connect — multi-surface presence

**Today:** CLI and dashboard do not share conversation or memory. Adding Telegram or Discord would mean a new app with its own history.

**Missing:** A connector interface, a gateway that owns identity + memory, and at least one real chat connector.

**This pass:** Connector protocol, in-process CLI and dashboard connectors, Telegram long polling (optional token), shared identity memory and a shared recent transcript. Discord, Slack, WhatsApp, Signal, and inbound email chat stay on the roadmap behind the same interface.

### 2. Remember — persistent memory and skills

**Today:** Compaction keeps one chat inside the context window. Nothing survives a new chat except workspace files the user or agent wrote.

**Missing:** Bounded retrieval, automatic extraction, skill files, backup/restore.

**This pass:** SQLite memory store with FTS5 (LIKE fallback), heuristic extraction of preferences/decisions/solutions, Markdown skills with trigger retrieval, rolling summarization when the store grows, zip backup/restore of the data directory.

### 3. Schedule — unattended automation

**Today:** No jobs.

**Missing:** Natural-language schedules, a ticker that runs while the UI/gateway is up, low-noise notifications.

**This pass:** Parse phrases such as “every morning at 8” or “in 10 minutes” (never expose cron to the user), persist jobs, fire them from the dashboard/gateway process, notify only on failure or meaningful output.

### 4. Delegate — isolated subagents

**Today:** One agent loop.

**Missing:** Child runs with their own history, workdir, inspect/stop/resume, and a script RPC so pipelines do not fill the parent context.

**This pass:** Subagent records on disk, Python script RPC through the sandbox, parent receives a short summary, CLI/API inspect/stop/resume. Optional capability tools stay off the default tool list.

### 5. Search and multimodal tools

**Today:** `fetch_url`, ComfyUI Image Studio, Reels TTS/visuals, hardware-aware model picks. No web search API, no general browser automation, no vision Q&A tool, no model-routing tool.

**This pass:** Document the existing local multimodal path and keep new agent tools optional. Do not duplicate ComfyUI or TTS. Web search, browser automation, and vision remain roadmap items as callable tools.

### 6. Experiment — isolated execution

**Today:** MCP workspace sandbox only.

**Missing:** Pluggable backends and process hardening.

**This pass:** Backend interface; local backend with timeout, cwd jail, env scrubbing, output caps, and POSIX rlimits / optional `unshare --net`; Docker backend when the daemon is present; SSH, Singularity, and Modal stubs that report “not configured”.

## Target design

### Data directory layout

All durable agent state lives under one directory (`LOCAL_AGENT_DATA_DIR`, otherwise the per-user `LocalLLMAgent` folder):

```
<data_dir>/
  identity.json          # persistent agent id, name, created_at
  agent.db               # memories, jobs, subagents, connector offsets
  skills/                # one Markdown file per extracted skill
  sessions/
    shared.jsonl         # recent cross-surface turns (bounded)
    <connector>/<chat>.jsonl
  scheduler/
    notifications.jsonl
  subagents/<id>/
    meta.json
    history.jsonl
    work/                # script RPC cwd
    logs/
  sandbox/work/          # experiment workdirs
  backups/               # default backup output
  workspace/             # existing live workspace (frozen / live UI)
  runs/                  # traces, evals, images
```

Secrets (`.env`, bot tokens, mailbox passwords) stay in the environment or OS credential locations. They are excluded from backups.

Source checkouts still default the *workspace* to `examples/sample_workspace` for evals. Identity and memory still use the data directory so CLI, dashboard, and Telegram share one agent.

### Identity vs session

- **Identity** is the long-term agent: id, display name, preferences, memory, skills, jobs.
- **Session** is one surface conversation (`connector` + `chat_id`). Dashboard Chat, CLI, and a Telegram chat each have a session file.
- **Shared transcript** (`sessions/shared.jsonl`) keeps a short cross-surface window so a fact stated on Telegram is visible to CLI without dumping every historical session into the prompt.
- Retrieval injects a small memory/skill preamble. Full session logs stay on disk.

### Memory store and retrieval

- SQLite table `memories` with kind (`preference`, `decision`, `project`, `solution`, `fact`, `summary`), content, tags, importance, timestamps.
- FTS5 index when available; otherwise `LIKE` search.
- Retrieval: query tokens → top-k (default 6) ranked by FTS rank, importance, and recency, clipped to a character budget (~1800).
- Writes:
  - Explicit: “remember that …”, CLI/API add.
  - Heuristic: preferences, decisions, and successful tool workflows after a completed live run.
- Bound: when the store exceeds ~400 rows, the oldest low-importance rows collapse into one `summary` memory.

Eval and mock runs do not read or write memory, so the 50-case harness stays deterministic.

### Skill format and extraction loop

Each skill is Markdown:

```markdown
---
id: inbox-triage
name: Inbox triage
triggers: inbox, triage, unread
success_count: 2
updated_at: 2026-12-29T00:00:00+00:00
---

## When to use
The user asks to triage mail or the inbox.

## Steps
1. Call email_status / triage_inbox.
2. Create tasks for action items.
3. Write a short brief.
```

Extraction runs after a successful live turn with tool calls (or when the user says “save this as a skill”). Triggers come from task keywords. Retrieval matches the current prompt against triggers and injects at most two skill summaries.

### Connector interface

```python
class Connector(Protocol):
    name: str
    def start(self, gateway: Gateway) -> None: ...
    def stop(self) -> None: ...
    def send(self, chat_id: str, text: str) -> None: ...
```

Inbound messages become `InboundMessage(connector, chat_id, text)`. The gateway:

1. Handles remember/schedule/skill intents without calling the LLM when the phrasing is explicit.
2. Otherwise runs the agent with a memory preamble and the surface session history.
3. Persists the turn to the surface session and the shared transcript.
4. Replies through the originating connector.

Telegram uses Bot API long polling over HTTPS (`getUpdates`). No webhook or always-on public port. If `LOCAL_AGENT_TELEGRAM_TOKEN` is unset, the connector stays idle. Optional `LOCAL_AGENT_TELEGRAM_ALLOWED_CHATS` restricts who can talk to the bot.

### Scheduler semantics

- User-facing input is natural language only.
- Stored job: id, prompt, original phrase, kind (`once`, `interval`, `daily`, `weekly`), next run, last result, enabled.
- The dashboard UI and `local-agent gateway` tick every few seconds.
- A job runs the same agent runtime as chat (live model). Tests inject a stub runner.
- Notifications go to `scheduler/notifications.jsonl`, the dashboard, and Telegram if configured.
- Quiet results (`nothing to report`, empty, `no changes`) do not notify. Failures always notify.

Jobs run only while a local process is up (UI, desktop, or gateway). A later pass can add an OS service installer.

### Subagent RPC protocol

Parent operations (CLI, HTTP, optional tools):

| Operation | Result returned to parent |
| --- | --- |
| `spawn(task)` | `{id, status}` |
| `run_script(id, path, args)` | `{ok, summary, log_path}` — stdout clipped |
| `inspect(id)` | status, summary, last log excerpt |
| `stop(id)` | status `stopped` |
| `resume(id)` | continues from saved history / workdir |

Each subagent has its own directory, history, and sandbox workdir. Script RPC executes through the sandbox backend. The parent context stores the summary, not the full pipeline log.

### Sandbox backend interface and hardening defaults

```python
class SandboxBackend(Protocol):
    name: str
    def available(self) -> Availability: ...
    def run(self, request: SandboxRequest) -> SandboxResult: ...
```

Defaults (lightest sufficient isolation):

- cwd jailed to the request workdir
- timeout (default 30s)
- stdout/stderr cap
- environment scrubbed of tokens and passwords
- network off unless requested
- POSIX: CPU, address-space, and process rlimits; `unshare --net` when present and permitted
- Windows: timeout + cwd jail + new process group (rlimits are POSIX-only)
- Docker: `--network none`, memory/CPU caps, bind-mount workdir only, when the daemon answers

SSH / Singularity / Modal implement the same interface and return a clear unavailable error until configured.

Everyday chat stays on the MCP workspace sandbox. Experiment execution is opt-in via CLI, dashboard, or capability tools.

### Backup / restore format

Backup is a zip:

```
manifest.json
identity.json
agent.db
skills/...
sessions/...
scheduler/...
subagents/...
```

`manifest.json`:

```json
{
  "format": "local-agent-backup",
  "version": 1,
  "created_at": "...",
  "agent_id": "...",
  "includes": ["identity", "memory", "skills", "sessions", "scheduler", "subagents"]
}
```

Restore extracts into a target data directory (created if needed) after validating the manifest. Workspace files and `runs/` traces are optional extras, off by default, because they can be large.

## Context-cost rules

- Default MCP tool list is unchanged. Memory/skill/schedule/subagent/sandbox tools are **off** unless `LOCAL_AGENT_CAPABILITIES=1` or the dashboard toggle is on.
- Live chat injects a short retrieved preamble, not the full store.
- Subagent logs and sandbox output stay on disk; the parent sees summaries.
- Mock and eval paths skip memory so existing tests and the 50-case harness keep their current behavior.

## Phased roadmap (after this pass)

1. **Connect:** Discord, Slack, WhatsApp, Signal, and email-as-chat connectors on the same gateway; per-surface allow-lists; optional OS service for the gateway.
2. **Remember:** LLM-assisted extraction when a local model is free; embedding retrieval as an optional local index; team-shared memory with access control.
3. **Schedule:** OS login service / Windows Task companion so jobs run without the dashboard open; richer recurrence; per-job notify channels.
4. **Delegate:** Parallel subagent pools; non-Python script RPC; resume across process restarts for in-flight LLM tasks.
5. **Search & multimodal:** Optional local web search, browser automation, vision Q&A, and model routing tools that wrap existing ComfyUI/TTS rather than replacing them.
6. **Experiment:** Real SSH, Singularity, and Modal backends; Windows job-object memory caps; signed sandbox profiles.

## Owner inputs

- Telegram bot token and allowed chat ids, if multi-surface chat should be live.
- Whether the gateway should install as a background service on Windows.
- Docker Desktop / engine, if container isolation should be the experiment default on machines that have it.
