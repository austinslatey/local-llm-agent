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

**Implemented:** Connector protocol, CLI, dashboard, Telegram long polling, Discord REST polling, Slack history polling, WhatsApp local bridge or Cloud API webhook, Signal via signal-cli REST, and email-as-chat over IMAP/SMTP. Every extra connector is optional, allow-listed, and idle when unconfigured. Memory and skill logic stay in the gateway.

### 2. Remember — persistent memory and skills

**Today:** Compaction keeps one chat inside the context window. Nothing survives a new chat except workspace files the user or agent wrote.

**Missing:** Bounded retrieval, automatic extraction, skill files, backup/restore.

**This pass:** SQLite memory store with FTS5 (LIKE fallback), heuristic extraction of preferences/decisions/solutions, Markdown skills with trigger retrieval, rolling summarization when the store grows, zip backup/restore of the data directory.

### 3. Schedule — unattended automation

**Today:** No jobs.

**Missing:** Natural-language schedules, a ticker that runs while the UI/gateway is up, low-noise notifications.

**Implemented:** Plain-language jobs, low-noise notifications, missed-run catch-up (one run, then the next slot), retries with backoff, preferred-connector failure notices, and an OS service installer (`local-agent service install`) for systemd, launchd, or Windows Task Scheduler.

### 4. Delegate — isolated subagents

**Today:** One agent loop.

**Missing:** Child runs with their own history, workdir, inspect/stop/resume, and a script RPC so pipelines do not fill the parent context.

**This pass:** Subagent records on disk, Python script RPC through the sandbox, parent receives a short summary, CLI/API inspect/stop/resume. Optional capability tools stay off the default tool list.

### 5. Search and multimodal tools

**Today:** `fetch_url`, ComfyUI Image Studio, Reels TTS/visuals, hardware-aware model picks. No web search API, no general browser automation, no vision Q&A tool, no model-routing tool.

**Implemented:** Optional capability tools for web search (SearXNG, hosted API, then DuckDuckGo), browser automation (Playwright, fetch fallback), vision (local Ollama/LM Studio, hosted fallback), TTS and ComfyUI image generation wrapping the existing engines, and model routing rules. These stay out of the default context unless `LOCAL_AGENT_CAPABILITIES=1`.

### 6. Experiment — isolated execution

**Today:** MCP workspace sandbox only.

**Missing:** Pluggable backends and process hardening.

**Implemented:** Local backend as the default; Docker with no network, read-only root, dropped capabilities, no-new-privileges, non-root user, and CPU/memory/pids limits; real SSH, Singularity/Apptainer, and Modal backends that stay unavailable until configured.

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
- Docker: `--network none`, `--read-only`, `--cap-drop ALL`, `no-new-privileges`, user `65534`, memory/CPU/pids caps, bind-mount workdir only

SSH uses the system OpenSSH client when `LOCAL_AGENT_SSH_HOST` is set. Singularity/Apptainer runs a contained image. Modal uses the optional `modal` package when tokens are present.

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

## Remaining roadmap

1. **Remember:** LLM-assisted extraction when a local model is free; embedding retrieval as an optional local index; team-shared memory with access control.
2. **Delegate:** Parallel subagent pools; non-Python script RPC; resume across process restarts for in-flight LLM tasks.
3. **Connect:** Discord Gateway websocket and Slack Socket Mode as optional lower-latency transports beside the current pollers.
4. **Experiment:** Windows job-object memory caps and signed sandbox profiles.

## Owner inputs

- Connector tokens and allow-lists: Telegram, Discord, Slack, WhatsApp bridge or Cloud API, Signal number + signal-cli REST, and `LOCAL_AGENT_EMAIL_CHAT=1` with SMTP.
- `local-agent service install` to keep the gateway running while you are offline.
- `LOCAL_AGENT_SEARXNG_URL` for local search; Playwright for full browser automation; ComfyUI for image-generation tools.
- Docker, `LOCAL_AGENT_SSH_HOST`, Apptainer/Singularity, or Modal tokens for stronger isolation.
