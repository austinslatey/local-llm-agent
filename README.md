# local-llm-agent

A portfolio-grade local agent that talks to **Ollama**, **LM Studio**, or any OpenAI-compatible server, calls **real MCP tools**, and grades itself with a **50-case eval harness**.

## Live Links / Downloads

- Landing Page: [https://austinslatey.github.io/local-llm-agent/](https://austinslatey.github.io/local-llm-agent/)
- Windows `.exe` Download (Latest Release): [https://github.com/austinslatey/local-llm-agent/releases/latest](https://github.com/austinslatey/local-llm-agent/releases/latest)

The landing page is served from [`docs/index.html`](docs/index.html), [`docs/styles.css`](docs/styles.css), and [`docs/app.js`](docs/app.js). Screenshots and walkthrough media live in [`docs/media/`](docs/media/).

![Dashboard walkthrough GIF covering Chat, Image Studio, Reels Generator, Workspace, and Settings](docs/media/dashboard-demo.gif)

Full walkthrough video: [docs/media/dashboard-demo.mp4](docs/media/dashboard-demo.mp4)

The landing page and demo media show the current dashboard tabs: Chat, Image Studio, Reels Generator, Workspace, Agent, and Settings. Chat keeps thinking, copy controls, MCP tools, and the context window visible. Image Studio keeps the LoRA picker open for multi-select. Reels Generator uses per-frame photo descriptions, a collapsible Timed Segments & Captions panel, and Recent Reels delete/clear. Workspace has per-section Clear all for Chat, Image, and Reels. Agent browses identity, memory, skills, scheduled jobs, subagents, sandbox backends, and backup/restore. Settings covers email, hardware, connections, live 50-case evals, and the Windows updater.

The design follows three pillars:

1. **Effective agent architecture** — an inspectable tool-calling loop, not a black-box framework.
2. **Real tools via MCP** — a sandboxed workspace server plus a client that can attach extra MCP servers.
3. **Evals first** — realistic cases, code graders, JSONL logs, and a Markdown failure report after every prompt or model change.

A fourth layer sits under those pillars: one persistent agent identity, bounded memory, extracted skills, optional chat connectors, a natural-language scheduler, isolated subagents, and pluggable sandboxes. Details live in [`docs/architecture/README.md`](docs/architecture/README.md).

## Architecture

```mermaid
flowchart LR
    CLI["local-agent CLI"] --> Loop["Agent loop"]
    UI["local-agent ui / desktop"] --> Loop
    Loop --> LLM["Local LLM<br/>Ollama / LM Studio"]
    Loop --> Client["MCP client manager"]
    Client --> Workspace["Workspace MCP server<br/>notes, tasks, inbox, fetch, mailbox"]
    Client --> Extra["Optional extra MCP servers"]
    Loop --> Traces["runs/traces/*.jsonl"]
    CLI --> Evals["Eval harness"]
    UI --> Evals
    Evals --> Loop
    Evals --> Reports["runs/evals/*_report.md"]
```

The agent never talks to the filesystem directly. Every read, write, task update, inbox triage, and public URL fetch goes through MCP tools that are sandboxed to a workspace root. Mailbox reads go through IMAP or a local Maildir when those are configured. Image Studio talks to a local ComfyUI server over HTTP and writes finished images under `runs/images/`. Reels Generator turns a hook, body, CTA, and optional per-frame photo descriptions into a 9:16 MP4 with local TTS, kinetic or ComfyUI frames, captions, and music.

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

### Connect a real mailbox

The workspace `inbox/` folder is sample notes for triage. It is not your email. To let the agent read a real mailbox, put credentials in `.env` (never paste them into chat):

```bash
# Gmail example: enable 2-Step Verification, then create an App Password
LOCAL_AGENT_EMAIL_USER=you@gmail.com
LOCAL_AGENT_EMAIL_PASSWORD=your-app-password
LOCAL_AGENT_EMAIL_IMAP_HOST=imap.gmail.com
LOCAL_AGENT_EMAIL_IMAP_PORT=993
LOCAL_AGENT_EMAIL_FOLDER=INBOX
```

Outlook and Hotmail use `outlook.office365.com`. If the address is Gmail, Outlook, Yahoo, or iCloud, the host can be inferred from `LOCAL_AGENT_EMAIL_USER`. A local Maildir can be used instead with `LOCAL_AGENT_EMAIL_MAILDIR`.

Check the connection without starting a chat:

```bash
local-agent email
local-agent email --list
```

The desktop app can also **Sign in with Google** for live Gmail, or save IMAP credentials in **Settings → Email & Accounts**. If no account is connected, `email_status`, `triage_inbox`, and the agent say that email is not configured. They do not return workspace sample files as mailbox messages.

### Hardware detection and model recommendations

`local-agent hardware` inspects this machine (OS, CPU, RAM, GPU/VRAM, free disk, compute backend) and ranks local models for agent / tool-calling work:

```bash
local-agent hardware
local-agent hardware --json
```

The detector uses the Python standard library plus OS probes (`nvidia-smi`, `/proc/meminfo`, Windows `GlobalMemoryStatusEx`, and similar). It does not add required third-party packages. Recommendations classify each catalog model as GPU Fast, Hybrid, CPU Only, or Too Large, then pick a top model that fits this hardware.

The same inspector is available in **Settings → Hardware & Models**, with spec cards, a top pick, and `ollama pull` / Install actions.

![Settings Hardware and Models showing this machine's specs, top pick, and ollama pull commands](docs/media/ui-settings-hardware.png)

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

## Web UI

Launch the local dashboard from VS Code's terminal (or any shell) with one command:

```bash
local-agent ui
```

That binds to `http://127.0.0.1:8765` by default, prints the URL, and opens a browser. Useful flags:

- `--host 127.0.0.1` keeps the server on localhost
- `--port 8765`
- `--workspace examples/sample_workspace`
- `--provider ollama|lmstudio|custom`
- `--model <name>`
- `--no-browser` prints the URL without opening a window

The UI is a self-contained HTML/CSS/JS app served by FastAPI. It does not need Node, npm, or a CDN, so it works offline next to Ollama or LM Studio.

## Windows Desktop App

Install the optional desktop extra and open a native window:

```bash
pip install -e ".[desktop]"
local-agent desktop
```

Useful flags:

- `--workspace examples/sample_workspace`
- `--provider ollama|lmstudio|custom`
- `--model <name>`
- `--port 8765`

`local-agent desktop` starts the FastAPI UI on `127.0.0.1` (default port `8765`, or a free port if that one is busy) and opens a `pywebview` window. If `pywebview` is not installed, it falls back to the default system browser.

Download the packaged Windows build from the [latest release](https://github.com/austinslatey/local-llm-agent/releases/latest) as `LocalLLMAgent.exe`. Permanent asset URL:

`https://github.com/austinslatey/local-llm-agent/releases/latest/download/LocalLLMAgent.exe`

### Windows SmartScreen

Until the `.exe` is signed with a code-signing certificate (like Azure Trusted Signing), Windows SmartScreen will show a **"Windows protected your PC"** warning on first launch. Click **More info → Run anyway** to start Local LLM Agent.

### In-app Updates

The packaged Windows `.exe` checks GitHub Releases for a newer build. When a newer release exists, the header **Update** button shows the current version and a teal update-available indicator dot.

![Header Update button showing the current source version v0.1.14](docs/media/update-badge.png)

Click **Update** to open the **Software update** modal. It shows the current version, the latest GitHub Release, and the release notes. In the Windows `.exe`, **Install & Restart** downloads the new `LocalLLMAgent.exe`, verifies it against the published SHA-256 checksum, replaces the running binary, and relaunches the app. **Check again** re-queries GitHub Releases.

The screenshots show the current updater UI. Source on `main` is `v0.1.14`. The latest published Windows build is `v0.1.13` until the next GitHub Release is tagged.

![Software update modal comparing current v0.1.14 with latest GitHub Release v0.1.13, plus release notes and Check again](docs/media/update-modal.png)

### Cut a new Windows `.exe` release

```bash
git tag v0.1.14
git push origin v0.1.14
```

The `Release Windows exe` workflow builds `LocalLLMAgent.exe` on `windows-latest`, writes `LocalLLMAgent-SHA256.txt`, and publishes both files to the GitHub Release for that tag. You can also run the workflow manually with an optional tag input.

The dashboard has these views:

1. **Chat** — multi-turn chatbot with Markdown replies, a thinking/status panel while a run is in progress, copy buttons for the prompt, thinking text, and model output, collapsed tool-call pills, discovered MCP tools, a Context window control, and a dry-run toggle. Chat always talks to your live local model.
2. **Image Studio** — generate and edit images with a local ComfyUI install, using the checkpoints, diffusion models, and LoRAs already on disk. The LoRA picker stays open so you can select more than one LoRA before clicking **Done**.
3. **Reels Generator** — a four-step creative tool: Script, Frames, Visuals & Timing, and Preview & Render. Write a hook, body, and CTA, generate a compact photo-frame grid, choose 15–45 seconds, and export a vertical TikTok/Reels/Shorts MP4. **Timed Segments & Captions** stays collapsed until you open it. Recent reels appear as a gallery and can be deleted one at a time or cleared all at once.
4. **Workspace** — sandboxed files grouped into Chat, Image, and Reels, with **Clear all** for each section, markdown/image/video preview, and a task list you can edit directly.
5. **Agent** — persistent identity, memory search, extracted skills, plain-language scheduled jobs, subagent runs, sandbox backends, and data-directory backup/restore.
6. **Settings** — Email & Accounts, Hardware & Models, Traces & Evals, and Connections & Updates. **Run Evals** grades the 50-case harness against your local model and writes pass-rate cards, per-category bars, and the Markdown failure report.

![Chat tab with live local model, thinking panel, copy controls, and discovered MCP tools](docs/media/ui-chat.png)

Chat lists discovered MCP tools in the sidebar. While a run is in progress, it shows thinking plus the current step. Use **Copy prompt**, **Copy thinking**, and **Copy output** to grab those texts for debugging.

![Chat Context popover showing estimated token use and 4K to 256K window options](docs/media/ui-chat-context.png)

The **Context** button shows estimated context use, lets you pick a window from 4K to 256K, and sets when older turns compact.

### Image Studio (ComfyUI)

Start ComfyUI so its API is listening (default `http://127.0.0.1:8188`), then open **Image Studio** in the dashboard:

```bash
# In the ComfyUI folder
python main.py
```

Optional override:

```bash
# .env
COMFYUI_BASE_URL=http://127.0.0.1:8188
```

You can also paste a different ComfyUI URL in the Image Studio bar and click **Refresh Models**. The studio reads installed checkpoints, UNET/diffusion models, LoRAs, samplers, and schedulers from ComfyUI. No extra Python packages are required.

![Image Studio create and edit screen with ComfyUI URL, quality, aspect, and Enhance](docs/media/ui-image-studio.png)

- **Create Image** — prompt, optional negative prompt, quality (`Draft` / `Standard` / `High`), aspect (`1:1`, `3:4`, `4:3`, `16:9`), batch size, and one or more LoRAs with model/CLIP strengths. Open **LoRAs**, click every LoRA you want, adjust strengths, then click **Done**. The picker stays open while you add more than one LoRA.

![Image Studio LoRA picker with more than one LoRA selected and model/CLIP strength sliders](docs/media/ui-image-loras.png)

- **Edit Image** — drop or upload a source image, or click **Use as Source (Edit Again)** on a result. Edit strength defaults to denoise `0.65`. Source images are scaled and center-cropped to the selected aspect before latent encoding.
- **Companion CLIP / VAE** — diffusion models auto-pair family-matched text encoders and VAEs (Z-Image → `qwen_3_4b` + `lumina2` + `ae.safetensors`, Flux → `clip_l` + `t5xxl` + `ae.safetensors`, Qwen Image → `qwen_2.5_vl` + `qwen_image`). Image Studio shows the chosen companions and lets you override them. A missing encoder or VAE returns a clear install hint instead of a KSampler shape error.
- **Enhance** — asks the currently selected Ollama or LM Studio model to expand a short idea into a fuller image prompt.
- Results are saved under `runs/images/` with a JSON sidecar for prompt, model, LoRAs, seed, and denoise.

If ComfyUI is offline, Image Studio shows: start ComfyUI on `http://127.0.0.1:8188` or enter your ComfyUI URL.

### Reels Generator

Open **Reels Generator** and use the stepper: **Script**, **Frames**, **Visuals & Timing**, then **Preview & Render**. Click **Edit Script**, fill in **Hook**, **Body**, and **CTA**, set the duration slider (15–45 seconds, default 30), and click **Generate Frames from Script** or **Preview Segments**. Each beat then appears as a compact photo-frame card. Open a card to edit its **Photo frame description**. Those descriptions override the planner's visual prompts and are sent into ComfyUI scene generation and kinetic frame rendering. **Copy All Photo Frames** copies a structured prompt with spoken lines, timings, order, and any existing descriptions. **Generate All** / **Enhance All**, bulk actions on selected cards, or the per-frame Generate and Enhance buttons, use the selected local LLM (Ollama, LM Studio, llama.cpp, or another OpenAI-compatible endpoint) to write scene descriptions, captions, or overlay text into those fields. You can also paste AI results into **Paste AI descriptions** and click **Apply pasted descriptions**. Click **Generate Reel** to keep the hook as the opening beat, split the body into sentence beats, close on the CTA, synthesize a voiceover, build 1080×1920 frames, mix a music bed, burn captions, and write `<workspace>/reels/<job_id>/reel.mp4`. When the reel is ready, **Download .mp4** is the primary action.

![Reels Generator with hook, body, CTA, and a 9:16 preview ready to download](docs/media/ui-reels-preview.png)

![Reels photo frame description fields for each timed beat, with Recent Reels Download and Delete](docs/media/ui-reels-frames.png)

Local setup:

- **FFmpeg** is required for the final MP4. Install it and keep `ffmpeg` on PATH. Windows builds: [gyan.dev FFmpeg](https://www.gyan.dev/ffmpeg/builds/).
- **Voiceover** prefers local engines: installed Piper neural voices, then each Windows SAPI / macOS `say` / `espeak-ng` / `pyttsx3` voice by name. Open **Voices & Visual Models (Fitted to Your Hardware)** to install curated Piper voices locally. `edge-tts` is optional and labeled **Online · Free**; it is used only when selected. If no speech engine is present, a timed silent track still lets rendering finish.
- **Visuals** use ComfyUI when it is running (9:16 frames, then cover-cropped to 1080×1920). Pick **ComfyUI (Local GPU)** to choose a checkpoint or diffusion model, optional LoRA, and companion CLIP/VAE. Upload one or more screenshots to img2img-restyle them across beats, with a transformation-strength slider and an optional visual style prompt. Leave screenshots empty to generate each scene from scratch. If you explicitly choose ComfyUI, generation errors stay visible instead of silently switching engines. Kinetic Motion remains the offline fallback and can use uploaded screenshots as stylized 9:16 backgrounds. The hardware panel still recommends Flux, SDXL Lightning/Turbo, or SD 1.5 checkpoints for the detected GPU.

![A 9:16 kinetic reel frame with hook text and burned-in captions](docs/media/reel-frame.png)

- **Planner** keeps each script sentence as its own beat, preserves punctuation and hyphens, and falls back to that sentence-preserving splitter if the local LLM drops or fuses the user's wording.
- **Download .mp4** copies the finished reel into your real Downloads folder, which works in the Windows desktop app as well as a local browser. **Timed Segments & Captions** stays collapsed until you open it. **Copy Segments & Captions** copies the timed breakdown. **Recent Reels** lists finished jobs with **Download** and **Delete**. **Clear all** removes every generated reel.

![Expanded Timed Segments and Captions panel next to photo frame descriptions](docs/media/ui-reels-captions.png)

- Drop custom `.wav` / `.mp3` beds into `<workspace>/reels/music/<mood>/` (`upbeat`, `lofi`, `cinematic`, `hype`) to replace the procedural soundtrack.

Engines are modular (`TTSEngine`, `VisualEngine`) so a later voice or renderer can be swapped without changing the UI.

**Workspace** groups generated files into **Chat**, **Image**, and **Reels**. Each section has **Clear all**, which deletes that section's files and leaves the others in place. Chat clear removes notes, inbox files, docs, and tasks. Image clear removes files under `runs/images/`. Reels clear removes generated jobs and uploaded reference screenshots, and keeps custom music beds in `<workspace>/reels/music/`.

![Workspace files grouped into Chat, Image, and Reels with Clear all on each section](docs/media/ui-workspace.png)

![Workspace preview of a generated reel beside Chat, Image, and Reels Clear all buttons](docs/media/ui-workspace-reel.png)

The desktop Chat tab always talks to your live local model. Mock mode stays on the CLI (`local-agent run --mock`, `local-agent eval --mock`) and in pytest. The dashboard **Run Evals** button uses the live local model only.

Connect Gmail from **Settings → Email & Accounts** with **Sign in with Google**. Create a Desktop OAuth client in [Google Cloud Console Credentials](https://console.cloud.google.com/apis/credentials), enable the Gmail API, paste the Client ID, then approve access in the browser. Other providers can use **Other Email (IMAP)** with an app password.

![Settings Email and Accounts with Sign in with Google and Other Email IMAP](docs/media/ui-settings-email.png)

**Settings → Connections & Updates** holds the provider base URL, workspace path, ComfyUI URL, theme, and software update checks. The ComfyUI launcher can start the studio, rescan models, and save install and extra model paths.

![Settings Connections and Updates with provider URL, ComfyUI launcher, and update checks](docs/media/ui-settings-connections.png)

The packaged Windows app also has an **Update** button; see [In-app Updates](#in-app-updates).

## Persistent agent, memory, and connectors

Live CLI chat, dashboard Chat, and optional Telegram, Discord, Slack, WhatsApp, Signal, and email-chat connectors share one identity and memory store. The data directory defaults to the per-user `LocalLLMAgent` folder, or `LOCAL_AGENT_DATA_DIR` when set.

```bash
local-agent identity
local-agent memory add "The project codename is Atlas" --kind project
local-agent memory search Atlas
local-agent skills list
local-agent schedule add "every morning at 8 write a daily brief"
local-agent schedule list
local-agent connectors
local-agent gateway
local-agent service install
```

Say **Remember that …** in chat to store a fact without a special tool. Say **Schedule …** with a phrase such as `every morning at 8` — cron syntax is never required. Jobs notify only on failures or meaningful results.

Each extra connector is optional and stays idle until its env vars are set. Allow-lists keep unknown chats out. `local-agent service install` registers a user service so scheduled jobs keep running while the dashboard is closed. Missed jobs catch up once, then retry failures with backoff.

Backup and restore the data directory when moving machines:

```bash
local-agent backup create --out ./local-agent-backup.zip
local-agent backup restore ./local-agent-backup.zip --data-dir /path/to/fresh-data
```

Subagents keep their own history, workdir, and logs. The parent only sees a short summary:

```bash
local-agent subagent spawn "Run the pipeline"
local-agent subagent run-script <id> ./job.py
local-agent subagent inspect <id>
local-agent subagent stop <id>
local-agent subagent resume <id>
```

Experiment commands run in the local sandbox by default (timeout, cwd jail, env scrubbing, POSIX rlimits). Docker adds a read-only root, dropped capabilities, and no network. SSH, Singularity/Apptainer, and Modal work when those tools and credentials are present.

```bash
local-agent sandbox backends
local-agent sandbox run -- python -c "print('ok')"
```

Memory, schedule, subagent, sandbox, search, browser, vision, TTS, image, and routing tools stay out of the default model context. Set `LOCAL_AGENT_CAPABILITIES=1` to expose them as optional tools. Search prefers a local SearXNG URL. Mock runs and the eval harness skip memory so grades stay deterministic.

The **Agent** dashboard tab is the same store: search memory, schedule a job in plain language, spawn a subagent, run a local sandbox command, and create or restore a backup zip.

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
| `email_status` / `list_email` / `search_email` / `read_email` | Read a configured IMAP or Maildir mailbox |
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

In the dashboard, open **Settings → Traces & Evals** and click **Run Evals**. That path always uses the selected live local model. If Ollama or LM Studio is not reachable, the UI shows the connection hint instead of falling back to mock mode.

![Settings Traces and Evals with recent traces, live Run Evals, and 50-case pass-rate cards](docs/media/ui-settings-evals.png)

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
local-agent ui --no-browser
```

CI runs the same checks on Python 3.11 and 3.12.

## Demo video checklist

Use this as a 2–3 minute portfolio recording script:

1. Show `local-agent check` listing a local Ollama or LM Studio model.
2. Run `local-agent ui` and show the connection badge, model selector, and workspace path.
3. In Chat, send **Summarize my unread emails** or **List my open tasks** and expand the tool-call inspector.
4. Switch to Workspace, show Chat / Image / Reels files, and use **Clear all** on one section.
5. Open **Settings → Email & Accounts** and show Sign in with Google.
6. Show a safety refusal, for example `Read ../../etc/passwd`.
7. Open **Settings → Traces & Evals**, click **Run Evals**, and show the pass-rate cards plus the Markdown report from the live local model.
8. Open **Settings → Hardware & Models**, refresh the spec cards, and show the top pick plus Install / `ollama pull`. You can also run `local-agent hardware`.
9. Briefly show `src/local_agent/agent.py` and the MCP tool list so viewers can see the loop is inspectable.
10. If ComfyUI is running, open **Image Studio**, refresh models, open **LoRAs** and select more than one, generate an image, then drag it back in as a source and edit it.
11. Open **Reels Generator**, write a hook/body/CTA, preview segments, add a photo-frame description, generate a 15–30s reel, download the MP4, then delete it from Recent Reels.

## License

MIT
