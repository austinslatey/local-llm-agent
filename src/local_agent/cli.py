"""Command-line interface for the local LLM agent."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from local_agent import __version__
from local_agent.agent import MUTATING_TOOLS
from local_agent.backup import create_backup, restore_backup
from local_agent.config import Settings, load_settings
from local_agent.email_mailbox import email_status, list_email
from local_agent.evals.runner import run_evals
from local_agent.hardware import detect_hardware
from local_agent.live import run_live_turn
from local_agent.llm import ToolCall, probe_server
from local_agent.mcp_server.server import main as run_mcp_server
from local_agent.recommender import recommend_models
from local_agent.runtime import AgentRuntime
from local_agent.sandbox.base import SandboxLimits
from local_agent.tracing import (
    JsonlTracer,
    latest_files,
    new_trace_path,
    read_jsonl,
    summarize_trace,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Local LLM agent with MCP tools and an eval harness.",
)
console = Console()


def _settings(
    provider: str | None,
    model: str | None,
    base_url: str | None,
    workspace: Path | None,
    max_steps: int | None,
    prompt_version: str | None,
    live: bool = False,
) -> Settings:
    return load_settings(
        provider=provider,
        model=model,
        base_url=base_url,
        workspace=workspace,
        max_steps=max_steps,
        prompt_version=prompt_version,
        live=live,
    )


def _confirm_factory(assume_yes: bool):
    if assume_yes:
        return None

    def _confirm(call: ToolCall) -> bool:
        preview = json.dumps(call.arguments, ensure_ascii=False)
        return typer.confirm(f"Allow mutating tool {call.name}({preview})?", default=False)

    return _confirm


@app.callback()
def _version_callback(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    if version:
        console.print(__version__)
        raise typer.Exit()


@app.command()
def check(
    provider: str | None = typer.Option(None, "--provider", help="ollama | lmstudio | custom"),
    model: str | None = typer.Option(None, "--model"),
    base_url: str | None = typer.Option(None, "--base-url"),
) -> None:
    """Check connectivity to the local LLM server and list models."""
    settings = _settings(provider, model, base_url, None, None, None)
    result = probe_server(settings)
    console.print(f"Provider: [bold]{settings.provider}[/bold]")
    console.print(f"Base URL: {settings.base_url}")
    if not result["ok"]:
        console.print(f"[red]Not reachable:[/red] {result['error']}")
        if result.get("hint"):
            console.print(f"[yellow]Hint:[/yellow] {result['hint']}")
        raise typer.Exit(code=1)
    models = result.get("models") or []
    console.print("[green]Server is reachable.[/green]")
    if models:
        table = Table(title="Available models")
        table.add_column("Model")
        for name in models:
            table.add_row(name)
        console.print(table)
    if result.get("hint"):
        console.print(f"[yellow]Hint:[/yellow] {result['hint']}")
    if settings.model not in models and models:
        console.print(
            f"[yellow]Configured model {settings.model!r} was not in the list. "
            "Pass --model with one of the names above.[/yellow]"
        )


@app.command("email")
def email_cmd(
    list_messages: bool = typer.Option(False, "--list", help="List recent mailbox messages."),
    limit: int = typer.Option(10, "--limit", help="Maximum messages to list."),
) -> None:
    """Check whether a real mailbox is configured and optionally list messages."""
    load_settings()
    status = email_status(connect=True)
    if not status.get("configured"):
        console.print("[yellow]Email is not configured.[/yellow]")
        console.print(status.get("message") or "")
        raise typer.Exit(code=1)
    if not status.get("connected"):
        console.print("[red]Mailbox is configured but the connection failed.[/red]")
        console.print(status.get("message") or status.get("error") or "")
        raise typer.Exit(code=1)
    backend = status.get("backend")
    target = status.get("user") or status.get("maildir") or backend
    console.print(f"[green]Connected[/green] to {backend} mailbox ({target}).")
    if status.get("message_count") is not None:
        console.print(f"Messages in folder: {status['message_count']}")
    if not list_messages:
        return
    payload = list_email(limit=limit)
    items = payload.get("items") or []
    if not items:
        console.print("Mailbox is empty.")
        return
    table = Table(title="Recent mailbox messages")
    table.add_column("UID")
    table.add_column("Date")
    table.add_column("From")
    table.add_column("Subject")
    for item in items:
        table.add_row(
            str(item.get("uid") or ""),
            str(item.get("date") or ""),
            str(item.get("from") or ""),
            str(item.get("subject") or ""),
        )
    console.print(table)


@app.command()
def hardware(
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    workspace: Path | None = typer.Option(None, "--workspace"),
    provider: str | None = typer.Option(None, "--provider", help="ollama | lmstudio | custom"),
    base_url: str | None = typer.Option(None, "--base-url"),
) -> None:
    """Detect CPU, RAM, GPU/VRAM, and recommend local models for agent work."""
    settings = _settings(provider, None, base_url, workspace, None, None)
    snapshot = detect_hardware(settings.workspace)
    installed: list[str] = []
    try:
        probe = probe_server(settings)
        if probe.get("ok"):
            installed = [str(name) for name in (probe.get("models") or [])]
    except Exception:  # noqa: BLE001 - hardware advice should still print if the LLM server is down
        installed = []
    payload = recommend_models(snapshot, installed_models=installed)
    if json_output:
        typer.echo(
            json.dumps(
                {
                    "hardware": snapshot.to_dict(),
                    "tier_label": payload["tier_label"],
                    "hardware_summary": payload["hardware_summary"],
                    "top_pick": payload["top_pick"],
                    "recommendations": payload["recommendations"],
                },
                indent=2,
            )
        )
        return

    hw = snapshot.to_dict()
    console.print("[bold]Detected hardware[/bold]")
    console.print(payload["hardware_summary"])
    console.print(f"Tier: {payload['tier_label']}")
    specs = Table(show_header=False, box=None, pad_edge=False)
    specs.add_column("Field", style="cyan")
    specs.add_column("Value")
    specs.add_row("OS", f"{hw['os_name']} {hw['os_version']} ({hw['arch']})")
    specs.add_row("CPU", f"{hw['cpu_name']} · {hw['cpu_cores_logical']} logical cores")
    specs.add_row(
        "RAM",
        f"{hw['ram_total_gb']:.1f} GB total · {hw['ram_available_gb']:.1f} GB available",
    )
    if hw["gpus"]:
        gpu_bits = []
        for gpu in hw["gpus"]:
            vram = (
                f"{gpu['vram_total_gb']:.1f} GB"
                if gpu.get("vram_total_gb") is not None
                else "VRAM unknown"
            )
            unified = " unified" if gpu.get("unified_memory") else ""
            gpu_bits.append(f"{gpu['name']} ({vram}{unified})")
        specs.add_row("GPU", "; ".join(gpu_bits))
    else:
        specs.add_row("GPU", "None detected")
    specs.add_row("Free disk", f"{hw['disk_free_gb']:.1f} GB")
    specs.add_row("Compute", hw["compute_backend"])
    console.print(specs)

    top = payload.get("top_pick")
    if top:
        console.print()
        console.print(f"[bold]Top pick:[/bold] {top['name']} ({top['ollama_tag']})")
        if top.get("reason"):
            console.print(top["reason"])
        console.print(f"Install: [bold]{top['pull_command']}[/bold]")

    table = Table(title="Recommended local models")
    table.add_column("Model")
    table.add_column("Fit")
    table.add_column("VRAM / RAM")
    table.add_column("Tools")
    table.add_column("Installed")
    table.add_column("Pull")
    for row in payload["recommendations"]:
        marker = "★ " if row.get("recommended") else ""
        table.add_row(
            f"{marker}{row['name']}",
            row["fit_label"],
            f"{row['vram_gb']:.1f} / {row['ram_gb']:.0f} GB",
            row["tool_calling"],
            "yes" if row.get("installed") else "—",
            row["pull_command"],
        )
    console.print(table)


@app.command()
def run(
    task: str = typer.Argument(..., help="Task for the agent to complete."),
    provider: str | None = typer.Option(None, "--provider"),
    model: str | None = typer.Option(None, "--model"),
    base_url: str | None = typer.Option(None, "--base-url"),
    workspace: Path | None = typer.Option(None, "--workspace"),
    max_steps: int | None = typer.Option(None, "--max-steps"),
    prompt_version: str | None = typer.Option(None, "--prompt-version"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip mutating tools."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not confirm mutating tools."),
) -> None:
    """Run the agent end-to-end on a task using MCP tools."""
    settings = _settings(provider, model, base_url, workspace, max_steps, prompt_version)
    result = asyncio.run(_run_once(settings, task, dry_run=dry_run, assume_yes=yes, history=None))
    console.print()
    console.print("[bold]Final answer[/bold]")
    console.print(result.output)
    if result.trace_path:
        console.print(f"\nTrace: {result.trace_path}")
    if result.status != "completed":
        raise typer.Exit(code=1)


@app.command()
def chat(
    provider: str | None = typer.Option(None, "--provider"),
    model: str | None = typer.Option(None, "--model"),
    base_url: str | None = typer.Option(None, "--base-url"),
    workspace: Path | None = typer.Option(None, "--workspace"),
    max_steps: int | None = typer.Option(None, "--max-steps"),
    prompt_version: str | None = typer.Option(None, "--prompt-version"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Start an interactive multi-turn session with tool calling."""
    settings = _settings(provider, model, base_url, workspace, max_steps, prompt_version)
    console.print("Interactive chat. Type [bold]exit[/bold] or [bold]quit[/bold] to stop.")
    history: list[dict] = []
    while True:
        try:
            task = console.input("[bold cyan]you>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not task:
            continue
        if task.lower() in {"exit", "quit"}:
            break
        result = asyncio.run(
            _run_once(settings, task, dry_run=dry_run, assume_yes=yes, history=history)
        )
        console.print(f"[bold green]agent>[/bold green] {result.output}")
        history = [msg for msg in result.messages if msg.get("role") != "system"]


@app.command("mcp-server")
def mcp_server(
    workspace: Path | None = typer.Option(None, "--workspace"),
) -> None:
    """Run the built-in workspace MCP server over stdio."""
    settings = _settings(None, None, None, workspace, None, None)
    os.environ["LOCAL_AGENT_WORKSPACE"] = str(settings.workspace)
    run_mcp_server()


@app.command("eval")
def eval_cmd(
    mock: bool = typer.Option(False, "--mock", help="Use the deterministic mock LLM."),
    limit: int | None = typer.Option(None, "--limit"),
    tag: str | None = typer.Option(None, "--tag"),
    model: str | None = typer.Option(None, "--model"),
    provider: str | None = typer.Option(None, "--provider"),
    base_url: str | None = typer.Option(None, "--base-url"),
    compare: Path | None = typer.Option(None, "--compare", help="Previous eval JSONL to diff."),
    llm_judge: bool = typer.Option(False, "--llm-judge", help="Also grade with an LLM rubric."),
    prompt_version: str | None = typer.Option(None, "--prompt-version"),
    max_steps: int | None = typer.Option(None, "--max-steps"),
) -> None:
    """Run the evaluation suite and write a failure-analysis report."""
    settings = _settings(provider, model, base_url, None, max_steps, prompt_version)
    payload = asyncio.run(
        run_evals(
            settings,
            mock=mock,
            limit=limit,
            tag=tag,
            llm_judge_enabled=llm_judge,
            compare=compare,
        )
    )
    summary = payload["summary"]
    console.print(
        f"Passed {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate']}%). Failed: {summary['failed']}."
    )
    console.print(f"JSONL: {payload['jsonl_path']}")
    console.print(f"Report: {payload['report_path']}")
    if summary["failed"]:
        raise typer.Exit(code=1)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address. Defaults to localhost only."),
    port: int = typer.Option(8765, "--port", help="Port for the local web UI."),
    workspace: Path | None = typer.Option(None, "--workspace"),
    provider: str | None = typer.Option(None, "--provider", help="ollama | lmstudio | custom"),
    model: str | None = typer.Option(None, "--model"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Print the URL without opening a browser."),
) -> None:
    """Launch the local web UI for Agent Studio, workspace, traces, and evals."""
    try:
        import uvicorn
    except ImportError as exc:
        console.print("[red]uvicorn is required for the web UI.[/red] Install with: pip install -e .")
        raise typer.Exit(code=1) from exc

    from local_agent.web.app import create_app

    settings = _settings(provider, model, None, workspace, None, None, live=workspace is None)
    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browse_host}:{port}"
    console.print(f"Local LLM Agent UI: [bold]{url}[/bold]")
    console.print(f"Workspace: {settings.workspace}")
    console.print(f"Provider: {settings.provider} · model: {settings.model}")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        console.print("[yellow]Warning:[/yellow] binding beyond localhost exposes the UI on the network.")
    if not no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(settings), host=host, port=port, log_level="info")


@app.command()
def desktop(
    workspace: Path | None = typer.Option(None, "--workspace"),
    provider: str | None = typer.Option(None, "--provider", help="ollama | lmstudio | custom"),
    model: str | None = typer.Option(None, "--model"),
    port: int = typer.Option(8765, "--port", help="Preferred localhost port for the UI server."),
) -> None:
    """Open the agent dashboard in a native desktop window."""
    from local_agent.desktop import launch_from_cli

    launch_from_cli(workspace=workspace, provider=provider, model=model, port=port)


@app.command()
def logs(
    limit: int = typer.Option(10, "--limit"),
) -> None:
    """Summarize recent agent traces and eval runs."""
    settings = load_settings()
    traces = latest_files(settings.traces_dir, "*.jsonl", limit=limit)
    evals = latest_files(settings.evals_dir, "*.jsonl", limit=limit)
    if not traces and not evals:
        console.print("No traces yet. Run `local-agent run` or `local-agent eval --mock`.")
        return
    if traces:
        table = Table(title="Recent agent traces")
        table.add_column("When")
        table.add_column("Status")
        table.add_column("Model")
        table.add_column("Task")
        for path in traces:
            row = summarize_trace(path)
            task = str(row.get("task") or "")
            table.add_row(
                str(row.get("timestamp") or path.name),
                str(row.get("status") or "?"),
                str(row.get("model") or "?"),
                task[:60],
            )
        console.print(table)
    if evals:
        table = Table(title="Recent eval runs")
        table.add_column("File")
        table.add_column("Passed")
        table.add_column("Failed")
        for path in evals:
            rows = read_jsonl(path)
            final = next((row for row in reversed(rows) if row.get("type") == "final"), {})
            table.add_row(
                path.name,
                str(final.get("passed", "?")),
                str(final.get("failed", "?")),
            )
        console.print(table)


@app.command()
def identity() -> None:
    """Show the persistent agent identity and data directory."""
    settings = load_settings()
    runtime = AgentRuntime(settings)
    payload = runtime.identity.to_dict()
    console.print(f"Agent: [bold]{payload['name']}[/bold] ({payload['agent_id']})")
    console.print(f"Created: {payload['created_at']}")
    console.print(f"Data directory: {runtime.data_dir}")
    console.print(f"Memories: {runtime.memory.count()} · Skills: {len(runtime.skills.list())}")


memory_app = typer.Typer(help="Inspect and edit durable agent memory.")
skills_app = typer.Typer(help="Browse extracted skills.")
schedule_app = typer.Typer(help="Create and run natural-language scheduled jobs.")
subagent_app = typer.Typer(help="Spawn and inspect isolated subagents.")
sandbox_app = typer.Typer(help="Run commands in a sandbox backend.")
backup_app = typer.Typer(help="Back up or restore the agent data directory.")
app.add_typer(memory_app, name="memory")
app.add_typer(skills_app, name="skills")
app.add_typer(schedule_app, name="schedule")
app.add_typer(subagent_app, name="subagent")
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(backup_app, name="backup")


@memory_app.command("list")
def memory_list(limit: int = typer.Option(20, "--limit")) -> None:
    runtime = AgentRuntime(load_settings())
    rows = runtime.memory.list(limit=limit)
    if not rows:
        console.print("No memories yet.")
        return
    table = Table(title="Memories")
    table.add_column("ID")
    table.add_column("Kind")
    table.add_column("Content")
    for item in rows:
        table.add_row(item.id, item.kind, item.content[:80])
    console.print(table)


@memory_app.command("search")
def memory_search(query: str = typer.Argument(...)) -> None:
    runtime = AgentRuntime(load_settings())
    rows = runtime.memory.search(query)
    if not rows:
        console.print("No matching memories.")
        return
    for item in rows:
        console.print(f"[cyan]{item.id}[/cyan] ({item.kind}) {item.content}")


@memory_app.command("add")
def memory_add(
    content: str = typer.Argument(...),
    kind: str = typer.Option("fact", "--kind"),
) -> None:
    runtime = AgentRuntime(load_settings())
    record = runtime.memory.add(content, kind=kind, source="cli")
    console.print(f"Saved memory {record.id}: {record.content}")


@skills_app.command("list")
def skills_list() -> None:
    runtime = AgentRuntime(load_settings())
    rows = runtime.skills.list()
    if not rows:
        console.print("No skills yet.")
        return
    table = Table(title="Skills")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Triggers")
    table.add_column("Uses")
    for skill in rows:
        table.add_row(skill.id, skill.name, ", ".join(skill.triggers), str(skill.success_count))
    console.print(table)


@schedule_app.command("add")
def schedule_add(request: str = typer.Argument(..., help="Plain language, e.g. 'every morning at 8 write a brief'")) -> None:
    runtime = AgentRuntime(load_settings())
    job = runtime.scheduler.add_from_text(request)
    console.print(f"Scheduled {job.id}: {job.prompt} ({job.kind}) next {job.next_run}")


@schedule_app.command("list")
def schedule_list() -> None:
    runtime = AgentRuntime(load_settings())
    jobs = runtime.scheduler.list()
    if not jobs:
        console.print("No scheduled jobs.")
        return
    table = Table(title="Scheduled jobs")
    table.add_column("ID")
    table.add_column("When")
    table.add_column("Kind")
    table.add_column("Prompt")
    table.add_column("Enabled")
    for job in jobs:
        table.add_row(job.id, job.next_run, job.kind, job.prompt[:60], "yes" if job.enabled else "no")
    console.print(table)


@schedule_app.command("tick")
def schedule_tick() -> None:
    """Run any jobs that are due right now."""
    settings = load_settings()
    runtime = AgentRuntime(settings)

    def _runner(prompt: str) -> str:
        result = asyncio.run(_run_once(settings, prompt, dry_run=False, assume_yes=True, history=None))
        return result.output

    runtime.scheduler.runner = _runner
    events = runtime.scheduler.tick()
    if not events:
        console.print("No jobs are due.")
        return
    for event in events:
        console.print(f"{event['job_id']} {event['status']}: {str(event.get('output') or '')[:200]}")


@subagent_app.command("spawn")
def subagent_spawn(task: str = typer.Argument(...)) -> None:
    runtime = AgentRuntime(load_settings())
    record = runtime.subagents.spawn(task)
    console.print(f"Spawned {record.id} in {record.workdir}")


@subagent_app.command("list")
def subagent_list() -> None:
    runtime = AgentRuntime(load_settings())
    rows = runtime.subagents.list()
    if not rows:
        console.print("No subagents.")
        return
    table = Table(title="Subagents")
    table.add_column("ID")
    table.add_column("Status")
    table.add_column("Task")
    table.add_column("Summary")
    for item in rows:
        table.add_row(item.id, item.status, item.task[:40], item.summary[:50])
    console.print(table)


@subagent_app.command("inspect")
def subagent_inspect(subagent_id: str = typer.Argument(...)) -> None:
    runtime = AgentRuntime(load_settings())
    payload = runtime.subagents.inspect(subagent_id)
    console.print_json(data=payload)


@subagent_app.command("run-script")
def subagent_run_script(
    subagent_id: str = typer.Argument(...),
    script: Path = typer.Argument(..., exists=True, readable=True),
) -> None:
    runtime = AgentRuntime(load_settings())
    result = runtime.subagents.run_script(subagent_id, script.name, source=script.read_text(encoding="utf-8"))
    console.print(result["summary"])
    if not result["ok"]:
        raise typer.Exit(code=1)


@subagent_app.command("stop")
def subagent_stop(subagent_id: str = typer.Argument(...)) -> None:
    runtime = AgentRuntime(load_settings())
    record = runtime.subagents.stop(subagent_id)
    console.print(f"{record.id} is {record.status}")


@subagent_app.command("resume")
def subagent_resume(subagent_id: str = typer.Argument(...)) -> None:
    runtime = AgentRuntime(load_settings())
    record = runtime.subagents.resume(subagent_id)
    console.print(f"{record.id} is {record.status}")


@sandbox_app.command("backends")
def sandbox_backends() -> None:
    runtime = AgentRuntime(load_settings())
    table = Table(title="Sandbox backends")
    table.add_column("Name")
    table.add_column("Available")
    table.add_column("Detail")
    for item in runtime.sandbox.backends():
        table.add_row(item["name"], "yes" if item["available"] else "no", item["detail"])
    console.print(table)


@sandbox_app.command("run", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
def sandbox_run(
    command: list[str] = typer.Argument(..., help="Command and arguments to run."),
    backend: str = typer.Option("local", "--backend"),
    timeout: float = typer.Option(30.0, "--timeout"),
) -> None:
    runtime = AgentRuntime(load_settings())
    result = runtime.sandbox.run(command, backend=backend, limits=SandboxLimits(timeout_seconds=timeout))
    if result.stdout:
        console.print(result.stdout)
    if result.stderr:
        console.print(f"[yellow]{result.stderr}[/yellow]")
    if result.error:
        console.print(f"[red]{result.error}[/red]")
    if not result.ok:
        raise typer.Exit(code=1)


@backup_app.command("create")
def backup_create(
    destination: Path | None = typer.Option(None, "--out", help="Zip path or directory."),
    include_workspace: bool = typer.Option(False, "--include-workspace"),
) -> None:
    settings = load_settings()
    payload = create_backup(settings.data_dir, destination, include_workspace=include_workspace)
    console.print(f"Wrote backup to {payload['path']}")


@backup_app.command("restore")
def backup_restore(
    archive: Path = typer.Argument(..., exists=True, readable=True),
    target: Path | None = typer.Option(None, "--data-dir", help="Restore into this data directory."),
) -> None:
    settings = load_settings()
    payload = restore_backup(archive, target or settings.data_dir)
    console.print(f"Restored agent {payload['agent_id']} into {payload['data_dir']}")


@app.command("connectors")
def connectors_cmd() -> None:
    """Show which chat connectors are configured."""
    runtime = AgentRuntime(load_settings())
    table = Table(title="Connectors")
    table.add_column("Name")
    table.add_column("Configured")
    table.add_column("Mode")
    table.add_column("Detail")
    for item in runtime.connector_statuses():
        table.add_row(
            str(item.get("name") or ""),
            "yes" if item.get("configured") else "no",
            str(item.get("mode") or ""),
            str(item.get("detail") or item.get("error") or ""),
        )
    console.print(table)


service_app = typer.Typer(help="Install or remove the background gateway service.")
app.add_typer(service_app, name="service")


@service_app.command("status")
def service_status_cmd() -> None:
    from local_agent.service import service_status

    payload = service_status()
    console.print_json(data=payload)


@service_app.command("install")
def service_install_cmd() -> None:
    from local_agent.service import install_service

    payload = install_service()
    console.print_json(data=payload)
    if not payload.get("ok"):
        raise typer.Exit(code=1)


@service_app.command("uninstall")
def service_uninstall_cmd() -> None:
    from local_agent.service import uninstall_service

    payload = uninstall_service()
    console.print_json(data=payload)


@app.command()
def gateway(
    telegram: bool = typer.Option(True, "--telegram/--no-telegram", help="Start Telegram long polling if a token is set."),
) -> None:
    """Keep the scheduler and optional chat connectors running."""
    settings = load_settings()
    runtime = AgentRuntime(settings)
    runtime.start_background(telegram=telegram)
    console.print(f"Gateway running. Data dir: {runtime.data_dir}")
    for item in runtime.connector_statuses():
        state = "configured" if item.get("configured") else "idle"
        console.print(f"{item.get('name')}: {state}")
    console.print("Press Ctrl+C to stop.")
    try:
        while True:
            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        console.print("\nStopping gateway.")
    finally:
        runtime.stop_background()


async def _run_once(
    settings: Settings,
    task: str,
    *,
    dry_run: bool,
    assume_yes: bool,
    history: list[dict] | None,
):
    tracer = JsonlTracer(
        new_trace_path(settings.traces_dir),
        metadata={
            "model": settings.model,
            "provider": settings.provider,
            "prompt_version": settings.prompt_version,
            "workspace": str(settings.workspace),
            "task": task,
        },
    )
    return await run_live_turn(
        settings,
        task,
        history=history,
        dry_run=dry_run,
        confirm=_confirm_factory(assume_yes),
        progress=lambda message: console.print(f"[dim]{message}[/dim]"),
        tracer=tracer,
        connector="cli",
        chat_id="local",
    )


# Imported by tests that assert mutating tool names stay in sync with the CLI gate.
__all__ = ["app", "MUTATING_TOOLS"]
