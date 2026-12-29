async function refreshAgent() {
  const identity = $("agent-identity");
  if (!identity) return;
  try {
    const payload = await api("/api/agent");
    $("agent-name").textContent = payload.identity?.name || "Local Agent";
    $("agent-id").textContent = payload.identity?.agent_id || "—";
    $("agent-data-dir").textContent = payload.data_dir || "—";
    const telegram = payload.telegram || {};
    $("agent-telegram").textContent = telegram.configured
      ? telegram.running
        ? "Long polling"
        : "Configured"
      : "Not configured";
    const service = payload.service || {};
    $("agent-service").textContent = service.installed ? `Installed (${service.platform})` : "Not installed";
    const connectors = payload.connectors || [];
    const connectorRoot = $("connector-list");
    if (connectorRoot) {
      connectorRoot.className = "agent-list";
      connectorRoot.innerHTML = connectors
        .map(
          (item) =>
            `<article class="agent-card"><strong>${escapeHtml(item.name || "")}</strong><p>${item.configured ? "configured" : "idle"} · ${escapeHtml(item.mode || "")}</p></article>`
        )
        .join("");
    }
    renderAgentList("memory-list", payload.memory_count ? null : [], "No memories yet.");
    const query = ($("memory-query")?.value || "").trim();
    const memories = await api(`/api/memory${query ? `?q=${encodeURIComponent(query)}` : ""}`);
    renderMemoryList(memories.items || []);
    renderSkills(payload.skills || []);
    renderJobs(payload.jobs || [], payload.notifications || []);
    renderSubagents(payload.subagents || []);
    const backends = payload.sandbox || [];
    $("sandbox-backends").textContent = backends
      .map((item) => `${item.name}: ${item.available ? "ready" : "unavailable"}`)
      .join(" · ");
  } catch (error) {
    $("agent-data-dir").textContent = error.message;
  }
}

function renderAgentList(id, items, empty) {
  const root = $(id);
  if (!root) return;
  if (!items || !items.length) {
    root.className = "agent-list empty-state";
    root.textContent = empty;
  }
}

function renderMemoryList(items) {
  const root = $("memory-list");
  if (!items.length) {
    root.className = "agent-list empty-state";
    root.textContent = "No memories yet.";
    return;
  }
  root.className = "agent-list";
  root.innerHTML = items
    .map(
      (item) =>
        `<article class="agent-card"><strong>${escapeHtml(item.kind)}</strong><p>${escapeHtml(item.content)}</p><button class="btn btn-ghost memory-delete" data-id="${escapeHtml(item.id)}" type="button">Delete</button></article>`
    )
    .join("");
  for (const button of root.querySelectorAll(".memory-delete")) {
    button.addEventListener("click", async () => {
      await api(`/api/memory/${button.dataset.id}`, { method: "DELETE" });
      refreshAgent();
    });
  }
}

function renderSkills(items) {
  const root = $("skills-list");
  if (!items.length) {
    root.className = "agent-list empty-state";
    root.textContent = "No skills yet.";
    return;
  }
  root.className = "agent-list";
  root.innerHTML = items
    .map(
      (item) =>
        `<article class="agent-card"><strong>${escapeHtml(item.name)}</strong><p>${escapeHtml((item.triggers || []).join(", "))}</p></article>`
    )
    .join("");
}

function renderJobs(items, notifications) {
  const root = $("jobs-list");
  if (!items.length) {
    root.className = "agent-list empty-state";
    root.textContent = "No jobs yet.";
  } else {
    root.className = "agent-list";
    root.innerHTML = items
      .map(
        (item) =>
          `<article class="agent-card"><strong>${escapeHtml(item.prompt)}</strong><p>${escapeHtml(item.kind)} · next ${escapeHtml(item.next_run)}</p><button class="btn btn-ghost job-delete" data-id="${escapeHtml(item.id)}" type="button">Delete</button></article>`
      )
      .join("");
    for (const button of root.querySelectorAll(".job-delete")) {
      button.addEventListener("click", async () => {
        await api(`/api/jobs/${button.dataset.id}`, { method: "DELETE" });
        refreshAgent();
      });
    }
  }
  const notes = (notifications || []).filter((item) => item.notify).slice(-3);
  $("job-notes").textContent = notes.length
    ? notes.map((item) => `${item.job_id}: ${item.status}`).join(" · ")
    : "Notifications stay quiet unless a job fails or returns a meaningful result.";
}

function renderSubagents(items) {
  const root = $("subagents-list");
  if (!items.length) {
    root.className = "agent-list empty-state";
    root.textContent = "No subagents yet.";
    return;
  }
  root.className = "agent-list";
  root.innerHTML = items
    .map(
      (item) =>
        `<article class="agent-card"><strong>${escapeHtml(item.id)}</strong> · ${escapeHtml(item.status)}<p>${escapeHtml(item.task)}</p><p>${escapeHtml(item.summary || "")}</p><div class="action-row"><button class="btn btn-ghost subagent-stop" data-id="${escapeHtml(item.id)}" type="button">Stop</button><button class="btn btn-ghost subagent-resume" data-id="${escapeHtml(item.id)}" type="button">Resume</button></div></article>`
    )
    .join("");
  for (const button of root.querySelectorAll(".subagent-stop")) {
    button.addEventListener("click", async () => {
      await api(`/api/subagents/${button.dataset.id}/stop`, { method: "POST", body: "{}" });
      refreshAgent();
    });
  }
  for (const button of root.querySelectorAll(".subagent-resume")) {
    button.addEventListener("click", async () => {
      await api(`/api/subagents/${button.dataset.id}/resume`, { method: "POST", body: "{}" });
      refreshAgent();
    });
  }
}

function bindAgentEvents() {
  if (!$("refresh-agent")) return;
  $("refresh-agent").addEventListener("click", refreshAgent);
  $("memory-search").addEventListener("click", async () => {
    const query = $("memory-query").value.trim();
    const payload = await api(`/api/memory${query ? `?q=${encodeURIComponent(query)}` : ""}`);
    renderMemoryList(payload.items || []);
  });
  $("memory-add").addEventListener("click", async () => {
    const content = $("memory-content").value.trim();
    if (!content) return;
    await api("/api/memory", { method: "POST", body: JSON.stringify({ content }) });
    $("memory-content").value = "";
    refreshAgent();
  });
  $("job-add").addEventListener("click", async () => {
    const request = $("job-request").value.trim();
    if (!request) return;
    try {
      await api("/api/jobs", { method: "POST", body: JSON.stringify({ request }) });
      $("job-request").value = "";
      refreshAgent();
    } catch (error) {
      $("job-notes").textContent = error.message;
    }
  });
  $("job-tick").addEventListener("click", async () => {
    await api("/api/jobs/tick", { method: "POST", body: "{}" });
    refreshAgent();
  });
  $("subagent-spawn").addEventListener("click", async () => {
    const task = $("subagent-task").value.trim();
    if (!task) return;
    await api("/api/subagents", { method: "POST", body: JSON.stringify({ task }) });
    $("subagent-task").value = "";
    refreshAgent();
  });
  $("sandbox-run").addEventListener("click", async () => {
    const raw = $("sandbox-command").value.trim();
    if (!raw) return;
    const command = raw.split(/\s+/);
    const payload = await api("/api/sandbox/run", {
      method: "POST",
      body: JSON.stringify({ command, backend: "local" }),
    });
    $("sandbox-output").textContent = payload.stdout || payload.stderr || payload.error || JSON.stringify(payload, null, 2);
  });
  $("backup-create").addEventListener("click", async () => {
    const payload = await api("/api/backup", { method: "POST", body: "{}" });
    $("backup-status").textContent = payload.path ? `Backup written to ${payload.path}` : "Backup failed.";
  });
  $("service-install")?.addEventListener("click", async () => {
    await api("/api/service/install", { method: "POST", body: "{}" });
    refreshAgent();
  });
  $("service-uninstall")?.addEventListener("click", async () => {
    await api("/api/service/uninstall", { method: "POST", body: "{}" });
    refreshAgent();
  });
  $("backup-restore").addEventListener("click", async () => {
    const path = $("restore-path").value.trim();
    if (!path) return;
    try {
      const payload = await api("/api/restore", { method: "POST", body: JSON.stringify({ path }) });
      $("backup-status").textContent = `Restored ${payload.agent_id} into ${payload.data_dir}`;
      refreshAgent();
    } catch (error) {
      $("backup-status").textContent = error.message;
    }
  });
}

document.addEventListener("studio:agent", refreshAgent);
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bindAgentEvents);
} else {
  bindAgentEvents();
}
