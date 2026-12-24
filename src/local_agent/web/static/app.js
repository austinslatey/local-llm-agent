const PRESETS = {
  triage:
    "Triage the inbox, create tasks for every action item, and write a daily brief to notes/daily-brief.md.",
  tasks: "List the current open tasks.",
  search: "Search the notes for Atlas and summarize what you find.",
};

const state = {
  status: null,
  history: [],
  running: false,
  evalCases: [],
  selectedFile: null,
  hardware: null,
};

const $ = (id) => document.getElementById(id);

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("local-agent-theme", theme);
}

function badgeClass(kind) {
  return `badge badge-${kind}`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await response.text();
  let payload = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = { detail: text };
  }
  if (!response.ok) {
    const detail = payload && payload.detail ? payload.detail : response.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

function currentRunOptions() {
  return {
    provider: $("provider-select").value,
    model: $("model-select").value || undefined,
    dry_run: $("dry-run-toggle").checked,
    mock: $("mock-toggle").checked,
  };
}

function renderConnection(status) {
  const badge = $("connection-badge");
  if ($("mock-toggle").checked) {
    badge.className = badgeClass("warn");
    badge.textContent = "Mock mode";
    return;
  }
  if (status && status.connected) {
    const label = status.provider === "lmstudio" ? "LM Studio" : status.provider === "ollama" ? "Ollama" : "Custom LLM";
    badge.className = badgeClass("ok");
    badge.textContent = `${label} connected`;
    return;
  }
  badge.className = badgeClass("bad");
  badge.textContent = status && status.provider === "lmstudio" ? "LM Studio offline" : "Ollama offline";
}

function fillModels(status) {
  const select = $("model-select");
  const models = [...(status.models || [])];
  if (status.model && !models.includes(status.model)) {
    models.unshift(status.model);
  }
  if ($("mock-toggle").checked && !models.includes("mock-llm")) {
    models.unshift("mock-llm");
  }
  select.innerHTML = "";
  for (const name of models.length ? models : [status.model || "local-model"]) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    select.appendChild(option);
  }
  select.value = $("mock-toggle").checked ? "mock-llm" : status.model;
}

function renderTools(tools) {
  const list = $("tool-list");
  list.innerHTML = "";
  if (!tools || !tools.length) {
    const item = document.createElement("li");
    item.textContent = "No tools discovered";
    list.appendChild(item);
    return;
  }
  for (const tool of tools) {
    const item = document.createElement("li");
    item.textContent = tool.name;
    item.title = tool.description || tool.name;
    list.appendChild(item);
  }
}

async function refreshStatus() {
  const params = new URLSearchParams({
    provider: $("provider-select").value,
  });
  const model = $("model-select").value;
  if (model && model !== "mock-llm") {
    params.set("model", model);
  }
  $("connection-badge").textContent = "Checking…";
  $("connection-badge").className = badgeClass("muted");
  try {
    const status = await api(`/api/status?${params.toString()}`);
    state.status = status;
    $("provider-select").value = status.provider;
    $("workspace-path").textContent = status.workspace;
    fillModels(status);
    renderTools(status.tools);
    renderConnection(status);
  } catch (error) {
    $("connection-badge").className = badgeClass("bad");
    $("connection-badge").textContent = "Status error";
    console.error(error);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdown(source) {
  const escaped = escapeHtml(source || "");
  const withCode = escaped.replace(/```([\s\S]*?)```/g, (_, code) => `<pre>${code.trim()}</pre>`);
  return withCode
    .split("\n")
    .map((line) => {
      if (line.startsWith("### ")) return `<h3>${line.slice(4)}</h3>`;
      if (line.startsWith("## ")) return `<h2>${line.slice(3)}</h2>`;
      if (line.startsWith("# ")) return `<h1>${line.slice(2)}</h1>`;
      if (line.startsWith("- ")) return `<li>${inlineMd(line.slice(2))}</li>`;
      if (!line.trim()) return "";
      return `<p>${inlineMd(line)}</p>`;
    })
    .join("");
}

function inlineMd(text) {
  return text
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function pretty(value) {
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch {
      return value;
    }
  }
  return JSON.stringify(value, null, 2);
}

function conversationRoot() {
  const root = $("conversation");
  if (root.querySelector(".empty-state")) {
    root.innerHTML = "";
  }
  return root;
}

function appendUserBubble(prompt) {
  const root = conversationRoot();
  const bubble = document.createElement("article");
  bubble.className = "bubble user";
  bubble.innerHTML = `<p class="role">You</p><div>${escapeHtml(prompt)}</div>`;
  root.appendChild(bubble);
}

function appendToolCard(event) {
  const root = conversationRoot();
  const card = document.createElement("article");
  card.className = "tool-card";
  const latency = event.latency_ms != null ? `${Math.round(event.latency_ms)} ms` : `step ${event.step || "?"}`;
  card.innerHTML = `
    <details open>
      <summary>Tool · ${escapeHtml(event.name || "unknown")} · ${escapeHtml(latency)}</summary>
      <p class="role">Arguments</p>
      <pre>${escapeHtml(pretty(event.arguments || {}))}</pre>
      <p class="role">Result</p>
      <pre>${escapeHtml(pretty(event.result || ""))}</pre>
    </details>
  `;
  root.appendChild(card);
}

function appendAnswer(text, status) {
  const root = conversationRoot();
  const card = document.createElement("article");
  card.className = "answer-card";
  card.innerHTML = `<h3>Agent · ${escapeHtml(status || "completed")}</h3><div>${renderMarkdown(text || "")}</div>`;
  root.appendChild(card);
}

function updateRunMeta(result) {
  $("meta-status").textContent = result.status || "—";
  $("meta-latency").textContent = result.latency_ms != null ? `${Math.round(result.latency_ms)} ms` : "—";
  const usage = result.usage || {};
  $("meta-tokens").textContent = usage.total_tokens != null ? String(usage.total_tokens) : "n/a";
  $("meta-trace").textContent = result.trace_id || "—";
}

async function readSse(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";
    for (const chunk of chunks) {
      const line = chunk.split("\n").find((item) => item.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

async function runAgent() {
  const prompt = $("prompt-input").value.trim();
  if (!prompt || state.running) return;
  state.running = true;
  $("run-button").disabled = true;
  $("run-indicator").className = badgeClass("warn");
  $("run-indicator").textContent = "Running";
  $("meta-status").textContent = "Running";
  appendUserBubble(prompt);

  const payload = {
    prompt,
    history: state.history,
    ...currentRunOptions(),
  };

  try {
    const response = await fetch("/api/run/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok || !response.body) {
      throw new Error("Streaming is unavailable");
    }
    let finalResult = null;
    await readSse(response, (event) => {
      if (event.type === "tool") appendToolCard(event);
      if (event.type === "run_complete") finalResult = event.result;
      if (event.type === "run_error") throw new Error(event.error || "Run failed");
    });
    if (!finalResult) {
      throw new Error("The agent stream ended before a final result arrived.");
    }
    appendAnswer(finalResult.output, finalResult.status);
    updateRunMeta(finalResult);
    state.history = finalResult.history || [];
    $("run-indicator").className = badgeClass(finalResult.status === "completed" ? "ok" : "bad");
    $("run-indicator").textContent = finalResult.status;
    await refreshWorkspace();
    await refreshTraces();
  } catch (error) {
    appendAnswer(error.message, "error");
    $("run-indicator").className = badgeClass("bad");
    $("run-indicator").textContent = "Error";
    $("meta-status").textContent = "Error";
  } finally {
    state.running = false;
    $("run-button").disabled = false;
  }
}

function groupFiles(files) {
  const groups = { inbox: [], notes: [], docs: [], other: [] };
  for (const item of files || []) {
    if (item.type !== "file") continue;
    if (item.path.startsWith("inbox/")) groups.inbox.push(item);
    else if (item.path.startsWith("notes/")) groups.notes.push(item);
    else if (item.path.startsWith("docs/")) groups.docs.push(item);
    else groups.other.push(item);
  }
  return groups;
}

function renderFileTree(files) {
  const tree = $("file-tree");
  tree.innerHTML = "";
  const groups = groupFiles(files);
  for (const [label, items] of Object.entries(groups)) {
    if (!items.length) continue;
    const heading = document.createElement("li");
    heading.className = "dir";
    heading.textContent = label;
    tree.appendChild(heading);
    for (const item of items) {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = item.path;
      button.dataset.path = item.path;
      if (state.selectedFile === item.path) button.classList.add("is-active");
      button.addEventListener("click", () => openFile(item.path));
      row.appendChild(button);
      tree.appendChild(row);
    }
  }
}

async function openFile(path) {
  state.selectedFile = path;
  $("preview-path").textContent = path;
  try {
    const payload = await api(`/api/workspace/file?path=${encodeURIComponent(path)}`);
    const body = $("preview-body");
    body.classList.remove("empty-state");
    if (payload.kind === "markdown") {
      body.innerHTML = renderMarkdown(payload.content || "");
    } else {
      body.innerHTML = `<pre>${escapeHtml(payload.content || "")}</pre>`;
    }
    renderFileTree((await api("/api/workspace")).files);
  } catch (error) {
    $("preview-body").textContent = error.message;
  }
}

function renderTasks(tasks) {
  const list = $("task-list");
  list.innerHTML = "";
  $("task-count").textContent = String(tasks.length);
  for (const task of tasks) {
    const item = document.createElement("li");
    const tags = (task.tags || []).join(", ");
    item.innerHTML = `
      <div>
        <div class="task-title">${escapeHtml(task.title || "")}</div>
        <div class="task-meta">
          <span class="priority-${escapeHtml(task.priority || "medium")}">${escapeHtml(task.priority || "medium")}</span>
          · ${escapeHtml(task.status || "open")}
          · ${escapeHtml(task.id || "")}
          ${tags ? " · " + escapeHtml(tags) : ""}
        </div>
      </div>
    `;
    if (task.status !== "done") {
      const button = document.createElement("button");
      button.className = "btn btn-ghost";
      button.type = "button";
      button.textContent = "Complete";
      button.addEventListener("click", async () => {
        await api(`/api/workspace/tasks/${encodeURIComponent(task.id)}/complete`, { method: "POST" });
        await refreshWorkspace();
      });
      item.appendChild(button);
    }
    list.appendChild(item);
  }
}

async function refreshWorkspace() {
  const payload = await api("/api/workspace");
  renderFileTree(payload.files || []);
  renderTasks(payload.tasks || []);
}

function formatWhen(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

async function refreshTraces() {
  const payload = await api("/api/traces");
  const body = $("trace-table").querySelector("tbody");
  body.innerHTML = "";
  for (const trace of payload.traces || []) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${escapeHtml(formatWhen(trace.timestamp))}</td>
      <td>${escapeHtml(trace.model || "—")}</td>
      <td>${escapeHtml(trace.status || "—")}</td>
      <td>${escapeHtml(String(trace.steps ?? trace.step_count ?? "—"))}</td>
      <td>${trace.latency_ms != null ? Math.round(trace.latency_ms) + " ms" : "—"}</td>
      <td class="clip">${escapeHtml(trace.task || "")}</td>
    `;
    row.addEventListener("click", () => openTrace(trace.id));
    body.appendChild(row);
  }
}

async function openTrace(traceId) {
  const payload = await api(`/api/traces/${encodeURIComponent(traceId)}`);
  $("trace-detail-panel").hidden = false;
  $("trace-detail-id").textContent = payload.id;
  const timeline = $("trace-timeline");
  timeline.innerHTML = "";
  for (const event of payload.events || []) {
    timeline.appendChild(renderTraceEvent(event));
  }
}

function renderTraceEvent(event) {
  const item = document.createElement("li");
  const type = event.type || "event";
  if (type === "tool") {
    item.innerHTML = `
      <strong>Tool · ${escapeHtml(event.name || "unknown")} · step ${escapeHtml(String(event.step || "?"))}</strong>
      <p class="role">Arguments</p>
      <pre>${escapeHtml(pretty(event.arguments || {}))}</pre>
      <p class="role">Result</p>
      <pre>${escapeHtml(pretty(event.result || ""))}</pre>
    `;
    return item;
  }
  if (type === "llm") {
    const calls = (event.tool_calls || []).map((call) => call.name).join(", ") || "final answer";
    item.innerHTML = `
      <strong>LLM · step ${escapeHtml(String(event.step || "?"))} · ${escapeHtml(calls)}</strong>
      <pre>${escapeHtml(event.content || pretty(event.tool_calls || []))}</pre>
    `;
    return item;
  }
  if (type === "final") {
    item.innerHTML = `
      <strong>Final · ${escapeHtml(event.status || "completed")}</strong>
      <pre>${escapeHtml(event.output || "")}</pre>
    `;
    return item;
  }
  if (type === "start" || type === "trace_header") {
    item.innerHTML = `
      <strong>${escapeHtml(type)}</strong>
      <pre>${escapeHtml(event.task || event.model || pretty({ model: event.model, workspace: event.workspace }))}</pre>
    `;
    return item;
  }
  item.innerHTML = `<strong>${escapeHtml(type)}</strong><pre>${escapeHtml(pretty(event))}</pre>`;
  return item;
}

function renderEvalSummary(summary, cases, report, runId) {
  $("stat-pass-rate").textContent = summary ? `${summary.pass_rate}%` : "—";
  $("stat-passed").textContent = summary ? String(summary.passed) : "—";
  $("stat-failed").textContent = summary ? String(summary.failed) : "—";
  $("stat-total").textContent = summary ? String(summary.total) : "—";
  const bars = $("tag-bars");
  bars.innerHTML = "";
  const byCategory = (summary && summary.by_category) || {};
  for (const [name, bucket] of Object.entries(byCategory)) {
    const rate = bucket.total ? Math.round((bucket.passed / bucket.total) * 100) : 0;
    const row = document.createElement("div");
    row.className = "tag-bar";
    row.innerHTML = `
      <span>${escapeHtml(name)}</span>
      <div class="track"><div class="fill" style="width:${rate}%"></div></div>
      <span>${rate}%</span>
    `;
    bars.appendChild(row);
  }
  state.evalCases = cases || [];
  renderEvalCases();
  $("eval-report").textContent = report || "No report yet.";
  $("eval-run-id").textContent = runId || "";
}

function renderEvalCases() {
  const needle = $("eval-filter").value.trim().toLowerCase();
  const body = $("eval-table").querySelector("tbody");
  body.innerHTML = "";
  for (const row of state.evalCases) {
    const haystack = `${row.id} ${row.category} ${row.task} ${(row.called_tools || []).join(" ")}`.toLowerCase();
    if (needle && !haystack.includes(needle)) continue;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(row.id || "")}</td>
      <td>${escapeHtml(row.category || "")}</td>
      <td class="${row.passed ? "pass" : "fail"}">${row.passed ? "pass" : "fail"}</td>
      <td>${escapeHtml((row.called_tools || []).join(", ") || "—")}</td>
      <td>${escapeHtml(row.task || "")}</td>
    `;
    body.appendChild(tr);
  }
}

async function refreshEvals() {
  const payload = await api("/api/evals");
  const tagSelect = $("eval-tag");
  const current = tagSelect.value;
  tagSelect.innerHTML = `<option value="">All tags</option>`;
  const tags = [...new Set(payload.tags || [])].sort();
  for (const tag of tags) {
    const option = document.createElement("option");
    option.value = tag;
    option.textContent = tag;
    tagSelect.appendChild(option);
  }
  tagSelect.value = current;
  const body = $("eval-history").querySelector("tbody");
  body.innerHTML = "";
  for (const run of payload.runs || []) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${escapeHtml(formatWhen(run.timestamp))}</td>
      <td>${escapeHtml(run.model || "—")}</td>
      <td>${escapeHtml(String(run.pass_rate))}%</td>
      <td>${escapeHtml(String(run.passed))}</td>
      <td>${escapeHtml(String(run.failed))}</td>
    `;
    row.addEventListener("click", async () => {
      const detail = await api(`/api/evals/${encodeURIComponent(run.id)}`);
      renderEvalSummary(detail, detail.cases, detail.report, detail.id);
    });
    body.appendChild(row);
  }
  if ((payload.runs || []).length && !state.evalCases.length) {
    const detail = await api(`/api/evals/${encodeURIComponent(payload.runs[0].id)}`);
    renderEvalSummary(detail, detail.cases, detail.report, detail.id);
  }
}

async function runEvals(mock) {
  $("eval-mock").disabled = true;
  $("eval-live").disabled = true;
  $("stat-pass-rate").textContent = "…";
  $("stat-passed").textContent = "…";
  $("stat-failed").textContent = "…";
  $("stat-total").textContent = "…";
  $("tag-bars").innerHTML = "";
  $("eval-table").querySelector("tbody").innerHTML = "";
  $("eval-report").textContent = mock ? "Running mock evals…" : "Running live evals…";
  try {
    const limitValue = $("eval-limit").value;
    const payload = await api("/api/evals/run", {
      method: "POST",
      body: JSON.stringify({
        mock,
        tag: $("eval-tag").value || null,
        limit: limitValue ? Number(limitValue) : null,
        provider: $("provider-select").value,
        model: $("model-select").value === "mock-llm" ? undefined : $("model-select").value,
      }),
    });
    renderEvalSummary(payload.summary, payload.results, payload.report, payload.id);
    await refreshEvals();
  } catch (error) {
    $("eval-report").textContent = error.message;
  } finally {
    $("eval-mock").disabled = false;
    $("eval-live").disabled = false;
  }
}

function fitBadgeClass(fit) {
  return `badge badge-fit-${fit || "cpu_only"}`;
}

function toolBadgeClass(rating) {
  return `badge badge-tools-${rating || "basic"}`;
}

function fitShortLabel(fit) {
  return (
    {
      gpu_fast: "GPU Fast",
      hybrid: "Hybrid",
      cpu_only: "CPU Only",
      too_large: "Too Large",
    }[fit] || fit || "Unknown"
  );
}

function formatGb(value, digits = 1) {
  return value == null || Number.isNaN(Number(value)) ? "—" : `${Number(value).toFixed(digits)} GB`;
}

function primaryGpu(hardware) {
  const gpus = (hardware && hardware.gpus) || [];
  if (!gpus.length) return null;
  return [...gpus].sort((a, b) => (b.vram_total_gb || 0) - (a.vram_total_gb || 0))[0];
}

async function copyText(value, button) {
  const text = String(value || "");
  try {
    await navigator.clipboard.writeText(text);
    if (button) {
      const previous = button.textContent;
      button.textContent = "Copied";
      setTimeout(() => {
        button.textContent = previous;
      }, 1200);
    }
  } catch (error) {
    console.error(error);
  }
}

function selectStudioModel(tag) {
  if (!tag) return;
  const select = $("model-select");
  const exists = [...select.options].some((option) => option.value === tag);
  if (!exists) {
    const option = document.createElement("option");
    option.value = tag;
    option.textContent = tag;
    select.appendChild(option);
  }
  select.value = tag;
  $("mock-toggle").checked = false;
  renderConnection(state.status);
  switchTab("studio");
}

function renderHardware(payload) {
  state.hardware = payload;
  const hardware = payload.hardware || {};
  const gpu = primaryGpu(hardware);
  $("hardware-summary").textContent = payload.summary || "Hardware detected.";
  $("hardware-tier").textContent = payload.tier_label || "";
  if (gpu) {
    const vram = gpu.vram_total_gb != null ? formatGb(gpu.vram_total_gb) : "VRAM unknown";
    $("hw-gpu").textContent = `${gpu.name} · ${vram}`;
  } else {
    $("hw-gpu").textContent = "No discrete GPU";
  }
  $("hw-ram").textContent = `${formatGb(hardware.ram_total_gb)} total · ${formatGb(hardware.ram_available_gb)} free`;
  $("hw-cpu").textContent = hardware.cpu_name
    ? `${hardware.cpu_name} · ${hardware.cpu_cores_logical || "?"} cores`
    : "—";
  $("hw-disk").textContent = formatGb(hardware.disk_free_gb);
  $("hw-backend").textContent = (hardware.compute_backend || "cpu").toUpperCase();

  const top = payload.top_pick;
  const banner = $("top-pick-banner");
  if (top) {
    banner.hidden = false;
    $("top-pick-name").textContent = `${top.name} · ${top.ollama_tag}`;
    $("top-pick-reason").textContent = top.reason || top.summary || "";
    $("top-pick-pull").textContent = top.pull_command || `ollama pull ${top.ollama_tag}`;
    $("top-pick-fit").className = fitBadgeClass(top.fit);
    $("top-pick-fit").textContent = fitShortLabel(top.fit);
    $("use-top-pick").dataset.tag = top.ollama_tag;
    $("copy-top-pick").dataset.command = top.pull_command || `ollama pull ${top.ollama_tag}`;
  } else {
    banner.hidden = true;
  }
  renderModelRecs();
}

function renderModelRecs() {
  const root = $("model-recs");
  const payload = state.hardware;
  const rows = (payload && payload.recommendations) || [];
  const needle = ($("model-filter").value || "").trim().toLowerCase();
  const fitFilter = $("fit-filter").value;
  root.innerHTML = "";
  const visible = rows.filter((row) => {
    if (fitFilter && row.fit !== fitFilter) return false;
    const haystack = `${row.name} ${row.ollama_tag} ${row.category} ${row.summary} ${row.tool_calling}`.toLowerCase();
    return !needle || haystack.includes(needle);
  });
  if (!visible.length) {
    root.innerHTML = '<div class="empty-state">No models match this filter.</div>';
    return;
  }
  for (const row of visible) {
    const card = document.createElement("article");
    card.className = `model-card${row.recommended ? " is-top" : ""}`;
    card.innerHTML = `
      <div class="model-card-head">
        <h3>${escapeHtml(row.name || row.ollama_tag || "Model")}</h3>
        <div class="model-card-meta">
          <span class="${fitBadgeClass(row.fit)}">${escapeHtml(fitShortLabel(row.fit))}</span>
          <span class="${toolBadgeClass(row.tool_calling)}">${escapeHtml(row.tool_calling || "basic")} tools</span>
          ${row.installed ? '<span class="badge badge-ok">Installed</span>' : ""}
          ${row.recommended ? '<span class="badge badge-ok">Top pick</span>' : ""}
        </div>
      </div>
      <p>${escapeHtml(row.summary || "")}</p>
      <div class="model-card-meta">
        <span class="badge badge-muted">${escapeHtml(row.category || "")}</span>
        <span class="badge badge-muted">${escapeHtml(String(row.params_b))}B · ${escapeHtml(row.quantization || "Q4_K_M")}</span>
        <span class="badge badge-muted">VRAM ${escapeHtml(formatGb(row.vram_gb))} · RAM ${escapeHtml(formatGb(row.ram_gb, 0))}</span>
      </div>
      <div class="model-card-actions">
        <code>${escapeHtml(row.pull_command || `ollama pull ${row.ollama_tag}`)}</code>
        <button class="btn btn-ghost copy-pull" type="button">Copy pull</button>
        <button class="btn btn-secondary use-model" type="button">Use Model</button>
      </div>
    `;
    card.querySelector(".copy-pull").addEventListener("click", (event) => {
      copyText(row.pull_command || `ollama pull ${row.ollama_tag}`, event.currentTarget);
    });
    card.querySelector(".use-model").addEventListener("click", () => selectStudioModel(row.ollama_tag));
    root.appendChild(card);
  }
}

async function refreshHardware() {
  $("hardware-summary").textContent = "Detecting CPU, RAM, GPU, and free disk…";
  try {
    const payload = await api("/api/hardware");
    renderHardware(payload);
  } catch (error) {
    $("hardware-summary").textContent = error.message;
    $("model-recs").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

function switchTab(name) {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.classList.toggle("is-active", tab.dataset.tab === name);
  }
  for (const view of document.querySelectorAll(".view")) {
    view.classList.toggle("is-active", view.id === `view-${name}`);
  }
  if (name === "workspace") refreshWorkspace();
  if (name === "traces") refreshTraces();
  if (name === "evals") refreshEvals();
  if (name === "hardware") refreshHardware();
}

function bindEvents() {
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    setTheme(next);
  });
  $("refresh-status").addEventListener("click", refreshStatus);
  $("provider-select").addEventListener("change", refreshStatus);
  $("mock-toggle").addEventListener("change", () => {
    renderConnection(state.status);
    if (state.status) fillModels(state.status);
  });
  $("run-button").addEventListener("click", runAgent);
  $("prompt-input").addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") runAgent();
  });
  $("clear-chat").addEventListener("click", () => {
    state.history = [];
    $("conversation").innerHTML =
      '<div class="empty-state">Run a preset or write a prompt. Tool calls expand to show JSON arguments, results, and step latency.</div>';
    $("run-indicator").className = badgeClass("muted");
    $("run-indicator").textContent = "Ready";
  });
  for (const chip of document.querySelectorAll("[data-preset]")) {
    chip.addEventListener("click", () => {
      $("prompt-input").value = PRESETS[chip.dataset.preset];
      $("prompt-input").focus();
    });
  }
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  }
  $("refresh-workspace").addEventListener("click", refreshWorkspace);
  $("refresh-traces").addEventListener("click", refreshTraces);
  $("refresh-evals").addEventListener("click", refreshEvals);
  $("refresh-hardware").addEventListener("click", refreshHardware);
  $("model-filter").addEventListener("input", renderModelRecs);
  $("fit-filter").addEventListener("change", renderModelRecs);
  $("copy-top-pick").addEventListener("click", (event) => {
    copyText($("copy-top-pick").dataset.command || $("top-pick-pull").textContent, event.currentTarget);
  });
  $("use-top-pick").addEventListener("click", () => {
    selectStudioModel($("use-top-pick").dataset.tag);
  });
  $("eval-mock").addEventListener("click", () => runEvals(true));
  $("eval-live").addEventListener("click", () => runEvals(false));
  $("eval-filter").addEventListener("input", renderEvalCases);
  $("task-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const tags = $("task-tags")
      .value.split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    await api("/api/workspace/tasks", {
      method: "POST",
      body: JSON.stringify({
        title: $("task-title").value,
        priority: $("task-priority").value,
        tags,
      }),
    });
    $("task-form").reset();
    $("task-priority").value = "medium";
    await refreshWorkspace();
  });
}

async function boot() {
  setTheme(localStorage.getItem("local-agent-theme") || "dark");
  bindEvents();
  await refreshStatus();
  await refreshWorkspace();
}

boot();
