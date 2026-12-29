const PRESETS = {
  unread: "Summarize my unread emails.",
  reply: "What needs a reply today?",
  tasks: "List my open tasks.",
};

const CONTEXT_WINDOWS = {
  auto: 8192,
  4096: 4096,
  8192: 8192,
  16384: 16384,
  32768: 32768,
  65536: 65536,
  131072: 131072,
  262144: 262144,
};

const state = {
  status: null,
  history: [],
  running: false,
  evalCases: [],
  selectedFile: null,
  hardware: null,
  update: null,
  pendingTools: [],
  thinkingCard: null,
  contextWindowKey: localStorage.getItem("local-agent-context-window") || "auto",
  compactAt: Number(localStorage.getItem("local-agent-compact-at") || 0) || null,
  contextUsage: null,
  settingsPane: "email",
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

function selectedContextWindow() {
  const key = String(state.contextWindowKey || "auto");
  return CONTEXT_WINDOWS[key] || 8192;
}

function selectedCompactAt() {
  const windowSize = selectedContextWindow();
  const custom = Number(state.compactAt || $("compact-at-input")?.value || 0);
  if (custom > 0) return Math.min(windowSize, Math.max(512, custom));
  return Math.round(windowSize * 0.85);
}

function currentRunOptions() {
  return {
    provider: $("provider-select").value,
    model: $("model-select").value || undefined,
    dry_run: $("dry-run-toggle").checked,
    mock: false,
    context_window: selectedContextWindow(),
    compact_at_tokens: selectedCompactAt(),
  };
}

function renderConnection(status) {
  const badge = $("connection-badge");
  if (status && status.connected) {
    const label = status.provider === "lmstudio" ? "LM Studio" : status.provider === "ollama" ? "Ollama" : "Custom LLM";
    badge.className = badgeClass("ok");
    badge.textContent = `${label} connected`;
    return;
  }
  badge.className = badgeClass("bad");
  badge.textContent = status && status.provider === "lmstudio" ? "LM Studio offline" : "Ollama offline";
}

function fillModelSelect(select, status) {
  if (!select) return;
  const models = [...(status.models || [])];
  if (status.model && !models.includes(status.model)) {
    models.unshift(status.model);
  }
  const previous = select.value;
  select.innerHTML = "";
  for (const name of models.length ? models : [status.model || "local-model"]) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    select.appendChild(option);
  }
  const preferred = previous || status.model;
  if ([...select.options].some((option) => option.value === preferred)) {
    select.value = preferred;
  } else {
    select.value = status.model;
  }
}

function fillModels(status) {
  fillModelSelect($("model-select"), status);
  fillModelSelect($("studio-model-select"), status);
  if ($("studio-provider-select")) {
    $("studio-provider-select").value = $("provider-select").value;
  }
}

function syncProvider(fromStudio) {
  if (fromStudio && $("studio-provider-select")) {
    $("provider-select").value = $("studio-provider-select").value;
  } else if ($("studio-provider-select")) {
    $("studio-provider-select").value = $("provider-select").value;
  }
}

function syncModel(fromStudio) {
  const source = fromStudio ? $("studio-model-select") : $("model-select");
  const target = fromStudio ? $("model-select") : $("studio-model-select");
  if (!source || !target) return;
  if (![...target.options].some((option) => option.value === source.value)) {
    const option = document.createElement("option");
    option.value = source.value;
    option.textContent = source.value;
    target.appendChild(option);
  }
  target.value = source.value;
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
  if (model) {
    params.set("model", model);
  }
  $("connection-badge").textContent = "Checking…";
  $("connection-badge").className = badgeClass("muted");
  try {
    const status = await api(`/api/status?${params.toString()}`);
    state.status = status;
    $("provider-select").value = status.provider;
    if ($("studio-provider-select")) $("studio-provider-select").value = status.provider;
    $("workspace-path").textContent = status.workspace;
    if (status.version) {
      $("app-version").textContent = `v${status.version}`;
    }
    fillModels(status);
    renderTools(status.tools);
    renderConnection(status);
    if ($("settings-workspace")) $("settings-workspace").value = status.workspace || "";
    if ($("settings-base-url") && !$("settings-base-url").value) {
      $("settings-base-url").value = status.base_url || "";
    }
    renderEmailStatus(status.email, status.google);
    refreshContextUsage();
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
  const fences = [];
  const withFences = escaped.replace(/```([\s\S]*?)```/g, (_, code) => {
    fences.push(`<pre><code>${code.replace(/^\w*\n/, "").trim()}</code></pre>`);
    return `\u0000FENCE${fences.length - 1}\u0000`;
  });
  const html = [];
  let listType = null;
  const closeList = () => {
    if (listType) {
      html.push(listType === "ol" ? "</ol>" : "</ul>");
      listType = null;
    }
  };
  for (const rawLine of withFences.split("\n")) {
    const fenceMatch = rawLine.match(/^\u0000FENCE(\d+)\u0000$/);
    if (fenceMatch) {
      closeList();
      html.push(fences[Number(fenceMatch[1])]);
      continue;
    }
    const line = rawLine;
    if (line.startsWith("### ")) {
      closeList();
      html.push(`<h3>${inlineMd(line.slice(4))}</h3>`);
    } else if (line.startsWith("## ")) {
      closeList();
      html.push(`<h2>${inlineMd(line.slice(3))}</h2>`);
    } else if (line.startsWith("# ")) {
      closeList();
      html.push(`<h1>${inlineMd(line.slice(2))}</h1>`);
    } else if (/^\s*[-*] /.test(line)) {
      if (listType !== "ul") {
        closeList();
        html.push("<ul>");
        listType = "ul";
      }
      html.push(`<li>${inlineMd(line.replace(/^\s*[-*] /, ""))}</li>`);
    } else if (/^\s*\d+\. /.test(line)) {
      if (listType !== "ol") {
        closeList();
        html.push("<ol>");
        listType = "ol";
      }
      html.push(`<li>${inlineMd(line.replace(/^\s*\d+\. /, ""))}</li>`);
    } else if (!line.trim()) {
      closeList();
    } else {
      closeList();
      html.push(`<p>${inlineMd(line)}</p>`);
    }
  }
  closeList();
  return html.join("");
}

function inlineMd(text) {
  return text
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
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

function emptyChatMarkup() {
  return `
    <div class="empty-state chat-empty">
      <p>Ask about your live inbox, tasks, or workspace. Connect Gmail in Settings if email is not linked yet.</p>
      <div class="preset-row" id="chat-suggestions">
        <button class="chip" data-preset="unread" type="button">Summarize my unread emails</button>
        <button class="chip" data-preset="reply" type="button">What needs a reply today?</button>
        <button class="chip" data-preset="tasks" type="button">List my open tasks</button>
      </div>
    </div>
  `;
}

function bindPresetChips(root = document) {
  for (const chip of root.querySelectorAll("[data-preset]")) {
    chip.addEventListener("click", () => {
      $("prompt-input").value = PRESETS[chip.dataset.preset];
      runAgent();
    });
  }
}

function scrollConversation() {
  const root = $("conversation");
  root.scrollTop = root.scrollHeight;
}

function bubbleHead(role, copyLabel, getText) {
  const head = document.createElement("div");
  head.className = "bubble-head";
  const label = document.createElement("p");
  label.className = "role";
  label.textContent = role;
  const button = document.createElement("button");
  button.className = "btn btn-ghost copy-chat";
  button.type = "button";
  button.textContent = copyLabel;
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    copyText(getText(), event.currentTarget);
  });
  head.append(label, button);
  return head;
}

function thinkingCopyText(card) {
  const step = (card.querySelector(".thinking-step")?.textContent || "").trim();
  const block = card.querySelector(".thinking-text");
  const thinking = block && !block.hidden ? block.textContent.trim() : "";
  return [step, thinking].filter(Boolean).join("\n\n");
}

function appendUserBubble(prompt) {
  const root = conversationRoot();
  const bubble = document.createElement("article");
  bubble.className = "bubble user";
  bubble.dataset.copyText = prompt;
  bubble.appendChild(bubbleHead("You", "Copy prompt", () => bubble.dataset.copyText || ""));
  const body = document.createElement("div");
  body.innerHTML = escapeHtml(prompt).replaceAll("\n", "<br>");
  bubble.appendChild(body);
  root.appendChild(bubble);
  scrollConversation();
}

function appendThinkingCard() {
  const root = conversationRoot();
  const card = document.createElement("article");
  card.className = "thinking-card is-running";
  card.appendChild(bubbleHead("Thinking", "Copy thinking", () => thinkingCopyText(card)));
  const step = document.createElement("p");
  step.className = "thinking-step";
  step.textContent = "Waiting on the model…";
  const text = document.createElement("pre");
  text.className = "thinking-text";
  text.hidden = true;
  card.append(step, text);
  root.appendChild(card);
  state.thinkingCard = card;
  scrollConversation();
}

function updateThinkingStep(message) {
  const text = (message || "").trim();
  if (!text) return;
  $("meta-status").textContent = text;
  const card = state.thinkingCard;
  if (!card) return;
  const step = card.querySelector(".thinking-step");
  if (step) step.textContent = text;
}

function appendThinkingText(content) {
  const text = (content || "").trim();
  const card = state.thinkingCard;
  if (!text || !card) return;
  const block = card.querySelector(".thinking-text");
  if (!block) return;
  const previous = block.hidden ? "" : block.textContent.trim();
  block.hidden = false;
  block.textContent = previous ? `${previous}\n\n${text}` : text;
  scrollConversation();
}

function finishThinkingCard(status) {
  const card = state.thinkingCard;
  if (!card) return;
  card.classList.remove("is-running");
  const step = card.querySelector(".thinking-step");
  if (!step) return;
  if (status && status !== "completed") {
    step.textContent = `Run ${status}`;
    return;
  }
  if (!step.textContent || step.textContent === "Waiting on the model…") {
    step.textContent = "Run finished";
  }
}

function toolResultCount(event) {
  try {
    const parsed = typeof event.result === "string" ? JSON.parse(event.result) : event.result;
    if (parsed && Array.isArray(parsed.tasks)) return `${parsed.tasks.length} items`;
    if (parsed && Array.isArray(parsed.files)) return `${parsed.files.length} items`;
    if (parsed && Array.isArray(parsed.items)) return `${parsed.items.length} items`;
    if (parsed && Array.isArray(parsed.hits)) return `${parsed.hits.length} items`;
  } catch {
    return "";
  }
  return "";
}

function appendPendingTools(toolCalls) {
  const root = conversationRoot();
  for (const call of toolCalls || []) {
    const pill = document.createElement("article");
    pill.className = "tool-pill is-running";
    pill.dataset.toolName = call.name || "tool";
    pill.innerHTML = `<span>⏳ Running ${escapeHtml(call.name || "tool")}…</span>`;
    root.appendChild(pill);
    state.pendingTools.push(pill);
  }
  scrollConversation();
}

function appendToolCard(event) {
  const root = conversationRoot();
  const pendingIndex = state.pendingTools.findIndex(
    (pill) => pill.dataset.toolName === (event.name || "tool")
  );
  if (pendingIndex >= 0) {
    state.pendingTools[pendingIndex].remove();
    state.pendingTools.splice(pendingIndex, 1);
  }
  const card = document.createElement("article");
  card.className = "tool-card";
  const count = toolResultCount(event);
  const label = `✓ Used ${event.name || "unknown"}${count ? " · " + count : ""}`;
  card.innerHTML = `
    <details>
      <summary>${escapeHtml(label)}</summary>
      <p class="role">Arguments</p>
      <pre>${escapeHtml(pretty(event.arguments || {}))}</pre>
      <p class="role">Result</p>
      <pre>${escapeHtml(pretty(event.result || ""))}</pre>
    </details>
  `;
  root.appendChild(card);
  scrollConversation();
}

function appendAnswer(text, status) {
  const root = conversationRoot();
  for (const pill of state.pendingTools) pill.remove();
  state.pendingTools = [];
  const card = document.createElement("article");
  card.className = "bubble assistant";
  const reply = (text || "").trim() || "I finished that request. Ask a follow-up if you want more detail.";
  const failed = status && status !== "completed";
  card.dataset.copyText = reply;
  card.appendChild(
    bubbleHead(failed ? "Agent · " + status : "Agent", "Copy output", () => card.dataset.copyText || "")
  );
  const body = document.createElement("div");
  body.className = "md";
  body.innerHTML = renderMarkdown(reply);
  card.appendChild(body);
  root.appendChild(card);
  scrollConversation();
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
  appendThinkingCard();
  $("prompt-input").value = "";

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
      if (event.type === "status") updateThinkingStep(event.message);
      if (event.type === "thinking") appendThinkingText(event.content);
      if (event.type === "llm" && (event.tool_calls || []).length) {
        appendPendingTools(event.tool_calls);
      }
      if (event.type === "tool") {
        updateThinkingStep(`Got result from ${event.name || "tool"}`);
        appendToolCard(event);
      }
      if (event.type === "context_compacted") {
        appendCompactPill(event);
        refreshContextUsage();
      }
      if (event.type === "run_complete") finalResult = event.result;
      if (event.type === "run_error") throw new Error(event.error || "Run failed");
    });
    if (!finalResult) {
      throw new Error("The agent stream ended before a final result arrived.");
    }
    finishThinkingCard(finalResult.status);
    appendAnswer(finalResult.output, finalResult.status);
    updateRunMeta(finalResult);
    state.history = finalResult.history && finalResult.history.length
      ? finalResult.history
      : [
          ...state.history,
          { role: "user", content: prompt },
          { role: "assistant", content: finalResult.output || "" },
        ];
    if (finalResult.context_usage) renderContextUsage(finalResult.context_usage);
    $("run-indicator").className = badgeClass(finalResult.status === "completed" ? "ok" : "bad");
    $("run-indicator").textContent = finalResult.status;
    await refreshWorkspace();
    await refreshTraces();
  } catch (error) {
    finishThinkingCard("error");
    appendAnswer(error.message, "error");
    $("run-indicator").className = badgeClass("bad");
    $("run-indicator").textContent = "Error";
    $("meta-status").textContent = "Error";
  } finally {
    state.running = false;
    $("run-button").disabled = false;
    $("prompt-input").focus();
  }
}

function renderUpdateModal(payload) {
  state.update = payload;
  const current = payload.current_version ? `v${String(payload.current_version).replace(/^v/, "")}` : "v0.1.14";
  const latest = payload.latest_version ? `v${String(payload.latest_version).replace(/^v/, "")}` : "—";
  $("app-version").textContent = current;
  $("update-current").textContent = current;
  $("update-latest").textContent = latest;
  $("update-notes").textContent = payload.release_notes || payload.error || "No release notes yet.";
  $("update-badge").hidden = !payload.update_available;
  $("update-button").classList.toggle("has-update", Boolean(payload.update_available));
  const install = $("update-install");
  const download = $("update-download");
  install.hidden = true;
  download.hidden = true;
  if (payload.error && !payload.update_available) {
    $("update-status").textContent = `Could not check for updates: ${payload.error}`;
    return;
  }
  if (!payload.update_available) {
    $("update-status").textContent = "You are on the latest version.";
    return;
  }
  $("update-status").textContent = `Version ${latest} is available.`;
  if (payload.release_url) download.href = payload.release_url;
  if (payload.can_self_update) {
    install.hidden = false;
  } else {
    download.hidden = false;
  }
}

async function checkForUpdate({ open = false } = {}) {
  if (open) $("update-modal").hidden = false;
  $("update-status").textContent = "Checking GitHub Releases…";
  try {
    const payload = await api("/api/update/check");
    renderUpdateModal(payload);
  } catch (error) {
    renderUpdateModal({
      current_version: "0.1.14",
      update_available: false,
      error: error.message,
    });
  }
}

async function applyUpdate() {
  $("update-install").disabled = true;
  $("update-status").textContent = "Downloading and verifying the update…";
  try {
    const payload = await api("/api/update/apply", { method: "POST", body: "{}" });
    if (payload.status === "restarting") {
      $("update-status").textContent = "Update staged. Restarting…";
      return;
    }
    if (payload.status === "up_to_date") {
      $("update-status").textContent = "You are on the latest version.";
      return;
    }
    if (payload.status === "manual") {
      $("update-status").textContent = payload.message;
      $("update-download").hidden = false;
      if (payload.release_url) $("update-download").href = payload.release_url;
      return;
    }
    $("update-status").textContent = payload.error || payload.message || "Update could not be applied.";
  } catch (error) {
    $("update-status").textContent = error.message;
  } finally {
    $("update-install").disabled = false;
  }
}

function fillFileTree(tree, items, onOpen, emptyLabel) {
  if (!tree) return;
  tree.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("li");
    empty.className = "empty-state";
    empty.textContent = emptyLabel;
    tree.appendChild(empty);
    return;
  }
  for (const item of items) {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.path || item.filename || item.job_id || "file";
    button.dataset.path = item.path || "";
    if (state.selectedFile === (item.path || item.filename)) button.classList.add("is-active");
    button.addEventListener("click", () => onOpen(item));
    row.appendChild(button);
    tree.appendChild(row);
  }
}

function renderFileTree(files, sections) {
  const chatItems = (sections && sections.chat) || (files || []).filter((item) => item.type === "file" && !(item.path || "").startsWith("reels/"));
  fillFileTree($("file-tree"), chatItems, (item) => openFile(item.path), "No chat files.");
  fillFileTree($("image-file-tree"), (sections && sections.image) || [], (item) => openImageFile(item), "No generated images.");
  fillFileTree($("reels-file-tree"), (sections && sections.reels) || [], (item) => openReelFile(item), "No generated reels.");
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
    const workspace = await api("/api/workspace");
    renderFileTree(workspace.files, workspace.sections);
  } catch (error) {
    $("preview-body").textContent = error.message;
  }
}

function openImageFile(item) {
  state.selectedFile = item.path || item.filename;
  $("preview-path").textContent = item.filename || item.path || "image";
  const body = $("preview-body");
  body.classList.remove("empty-state");
  body.innerHTML = `<img class="workspace-preview-media" src="${escapeHtml(item.url || "")}" alt="${escapeHtml(item.filename || "Generated image")}" />`;
}

function openReelFile(item) {
  state.selectedFile = item.path;
  $("preview-path").textContent = item.path || item.job_id || "reel";
  const body = $("preview-body");
  body.classList.remove("empty-state");
  if (item.url) {
    body.innerHTML = `<video class="workspace-preview-media" src="${escapeHtml(item.url)}" controls playsinline></video>`;
  } else {
    body.textContent = `Reel ${item.job_id || ""} is ${item.status || "unavailable"}.`;
  }
}

async function clearWorkspaceSection(section, label) {
  if (!window.confirm(`Clear all ${label} workspace files? This cannot be undone.`)) return;
  const payload = await api("/api/workspace/clear", {
    method: "POST",
    body: JSON.stringify({ section }),
  });
  state.selectedFile = null;
  $("preview-path").textContent = "Select a file";
  $("preview-body").className = "preview-body empty-state";
  $("preview-body").textContent = "Chat notes, generated images, and reels appear here.";
  renderFileTree(payload.files || [], payload.sections || {});
  renderTasks(payload.tasks || []);
  if (section === "reels") document.dispatchEvent(new Event("studio:reels"));
  if (section === "image") document.dispatchEvent(new Event("studio:images"));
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
  renderFileTree(payload.files || [], payload.sections || {});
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
    const thinking = event.reasoning
      ? `<p class="role">Thinking</p><pre>${escapeHtml(event.reasoning)}</pre>`
      : "";
    item.innerHTML = `
      <strong>LLM · step ${escapeHtml(String(event.step || "?"))} · ${escapeHtml(calls)}</strong>
      ${thinking}
      <pre>${escapeHtml(event.content || pretty(event.tool_calls || []))}</pre>
    `;
    return item;
  }
  if (type === "thinking") {
    item.innerHTML = `
      <strong>Thinking · step ${escapeHtml(String(event.step || "?"))}</strong>
      <pre>${escapeHtml(event.content || "")}</pre>
    `;
    return item;
  }
  if (type === "status") {
    item.innerHTML = `
      <strong>Status · ${escapeHtml(event.phase || "update")}</strong>
      <pre>${escapeHtml(event.message || "")}</pre>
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

async function runEvals() {
  $("eval-run").disabled = true;
  $("stat-pass-rate").textContent = "…";
  $("stat-passed").textContent = "…";
  $("stat-failed").textContent = "…";
  $("stat-total").textContent = "…";
  $("tag-bars").innerHTML = "";
  $("eval-table").querySelector("tbody").innerHTML = "";
  $("eval-report").textContent = "Running evals against the local model…";
  try {
    const limitValue = $("eval-limit").value;
    const payload = await api("/api/evals/run", {
      method: "POST",
      body: JSON.stringify({
        mock: false,
        tag: $("eval-tag").value || null,
        limit: limitValue ? Number(limitValue) : null,
        provider: $("provider-select").value,
        model: $("model-select").value || undefined,
      }),
    });
    renderEvalSummary(payload.summary, payload.results, payload.report, payload.id);
    await refreshEvals();
  } catch (error) {
    $("eval-report").textContent = error.message;
  } finally {
    $("eval-run").disabled = false;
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
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch (error) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.left = "-9999px";
    document.body.appendChild(area);
    area.select();
    copied = document.execCommand("copy");
    area.remove();
    if (!copied) console.error(error);
  }
  if (button && copied) {
    const previous = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => {
      button.textContent = previous;
    }, 1200);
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
  if ($("studio-model-select")) {
    const studio = $("studio-model-select");
    if (![...studio.options].some((option) => option.value === tag)) {
      const option = document.createElement("option");
      option.value = tag;
      option.textContent = tag;
      studio.appendChild(option);
    }
    studio.value = tag;
  }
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
        <button class="btn btn-secondary install-model" type="button">${row.installed ? "Installed" : "Install"}</button>
        <button class="btn btn-secondary use-model" type="button">Use in Chat</button>
      </div>
    `;
    card.querySelector(".copy-pull").addEventListener("click", (event) => {
      copyText(row.pull_command || `ollama pull ${row.ollama_tag}`, event.currentTarget);
    });
    card.querySelector(".use-model").addEventListener("click", () => selectStudioModel(row.ollama_tag));
    const install = card.querySelector(".install-model");
    install.disabled = Boolean(row.installed);
    install.addEventListener("click", () => installOllamaModel(row.ollama_tag, install));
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
  if (name === "agent") document.dispatchEvent(new Event("studio:agent"));
  if (name === "settings") showSettingsPane(state.settingsPane || "email");
  if (name === "images") document.dispatchEvent(new Event("studio:images"));
  if (name === "reels") document.dispatchEvent(new Event("studio:reels"));
}

function showSettingsPane(name) {
  state.settingsPane = name;
  for (const button of document.querySelectorAll(".settings-link")) {
    button.classList.toggle("is-active", button.dataset.settings === name);
  }
  for (const pane of document.querySelectorAll(".settings-pane")) {
    pane.classList.toggle("is-active", pane.id === `settings-${name}`);
  }
  if (name === "traces") {
    refreshTraces();
    refreshEvals();
  }
  if (name === "hardware") refreshHardware();
  if (name === "email") refreshEmailSettings();
  if (name === "connections") {
    refreshConnectionSettings();
    if (window.ComfyLauncher) {
      window.ComfyLauncher.refreshConfig().catch(() => null);
      window.ComfyLauncher.refreshAssets().catch(() => null);
    }
  }
}

function bindEvents() {
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    setTheme(next);
  });
  $("refresh-status").addEventListener("click", refreshStatus);
  $("provider-select").addEventListener("change", () => {
    syncProvider(false);
    refreshStatus();
  });
  $("model-select").addEventListener("change", () => syncModel(false));
  $("studio-provider-select").addEventListener("change", () => {
    syncProvider(true);
    refreshStatus();
  });
  $("studio-model-select").addEventListener("change", () => syncModel(true));
  $("chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    runAgent();
  });
  $("prompt-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      runAgent();
    }
  });
  $("clear-chat").addEventListener("click", () => {
    state.history = [];
    state.pendingTools = [];
    state.thinkingCard = null;
    $("conversation").innerHTML = emptyChatMarkup();
    bindPresetChips($("conversation"));
    $("run-indicator").className = badgeClass("muted");
    $("run-indicator").textContent = "Ready";
    $("meta-status").textContent = "Idle";
    $("meta-latency").textContent = "—";
    $("meta-tokens").textContent = "—";
    $("meta-trace").textContent = "—";
    refreshContextUsage();
  });
  bindPresetChips();
  $("update-button").addEventListener("click", () => checkForUpdate({ open: true }));
  $("update-close").addEventListener("click", () => {
    $("update-modal").hidden = true;
  });
  $("update-modal").addEventListener("click", (event) => {
    if (event.target === $("update-modal")) $("update-modal").hidden = true;
  });
  $("update-recheck").addEventListener("click", () => checkForUpdate({ open: true }));
  $("update-install").addEventListener("click", applyUpdate);
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  }
  $("refresh-workspace").addEventListener("click", refreshWorkspace);
  $("clear-chat-files").addEventListener("click", () => clearWorkspaceSection("chat", "Chat"));
  $("clear-image-files").addEventListener("click", () => clearWorkspaceSection("image", "Image"));
  $("clear-reels-files").addEventListener("click", () => clearWorkspaceSection("reels", "Reels"));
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
  $("eval-run").addEventListener("click", () => runEvals());
  $("eval-filter").addEventListener("input", renderEvalCases);
  for (const button of document.querySelectorAll(".settings-link")) {
    button.addEventListener("click", () => showSettingsPane(button.dataset.settings));
  }
  $("context-button").addEventListener("click", (event) => {
    event.stopPropagation();
    $("context-popover").hidden = !$("context-popover").hidden;
    refreshContextUsage();
  });
  document.addEventListener("click", (event) => {
    const popover = $("context-popover");
    if (!popover || popover.hidden) return;
    if (popover.contains(event.target) || event.target === $("context-button")) return;
    popover.hidden = true;
  });
  for (const button of document.querySelectorAll("#context-window-list [data-window]")) {
    button.addEventListener("click", () => setContextWindow(button.dataset.window));
  }
  $("compact-at-input").addEventListener("change", () => {
    state.compactAt = Number($("compact-at-input").value || 0) || null;
    if (state.compactAt) localStorage.setItem("local-agent-compact-at", String(state.compactAt));
    refreshContextUsage();
  });
  $("compact-now").addEventListener("click", compactNow);
  $("google-save-client").addEventListener("click", saveGoogleClient);
  $("google-signin").addEventListener("click", startGoogleSignIn);
  $("google-disconnect").addEventListener("click", disconnectGoogle);
  $("imap-save").addEventListener("click", saveImapAccount);
  $("imap-disconnect").addEventListener("click", disconnectImapAccount);
  $("settings-check-connection").addEventListener("click", refreshStatus);
  $("settings-theme-toggle").addEventListener("click", () => $("theme-toggle").click());
  $("settings-update-check").addEventListener("click", () => checkForUpdate({ open: true }));
  $("settings-provider-select").addEventListener("change", () => {
    $("provider-select").value = $("settings-provider-select").value;
    syncProvider(false);
    refreshStatus();
  });
  $("settings-comfy-url").addEventListener("change", () => {
    if ($("comfy-url")) $("comfy-url").value = $("settings-comfy-url").value;
  });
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

function formatTokenCount(value) {
  const number = Number(value || 0);
  if (number >= 1000) {
    const scaled = number / 1000;
    return `${scaled.toFixed(1).replace(/\.0$/, "")}K`;
  }
  return String(Math.round(number));
}

function setContextWindow(key) {
  state.contextWindowKey = key || "auto";
  localStorage.setItem("local-agent-context-window", state.contextWindowKey);
  const windowSize = selectedContextWindow();
  if (!state.compactAt) {
    $("compact-at-input").value = String(Math.round(windowSize * 0.85));
  }
  for (const button of document.querySelectorAll("#context-window-list [data-window]")) {
    button.classList.toggle("is-active", button.dataset.window === state.contextWindowKey);
  }
  refreshContextUsage();
}

function renderContextUsage(usage) {
  if (!usage) return;
  state.contextUsage = usage;
  const windowSize = usage.window || selectedContextWindow();
  $("context-use-label").textContent = usage.label || `about ${formatTokenCount(usage.used)} of ${formatTokenCount(windowSize)}`;
  const usedPct = Math.max(0, Math.min(100, ((usage.used || 0) / windowSize) * 100));
  $("context-meter-fill").style.width = `${usedPct}%`;
  const tickPct = Math.max(0, Math.min(100, ((usage.compact_at_tokens || selectedCompactAt()) / windowSize) * 100));
  $("context-meter-tick").style.left = `${tickPct}%`;
  const rows = [
    ["system", usage.system_prompt],
    ["tools", usage.tools],
    ["conversation", usage.conversation],
    ["tools-results", usage.tool_results],
    ["free", usage.free],
  ];
  for (const [key, value] of rows) {
    const bar = $(`ctx-${key}`);
    const label = $(`ctx-${key}-val`);
    if (bar) bar.style.width = `${Math.max(2, Math.min(100, ((value || 0) / windowSize) * 100))}%`;
    if (label) label.textContent = formatTokenCount(value || 0);
  }
  const threshold = usage.compact_at_tokens || selectedCompactAt();
  const pct = usage.compact_pct || Math.round((threshold / windowSize) * 100);
  $("context-status-line").textContent = `Compacts automatically near ${formatTokenCount(threshold)} (${pct}%).`;
  if (!$("compact-at-input").value) $("compact-at-input").value = String(threshold);
}

async function refreshContextUsage() {
  try {
    const payload = await api("/api/context/usage", {
      method: "POST",
      body: JSON.stringify({
        history: state.history,
        prompt: $("prompt-input").value || "",
        context_window: selectedContextWindow(),
        compact_at_tokens: selectedCompactAt(),
      }),
    });
    renderContextUsage(payload.context_usage);
  } catch (error) {
    console.error(error);
  }
}

function appendCompactPill(event) {
  const root = conversationRoot();
  const pill = document.createElement("div");
  pill.className = "compact-pill";
  pill.textContent = `Compacted earlier context: ${formatTokenCount(event.before_tokens)} → ${formatTokenCount(event.after_tokens)} tokens`;
  root.appendChild(pill);
  scrollConversation();
}

async function compactNow() {
  $("compact-now").disabled = true;
  try {
    const payload = await api("/api/context/compact", {
      method: "POST",
      body: JSON.stringify({
        history: state.history,
        prompt: $("prompt-input").value || "",
        context_window: selectedContextWindow(),
        compact_at_tokens: selectedCompactAt(),
        provider: $("provider-select").value,
        model: $("model-select").value || undefined,
      }),
    });
    if (payload.history) state.history = payload.history;
    if (payload.summary) appendCompactPill(payload);
    renderContextUsage(payload.context_usage);
  } catch (error) {
    $("context-status-line").textContent = error.message;
  } finally {
    $("compact-now").disabled = false;
  }
}

function renderEmailStatus(email, google) {
  const gmail = google || (email && email.google) || {};
  const gmailConnected = Boolean(gmail.connected);
  if ($("google-status-pill")) {
    $("google-status-pill").className = badgeClass(gmailConnected ? "ok" : "muted");
    $("google-status-pill").textContent = gmailConnected ? gmail.email || "Gmail connected" : "Not connected";
  }
  if ($("google-status-text")) {
    $("google-status-text").textContent = gmail.message || (gmailConnected ? "Gmail is connected." : "Gmail is not connected.");
  }
  if ($("google-client-id") && gmail.client_id && !$("google-client-id").value) {
    $("google-client-id").value = gmail.client_id;
  }
  const imapConnected = Boolean(email && email.configured && email.backend === "imap");
  if ($("imap-status-pill")) {
    $("imap-status-pill").className = badgeClass(imapConnected ? "ok" : "muted");
    $("imap-status-pill").textContent = imapConnected ? email.user || "IMAP connected" : "Not connected";
  }
  if ($("imap-status-text")) {
    $("imap-status-text").textContent = imapConnected
      ? email.message || "IMAP is connected."
      : (email && email.message) || "IMAP is not connected.";
  }
}

async function refreshEmailSettings() {
  try {
    const google = await api("/api/auth/google/status");
    const email = await api("/api/email/status");
    renderEmailStatus(email, google);
  } catch (error) {
    if ($("google-status-text")) $("google-status-text").textContent = error.message;
  }
}

async function saveGoogleClient() {
  await api("/api/auth/google/client", {
    method: "POST",
    body: JSON.stringify({
      client_id: $("google-client-id").value.trim(),
      client_secret: $("google-client-secret").value.trim() || null,
    }),
  });
  await refreshEmailSettings();
}

async function startGoogleSignIn() {
  try {
    if ($("google-client-id").value.trim()) await saveGoogleClient();
    const payload = await api("/api/auth/google/start", {
      method: "POST",
      body: JSON.stringify({
        client_id: $("google-client-id").value.trim() || undefined,
        client_secret: $("google-client-secret").value.trim() || undefined,
        open_browser: false,
      }),
    });
    $("google-status-text").textContent = "Finish Google sign-in in your browser, then return here.";
    if (payload.auth_url) window.open(payload.auth_url, "_blank", "noopener");
    const started = Date.now();
    const timer = setInterval(async () => {
      await refreshEmailSettings();
      const status = await api("/api/auth/google/status");
      if (status.connected || Date.now() - started > 120000) clearInterval(timer);
    }, 2000);
  } catch (error) {
    $("google-status-text").textContent = error.message;
  }
}

async function disconnectGoogle() {
  await api("/api/auth/google/disconnect", { method: "POST", body: "{}" });
  await refreshEmailSettings();
}

async function saveImapAccount() {
  try {
    await api("/api/email/imap", {
      method: "POST",
      body: JSON.stringify({
        user: $("imap-user").value.trim(),
        password: $("imap-password").value,
        host: $("imap-host").value.trim() || null,
        port: Number($("imap-port").value || 993),
        ssl: true,
      }),
    });
    $("imap-password").value = "";
    await refreshEmailSettings();
  } catch (error) {
    $("imap-status-text").textContent = error.message;
  }
}

async function disconnectImapAccount() {
  await api("/api/email/imap/disconnect", { method: "POST", body: "{}" });
  await refreshEmailSettings();
}

async function installOllamaModel(tag, button) {
  if (!tag) return;
  const previous = button.textContent;
  button.disabled = true;
  button.textContent = "Installing…";
  try {
    const payload = await api("/api/hardware/pull", {
      method: "POST",
      body: JSON.stringify({ model: tag }),
    });
    if (!payload.ok) throw new Error(payload.error || "Install failed");
    button.textContent = "Installed";
    await refreshHardware();
    await refreshStatus();
  } catch (error) {
    button.disabled = false;
    button.textContent = previous;
    $("hardware-summary").textContent = error.message;
  }
}

function refreshConnectionSettings() {
  if ($("settings-provider-select")) $("settings-provider-select").value = $("provider-select").value;
  if ($("settings-workspace") && state.status) $("settings-workspace").value = state.status.workspace || "";
  if ($("settings-base-url") && state.status) $("settings-base-url").value = state.status.base_url || "";
  if ($("settings-comfy-url") && $("comfy-url")) $("settings-comfy-url").value = $("comfy-url").value;
  if ($("settings-update-status") && state.update) {
    $("settings-update-status").textContent = state.update.update_available
      ? `Version ${state.update.latest_version} is available.`
      : "You are on the latest version.";
  }
}

async function boot() {
  setTheme(localStorage.getItem("local-agent-theme") || "dark");
  bindEvents();
  setContextWindow(state.contextWindowKey);
  if (state.compactAt) $("compact-at-input").value = String(state.compactAt);
  await refreshStatus();
  await refreshWorkspace();
  checkForUpdate();
}

boot();
