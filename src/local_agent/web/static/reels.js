(() => {
  const $ = (id) => document.getElementById(id);
  if (!$("view-reels")) return;

  const SAMPLE = {
    hook: "Stop scrolling — this 30-second trick changes how you plan your day.",
    body: [
      "Most people start with a huge to-do list and freeze.",
      "Pick one outcome, write the first tiny step, and start a 10-minute timer.",
      "When the timer ends, you already have momentum.",
    ].join("\n"),
    cta: "Save this and try it before lunch.",
  };

  function sectionValue(id) {
    return ($(id) && $(id).value ? $(id).value : "").trim();
  }

  function combinedScript() {
    return [sectionValue("reels-hook"), sectionValue("reels-body"), sectionValue("reels-cta")]
      .filter(Boolean)
      .join("\n");
  }

  const state = {
    capabilities: null,
    recommendations: null,
    plan: null,
    jobId: null,
    savedPath: null,
    poll: null,
    generating: false,
    writingFrames: false,
    references: [],
    frameDescriptions: [],
  };

  function words(text) {
    return (text || "").trim().split(/\s+/).filter(Boolean);
  }

  function updatePace() {
    const count = words(combinedScript()).length;
    const seconds = Number($("reels-duration").value || 30);
    const pace = seconds ? (count / seconds).toFixed(1) : "0.0";
    $("reels-pace-badge").textContent = `${count} words · ${pace} w/s`;
    $("reels-duration-label").textContent = `${seconds} seconds`;
    $("reels-sample").hidden = Boolean(combinedScript());
  }

  function showError(message) {
    const node = $("reels-error");
    if (!message) {
      node.hidden = true;
      node.textContent = "";
      return;
    }
    node.hidden = false;
    node.textContent = message;
  }

  function showNote(message) {
    const node = $("reels-note");
    if (!message) {
      node.hidden = true;
      node.textContent = "";
      return;
    }
    node.hidden = false;
    node.textContent = message;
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

  function requestBody() {
    const hook = sectionValue("reels-hook");
    const body = sectionValue("reels-body");
    const cta = sectionValue("reels-cta");
    const script = combinedScript();
    if (!script) throw new Error("Write a hook, body, or CTA first.");
    const comfyModel = $("reels-comfy-model") ? $("reels-comfy-model").value : "";
    const loraName = $("reels-lora") ? $("reels-lora").value : "";
    const loraStrength = Number(($("reels-lora-strength") && $("reels-lora-strength").value) || 0.8);
    return {
      script,
      hook: hook || null,
      body: body || null,
      cta: cta || null,
      duration_seconds: Number($("reels-duration").value || 30),
      tone: $("reels-tone").value,
      voice: $("reels-voice").value || "auto",
      music_mood: $("reels-music").value,
      visual_engine: $("reels-visual").value,
      comfyui_model: comfyModel || null,
      comfyui_loras: loraName ? [{ name: loraName, strength_model: loraStrength, strength_clip: loraStrength }] : [],
      comfyui_clip: $("reels-clip") && $("reels-clip").value ? $("reels-clip").value : null,
      comfyui_vae: $("reels-vae") && $("reels-vae").value ? $("reels-vae").value : null,
      visual_denoise: Number(($("reels-denoise") && $("reels-denoise").value) || 0.6),
      visual_style: $("reels-visual-style") && $("reels-visual-style").value.trim() ? $("reels-visual-style").value.trim() : null,
      reference_ids: state.references.map((item) => item.id),
      llm_model: $("reels-llm-model") ? $("reels-llm-model").value || "auto" : "auto",
      frame_descriptions: collectFrameDescriptions(),
      provider: $("provider-select") ? $("provider-select").value : null,
      model: $("model-select") && $("model-select").value ? $("model-select").value : null,
      base_url: $("settings-base-url") && $("settings-base-url").value ? $("settings-base-url").value : null,
    };
  }

  function collectFrameDescriptions() {
    const fields = [...document.querySelectorAll("[data-frame-description]")];
    if (fields.length) {
      state.frameDescriptions = fields.map((field) => field.value.trim());
    }
    return state.frameDescriptions.slice();
  }

  function collectPhotoFrames() {
    const descriptions = collectFrameDescriptions();
    const segments = (state.plan && state.plan.segments) || [];
    return segments.map((segment, index) => ({
      index: segment.index ?? index,
      text: segment.text || "",
      description: descriptions[index] || "",
      start_sec: segment.start_sec,
      end_sec: segment.end_sec,
      visual_prompt: segment.visual_prompt || "",
      motion: segment.motion || "",
      transition: segment.transition || "",
      is_hook: Boolean(segment.is_hook),
      captions: (segment.caption_chunks || []).map((chunk) => chunk.text).join(" · "),
    }));
  }

  function applyFrameDescriptions(descriptions) {
    const fields = [...document.querySelectorAll("[data-frame-description]")];
    fields.forEach((field, index) => {
      const value = descriptions[index];
      if (typeof value === "string" && value.trim()) field.value = value.trim();
    });
    state.frameDescriptions = collectFrameDescriptions();
  }

  function llmSelection() {
    return {
      llm_model: $("reels-llm-model") ? $("reels-llm-model").value || "auto" : "auto",
      provider: $("provider-select") ? $("provider-select").value : null,
      model: $("model-select") && $("model-select").value ? $("model-select").value : null,
      base_url: $("settings-base-url") && $("settings-base-url").value ? $("settings-base-url").value : null,
    };
  }

  function setFrameWriteBusy(busy) {
    state.writingFrames = busy;
    [
      "reels-copy-frames",
      "reels-generate-frames",
      "reels-enhance-frames",
      "reels-apply-frames",
      "reels-refresh-frames",
    ].forEach((id) => {
      if ($(id)) $(id).disabled = busy;
    });
    document.querySelectorAll("[data-generate-frame], [data-enhance-frame]").forEach((button) => {
      button.disabled = busy;
    });
  }

  async function ensurePhotoFrames() {
    if (state.plan && (state.plan.segments || []).length && document.querySelector("[data-frame-description]")) {
      return collectPhotoFrames();
    }
    await previewPlan();
    const frames = collectPhotoFrames();
    if (!frames.length) throw new Error("Preview segments first so photo frames exist.");
    return frames;
  }

  function pill(label, ok, note) {
    const cls = ok ? "badge" : "badge badge-muted";
    return `<span class="${cls}" title="${escapeHtml(note || "")}">${escapeHtml(label)}</span>`;
  }

  function escapeHtml(value) {
    return String(value || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function voiceOptionValue(item) {
    if (!item || item.id === "auto") return "auto";
    if (item.engine === "edge-tts") return `edge-tts:${item.id}`;
    return item.id;
  }

  function renderCapabilities(payload) {
    state.capabilities = payload;
    const tts = (payload.tts_engines || []).find((item) => item.available && item.id !== "silent_fallback");
    const comfy = (payload.visual_engines || []).find((item) => item.id === "comfyui");
    $("reels-engine-pills").innerHTML = [
      pill(payload.ffmpeg_available ? "FFmpeg ready" : "FFmpeg missing", payload.ffmpeg_available, payload.ffmpeg_hint),
      pill(tts ? `${tts.name}` : "TTS silent fallback", Boolean(tts), payload.tts_note),
      pill(comfy && comfy.available ? "ComfyUI live" : "Kinetic offline", true, comfy ? comfy.note : ""),
      pill(payload.llm_available ? "Local LLM" : "Heuristic planner", payload.llm_available, ""),
    ].join("");
    const voice = $("reels-voice");
    const current = voice.value;
    voice.innerHTML = "";
    for (const item of payload.voices || []) {
      const option = document.createElement("option");
      option.value = voiceOptionValue(item);
      option.textContent = `${item.name} · ${item.local ? "Local" : "Online"}`;
      voice.appendChild(option);
    }
    if ([...voice.options].some((option) => option.value === current)) voice.value = current;
    if (!payload.ffmpeg_available && payload.ffmpeg_hint) showError(payload.ffmpeg_hint);
    else if (payload.tts_note) showNote(payload.tts_note);
    if (payload.recommendations) renderRecommendations(payload.recommendations);
    fillLlmModels(payload.llm_models || []);
    fillComfyModels(payload);
    fillComfyCompanions(payload);
    updateComfyPanel();
    const badge = $("reels-comfy-badge");
    if (badge) {
      const live = Boolean(comfy && comfy.available);
      badge.className = live ? "badge badge-ok" : "badge badge-muted";
      badge.textContent = live ? "Running" : "Stopped";
    }
  }

  function fillLlmModels(models) {
    const select = $("reels-llm-model");
    if (!select) return;
    const current = select.value || "auto";
    select.innerHTML = "";
    const presets = [
      ["auto", "Auto (active local LLM)"],
      ["off", "Off (use script as-is)"],
    ];
    for (const [value, label] of presets) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    }
    for (const name of models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      select.appendChild(option);
    }
    if ([...select.options].some((option) => option.value === current)) select.value = current;
  }

  function fillComfyModels(payload) {
    const modelSelect = $("reels-comfy-model");
    if (!modelSelect) return;
    const currentModel = modelSelect.value;
    const catalog = payload.comfyui || {};
    modelSelect.innerHTML = `<option value="">Auto checkpoint</option>`;
    const models = [
      ...((catalog.checkpoints || []).map((item) => ({
        name: item.name || item,
        family: item.family || "Checkpoint",
        kind: "checkpoint",
      }))),
      ...((catalog.diffusion_models || []).map((item) => ({
        name: item.name || item,
        family: item.family || "Diffusion",
        kind: "unet",
      }))),
    ].filter((item) => item.name);
    for (const item of models) {
      const option = document.createElement("option");
      option.value = item.name;
      option.dataset.kind = item.kind;
      option.dataset.family = item.family;
      option.textContent = `${item.family} · ${item.name}`;
      modelSelect.appendChild(option);
    }
    if ([...modelSelect.options].some((option) => option.value === currentModel)) modelSelect.value = currentModel;
  }

  function fillSelectOptions(select, values, autoLabel) {
    if (!select) return;
    const current = select.value;
    select.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "";
    auto.textContent = autoLabel;
    select.appendChild(auto);
    for (const value of values || []) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    }
    if ([...select.options].some((option) => option.value === current)) select.value = current;
  }

  function fillComfyCompanions(payload) {
    const catalog = payload.comfyui || {};
    fillSelectOptions($("reels-lora"), catalog.loras || [], "None");
    fillSelectOptions($("reels-clip"), catalog.text_encoders || catalog.clips || [], "Auto");
    fillSelectOptions($("reels-vae"), catalog.vaes || [], "Auto");
    refreshReelPairing();
  }

  function selectedComfyModel() {
    const select = $("reels-comfy-model");
    if (!select || !select.value) return null;
    const option = select.selectedOptions[0];
    return {
      name: select.value,
      kind: (option && option.dataset.kind) || "checkpoint",
      family: (option && option.dataset.family) || "",
    };
  }

  async function refreshReelPairing() {
    const summary = $("reels-companion-summary");
    const model = selectedComfyModel();
    if (!summary) return;
    if (!model || model.kind !== "unet") {
      summary.textContent = model
        ? "Checkpoint models include their own CLIP and VAE."
        : "Companion CLIP / VAE are paired automatically for the selected diffusion model.";
      return;
    }
    try {
      const params = new URLSearchParams({ model: model.name, model_type: "unet" });
      if ($("reels-clip") && $("reels-clip").value) params.set("clip", $("reels-clip").value);
      if ($("reels-vae") && $("reels-vae").value) params.set("vae", $("reels-vae").value);
      const pairing = await api(`/api/comfyui/pairing?${params.toString()}`);
      const clipLabel = pairing.clips && pairing.clips.length > 1 ? pairing.clips.join(" + ") : pairing.clip || "none";
      summary.textContent = pairing.error
        ? pairing.error
        : `Using ${clipLabel} (${pairing.clip_type || "clip"}) and VAE ${pairing.vae || "none"}.`;
    } catch (error) {
      summary.textContent = error.message;
    }
  }

  function updateComfyPanel() {
    const panel = $("reels-comfy-panel");
    if (!panel) return;
    panel.hidden = false;
    const denoiseRow = $("reels-denoise-row");
    if (denoiseRow) denoiseRow.hidden = !state.references.length;
  }

  function denoiseLabel(value) {
    const amount = Number(value);
    if (amount <= 0.4) return `${amount.toFixed(2)} · Subtle stylize`;
    if (amount >= 0.8) return `${amount.toFixed(2)} · Heavy reimagine`;
    return `${amount.toFixed(2)} · Balanced restyle`;
  }

  function renderReferenceThumbs() {
    const root = $("reels-ref-thumbs");
    if (!root) return;
    root.innerHTML = "";
    root.hidden = !state.references.length;
    for (const item of state.references) {
      const card = document.createElement("div");
      card.className = "reels-ref-thumb";
      card.innerHTML = `<img src="${escapeHtml(item.url)}" alt="Reference screenshot" /><button type="button" class="btn btn-ghost" data-remove-ref="${escapeHtml(item.id)}">Remove</button>`;
      root.appendChild(card);
    }
    root.querySelectorAll("[data-remove-ref]").forEach((button) => {
      button.addEventListener("click", () => {
        state.references = state.references.filter((item) => item.id !== button.dataset.removeRef);
        renderReferenceThumbs();
        updateComfyPanel();
      });
    });
    updateComfyPanel();
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("Could not read the screenshot."));
      reader.readAsDataURL(file);
    });
  }

  async function uploadReferenceFiles(files) {
    for (const file of files) {
      const dataUrl = await fileToDataUrl(file);
      const payload = await api("/api/reels/references", {
        method: "POST",
        body: JSON.stringify({ filename: file.name || "screenshot.png", data_url: dataUrl }),
      });
      state.references.push(payload);
    }
    renderReferenceThumbs();
  }

  function renderRecommendations(payload) {
    state.recommendations = payload;
    $("reels-hardware-summary").textContent = payload.hardware_summary || "Hardware summary unavailable.";
    const voiceRoot = $("reels-voice-recs");
    voiceRoot.innerHTML = "";
    for (const item of payload.voices || []) {
      const card = document.createElement("article");
      card.className = "reels-rec-card";
      card.innerHTML = `<header><strong>${escapeHtml(item.name)}</strong><span class="badge ${item.installed ? "badge-ok" : "badge-muted"}">${item.installed ? "Installed" : `~${item.size_mb} MB`}</span></header>
        <p class="lede">${escapeHtml(item.gender_style)} · ${escapeHtml(item.hardware_fit)}</p>
        <div class="reels-rec-actions"></div>`;
      const actions = card.querySelector(".reels-rec-actions");
      if (item.installed) {
        const use = document.createElement("button");
        use.type = "button";
        use.className = "btn btn-secondary";
        use.textContent = "Use";
        use.addEventListener("click", () => selectVoice(item.voice_id));
        actions.appendChild(use);
      } else {
        const install = document.createElement("button");
        install.type = "button";
        install.className = "btn btn-primary";
        install.textContent = "Install";
        install.addEventListener("click", () => installVoice(item.id, install));
        actions.appendChild(install);
      }
      voiceRoot.appendChild(card);
    }
    const visualRoot = $("reels-visual-recs");
    visualRoot.innerHTML = "";
    const modelSelect = $("reels-comfy-model");
    const currentModel = modelSelect.value;
    modelSelect.innerHTML = `<option value="">Auto checkpoint</option>`;
    for (const item of payload.visual_models || []) {
      const card = document.createElement("article");
      card.className = "reels-rec-card";
      const badge = item.recommended ? "Recommended" : `${item.vram_gb} GB VRAM`;
      card.innerHTML = `<header><strong>${escapeHtml(item.name)}</strong><span class="badge ${item.recommended ? "badge-ok" : "badge-muted"}">${escapeHtml(badge)}</span></header>
        <p class="lede">${escapeHtml(item.speed)} · ${escapeHtml(item.quality)} · ${escapeHtml(item.hardware_fit)}</p>
        <p class="lede">${escapeHtml(item.installed ? "Detected in local ComfyUI / built-in." : item.folder_hint || "")}</p>
        <div class="reels-rec-actions"></div>`;
      const actions = card.querySelector(".reels-rec-actions");
      if (item.can_use) {
        const use = document.createElement("button");
        use.type = "button";
        use.className = "btn btn-secondary";
        use.textContent = "Use in Reels";
        use.addEventListener("click", () => selectVisual(item));
        actions.appendChild(use);
      } else if (item.download_url) {
        const link = document.createElement("a");
        link.className = "btn btn-ghost";
        link.href = item.download_url;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = "Download model";
        actions.appendChild(link);
      }
      visualRoot.appendChild(card);
      if (item.comfy_model) {
        const option = document.createElement("option");
        option.value = item.comfy_model;
        option.textContent = item.comfy_model;
        modelSelect.appendChild(option);
      }
    }
    if ([...modelSelect.options].some((option) => option.value === currentModel)) modelSelect.value = currentModel;
  }

  function selectVoice(voiceId) {
    const voice = $("reels-voice");
    if (![...voice.options].some((option) => option.value === voiceId)) {
      const option = document.createElement("option");
      option.value = voiceId;
      option.textContent = `${voiceId} · Local`;
      voice.appendChild(option);
    }
    voice.value = voiceId;
  }

  function selectVisual(item) {
    if (item.engine === "kinetic" || item.id === "kinetic") {
      $("reels-visual").value = "kinetic";
      $("reels-comfy-model").value = "";
      return;
    }
    $("reels-visual").value = "comfyui";
    if (item.comfy_model) $("reels-comfy-model").value = item.comfy_model;
    updateComfyPanel();
    refreshReelPairing();
  }

  async function installVoice(voiceId, button) {
    const previous = button.textContent;
    button.disabled = true;
    button.textContent = "Installing…";
    showError("");
    try {
      await api("/api/reels/voices/install", { method: "POST", body: JSON.stringify({ voice_id: voiceId }) });
      renderCapabilities(await api("/api/reels/capabilities"));
      selectVoice(`piper:${voiceId}`);
    } catch (error) {
      showError(error.message);
      button.disabled = false;
      button.textContent = previous;
    }
  }

  function formatPlan(plan) {
    const lines = [
      `# Timed Segments & Captions`,
      `Target duration: ${plan.target_duration}s`,
      `Hook: ${plan.hook_text || ""}`,
      `Planner: ${plan.planner_source || ""}`,
      "",
    ];
    for (const segment of plan.segments || []) {
      const title = segment.is_hook ? "Hook" : `Beat ${segment.index}`;
      lines.push(`## ${title} · ${Number(segment.start_sec).toFixed(1)}–${Number(segment.end_sec).toFixed(1)}s`);
      lines.push(segment.text || "");
      lines.push(`Motion / transition: ${segment.motion} · ${segment.transition}`);
      if (segment.visual_prompt) lines.push(`Photo frame: ${segment.visual_prompt}`);
      const captions = (segment.caption_chunks || []).map((chunk) => chunk.text).join(" · ");
      lines.push(`Captions: ${captions}`);
      lines.push("");
    }
    return lines.join("\n").trim() + "\n";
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
      button.textContent = "Copied!";
      window.setTimeout(() => {
        button.textContent = previous;
      }, 1400);
    }
    return copied;
  }

  function renderFrameEditors(plan) {
    const root = $("reels-frame-list");
    if (!root) return;
    const segments = plan.segments || [];
    if (!segments.length) {
      root.innerHTML = `<div class="empty-state">Frame descriptions appear after Preview Segments.</div>`;
      return;
    }
    const previous = collectFrameDescriptions();
    root.innerHTML = "";
    segments.forEach((segment, index) => {
      const card = document.createElement("article");
      card.className = "reels-frame-card";
      const saved = previous[index] || state.frameDescriptions[index] || "";
      const suggested = saved || "";
      card.innerHTML = `<strong>${segment.is_hook ? "Hook" : `Beat ${segment.index}`} · photo frame ${index + 1}</strong>
        <p class="lede">${escapeHtml(segment.text)}</p>
        <label class="stack">
          <span>Photo frame description</span>
          <textarea data-frame-description="${index}" rows="3" placeholder="Describe the 9:16 photo for this beat…">${escapeHtml(suggested)}</textarea>
        </label>
        <div class="reels-frame-actions">
          <button type="button" class="btn btn-secondary" data-generate-frame="${index}">Generate</button>
          <button type="button" class="btn btn-ghost" data-enhance-frame="${index}">Enhance</button>
        </div>
        <p class="lede">Planner visual: ${escapeHtml(segment.visual_prompt || "")}</p>`;
      root.appendChild(card);
    });
    root.querySelectorAll("[data-generate-frame]").forEach((button) => {
      button.addEventListener("click", () => writeFrameTexts("generate", Number(button.dataset.generateFrame)));
    });
    root.querySelectorAll("[data-enhance-frame]").forEach((button) => {
      button.addEventListener("click", () => writeFrameTexts("enhance", Number(button.dataset.enhanceFrame)));
    });
    state.frameDescriptions = collectFrameDescriptions();
  }

  function renderPlan(plan) {
    state.plan = plan;
    const body = $("reels-plan-body");
    body.innerHTML = (plan.segments || [])
      .map((segment) => {
        const captions = (segment.caption_chunks || []).map((chunk) => escapeHtml(chunk.text)).join(" · ");
        return `<article class="reels-segment">
          <strong>${segment.is_hook ? "Hook" : `Beat ${segment.index}`} · ${segment.start_sec.toFixed(1)}–${segment.end_sec.toFixed(1)}s</strong>
          <p>${escapeHtml(segment.text)}</p>
          <p class="lede">${escapeHtml(segment.motion)} · ${escapeHtml(segment.transition)}</p>
          <p class="lede">${escapeHtml(segment.visual_prompt || "")}</p>
          <p class="lede">${captions}</p>
        </article>`;
      })
      .join("");
    const details = $("reels-plan-details");
    details.hidden = !(plan.segments || []).length;
    details.open = false;
    renderFrameEditors(plan);
  }

  function setProgress(job) {
    $("reels-progress-card").hidden = false;
    $("reels-progress-label").textContent = job.stage_message || job.status;
    $("reels-progress-pct").textContent = `${job.progress || 0}%`;
    $("reels-progress-fill").style.width = `${job.progress || 0}%`;
    $("reels-status-pill").textContent = job.status;
    const order = ["planning", "voiceover", "visuals", "music", "rendering", "done"];
    const current = order.indexOf(job.status);
    for (const item of $("reels-steps").querySelectorAll("li")) {
      const index = order.indexOf(item.dataset.step);
      item.classList.toggle("is-active", item.dataset.step === job.status);
      item.classList.toggle("is-done", current > index || job.status === "done");
    }
  }

  function showSaveStatus(message, savedPath) {
    const node = $("reels-save-status");
    node.hidden = !message;
    node.textContent = message || "";
    state.savedPath = savedPath || null;
    $("reels-open-folder").hidden = !savedPath;
  }

  function showResult(job) {
    state.jobId = job.job_id;
    const player = $("reels-player");
    player.src = `${job.video_url}?t=${Date.now()}`;
    player.hidden = false;
    $("reels-preview-empty").hidden = true;
    $("reels-result-actions").hidden = false;
    showSaveStatus("", null);
    const size = job.file_size_bytes ? `${Math.max(1, Math.round(job.file_size_bytes / 1024))} KB` : "";
    $("reels-meta-pill").textContent = [
      `${job.duration_seconds}s`,
      size,
      job.visual_engine_used,
      job.tts_engine_used,
    ]
      .filter(Boolean)
      .join(" · ");
    if (job.plan) renderPlan(job.plan);
    if (job.note) showNote(job.note);
  }

  async function saveReel(jobId) {
    if (!jobId) throw new Error("Generate a reel first.");
    const payload = await api(`/api/reels/save/${jobId}`, { method: "POST", body: "{}" });
    const folderHint = payload.saved_path || payload.filename;
    showSaveStatus(`Saved to Downloads\\${payload.filename}`, payload.saved_path);
    showNote(`Saved to ${folderHint}`);
    return payload;
  }

  async function openSavedFolder(jobId, path) {
    await api(`/api/reels/open-folder/${jobId}`, {
      method: "POST",
      body: JSON.stringify(path ? { path } : {}),
    });
  }

  async function refreshHistory() {
    const payload = await api("/api/reels/history");
    const strip = $("reels-history-strip");
    const jobs = (payload.jobs || []).filter((job) => job.status === "done" && job.video_url);
    if (!jobs.length) {
      strip.className = "reels-history-strip empty-state";
      strip.textContent = "No reels yet.";
      return;
    }
    strip.className = "reels-history-strip";
    strip.innerHTML = "";
    for (const job of jobs) {
      const card = document.createElement("div");
      card.className = "reels-history-card";
      card.innerHTML = `<strong>${escapeHtml(job.duration_seconds)}s · ${escapeHtml(job.tone)}</strong><span>${escapeHtml(job.created_at)}</span>`;
      card.addEventListener("click", () => showResult(job));
      const actions = document.createElement("div");
      actions.className = "reels-history-actions";
      const download = document.createElement("button");
      download.type = "button";
      download.className = "btn btn-ghost reels-history-download";
      download.textContent = "Download";
      download.addEventListener("click", async (event) => {
        event.stopPropagation();
        showResult(job);
        try {
          await saveReel(job.job_id);
        } catch (error) {
          showError(error.message);
        }
      });
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn btn-ghost reels-history-delete";
      remove.textContent = "Delete";
      remove.addEventListener("click", async (event) => {
        event.stopPropagation();
        await deleteReel(job.job_id);
      });
      actions.appendChild(download);
      actions.appendChild(remove);
      card.appendChild(actions);
      strip.appendChild(card);
    }
  }

  function resetPreview() {
    state.jobId = null;
    const player = $("reels-player");
    player.pause();
    player.removeAttribute("src");
    player.load();
    player.hidden = true;
    $("reels-preview-empty").hidden = false;
    $("reels-result-actions").hidden = true;
    $("reels-plan-details").hidden = true;
    $("reels-plan-details").open = false;
    $("reels-status-pill").textContent = "Idle";
  }

  async function deleteReel(jobId) {
    if (!jobId) return;
    if (!window.confirm("Delete this reel from recently generated reels?")) return;
    showError("");
    try {
      await api(`/api/reels/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      if (state.jobId === jobId) resetPreview();
      await refreshHistory();
    } catch (error) {
      showError(error.message);
    }
  }

  async function clearAllReels() {
    if (!window.confirm("Clear all recently generated reels?")) return;
    showError("");
    try {
      await api("/api/workspace/clear", { method: "POST", body: JSON.stringify({ section: "reels" }) });
      resetPreview();
      await refreshHistory();
    } catch (error) {
      showError(error.message);
    }
  }

  async function pollJob(jobId) {
    const job = await api(`/api/reels/jobs/${jobId}`);
    setProgress(job);
    if (job.status === "done") {
      state.generating = false;
      $("reels-generate").disabled = false;
      showResult(job);
      await refreshHistory();
      return;
    }
    if (job.status === "error") {
      state.generating = false;
      $("reels-generate").disabled = false;
      showError(job.error || "Reel generation failed.");
      return;
    }
    state.poll = window.setTimeout(() => pollJob(jobId).catch((error) => showError(error.message)), 700);
  }

  async function previewPlan() {
    showError("");
    showNote("");
    try {
      const payload = await api("/api/reels/plan", { method: "POST", body: JSON.stringify(requestBody()) });
      renderPlan(payload.plan);
      $("reels-status-pill").textContent = payload.plan.planner_source === "local_llm" ? "LLM plan" : "Heuristic plan";
    } catch (error) {
      showError(error.message);
      throw error;
    }
  }

  async function copyAllPhotoFrames(button) {
    showError("");
    try {
      const frames = await ensurePhotoFrames();
      const payload = await api("/api/reels/frames/export", {
        method: "POST",
        body: JSON.stringify({
          frames,
          tone: $("reels-tone").value,
          duration_seconds: Number($("reels-duration").value || 30),
          visual_style: $("reels-visual-style") && $("reels-visual-style").value.trim() ? $("reels-visual-style").value.trim() : null,
          hook: sectionValue("reels-hook") || null,
          body: sectionValue("reels-body") || null,
          cta: sectionValue("reels-cta") || null,
        }),
      });
      const copied = await copyText(payload.text, button);
      if (!copied) throw new Error("Could not copy the photo frames.");
      showNote("Copied every photo frame. Paste that into an AI, then paste the improved descriptions back here.");
    } catch (error) {
      showError(error.message);
    }
  }

  async function writeFrameTexts(mode, frameIndex) {
    if (state.writingFrames) return;
    showError("");
    showNote("");
    setFrameWriteBusy(true);
    try {
      const frames = await ensurePhotoFrames();
      const payload = await api("/api/reels/frames/generate", {
        method: "POST",
        body: JSON.stringify({
          frames,
          mode,
          purpose: $("reels-frame-purpose") ? $("reels-frame-purpose").value : "scene",
          frame_index: Number.isInteger(frameIndex) ? frameIndex : null,
          tone: $("reels-tone").value,
          visual_style: $("reels-visual-style") && $("reels-visual-style").value.trim() ? $("reels-visual-style").value.trim() : null,
          ...llmSelection(),
        }),
      });
      if (!payload.ok) {
        throw new Error(payload.hint || payload.error || "No local LLM is running.");
      }
      const next = collectFrameDescriptions();
      for (const item of payload.frames || []) {
        if (typeof item.index === "number" && item.description) next[item.index] = item.description;
      }
      applyFrameDescriptions(next);
      const count = (payload.frames || []).length;
      showNote(
        mode === "enhance"
          ? `Enhanced ${count} photo frame${count === 1 ? "" : "s"} with the local LLM.`
          : `Generated text for ${count} photo frame${count === 1 ? "" : "s"} with the local LLM.`,
      );
    } catch (error) {
      showError(error.message);
    } finally {
      setFrameWriteBusy(false);
    }
  }

  async function applyPastedFrameText() {
    showError("");
    showNote("");
    try {
      const frames = await ensurePhotoFrames();
      const text = $("reels-frame-paste") ? $("reels-frame-paste").value : "";
      const payload = await api("/api/reels/frames/parse", {
        method: "POST",
        body: JSON.stringify({ text, frame_count: frames.length }),
      });
      applyFrameDescriptions(payload.descriptions || []);
      const applied = (payload.descriptions || []).filter((item) => item && item.trim()).length;
      showNote(`Applied pasted descriptions to ${applied} photo frame${applied === 1 ? "" : "s"}.`);
    } catch (error) {
      showError(error.message);
    }
  }

  async function generate() {
    if (state.generating) return;
    showError("");
    showNote("");
    try {
      const body = requestBody();
      state.generating = true;
      $("reels-generate").disabled = true;
      $("reels-player").hidden = true;
      $("reels-preview-empty").hidden = false;
      $("reels-result-actions").hidden = true;
      const job = await api("/api/reels/generate", { method: "POST", body: JSON.stringify(body) });
      state.jobId = job.job_id;
      setProgress(job);
      await pollJob(job.job_id);
    } catch (error) {
      state.generating = false;
      $("reels-generate").disabled = false;
      showError(error.message);
    }
  }

  async function boot() {
    updatePace();
    try {
      renderCapabilities(await api("/api/reels/capabilities"));
      if (!state.recommendations) {
        renderRecommendations(await api("/api/reels/recommendations"));
      }
      if (state.capabilities) fillComfyModels(state.capabilities);
      await refreshHistory();
    } catch (error) {
      showError(error.message);
    }
  }

  $("reels-hook").addEventListener("input", updatePace);
  $("reels-body").addEventListener("input", updatePace);
  $("reels-cta").addEventListener("input", updatePace);
  $("reels-duration").addEventListener("input", updatePace);
  $("reels-sample").addEventListener("click", () => {
    if (combinedScript()) return;
    $("reels-hook").value = SAMPLE.hook;
    $("reels-body").value = SAMPLE.body;
    $("reels-cta").value = SAMPLE.cta;
    updatePace();
  });
  $("reels-preview-plan").addEventListener("click", () => previewPlan().catch(() => {}));
  if ($("reels-refresh-frames")) $("reels-refresh-frames").addEventListener("click", () => previewPlan().catch(() => {}));
  if ($("reels-copy-frames")) {
    $("reels-copy-frames").addEventListener("click", (event) => copyAllPhotoFrames(event.currentTarget));
  }
  if ($("reels-generate-frames")) {
    $("reels-generate-frames").addEventListener("click", () => writeFrameTexts("generate"));
  }
  if ($("reels-enhance-frames")) {
    $("reels-enhance-frames").addEventListener("click", () => writeFrameTexts("enhance"));
  }
  if ($("reels-apply-frames")) {
    $("reels-apply-frames").addEventListener("click", applyPastedFrameText);
  }
  $("reels-generate").addEventListener("click", generate);
  if ($("reels-clear-history")) $("reels-clear-history").addEventListener("click", clearAllReels);
  if ($("reels-visual")) $("reels-visual").addEventListener("change", updateComfyPanel);
  if ($("reels-comfy-model")) $("reels-comfy-model").addEventListener("change", refreshReelPairing);
  if ($("reels-clip")) $("reels-clip").addEventListener("change", refreshReelPairing);
  if ($("reels-vae")) $("reels-vae").addEventListener("change", refreshReelPairing);
  if ($("reels-lora-strength")) {
    $("reels-lora-strength").addEventListener("input", () => {
      $("reels-lora-strength-value").textContent = Number($("reels-lora-strength").value).toFixed(2);
    });
  }
  if ($("reels-denoise")) {
    $("reels-denoise").addEventListener("input", () => {
      $("reels-denoise-value").textContent = denoiseLabel($("reels-denoise").value);
    });
  }
  const dropzone = $("reels-ref-dropzone");
  if (dropzone) {
    dropzone.addEventListener("click", () => $("reels-ref-input").click());
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        $("reels-ref-input").click();
      }
    });
    dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", async (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragover");
      const files = [...((event.dataTransfer && event.dataTransfer.files) || [])];
      try {
        if (files.length) await uploadReferenceFiles(files);
      } catch (error) {
        showError(error.message);
      }
    });
  }
  if ($("reels-ref-input")) {
    $("reels-ref-input").addEventListener("change", async () => {
      const files = [...($("reels-ref-input").files || [])];
      try {
        if (files.length) await uploadReferenceFiles(files);
      } catch (error) {
        showError(error.message);
      }
      $("reels-ref-input").value = "";
    });
  }
  updateComfyPanel();
  $("reels-copy-plan").addEventListener("click", async (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!state.plan) return;
    await copyText(formatPlan(state.plan), $("reels-copy-plan"));
  });
  $("reels-download").addEventListener("click", async () => {
    showError("");
    try {
      await saveReel(state.jobId);
    } catch (error) {
      showError(error.message);
    }
  });
  $("reels-open-folder").addEventListener("click", async () => {
    try {
      await openSavedFolder(state.jobId, state.savedPath);
    } catch (error) {
      showError(error.message);
    }
  });
  document.addEventListener("studio:reels", boot);
  document.addEventListener("studio:comfy-ready", boot);
  boot();
})();
