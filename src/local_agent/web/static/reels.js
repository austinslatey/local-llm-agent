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

  const STEPS = ["script", "frames", "visuals", "preview"];
  const SPEAKING_WPS = 2.5;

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
    selectedFrame: 0,
    selectedFrames: new Set(),
    expandedFrames: new Set(),
    generatingFrames: new Set(),
    currentStep: "script",
    completedSteps: new Set(["script"]),
    scriptOpen: false,
    detection: null,
    modelsLoaded: false,
    detectOnly: false,
    optimizedTone: null,
    optimizedDuration: null,
    detecting: false,
  };

  function words(text) {
    return (text || "").trim().split(/\s+/).filter(Boolean);
  }

  function estimatedSpokenSeconds(count) {
    if (!count) return 0;
    return Math.max(1, Math.round(count / SPEAKING_WPS));
  }

  function truncate(text, limit) {
    const value = String(text || "").trim();
    if (value.length <= limit) return value;
    return `${value.slice(0, limit - 1).trim()}…`;
  }

  function updatePace() {
    const count = words(combinedScript()).length;
    const seconds = Number($("reels-duration").value || 30);
    const spoken = estimatedSpokenSeconds(count);
    $("reels-pace-badge").textContent = `${count} words · ~${spoken}s spoken`;
    $("reels-duration-label").textContent = `${seconds} seconds`;
    $("reels-sample").hidden = Boolean(combinedScript());
    updateScriptSummary();
    refreshStepper();
    maybeSuggestReoptimize();
  }

  function updateScriptSummary() {
    const hook = sectionValue("reels-hook");
    const body = sectionValue("reels-body");
    const cta = sectionValue("reels-cta");
    const setLine = (id, fallback, value) => {
      const node = $(id);
      if (!node) return;
      const span = node.querySelector("span");
      if (span) span.textContent = value ? truncate(value, 110) : fallback;
    };
    setLine("reels-script-hook-preview", "Add a hook that stops the scroll.", hook);
    setLine("reels-script-body-preview", "Add the spoken body.", body);
    setLine("reels-script-cta-preview", "Add a closing call to action.", cta);
  }

  function setScriptOpen(open) {
    state.scriptOpen = Boolean(open);
    const editor = $("reels-script-editor");
    const summary = $("reels-script-summary");
    const button = $("reels-edit-script");
    if (editor) editor.hidden = !state.scriptOpen;
    if (summary) summary.hidden = state.scriptOpen;
    if (button) {
      button.setAttribute("aria-expanded", state.scriptOpen ? "true" : "false");
      button.textContent = state.scriptOpen ? "Done editing" : "Edit Script";
    }
    if (state.scriptOpen && $("reels-hook")) $("reels-hook").focus();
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
    const comfyModel = concreteModelValue($("reels-comfy-model") ? $("reels-comfy-model").value : "");
    const loraName = concreteModelValue($("reels-lora") ? $("reels-lora").value : "");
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
      comfyui_clip: concreteModelValue($("reels-clip") && $("reels-clip").value) || null,
      comfyui_vae: concreteModelValue($("reels-vae") && $("reels-vae").value) || null,
      visual_denoise: Number(($("reels-denoise") && $("reels-denoise").value) || 0.6),
      visual_style: $("reels-visual-style") && $("reels-visual-style").value.trim() ? $("reels-visual-style").value.trim() : null,
      reference_ids: state.references.map((item) => item.id),
      llm_model: llmRequestValue($("reels-llm-model") ? $("reels-llm-model").value : "auto"),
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

  function applyFrameDescriptions(descriptions, overwriteEmpty = false) {
    const fields = [...document.querySelectorAll("[data-frame-description]")];
    fields.forEach((field, index) => {
      const value = descriptions[index];
      if (typeof value !== "string") return;
      if (overwriteEmpty || value.trim()) field.value = value.trim();
    });
    state.frameDescriptions = collectFrameDescriptions();
    renderFrameEditors(state.plan);
  }

  function llmSelection() {
    return {
      llm_model: llmRequestValue($("reels-llm-model") ? $("reels-llm-model").value : "auto"),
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
      "reels-bulk-generate",
      "reels-bulk-enhance",
      "reels-bulk-delete",
      "reels-frame-detail-generate",
      "reels-frame-detail-enhance",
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
    if (state.modelsLoaded && state.detection) {
      applyRecommendedModels(state.detection);
      applyDetectionLabels(state.detection, true);
    }
    const badge = $("reels-comfy-badge");
    if (badge) {
      const live = Boolean(comfy && comfy.available);
      badge.className = live ? "badge badge-ok" : "badge badge-muted";
      badge.textContent = live ? "Running" : "Stopped";
    }
    updateStatusToggle(payload, tts, comfy);
  }

  function updateStatusToggle(payload, tts, comfy) {
    const toggle = $("reels-status-toggle");
    if (!toggle) return;
    const loaded = state.detection && state.modelsLoaded ? state.detection.status_bar : "";
    const bits = [
      loaded || (payload.llm_available ? "LLM" : "No LLM"),
      loaded ? "" : comfy && comfy.available ? "ComfyUI" : "Kinetic",
      payload.ffmpeg_available ? "FFmpeg" : "No FFmpeg",
      loaded ? "" : tts ? "Voice" : "Silent",
    ].filter(Boolean);
    toggle.textContent = bits.join(" · ");
  }

  function statusLabel(stateName) {
    return {
      ready: "Ready",
      loading: "Loading",
      not_found: "Not found",
      fallback: "Fallback",
    }[stateName] || "Fallback";
  }

  function setModelStatus(id, stateName) {
    const node = $(id);
    if (!node) return;
    node.dataset.state = stateName;
    node.textContent = statusLabel(stateName);
  }

  function setDetectingStatus() {
    [
      "reels-visual-status",
      "reels-checkpoint-status",
      "reels-lora-status",
      "reels-clip-status",
      "reels-vae-status",
      "reels-llm-status",
      "reels-voice-status",
    ].forEach((id) => setModelStatus(id, "loading"));
  }

  function applyDetectionLabels(payload, loaded) {
    const labels = payload.labels || {};
    const statuses = payload.statuses || {};
    if ($("reels-visual-label")) $("reels-visual-label").textContent = labels.visual || "Visual Engine";
    if ($("reels-checkpoint-label")) $("reels-checkpoint-label").textContent = labels.checkpoint || "ComfyUI Model";
    if ($("reels-lora-label")) $("reels-lora-label").textContent = labels.lora || "LoRA";
    if ($("reels-clip-label")) $("reels-clip-label").textContent = labels.clip || "Text encoder";
    if ($("reels-vae-label")) $("reels-vae-label").textContent = labels.vae || "VAE";
    if ($("reels-llm-label")) $("reels-llm-label").textContent = labels.llm || "Local LLM (Prompt Enhancer)";
    if ($("reels-voice-label")) $("reels-voice-label").textContent = labels.voice || "Voice Preference";
    setModelStatus("reels-visual-status", statuses.visual || "fallback");
    setModelStatus("reels-checkpoint-status", statuses.checkpoint || "not_found");
    setModelStatus("reels-lora-status", statuses.lora || "fallback");
    setModelStatus("reels-clip-status", statuses.clip || "fallback");
    setModelStatus("reels-vae-status", statuses.vae || "fallback");
    setModelStatus("reels-llm-status", statuses.llm || "fallback");
    setModelStatus("reels-voice-status", statuses.voice || "fallback");
    const summary = $("reels-detect-summary");
    if (summary) {
      summary.hidden = false;
      const rec = payload.summary || {};
      $("reels-detect-stack").textContent = `Recommended stack: ${rec.stack || "Kinetic Motion"}${rec.llm ? ` · ${rec.llm}` : " · heuristic planner"}`;
      $("reels-detect-voice").textContent = `Voice: ${rec.voice || "Silent fallback"}`;
      $("reels-detect-vram").textContent = rec.estimated_vram_gb
        ? `Estimated VRAM: ${rec.estimated_vram_gb} GB`
        : rec.vram_known
          ? `Estimated VRAM: fits ${rec.hardware_vram_gb} GB detected`
          : "Estimated VRAM: unknown on this machine";
      $("reels-detect-why").textContent = `Why this: ${payload.why || ""}`;
    }
    if (loaded && payload.status_bar && $("reels-status-toggle")) {
      const ffmpeg = state.capabilities && state.capabilities.ffmpeg_available ? "FFmpeg" : "No FFmpeg";
      $("reels-status-toggle").textContent = `${payload.status_bar} · ${ffmpeg}`;
    }
  }

  function selectedOptionText(id) {
    const select = $(id);
    if (!select || !select.selectedOptions.length) return "";
    return select.selectedOptions[0].textContent || select.value || "";
  }

  function refreshLoadedStatusBar() {
    const toggle = $("reels-status-toggle");
    if (!toggle) return;
    const visual = $("reels-visual") ? $("reels-visual").value : "";
    const model = concreteModelValue($("reels-comfy-model") && $("reels-comfy-model").value);
    const visualBit = visual === "comfyui" && model ? `ComfyUI · ${model}` : visual === "kinetic" ? "Kinetic" : selectedOptionText("reels-visual") || "Auto visual";
    const llmValue = $("reels-llm-model") ? $("reels-llm-model").value : "auto";
    const llmBit = concreteModelValue(llmValue) || "No LLM";
    const voiceBit = selectedOptionText("reels-voice") || "Voice";
    const ffmpeg = state.capabilities && state.capabilities.ffmpeg_available ? "FFmpeg" : "No FFmpeg";
    toggle.textContent = `${visualBit} · ${llmBit} · ${voiceBit} · ${ffmpeg}`;
  }

  function refreshOverrideLabels() {
    if ($("reels-visual-label") && $("reels-visual")) {
      const visual = $("reels-visual").value;
      const model = concreteModelValue($("reels-comfy-model") && $("reels-comfy-model").value);
      $("reels-visual-label").textContent = visual === "comfyui" && model
        ? `Visual Engine: ComfyUI with ${model}`
        : visual === "kinetic"
          ? "Visual Engine: Kinetic Motion (Offline)"
          : `Visual Engine: ${selectedOptionText("reels-visual")}`;
    }
    if ($("reels-checkpoint-label")) {
      const model = concreteModelValue($("reels-comfy-model") && $("reels-comfy-model").value);
      $("reels-checkpoint-label").textContent = model ? `Best detected: ${model}` : "Best detected: Not found";
    }
    if ($("reels-voice-label")) {
      $("reels-voice-label").textContent = `Voice: ${selectedOptionText("reels-voice") || "Auto"}`;
    }
    if ($("reels-llm-label")) {
      const llm = $("reels-llm-model") ? $("reels-llm-model").value : "auto";
      $("reels-llm-label").textContent = concreteModelValue(llm)
        ? `Best detected: ${llm}`
        : llm === "__not_found__"
          ? "Best detected: Not found"
          : `Local LLM: ${selectedOptionText("reels-llm-model")}`;
    }
  }

  function concreteModelValue(value) {
    const cleaned = String(value || "").trim();
    if (!cleaned || cleaned === "auto" || cleaned === "__not_found__" || cleaned === "__none__") return "";
    return cleaned;
  }

  function llmRequestValue(value) {
    const cleaned = String(value || "auto").trim();
    if (!cleaned || cleaned === "__not_found__") return "auto";
    return cleaned;
  }

  function ensureSelectValue(select, value, label) {
    if (!select) return;
    const wanted = value == null ? "" : String(value);
    if (![...select.options].some((option) => option.value === wanted)) {
      const option = document.createElement("option");
      option.value = wanted;
      option.textContent = label || wanted || "Not found";
      select.appendChild(option);
    }
    select.value = wanted;
  }

  function applyRecommendedModels(payload) {
    const rec = payload.recommended || {};
    if ($("reels-visual") && rec.visual_engine) $("reels-visual").value = rec.visual_engine;
    ensureSelectValue($("reels-comfy-model"), rec.comfyui_model || "__not_found__", rec.comfyui_model || "Not found");
    ensureSelectValue(
      $("reels-lora"),
      rec.comfyui_lora || "__not_found__",
      rec.comfyui_lora === "__none__" ? "None" : rec.comfyui_lora || "Not found",
    );
    ensureSelectValue($("reels-clip"), rec.comfyui_clip || "__not_found__", rec.comfyui_clip || "Not found");
    ensureSelectValue($("reels-vae"), rec.comfyui_vae || "__not_found__", rec.comfyui_vae || "Not found");
    ensureSelectValue($("reels-llm-model"), rec.llm_model || "__not_found__", rec.llm_model === "__not_found__" || !rec.llm_model ? "Not found" : rec.llm_model);
    if ($("reels-voice") && rec.voice) selectVoice(rec.voice);
    if ($("reels-music") && rec.music_mood) $("reels-music").value = rec.music_mood;
    updateComfyPanel();
    refreshReelPairing();
  }

  function detectQuery() {
    const params = new URLSearchParams({
      tone: $("reels-tone") ? $("reels-tone").value : "energetic",
      duration_seconds: String(Number(($("reels-duration") && $("reels-duration").value) || 30)),
    });
    const style = $("reels-visual-style") && $("reels-visual-style").value.trim();
    if (style) params.set("visual_style", style);
    return `/api/reels/detect?${params.toString()}`;
  }

  function snapshotStatuses() {
    const ids = [
      "reels-visual-status",
      "reels-checkpoint-status",
      "reels-lora-status",
      "reels-clip-status",
      "reels-vae-status",
      "reels-llm-status",
      "reels-voice-status",
    ];
    return ids.map((id) => [id, $(id) ? $(id).dataset.state : ""]);
  }

  function restoreStatuses(snapshot) {
    for (const [id, stateName] of snapshot || []) {
      if (stateName) setModelStatus(id, stateName);
    }
  }

  async function runDetection({ load }) {
    if (state.detecting) return state.detection;
    state.detecting = true;
    const previousStatuses = snapshotStatuses();
    setDetectingStatus();
    showError("");
    try {
      const payload = await api(detectQuery());
      state.detection = payload;
      state.detectOnly = !load;
      applyRecommendedModels(payload);
      applyDetectionLabels(payload, true);
      state.modelsLoaded = true;
      state.optimizedTone = $("reels-tone").value;
      state.optimizedDuration = Number($("reels-duration").value || 30);
      if ($("reels-reoptimize")) $("reels-reoptimize").hidden = true;
      showNote(load ? "Loaded the best detected local models." : "Detection finished. Dropdowns now show the detected names.");
      return payload;
    } catch (error) {
      showError(error.message);
      throw error;
    } finally {
      state.detecting = false;
    }
  }

  function maybeSuggestReoptimize() {
    const banner = $("reels-reoptimize");
    if (!banner || !state.modelsLoaded) return;
    const tone = $("reels-tone") ? $("reels-tone").value : "";
    const duration = Number(($("reels-duration") && $("reels-duration").value) || 30);
    const toneChanged = state.optimizedTone && tone !== state.optimizedTone;
    const lengthChanged = state.optimizedDuration && Math.abs(duration - state.optimizedDuration) >= 10;
    banner.hidden = !(toneChanged || lengthChanged);
  }

  function markManualOverride() {
    refreshOverrideLabels();
    refreshLoadedStatusBar();
    if (!state.modelsLoaded) return;
    showNote("Manual override is active. Auto fallbacks stay available in each dropdown.");
  }

  function fillLlmModels(models) {
    const select = $("reels-llm-model");
    if (!select) return;
    const current = select.value || "__not_found__";
    select.innerHTML = "";
    const presets = [
      ["__not_found__", "Not found"],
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
    modelSelect.innerHTML = `<option value="__not_found__">Not found</option><option value="">Auto checkpoint</option>`;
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

  function fillSelectOptions(select, values, autoLabel, extras = []) {
    if (!select) return;
    const current = select.value;
    select.innerHTML = "";
    const missing = document.createElement("option");
    missing.value = "__not_found__";
    missing.textContent = "Not found";
    select.appendChild(missing);
    for (const [value, label] of extras) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    }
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
    fillSelectOptions($("reels-lora"), catalog.loras || [], "Auto", [["__none__", "None"]]);
    fillSelectOptions($("reels-clip"), catalog.text_encoders || catalog.clips || [], "Auto");
    fillSelectOptions($("reels-vae"), catalog.vaes || [], "Auto");
    refreshReelPairing();
  }

  function selectedComfyModel() {
    const select = $("reels-comfy-model");
    if (!select || !concreteModelValue(select.value)) return null;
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
      if ($("reels-clip") && concreteModelValue($("reels-clip").value)) params.set("clip", $("reels-clip").value);
      if ($("reels-vae") && concreteModelValue($("reels-vae").value)) params.set("vae", $("reels-vae").value);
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
    modelSelect.innerHTML = `<option value="__not_found__">Not found</option><option value="">Auto checkpoint</option>`;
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
    if (state.capabilities) fillComfyModels(state.capabilities);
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

  function frameStatus(index, description) {
    if (state.generatingFrames.has(index) || (state.generating && state.writingFrames === false && $("reels-status-pill") && /visual/i.test($("reels-status-pill").textContent))) {
      if (state.generatingFrames.has(index)) return "generating";
    }
    if (state.generatingFrames.has(index)) return "generating";
    return description ? "ready" : "empty";
  }

  function frameThumbUrl(index) {
    if (!state.jobId) return "";
    return `/api/reels/jobs/${encodeURIComponent(state.jobId)}/frames/${index}?t=${Date.now()}`;
  }

  function renderOverview(segments) {
    const wrap = $("reels-frame-overview");
    const strip = $("reels-frame-overview-strip");
    if (!wrap || !strip) return;
    wrap.hidden = !segments.length;
    strip.innerHTML = "";
    segments.forEach((segment, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "reels-overview-chip";
      button.dataset.jumpFrame = String(index);
      button.setAttribute("role", "tab");
      button.setAttribute("aria-selected", index === state.selectedFrame ? "true" : "false");
      button.title = segment.is_hook ? "Hook" : `Beat ${segment.index}`;
      if (index === state.selectedFrame) button.classList.add("is-active");
      if (state.selectedFrames.has(index)) button.classList.add("is-checked");
      const status = frameStatus(index, (state.frameDescriptions[index] || "").trim());
      button.dataset.status = status;
      button.textContent = String(index + 1);
      button.addEventListener("click", () => jumpToFrame(index));
      strip.appendChild(button);
    });
  }

  function updateBulkBar() {
    const bar = $("reels-bulk-bar");
    const count = $("reels-bulk-count");
    if (!bar) return;
    bar.hidden = state.selectedFrames.size === 0;
    if (count) count.textContent = `${state.selectedFrames.size} selected`;
  }

  function jumpToFrame(index) {
    state.selectedFrame = index;
    renderFrameEditors(state.plan);
    const card = document.querySelector(`[data-frame-card="${index}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      card.focus();
    }
    openFrameDetail(index);
  }

  function openFrameDetail(index) {
    const segments = (state.plan && state.plan.segments) || [];
    const segment = segments[index];
    const detail = $("reels-frame-detail");
    if (!segment || !detail) return;
    state.selectedFrame = index;
    detail.hidden = false;
    $("reels-frame-detail-title").textContent = `${segment.is_hook ? "Hook" : `Beat ${segment.index}`} · Photo frame description ${index + 1}`;
    $("reels-frame-detail-spoken").textContent = segment.text || "";
    $("reels-frame-detail-planner").textContent = segment.visual_prompt ? `Planner visual: ${segment.visual_prompt}` : "";
    const field = document.querySelector(`[data-frame-description="${index}"]`);
    $("reels-frame-detail-text").value = field ? field.value : state.frameDescriptions[index] || "";
    document.querySelectorAll("[data-frame-card]").forEach((card) => {
      card.classList.toggle("is-selected", Number(card.dataset.frameCard) === index);
    });
    document.querySelectorAll("[data-jump-frame]").forEach((chip) => {
      const active = Number(chip.dataset.jumpFrame) === index;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-selected", active ? "true" : "false");
    });
  }

  function closeFrameDetail() {
    const detail = $("reels-frame-detail");
    if (detail) detail.hidden = true;
  }

  function syncDetailToField() {
    const index = state.selectedFrame;
    const field = document.querySelector(`[data-frame-description="${index}"]`);
    const editor = $("reels-frame-detail-text");
    if (!field || !editor) return;
    field.value = editor.value;
    state.frameDescriptions = collectFrameDescriptions();
    const card = document.querySelector(`[data-frame-card="${index}"] .reels-frame-desc`);
    if (card) {
      const text = editor.value.trim();
      card.textContent = text || "No description yet.";
      card.classList.toggle("is-empty", !text);
    }
    const status = document.querySelector(`[data-frame-card="${index}"] .reels-frame-status`);
    if (status) {
      const next = frameStatus(index, editor.value.trim());
      status.dataset.status = next;
      status.textContent = next;
    }
  }

  function renderFrameEditors(plan) {
    const root = $("reels-frame-list");
    if (!root) return;
    const segments = (plan && plan.segments) || [];
    if (!segments.length) {
      root.innerHTML = `<div class="empty-state">Frame descriptions appear after Preview Segments.</div>`;
      renderOverview([]);
      closeFrameDetail();
      updateBulkBar();
      return;
    }
    const previous = collectFrameDescriptions();
    if (previous.length) state.frameDescriptions = previous;
    root.innerHTML = "";
    const grid = document.createElement("div");
    grid.className = "reels-frame-grid";
    const hidden = document.createElement("div");
    hidden.className = "reels-frame-hidden-fields";
    hidden.hidden = true;
    segments.forEach((segment, index) => {
      const saved = previous[index] || state.frameDescriptions[index] || "";
      const field = document.createElement("textarea");
      field.dataset.frameDescription = String(index);
      field.value = saved;
      field.setAttribute("aria-hidden", "true");
      hidden.appendChild(field);

      const description = saved.trim();
      const status = frameStatus(index, description);
      const expanded = state.expandedFrames.has(index);
      const card = document.createElement("article");
      card.className = "reels-frame-card";
      card.dataset.frameCard = String(index);
      card.tabIndex = 0;
      if (index === state.selectedFrame) card.classList.add("is-selected");
      if (state.selectedFrames.has(index)) card.classList.add("is-checked");
      const title = segment.is_hook ? "Hook" : `Beat ${segment.index}`;
      const thumb = frameThumbUrl(segment.index ?? index);
      card.innerHTML = `
        <header class="reels-frame-card-head">
          <label class="reels-frame-check">
            <input type="checkbox" data-select-frame="${index}" ${state.selectedFrames.has(index) ? "checked" : ""} />
            <span class="sr-only">Select frame ${index + 1}</span>
          </label>
          <strong>${escapeHtml(title)}</strong>
          <span class="reels-frame-status" data-status="${status}">${status}</span>
        </header>
        <div class="reels-frame-thumb" aria-hidden="true">
          ${thumb ? `<img src="${escapeHtml(thumb)}" alt="" onerror="this.remove()" />` : ""}
          <span>${index + 1}</span>
        </div>
        <p class="lede reels-frame-spoken">${escapeHtml(truncate(segment.text, 72))}</p>
        <p class="reels-frame-desc ${description ? "" : "is-empty"} ${expanded ? "is-expanded" : ""}">${escapeHtml(description || "No description yet.")}</p>
        <button type="button" class="btn btn-ghost reels-frame-expand" data-expand-frame="${index}">${expanded ? "Show less" : "Show more"}</button>
        <div class="reels-frame-actions">
          <button type="button" class="btn btn-secondary" data-generate-frame="${index}">Generate</button>
          <button type="button" class="btn btn-ghost" data-enhance-frame="${index}">Enhance</button>
          <button type="button" class="btn btn-ghost" data-edit-frame="${index}">Edit</button>
        </div>`;
      grid.appendChild(card);
    });
    root.appendChild(grid);
    root.appendChild(hidden);
    root.querySelectorAll("[data-generate-frame]").forEach((button) => {
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        writeFrameTexts("generate", Number(button.dataset.generateFrame));
      });
    });
    root.querySelectorAll("[data-enhance-frame]").forEach((button) => {
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        writeFrameTexts("enhance", Number(button.dataset.enhanceFrame));
      });
    });
    root.querySelectorAll("[data-edit-frame]").forEach((button) => {
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        jumpToFrame(Number(button.dataset.editFrame));
      });
    });
    root.querySelectorAll("[data-expand-frame]").forEach((button) => {
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        const index = Number(button.dataset.expandFrame);
        if (state.expandedFrames.has(index)) state.expandedFrames.delete(index);
        else state.expandedFrames.add(index);
        renderFrameEditors(state.plan);
      });
    });
    root.querySelectorAll("[data-select-frame]").forEach((input) => {
      input.addEventListener("click", (event) => event.stopPropagation());
      input.addEventListener("change", () => {
        const index = Number(input.dataset.selectFrame);
        if (input.checked) state.selectedFrames.add(index);
        else state.selectedFrames.delete(index);
        const card = document.querySelector(`[data-frame-card="${index}"]`);
        if (card) card.classList.toggle("is-checked", input.checked);
        updateBulkBar();
        renderOverview(segments);
      });
    });
    root.querySelectorAll("[data-frame-card]").forEach((card) => {
      card.addEventListener("click", () => jumpToFrame(Number(card.dataset.frameCard)));
      card.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          jumpToFrame(Number(card.dataset.frameCard));
        }
      });
    });
    state.frameDescriptions = collectFrameDescriptions();
    renderOverview(segments);
    updateBulkBar();
    if (!$("reels-frame-detail").hidden) openFrameDetail(Math.min(state.selectedFrame, segments.length - 1));
    refreshStepper();
  }

  function renderTimeline(plan) {
    const wrap = $("reels-timeline");
    const track = $("reels-timeline-track");
    if (!wrap || !track) return;
    const segments = (plan && plan.segments) || [];
    wrap.hidden = !segments.length;
    const total = Number((plan && plan.target_duration) || $("reels-duration").value || 30);
    track.innerHTML = segments
      .map((segment, index) => {
        const width = Math.max(8, ((segment.end_sec - segment.start_sec) / total) * 100);
        const captions = (segment.caption_chunks || []).map((chunk) => chunk.text).join(" · ");
        return `<button type="button" class="reels-timeline-beat" data-jump-frame="${index}" style="flex-basis:${width}%">
          <strong>${segment.is_hook ? "Hook" : `Beat ${segment.index}`}</strong>
          <span>${Number(segment.start_sec).toFixed(1)}–${Number(segment.end_sec).toFixed(1)}s</span>
          <em>${escapeHtml(truncate(captions || segment.text, 42))}</em>
        </button>`;
      })
      .join("");
    track.querySelectorAll("[data-jump-frame]").forEach((button) => {
      button.addEventListener("click", () => {
        setStep("frames");
        jumpToFrame(Number(button.dataset.jumpFrame));
      });
    });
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
    renderTimeline(plan);
    if ((plan.segments || []).length) {
      state.completedSteps.add("script");
      state.completedSteps.add("frames");
    }
    refreshStepper();
  }

  function setProgress(job) {
    $("reels-progress-card").hidden = false;
    $("reels-progress-label").textContent = job.stage_message || job.status;
    $("reels-progress-pct").textContent = `${job.progress || 0}%`;
    $("reels-progress-fill").style.width = `${job.progress || 0}%`;
    const meter = $("reels-progress-meter");
    if (meter) meter.setAttribute("aria-valuenow", String(job.progress || 0));
    $("reels-status-pill").textContent = job.status;
    const order = ["planning", "voiceover", "visuals", "music", "rendering", "done"];
    const current = order.indexOf(job.status);
    for (const item of $("reels-steps").querySelectorAll("li")) {
      const index = order.indexOf(item.dataset.step);
      item.classList.toggle("is-active", item.dataset.step === job.status);
      item.classList.toggle("is-done", current > index || job.status === "done");
    }
    const match = String(job.stage_message || "").match(/scene\s+(\d+)\s*\/\s*(\d+)/i);
    state.generatingFrames = new Set();
    if (job.status === "visuals" && match) {
      const currentScene = Number(match[1]) - 1;
      if (currentScene >= 0) state.generatingFrames.add(currentScene);
    }
    if (state.plan) renderFrameEditors(state.plan);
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
    $("view-reels").classList.add("has-reel");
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
    else if (state.plan) renderFrameEditors(state.plan);
    if (job.note) showNote(job.note);
    state.completedSteps.add("preview");
    state.completedSteps.add("visuals");
    setStep("preview");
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
      const card = document.createElement("article");
      card.className = "reels-history-card";
      card.tabIndex = 0;
      const poster = `/api/reels/jobs/${encodeURIComponent(job.job_id)}/poster`;
      card.innerHTML = `<div class="reels-history-thumb"><img src="${escapeHtml(poster)}" alt="" /><video muted playsinline preload="metadata" src="${escapeHtml(job.video_url)}"></video></div>
        <strong>${escapeHtml(job.duration_seconds)}s</strong>
        <div class="reels-history-tags">
          <span class="badge badge-muted">${escapeHtml(job.tone || "style")}</span>
          <span class="badge badge-muted">${escapeHtml(job.music_mood || "music")}</span>
        </div>
        <span class="lede">${escapeHtml(job.created_at)}</span>`;
      const img = card.querySelector("img");
      img.addEventListener("error", () => {
        img.hidden = true;
      });
      card.addEventListener("click", () => showResult(job));
      card.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          showResult(job);
        }
      });
      const actions = document.createElement("div");
      actions.className = "reels-history-actions";
      const download = document.createElement("button");
      download.type = "button";
      download.className = "btn btn-primary reels-history-download";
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
    $("view-reels").classList.remove("has-reel");
    if ($("reels-timeline")) $("reels-timeline").hidden = !(state.plan && (state.plan.segments || []).length);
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
      state.generatingFrames = new Set();
      setGenerateDisabled(false);
      showResult(job);
      await refreshHistory();
      return;
    }
    if (job.status === "error") {
      state.generating = false;
      state.generatingFrames = new Set();
      setGenerateDisabled(false);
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
      setStep("frames");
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

  async function writeFrameTexts(mode, frameIndex, frameIndexes) {
    if (state.writingFrames) return;
    showError("");
    showNote("");
    const indexes = Array.isArray(frameIndexes)
      ? frameIndexes
      : Number.isInteger(frameIndex)
        ? [frameIndex]
        : null;
    setFrameWriteBusy(true);
    if (indexes) indexes.forEach((index) => state.generatingFrames.add(index));
    else {
      const count = ((state.plan && state.plan.segments) || []).length;
      for (let index = 0; index < count; index += 1) state.generatingFrames.add(index);
    }
    if (state.plan) renderFrameEditors(state.plan);
    try {
      const frames = await ensurePhotoFrames();
      const targets = indexes || [null];
      const written = [];
      for (const target of targets) {
        const payload = await api("/api/reels/frames/generate", {
          method: "POST",
          body: JSON.stringify({
            frames,
            mode,
            purpose: $("reels-frame-purpose") ? $("reels-frame-purpose").value : "scene",
            frame_index: Number.isInteger(target) ? target : null,
            tone: $("reels-tone").value,
            visual_style: $("reels-visual-style") && $("reels-visual-style").value.trim() ? $("reels-visual-style").value.trim() : null,
            ...llmSelection(),
          }),
        });
        if (!payload.ok) {
          throw new Error(payload.hint || payload.error || "No local LLM is running.");
        }
        written.push(...(payload.frames || []));
      }
      const next = collectFrameDescriptions();
      for (const item of written) {
        if (typeof item.index === "number" && item.description) next[item.index] = item.description;
      }
      applyFrameDescriptions(next);
      const count = written.length;
      showNote(
        mode === "enhance"
          ? `Enhanced ${count} photo frame${count === 1 ? "" : "s"} with the local LLM.`
          : `Generated text for ${count} photo frame${count === 1 ? "" : "s"} with the local LLM.`,
      );
    } catch (error) {
      showError(error.message);
    } finally {
      state.generatingFrames = new Set();
      setFrameWriteBusy(false);
      if (state.plan) renderFrameEditors(state.plan);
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

  function deleteSelectedFrames() {
    if (!state.selectedFrames.size) return;
    const next = collectFrameDescriptions();
    for (const index of state.selectedFrames) next[index] = "";
    state.selectedFrames = new Set();
    applyFrameDescriptions(next, true);
    showNote("Cleared descriptions on the selected frames.");
  }

  function setGenerateDisabled(disabled) {
    if ($("reels-generate")) $("reels-generate").disabled = disabled;
    document.querySelectorAll("[data-reels-generate]").forEach((button) => {
      button.disabled = disabled;
    });
  }

  async function generate() {
    if (state.generating) return;
    showError("");
    showNote("");
    try {
      const body = requestBody();
      state.generating = true;
      setGenerateDisabled(true);
      $("reels-player").hidden = true;
      $("reels-preview-empty").hidden = false;
      $("reels-result-actions").hidden = true;
      $("view-reels").classList.remove("has-reel");
      setStep("preview");
      const job = await api("/api/reels/generate", { method: "POST", body: JSON.stringify(body) });
      state.jobId = job.job_id;
      setProgress(job);
      await pollJob(job.job_id);
    } catch (error) {
      state.generating = false;
      setGenerateDisabled(false);
      showError(error.message);
    }
  }

  function stepAvailable(step) {
    if (step === "script") return true;
    if (step === "frames") return Boolean(combinedScript()) || state.completedSteps.has("frames");
    if (step === "visuals") return Boolean(combinedScript()) || state.completedSteps.has("frames");
    if (step === "preview") return state.completedSteps.has("frames") || state.completedSteps.has("preview");
    return false;
  }

  function refreshStepper() {
    if (combinedScript()) state.completedSteps.add("script");
    if (state.plan && (state.plan.segments || []).length) state.completedSteps.add("frames");
    document.querySelectorAll("[data-reels-step]").forEach((button) => {
      const step = button.dataset.reelsStep;
      const current = step === state.currentStep;
      const complete = state.completedSteps.has(step);
      const available = stepAvailable(step) || complete || current;
      button.classList.toggle("is-current", current);
      button.classList.toggle("is-complete", complete && !current);
      button.disabled = !available;
      if (current) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    const workspace = $("reels-workspace");
    if (workspace) workspace.dataset.activeStep = state.currentStep;
  }

  function setStep(step) {
    if (!STEPS.includes(step)) return;
    if (!stepAvailable(step) && step !== state.currentStep) return;
    state.currentStep = step;
    if (step === "script" && !combinedScript()) setScriptOpen(true);
    refreshStepper();
    const zone = document.querySelector(`[data-reels-zone="${step === "visuals" ? "visuals" : step}"]`);
    if (zone && window.matchMedia("(max-width: 1279px)").matches) {
      zone.scrollIntoView({ behavior: "smooth", block: "start" });
    } else if (step === "visuals") {
      const section = $("reels-visuals-section");
      if (section) section.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function toggleStatusPopover(force) {
    const popover = $("reels-status-popover");
    const toggle = $("reels-status-toggle");
    if (!popover || !toggle) return;
    const open = typeof force === "boolean" ? force : popover.hidden;
    popover.hidden = !open;
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
  }

  async function boot() {
    updatePace();
    refreshStepper();
    try {
      renderCapabilities(await api("/api/reels/capabilities"));
      if (!state.recommendations) {
        renderRecommendations(await api("/api/reels/recommendations"));
      }
      if (state.capabilities) fillComfyModels(state.capabilities);
      await runDetection({ load: !state.modelsLoaded });
      await refreshHistory();
    } catch (error) {
      showError(error.message);
    }
  }

  $("reels-hook").addEventListener("input", updatePace);
  $("reels-body").addEventListener("input", updatePace);
  $("reels-cta").addEventListener("input", updatePace);
  $("reels-duration").addEventListener("input", updatePace);
  if ($("reels-tone")) $("reels-tone").addEventListener("change", maybeSuggestReoptimize);
  if ($("reels-load-best")) {
    $("reels-load-best").addEventListener("click", () => runDetection({ load: true }).catch(() => {}));
  }
  if ($("reels-detect-only")) {
    $("reels-detect-only").addEventListener("click", () => runDetection({ load: false }).catch(() => {}));
  }
  if ($("reels-reoptimize-apply")) {
    $("reels-reoptimize-apply").addEventListener("click", () => runDetection({ load: true }).catch(() => {}));
  }
  if ($("reels-reoptimize-dismiss")) {
    $("reels-reoptimize-dismiss").addEventListener("click", () => {
      if ($("reels-reoptimize")) $("reels-reoptimize").hidden = true;
      state.optimizedTone = $("reels-tone").value;
      state.optimizedDuration = Number($("reels-duration").value || 30);
    });
  }
  ["reels-visual", "reels-comfy-model", "reels-lora", "reels-clip", "reels-vae", "reels-llm-model", "reels-voice", "reels-music"].forEach((id) => {
    if ($(id)) $(id).addEventListener("change", markManualOverride);
  });
  $("reels-sample").addEventListener("click", () => {
    if (combinedScript()) return;
    $("reels-hook").value = SAMPLE.hook;
    $("reels-body").value = SAMPLE.body;
    $("reels-cta").value = SAMPLE.cta;
    setScriptOpen(true);
    updatePace();
  });
  $("reels-preview-plan").addEventListener("click", () => previewPlan().catch(() => {}));
  if ($("reels-generate-frames-from-script")) {
    $("reels-generate-frames-from-script").addEventListener("click", () => previewPlan().catch(() => {}));
  }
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
  if ($("reels-bulk-generate")) {
    $("reels-bulk-generate").addEventListener("click", () => writeFrameTexts("generate", undefined, [...state.selectedFrames]));
  }
  if ($("reels-bulk-enhance")) {
    $("reels-bulk-enhance").addEventListener("click", () => writeFrameTexts("enhance", undefined, [...state.selectedFrames]));
  }
  if ($("reels-bulk-delete")) $("reels-bulk-delete").addEventListener("click", deleteSelectedFrames);
  if ($("reels-bulk-clear")) {
    $("reels-bulk-clear").addEventListener("click", () => {
      state.selectedFrames = new Set();
      if (state.plan) renderFrameEditors(state.plan);
    });
  }
  if ($("reels-edit-script")) {
    $("reels-edit-script").addEventListener("click", () => setScriptOpen(!state.scriptOpen));
  }
  if ($("reels-frame-detail-close")) $("reels-frame-detail-close").addEventListener("click", closeFrameDetail);
  if ($("reels-frame-detail-text")) $("reels-frame-detail-text").addEventListener("input", syncDetailToField);
  if ($("reels-frame-detail-generate")) {
    $("reels-frame-detail-generate").addEventListener("click", () => writeFrameTexts("generate", state.selectedFrame));
  }
  if ($("reels-frame-detail-enhance")) {
    $("reels-frame-detail-enhance").addEventListener("click", () => writeFrameTexts("enhance", state.selectedFrame));
  }
  $("reels-generate").addEventListener("click", generate);
  document.querySelectorAll("[data-reels-generate]").forEach((button) => {
    button.addEventListener("click", generate);
  });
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
  document.querySelectorAll("[data-reels-step]").forEach((button) => {
    button.addEventListener("click", () => setStep(button.dataset.reelsStep));
  });
  const stepper = $("reels-stepper");
  if (stepper) {
    stepper.addEventListener("keydown", (event) => {
      const currentIndex = STEPS.indexOf(state.currentStep);
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const delta = event.key === "ArrowRight" ? 1 : -1;
        const next = STEPS[Math.max(0, Math.min(STEPS.length - 1, currentIndex + delta))];
        setStep(next);
        const nextButton = document.querySelector(`[data-reels-step="${next}"]`);
        if (nextButton) nextButton.focus();
      }
    });
  }
  if ($("reels-status-toggle")) {
    $("reels-status-toggle").addEventListener("click", (event) => {
      event.stopPropagation();
      toggleStatusPopover();
    });
  }
  document.addEventListener("click", (event) => {
    const wrap = document.querySelector(".reels-status-wrap");
    if (wrap && !wrap.contains(event.target)) toggleStatusPopover(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      toggleStatusPopover(false);
      closeFrameDetail();
    }
  });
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
  setScriptOpen(true);
  boot();
})();
