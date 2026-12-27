(() => {
  const $ = (id) => document.getElementById(id);
  if (!$("view-reels")) return;

  const SAMPLE = [
    "Stop scrolling — this 30-second trick changes how you plan your day.",
    "Most people start with a huge to-do list and freeze.",
    "Pick one outcome, write the first tiny step, and start a 10-minute timer.",
    "When the timer ends, you already have momentum.",
    "Save this and try it before lunch.",
  ].join("\n");

  const state = {
    capabilities: null,
    jobId: null,
    poll: null,
    generating: false,
  };

  function words(text) {
    return (text || "").trim().split(/\s+/).filter(Boolean);
  }

  function updatePace() {
    const count = words($("reels-script").value).length;
    const seconds = Number($("reels-duration").value || 30);
    const pace = seconds ? (count / seconds).toFixed(1) : "0.0";
    $("reels-pace-badge").textContent = `${count} words · ${pace} w/s`;
    $("reels-duration-label").textContent = `${seconds} seconds`;
    $("reels-sample").hidden = Boolean($("reels-script").value.trim());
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
    const script = $("reels-script").value.trim();
    if (!script) throw new Error("Paste or write a script first.");
    return {
      script,
      duration_seconds: Number($("reels-duration").value || 30),
      tone: $("reels-tone").value,
      voice: $("reels-voice").value || "auto",
      music_mood: $("reels-music").value,
      visual_engine: $("reels-visual").value,
      provider: $("provider-select") ? $("provider-select").value : null,
      model: $("model-select") && $("model-select").value ? $("model-select").value : null,
    };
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
      option.value = item.engine === "edge-tts" ? `edge-tts:${item.id}` : item.id === "auto" ? "auto" : item.engine;
      if (item.id === "auto") option.value = "auto";
      option.textContent = `${item.name} · ${item.local ? "Local" : "Online"}`;
      voice.appendChild(option);
    }
    if ([...voice.options].some((option) => option.value === current)) voice.value = current;
    if (!payload.ffmpeg_available && payload.ffmpeg_hint) showError(payload.ffmpeg_hint);
    else if (payload.tts_note) showNote(payload.tts_note);
  }

  function renderPlan(plan) {
    const body = $("reels-plan-body");
    body.innerHTML = (plan.segments || [])
      .map((segment) => {
        const captions = (segment.caption_chunks || []).map((chunk) => escapeHtml(chunk.text)).join(" · ");
        return `<article class="reels-segment">
          <strong>${segment.is_hook ? "Hook" : `Beat ${segment.index}`} · ${segment.start_sec.toFixed(1)}–${segment.end_sec.toFixed(1)}s</strong>
          <p>${escapeHtml(segment.text)}</p>
          <p class="lede">${escapeHtml(segment.motion)} · ${escapeHtml(segment.transition)}</p>
          <p class="lede">${captions}</p>
        </article>`;
      })
      .join("");
    $("reels-plan-details").hidden = false;
    $("reels-plan-details").open = true;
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

  function showResult(job) {
    const player = $("reels-player");
    player.src = `${job.video_url}?t=${Date.now()}`;
    player.hidden = false;
    $("reels-preview-empty").hidden = true;
    $("reels-result-actions").hidden = false;
    $("reels-download").href = job.download_url;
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
      const button = document.createElement("button");
      button.type = "button";
      button.className = "reels-history-card";
      button.innerHTML = `<strong>${escapeHtml(job.duration_seconds)}s · ${escapeHtml(job.tone)}</strong><span>${escapeHtml(job.created_at)}</span>`;
      button.addEventListener("click", () => showResult(job));
      strip.appendChild(button);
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
      await refreshHistory();
    } catch (error) {
      showError(error.message);
    }
  }

  $("reels-script").addEventListener("input", updatePace);
  $("reels-duration").addEventListener("input", updatePace);
  $("reels-sample").addEventListener("click", () => {
    if ($("reels-script").value.trim()) return;
    $("reels-script").value = SAMPLE;
    updatePace();
  });
  $("reels-preview-plan").addEventListener("click", previewPlan);
  $("reels-generate").addEventListener("click", generate);
  document.addEventListener("studio:reels", boot);
  boot();
})();
