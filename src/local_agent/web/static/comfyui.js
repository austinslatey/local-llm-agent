(() => {
  const $ = (id) => document.getElementById(id);
  const ASSET_GROUPS = [
    ["checkpoints", "Checkpoints"],
    ["diffusion_models", "UNET / Diffusion"],
    ["loras", "LoRAs"],
    ["vaes", "VAEs"],
    ["controlnets", "ControlNets"],
    ["upscalers", "Upscalers"],
    ["text_encoders", "CLIP / Text Encoders"],
  ];

  const state = {
    config: null,
    assets: null,
    poll: null,
  };

  function escapeHtml(value) {
    return String(value || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function names(values) {
    return (values || []).map((item) => (item && item.name ? item.name : String(item))).filter(Boolean);
  }

  function setBadge(status) {
    const badges = [$("comfy-launcher-badge"), $("reels-comfy-badge")].filter(Boolean);
    const label = status === "running" ? "Running" : status === "starting" ? "Starting…" : "Stopped";
    const cls = status === "running" ? "badge badge-ok" : status === "starting" ? "badge" : "badge badge-muted";
    for (const badge of badges) {
      badge.className = cls;
      badge.textContent = label;
    }
  }

  function fillConfig(payload) {
    state.config = payload;
    if ($("comfy-install-path") && payload.comfyui_dir) $("comfy-install-path").value = payload.comfyui_dir;
    if ($("comfy-models-path") && payload.comfyui_models_dir) {
      $("comfy-models-path").value = payload.comfyui_models_dir;
    }
    if (payload.comfyui_url) {
      if ($("settings-comfy-url")) $("settings-comfy-url").value = payload.comfyui_url;
      if ($("comfy-url") && !$("comfy-url").dataset.touched) $("comfy-url").value = payload.comfyui_url;
    }
    const logs = payload.recent_logs || [];
    if ($("comfy-startup-log")) {
      $("comfy-startup-log").textContent = logs.length
        ? logs.join("\n")
        : "ComfyUI has not been launched from this app yet.";
    }
    setBadge(payload.status || (payload.reachable ? "running" : "stopped"));
  }

  function renderAssets(payload) {
    state.assets = payload;
    const root = $("comfy-assets-summary");
    if (!root) return;
    root.innerHTML = ASSET_GROUPS.map(([key, label]) => {
      const items = names(payload[key]);
      const folder = (payload.folders && payload.folders[key]) || {};
      const hint = folder.hint || folder.expected || "";
      const list = items.length
        ? `<ul>${items.map((name) => `<li>${escapeHtml(name)}</li>`).join("")}</ul>`
        : `<p class="lede">${escapeHtml(hint || `No ${label} found.`)}</p>`;
      return `<details class="comfy-asset-card"${items.length ? "" : " open"}>
        <summary><strong>${escapeHtml(label)}</strong><span class="badge ${items.length ? "badge-ok" : "badge-muted"}">${items.length}</span></summary>
        ${list}
      </details>`;
    }).join("");
  }

  async function refreshConfig() {
    const payload = await api("/api/comfyui/config");
    fillConfig(payload);
    return payload;
  }

  async function refreshAssets() {
    const payload = await api("/api/comfyui/assets");
    renderAssets(payload);
    return payload;
  }

  async function savePaths() {
    const payload = await api("/api/comfyui/config", {
      method: "POST",
      body: JSON.stringify({
        comfyui_dir: $("comfy-install-path") ? $("comfy-install-path").value.trim() : "",
        comfyui_models_dir: $("comfy-models-path") ? $("comfy-models-path").value.trim() : "",
        comfyui_url: ($("settings-comfy-url") && $("settings-comfy-url").value.trim()) || ($("comfy-url") && $("comfy-url").value.trim()) || "http://127.0.0.1:8188",
      }),
    });
    fillConfig(payload);
    return payload;
  }

  async function launchComfy() {
    setBadge("starting");
    await savePaths();
    const payload = await api("/api/comfyui/launch", {
      method: "POST",
      body: JSON.stringify({
        comfyui_dir: $("comfy-install-path") ? $("comfy-install-path").value.trim() : null,
        comfyui_models_dir: $("comfy-models-path") ? $("comfy-models-path").value.trim() : null,
        wait_seconds: 8,
      }),
    });
    fillConfig(payload);
    if (!payload.ready && payload.managed_running) pollUntilReady();
    await refreshAssets();
    document.dispatchEvent(new CustomEvent("studio:comfy-ready"));
    return payload;
  }

  async function stopComfy() {
    const payload = await api("/api/comfyui/stop", { method: "POST", body: "{}" });
    fillConfig(payload);
    return payload;
  }

  async function rescanModels() {
    await savePaths().catch(() => null);
    await refreshConfig();
    await refreshAssets();
    document.dispatchEvent(new CustomEvent("studio:comfy-ready"));
  }

  function pollUntilReady() {
    window.clearTimeout(state.poll);
    state.poll = window.setTimeout(async () => {
      try {
        const payload = await refreshConfig();
        if (payload.reachable) {
          await refreshAssets();
          document.dispatchEvent(new CustomEvent("studio:comfy-ready"));
          return;
        }
        if (payload.managed_running) pollUntilReady();
      } catch (error) {
        console.error(error);
      }
    }, 1200);
  }

  function bind(id, handler) {
    const node = $(id);
    if (node) node.addEventListener("click", () => handler().catch((error) => console.error(error)));
  }

  bind("comfy-launch", launchComfy);
  bind("comfy-stop", stopComfy);
  bind("comfy-rescan", rescanModels);
  bind("comfy-save-paths", savePaths);
  bind("image-comfy-launch", launchComfy);
  bind("reels-comfy-launch", launchComfy);
  bind("reels-comfy-rescan", rescanModels);

  window.ComfyLauncher = {
    refreshConfig,
    refreshAssets,
    launchComfy,
    rescanModels,
    names,
  };

  refreshConfig()
    .then(() => refreshAssets())
    .catch((error) => console.error(error));
})();
