const imageState = {
  connected: false,
  catalog: null,
  quality: "standard",
  aspect: "1:1",
  model: "",
  modelType: "checkpoint",
  family: "Model",
  loras: [],
  source: null,
  results: [],
  history: [],
  generating: false,
  enhancing: false,
  clip: "",
  vae: "",
  pairing: null,
};

function imageApi(path, options = {}) {
  return api(path, options);
}

function comfyUrl() {
  return ($("comfy-url") && $("comfy-url").value.trim()) || "http://127.0.0.1:8188";
}

function isEditMode() {
  return Boolean(imageState.source && imageState.source.comfy_name);
}

function setStudioError(message) {
  const box = $("image-studio-error");
  if (!box) return;
  if (!message) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.hidden = false;
  box.textContent = message;
}

function renderComfyPill(status) {
  const pill = $("comfy-connection-pill");
  if (!pill) return;
  if (status && status.connected) {
    pill.className = badgeClass("ok");
    pill.textContent = "ComfyUI connected";
    return;
  }
  pill.className = badgeClass("bad");
  pill.textContent = "ComfyUI offline";
}

function fillSelect(select, values, preferred) {
  if (!select) return;
  const previous = preferred || select.value;
  select.innerHTML = "";
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
  if ([...select.options].some((option) => option.value === previous)) {
    select.value = previous;
  }
}

function catalogModels() {
  const catalog = imageState.catalog || {};
  const checkpoints = (catalog.checkpoints || []).map((item) => ({
    name: item.name || item,
    family: item.family || "Model",
    modelType: "checkpoint",
  }));
  const diffusion = (catalog.diffusion_models || []).map((item) => ({
    name: item.name || item,
    family: item.family || "Model",
    modelType: "unet",
  }));
  return [...checkpoints, ...diffusion];
}

function groupedModels(query) {
  const needle = (query || "").trim().toLowerCase();
  const groups = new Map();
  for (const model of catalogModels()) {
    if (needle && !model.name.toLowerCase().includes(needle) && !model.family.toLowerCase().includes(needle)) {
      continue;
    }
    const family = ["SDXL", "Flux", "Qwen Image", "Z-Image"].includes(model.family) ? model.family : "Other";
    if (!groups.has(family)) groups.set(family, []);
    groups.get(family).push(model);
  }
  return groups;
}

function renderModelMenu() {
  const list = $("image-model-list");
  if (!list) return;
  const groups = groupedModels($("image-model-search") ? $("image-model-search").value : "");
  list.innerHTML = "";
  if (![...groups.values()].some((items) => items.length)) {
    const empty = document.createElement("p");
    empty.className = "lede";
    empty.textContent = imageState.connected
      ? "No matching models. Install checkpoints or diffusion models in ComfyUI."
      : "Start ComfyUI, then refresh models.";
    list.appendChild(empty);
    return;
  }
  for (const family of ["Qwen Image", "Z-Image", "SDXL", "Flux", "Other"]) {
    const items = groups.get(family) || [];
    if (!items.length) continue;
    const heading = document.createElement("div");
    heading.className = "image-model-group";
    heading.textContent = family === "Other" ? `OLDER MODELS` : family;
    if (family === "Other") {
      const count = document.createElement("span");
      count.textContent = String(items.length);
      heading.appendChild(count);
    }
    list.appendChild(heading);
    for (const model of items) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "image-model-option" + (model.name === imageState.model ? " is-active" : "");
      button.innerHTML = `<span class="model-family">${escapeHtml(model.family)}</span><span>${escapeHtml(model.name)}</span>`;
      button.addEventListener("click", () => selectImageModel(model));
      list.appendChild(button);
    }
  }
}

function selectImageModel(model) {
  const changed = imageState.model !== model.name;
  imageState.model = model.name;
  imageState.modelType = model.modelType;
  imageState.family = model.family;
  $("image-model-family").textContent = model.family;
  $("image-model-label").textContent = model.name;
  $("image-model-menu").hidden = true;
  if (changed) {
    imageState.clip = "";
    imageState.vae = "";
  }
  refreshCompanionPairing();
}

function fillAssetSelect(select, values, preferred) {
  if (!select) return;
  const previous = preferred || select.value;
  select.innerHTML = "";
  const auto = document.createElement("option");
  auto.value = "";
  auto.textContent = "Auto";
  select.appendChild(auto);
  for (const value of values || []) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.appendChild(option);
  }
  if ([...select.options].some((option) => option.value === previous)) {
    select.value = previous;
  }
}

async function refreshCompanionPairing() {
  const row = $("image-companion-row");
  const summary = $("image-companion-summary");
  if (!row) return;
  if (imageState.modelType !== "unet" || !imageState.model) {
    row.hidden = true;
    imageState.pairing = null;
    imageState.clip = "";
    imageState.vae = "";
    return;
  }
  row.hidden = false;
  const catalog = imageState.catalog || {};
  fillAssetSelect($("image-clip-select"), catalog.clips || catalog.text_encoders || [], imageState.clip);
  fillAssetSelect($("image-vae-select"), catalog.vaes || [], imageState.vae);
  try {
    const params = new URLSearchParams({
      model: imageState.model,
      model_type: imageState.modelType,
      url: comfyUrl(),
    });
    if (imageState.clip) params.set("clip", imageState.clip);
    if (imageState.vae) params.set("vae", imageState.vae);
    const pairing = await imageApi(`/api/comfyui/pairing?${params.toString()}`);
    imageState.pairing = pairing;
    const clipLabel = pairing.clips && pairing.clips.length > 1 ? pairing.clips.join(" + ") : pairing.clip || "none";
    if (summary) {
      summary.textContent = pairing.error
        ? pairing.error
        : `Using ${clipLabel} (${pairing.clip_type || "clip"}) and VAE ${pairing.vae || "none"}.`;
    }
    if (!imageState.clip && pairing.clip && $("image-clip-select")) {
      $("image-clip-select").value = pairing.clip;
    }
    if (!imageState.vae && pairing.vae && $("image-vae-select")) {
      $("image-vae-select").value = pairing.vae;
    }
    if (pairing.error) setStudioError(pairing.error);
  } catch (error) {
    if (summary) summary.textContent = error.message;
  }
}

function ensureDefaultModel() {
  const models = catalogModels();
  if (!models.length) {
    imageState.model = "";
    $("image-model-family").textContent = "Model";
    $("image-model-label").textContent = "Select a model";
    return;
  }
  const current = models.find((item) => item.name === imageState.model);
  selectImageModel(current || models[0]);
}

function renderLoraPopover() {
  const available = $("image-lora-available");
  const active = $("image-lora-active");
  if (!available || !active) return;
  const query = ($("image-lora-search").value || "").trim().toLowerCase();
  const selected = new Set(imageState.loras.map((item) => item.name));
  available.innerHTML = "";
  const loras = ((imageState.catalog && imageState.catalog.loras) || []).filter(
    (name) => !selected.has(name) && (!query || name.toLowerCase().includes(query)),
  );
  if (!loras.length) {
    const empty = document.createElement("p");
    empty.className = "lede";
    empty.textContent = imageState.connected ? "No matching LoRAs." : "Connect ComfyUI to list LoRAs.";
    available.appendChild(empty);
  }
  for (const name of loras) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = name;
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      addLora(name);
    });
    available.appendChild(button);
  }
  active.innerHTML = "";
  for (const lora of imageState.loras) {
    const card = document.createElement("div");
    card.className = "lora-card";
    card.innerHTML = `
      <div class="lora-card-head">
        <strong>${escapeHtml(lora.name)}</strong>
        <button type="button" class="btn btn-ghost" data-remove-lora="${escapeHtml(lora.name)}">Remove</button>
      </div>
      <label>Model <input type="range" min="0" max="2" step="0.05" value="${lora.strength_model}" data-lora-model="${escapeHtml(lora.name)}" /> <span>${lora.strength_model.toFixed(2)}</span></label>
      <label>CLIP <input type="range" min="0" max="2" step="0.05" value="${lora.strength_clip}" data-lora-clip="${escapeHtml(lora.name)}" /> <span>${lora.strength_clip.toFixed(2)}</span></label>
    `;
    active.appendChild(card);
  }
  active.querySelectorAll("[data-remove-lora]").forEach((button) => {
    button.addEventListener("click", () => removeLora(button.dataset.removeLora));
  });
  active.querySelectorAll("[data-lora-model]").forEach((input) => {
    input.addEventListener("input", () => updateLoraStrength(input.dataset.loraModel, "strength_model", input.value));
  });
  active.querySelectorAll("[data-lora-clip]").forEach((input) => {
    input.addEventListener("input", () => updateLoraStrength(input.dataset.loraClip, "strength_clip", input.value));
  });
  const badge = $("image-lora-count");
  if (imageState.loras.length) {
    badge.hidden = false;
    badge.textContent = String(imageState.loras.length);
  } else {
    badge.hidden = true;
  }
}

function addLora(name) {
  if (imageState.loras.some((item) => item.name === name)) return;
  imageState.loras.push({ name, strength_model: 0.8, strength_clip: 0.8 });
  renderLoraPopover();
}

function removeLora(name) {
  imageState.loras = imageState.loras.filter((item) => item.name !== name);
  renderLoraPopover();
}

function updateLoraStrength(name, key, value) {
  const lora = imageState.loras.find((item) => item.name === name);
  if (!lora) return;
  lora[key] = Number(value);
  renderLoraPopover();
}

function updateModeUi() {
  const editing = isEditMode();
  $("image-mode-pill").textContent = editing ? "Edit Image" : "Create Image";
  $("image-mode-pill").className = badgeClass(editing ? "warn" : "muted");
  $("edit-strength-row").hidden = !editing;
  $("image-generate").textContent = imageState.generating ? "Working…" : editing ? "Edit" : "Create";
  $("image-prompt").placeholder = editing
    ? "Describe how to edit this image..."
    : "Describe your image or how to edit it...";
  const preview = $("image-source-preview");
  if (imageState.source) {
    preview.hidden = false;
    $("image-source-thumb").src = imageState.source.preview_url;
    $("image-source-name").textContent = imageState.source.filename || imageState.source.comfy_name;
  } else {
    preview.hidden = true;
  }
}

function renderGallery() {
  const gallery = $("image-gallery");
  const empty = $("image-empty");
  if (!imageState.results.length) {
    gallery.hidden = true;
    gallery.innerHTML = "";
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  gallery.hidden = false;
  gallery.innerHTML = "";
  for (const item of imageState.results) {
    const card = document.createElement("article");
    card.className = "image-card";
    const meta = item.metadata || {};
    const before = imageState.source && meta.source_image
      ? `<figure><img src="${escapeHtml(imageState.source.preview_url)}" alt="Before" /><figcaption>Before</figcaption></figure>`
      : "";
    card.innerHTML = `
      <div class="image-card-preview ${before ? "is-compare" : ""}">
        ${before}
        <figure>
          <img src="${escapeHtml(item.url)}" alt="Generated image" draggable="true" data-reuse-url="${escapeHtml(item.url)}" />
          ${before ? "<figcaption>After</figcaption>" : ""}
        </figure>
      </div>
      <p class="image-card-meta">${escapeHtml(meta.prompt || "")}</p>
      <div class="action-row">
        <button type="button" class="btn btn-secondary" data-use-source="${escapeHtml(item.url)}">Use as Source (Edit Again)</button>
        <a class="btn btn-ghost" href="${escapeHtml(item.url)}" download="${escapeHtml(item.filename)}">Download</a>
        <button type="button" class="btn btn-ghost" data-copy-prompt="${escapeHtml(meta.prompt || "")}">Copy Prompt</button>
        <button type="button" class="btn btn-ghost" data-copy-seed="${escapeHtml(String(meta.seed ?? ""))}">Copy Seed</button>
      </div>
    `;
    gallery.appendChild(card);
  }
  gallery.querySelectorAll("[data-use-source]").forEach((button) => {
    button.addEventListener("click", () => useImageUrlAsSource(button.dataset.useSource));
  });
  gallery.querySelectorAll("[data-copy-prompt]").forEach((button) => {
    button.addEventListener("click", (event) => copyText(button.dataset.copyPrompt, event.currentTarget));
  });
  gallery.querySelectorAll("[data-copy-seed]").forEach((button) => {
    button.addEventListener("click", (event) => copyText(button.dataset.copySeed, event.currentTarget));
  });
  gallery.querySelectorAll("[data-reuse-url]").forEach((img) => {
    img.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData("text/uri-list", img.dataset.reuseUrl);
      event.dataTransfer.setData("text/plain", img.dataset.reuseUrl);
    });
  });
}

function renderHistory() {
  const strip = $("image-history-strip");
  if (!strip) return;
  strip.innerHTML = "";
  if (!imageState.history.length) {
    strip.innerHTML = `<p class="lede">Generated images will appear here.</p>`;
    return;
  }
  for (const item of imageState.history) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-thumb";
    const meta = item.metadata || {};
    button.innerHTML = `<img src="${escapeHtml(item.url)}" alt="" /><span>${escapeHtml(meta.prompt || item.filename)}</span>`;
    button.addEventListener("click", () => reuseHistoryItem(item));
    strip.appendChild(button);
  }
}

function reuseHistoryItem(item) {
  const meta = item.metadata || {};
  if (meta.prompt) $("image-prompt").value = meta.prompt;
  if (meta.negative_prompt) {
    $("image-negative").value = meta.negative_prompt;
    $("image-negative-wrap").hidden = false;
  }
  if (meta.seed != null) $("image-seed").value = meta.seed;
  imageState.results = [item, ...imageState.results.filter((row) => row.filename !== item.filename)];
  renderGallery();
}

async function refreshComfyStatus() {
  const pill = $("comfy-connection-pill");
  if (pill) {
    pill.className = badgeClass("muted");
    pill.textContent = "ComfyUI checking…";
  }
  try {
    const status = await imageApi(`/api/comfyui/status?url=${encodeURIComponent(comfyUrl())}`);
    imageState.catalog = status;
    imageState.connected = Boolean(status.connected);
    renderComfyPill(status);
    fillSelect($("image-sampler"), status.samplers || ["euler", "dpmpp_2m"], "euler");
    fillSelect($("image-scheduler"), status.schedulers || ["normal", "karras"], "normal");
    ensureDefaultModel();
    renderModelMenu();
    renderLoraPopover();
    refreshCompanionPairing();
    if (!status.connected) {
      setStudioError(status.hint || status.error || "Start ComfyUI on http://127.0.0.1:8188 or enter your ComfyUI URL above");
    } else {
      setStudioError(status.hint || "");
    }
  } catch (error) {
    imageState.connected = false;
    renderComfyPill(null);
    setStudioError(error.message);
  }
}

async function refreshImageHistory() {
  try {
    const payload = await imageApi("/api/comfyui/history");
    imageState.history = payload.images || [];
    renderHistory();
  } catch (error) {
    console.error(error);
  }
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read the image file."));
    reader.readAsDataURL(file);
  });
}

async function uploadSourceDataUrl(dataUrl, filename) {
  setStudioError("");
  const payload = await imageApi("/api/comfyui/upload", {
    method: "POST",
    body: JSON.stringify({
      filename: filename || "upload.png",
      data_url: dataUrl,
      comfyui_url: comfyUrl(),
    }),
  });
  imageState.source = payload;
  updateModeUi();
}

async function uploadSourceFile(file) {
  const dataUrl = await fileToDataUrl(file);
  await uploadSourceDataUrl(dataUrl, file.name);
}

async function useImageUrlAsSource(url) {
  const response = await fetch(url);
  const blob = await response.blob();
  const dataUrl = await fileToDataUrl(blob);
  await uploadSourceDataUrl(dataUrl, url.split("/").pop() || "source.png");
}

function currentDenoise() {
  const advanced = $("image-denoise").value;
  if (advanced) return Number(advanced);
  if (isEditMode()) return Number($("edit-denoise").value || 0.65);
  return 1;
}

async function generateImage(event) {
  if (event) event.preventDefault();
  if (imageState.generating) return;
  const prompt = $("image-prompt").value.trim();
  const custom = $("image-custom-workflow").value.trim();
  if (!prompt && !custom) {
    setStudioError("Describe the image or the edit first.");
    return;
  }
  if (!imageState.model && !custom) {
    setStudioError("Choose a ComfyUI model first.");
    return;
  }
  imageState.generating = true;
  $("image-generate").disabled = true;
  updateModeUi();
  setStudioError("");
  const seedRaw = $("image-seed").value;
  const stepsRaw = $("image-steps").value;
  const cfgRaw = $("image-cfg").value;
  try {
    const payload = await imageApi("/api/comfyui/generate", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        negative_prompt: $("image-negative").value,
        model: imageState.model,
        model_type: imageState.modelType,
        loras: imageState.loras,
        source_image: isEditMode() ? imageState.source.comfy_name : null,
        quality: imageState.quality,
        aspect: imageState.aspect,
        batch_size: Number($("image-batch").value || 1),
        steps: stepsRaw ? Number(stepsRaw) : null,
        cfg: cfgRaw ? Number(cfgRaw) : null,
        denoise: currentDenoise(),
        sampler_name: $("image-sampler").value || null,
        scheduler: $("image-scheduler").value || null,
        seed: seedRaw === "" ? null : Number(seedRaw),
        custom_workflow_json: custom || null,
        comfyui_url: comfyUrl(),
        clip: imageState.modelType === "unet" ? ($("image-clip-select") && $("image-clip-select").value) || imageState.clip || null : null,
        vae: imageState.modelType === "unet" ? ($("image-vae-select") && $("image-vae-select").value) || imageState.vae || null : null,
      }),
    });
    imageState.results = [...(payload.images || []), ...imageState.results];
    renderGallery();
    await refreshImageHistory();
  } catch (error) {
    setStudioError(error.message);
  } finally {
    imageState.generating = false;
    $("image-generate").disabled = false;
    updateModeUi();
  }
}

async function enhanceImagePrompt() {
  const prompt = $("image-prompt").value.trim();
  if (!prompt) {
    setStudioError("Write a short prompt before enhancing.");
    return;
  }
  imageState.enhancing = true;
  $("image-enhance").disabled = true;
  try {
    const payload = await imageApi("/api/comfyui/enhance-prompt", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        editing: isEditMode(),
        provider: $("provider-select").value,
        model: $("model-select").value || undefined,
      }),
    });
    if (!payload.ok) {
      setStudioError(payload.hint || payload.error || "No local LLM is running.");
      return;
    }
    $("image-prompt").value = payload.prompt;
    setStudioError("");
  } catch (error) {
    setStudioError(error.message);
  } finally {
    imageState.enhancing = false;
    $("image-enhance").disabled = false;
  }
}

function closePopovers(except) {
  for (const id of ["image-model-menu", "image-lora-popover", "image-advanced-popover"]) {
    if (id !== except && $(id)) $(id).hidden = true;
  }
  if (except !== "image-history-drawer" && $("image-history-drawer")) {
    $("image-history-drawer").hidden = true;
  }
}

function bindImageStudio() {
  if (!$("view-images")) return;
  $("comfy-refresh").addEventListener("click", refreshComfyStatus);
  document.addEventListener("studio:comfy-ready", refreshComfyStatus);
  $("comfy-url").addEventListener("change", refreshComfyStatus);
  $("quality-pills").addEventListener("click", (event) => {
    const button = event.target.closest("[data-quality]");
    if (!button) return;
    imageState.quality = button.dataset.quality;
    for (const item of $("quality-pills").querySelectorAll("button")) {
      item.classList.toggle("is-active", item === button);
    }
  });
  $("aspect-pills").addEventListener("click", (event) => {
    const button = event.target.closest("[data-aspect]");
    if (!button) return;
    imageState.aspect = button.dataset.aspect;
    for (const item of $("aspect-pills").querySelectorAll("button")) {
      item.classList.toggle("is-active", item === button);
    }
  });
  $("edit-denoise").addEventListener("input", () => {
    $("edit-denoise-value").textContent = Number($("edit-denoise").value).toFixed(2);
  });
  for (const chip of document.querySelectorAll("[data-image-example]")) {
    chip.addEventListener("click", () => {
      $("image-prompt").value = chip.dataset.imageExample;
      $("image-prompt").focus();
    });
  }
  const dropzone = $("image-dropzone");
  dropzone.addEventListener("click", () => $("image-file-input").click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      $("image-file-input").click();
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
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    try {
      if (file) {
        await uploadSourceFile(file);
        return;
      }
      const uri = event.dataTransfer.getData("text/uri-list") || event.dataTransfer.getData("text/plain");
      if (uri) await useImageUrlAsSource(uri);
    } catch (error) {
      setStudioError(error.message);
    }
  });
  $("image-file-input").addEventListener("change", async () => {
    const file = $("image-file-input").files && $("image-file-input").files[0];
    if (!file) return;
    try {
      await uploadSourceFile(file);
    } catch (error) {
      setStudioError(error.message);
    }
    $("image-file-input").value = "";
  });
  $("image-source-clear").addEventListener("click", () => {
    imageState.source = null;
    updateModeUi();
  });
  $("image-negative-toggle").addEventListener("click", () => {
    $("image-negative-wrap").hidden = !$("image-negative-wrap").hidden;
  });
  $("image-history-toggle").addEventListener("click", async () => {
    const open = $("image-history-drawer").hidden;
    closePopovers("image-history-drawer");
    $("image-history-drawer").hidden = !open;
    if (!$("image-history-drawer").hidden) await refreshImageHistory();
  });
  $("image-history-close").addEventListener("click", () => {
    $("image-history-drawer").hidden = true;
  });
  $("image-lora-toggle").addEventListener("click", () => {
    const open = $("image-lora-popover").hidden;
    closePopovers("image-lora-popover");
    $("image-lora-popover").hidden = !open;
    renderLoraPopover();
  });
  $("image-lora-search").addEventListener("input", renderLoraPopover);
  if ($("image-lora-popover")) {
    $("image-lora-popover").addEventListener("click", (event) => {
      event.stopPropagation();
    });
  }
  if ($("image-lora-done")) {
    $("image-lora-done").addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      $("image-lora-popover").hidden = true;
    });
  }
  $("image-model-button").addEventListener("click", () => {
    const open = $("image-model-menu").hidden;
    closePopovers("image-model-menu");
    $("image-model-menu").hidden = !open;
    renderModelMenu();
    $("image-model-search").focus();
  });
  $("image-model-search").addEventListener("input", renderModelMenu);
  if ($("image-clip-select")) {
    $("image-clip-select").addEventListener("change", () => {
      imageState.clip = $("image-clip-select").value;
      refreshCompanionPairing();
    });
  }
  if ($("image-vae-select")) {
    $("image-vae-select").addEventListener("change", () => {
      imageState.vae = $("image-vae-select").value;
      refreshCompanionPairing();
    });
  }
  $("image-advanced-toggle").addEventListener("click", () => {
    const open = $("image-advanced-popover").hidden;
    closePopovers("image-advanced-popover");
    $("image-advanced-popover").hidden = !open;
  });
  $("image-enhance").addEventListener("click", enhanceImagePrompt);
  $("image-composer").addEventListener("submit", generateImage);
  document.addEventListener("click", (event) => {
    const path = typeof event.composedPath === "function" ? event.composedPath() : [];
    const insideComposer = path.some(
      (node) =>
        node instanceof Element &&
        (node.classList.contains("image-composer") ||
          node.classList.contains("image-model-picker") ||
          node.classList.contains("image-lora-popover") ||
          node.classList.contains("image-advanced-popover") ||
          node.classList.contains("image-model-menu")),
    );
    if (insideComposer) return;
    if (event.target instanceof Element && (event.target.closest(".image-composer") || event.target.closest(".image-model-picker"))) {
      return;
    }
    closePopovers();
  });
  document.addEventListener("studio:images", () => {
    refreshComfyStatus();
    refreshImageHistory();
  });
  updateModeUi();
}

bindImageStudio();
if ($("view-images")) {
  refreshComfyStatus();
}
