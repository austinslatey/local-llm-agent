const DOWNLOAD_URL =
  "https://github.com/austinslatey/local-llm-agent/releases/latest/download/LocalLLMAgent.exe";
const LATEST_RELEASE_API =
  "https://api.github.com/repos/austinslatey/local-llm-agent/releases/latest";

const modal = document.getElementById("smartscreen-modal");
const continueLink = document.getElementById("continue-download");
let lastFocus = null;

function openModal() {
  lastFocus = document.activeElement;
  modal.hidden = false;
  document.body.style.overflow = "hidden";
  continueLink.focus();
}

function closeModal() {
  modal.hidden = true;
  document.body.style.overflow = "";
  if (lastFocus && typeof lastFocus.focus === "function") {
    lastFocus.focus();
  }
}

function startDownload() {
  const anchor = document.createElement("a");
  anchor.href = DOWNLOAD_URL;
  anchor.setAttribute("download", "LocalLLMAgent.exe");
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

function setLatestVersion(tag) {
  const label = tag.startsWith("v") ? tag : `v${tag}`;
  for (const node of document.querySelectorAll("[data-latest-version]")) {
    node.textContent = label;
  }
}

async function refreshLatestVersion() {
  try {
    const response = await fetch(LATEST_RELEASE_API, {
      headers: { Accept: "application/vnd.github+json" },
    });
    if (!response.ok) {
      return;
    }
    const payload = await response.json();
    if (payload && payload.tag_name) {
      setLatestVersion(String(payload.tag_name));
    }
  } catch (_error) {
    // Keep the static fallback version if GitHub is unreachable.
  }
}

function setupTour() {
  const tabs = document.querySelectorAll("[data-tour-target]");
  const panels = document.querySelectorAll("[data-tour-panel]");
  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-tour-target");
      for (const other of tabs) {
        const active = other === tab;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-selected", active ? "true" : "false");
      }
      for (const panel of panels) {
        const active = panel.getAttribute("data-tour-panel") === target;
        panel.hidden = !active;
        panel.classList.toggle("is-active", active);
      }
    });
  }
}

for (const button of document.querySelectorAll(".js-download")) {
  button.addEventListener("click", (event) => {
    event.preventDefault();
    openModal();
  });
}

for (const closer of document.querySelectorAll("[data-close-modal]")) {
  closer.addEventListener("click", closeModal);
}

continueLink.addEventListener("click", (event) => {
  event.preventDefault();
  startDownload();
  closeModal();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !modal.hidden) {
    closeModal();
  }
});

setupTour();
refreshLatestVersion();
