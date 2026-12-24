const DOWNLOAD_URL =
  "https://github.com/austinslatey/local-llm-agent/releases/latest/download/LocalLLMAgent.exe";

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
