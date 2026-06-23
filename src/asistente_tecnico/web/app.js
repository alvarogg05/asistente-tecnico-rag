"use strict";

const API_BASE_URL = window.location.protocol.startsWith("http")
  ? window.location.origin
  : "http://127.0.0.1:8000";
const FETCH_TIMEOUT_MS = 120000;

const chatEl = document.getElementById("chat");
const composerEl = document.getElementById("composer");
const questionEl = document.getElementById("question");
const btnSend = document.getElementById("btn-send");
const btnClear = document.getElementById("btn-clear");
const selPdf = document.getElementById("sel-pdf");
const inpTopK = document.getElementById("inp-topk");
const chkDebug = document.getElementById("chk-debug");
const badgeEl = document.getElementById("status-badge");

document.addEventListener("DOMContentLoaded", () => {
  loadSources();
  checkHealth();
  composerEl.addEventListener("submit", handleSubmit);
  btnClear.addEventListener("click", clearChat);
  questionEl.addEventListener("input", resizeQuestionBox);
});

async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    const data = await response.json();
    if (data.status === "ok") {
      badgeEl.textContent = `OK · ${data.chunks_indexed} chunks`;
      badgeEl.dataset.state = "ok";
      badgeEl.title = `${data.collection} · ${data.embedding_provider}/${data.generation_provider}`;
      return;
    }
    badgeEl.textContent = "Sin índice";
    badgeEl.dataset.state = "warning";
    badgeEl.title = data.reason || "La colección no está disponible";
  } catch {
    badgeEl.textContent = "Offline";
    badgeEl.dataset.state = "error";
    badgeEl.title = "No se pudo conectar con la API";
  }
}

async function loadSources() {
  try {
    const response = await fetch(`${API_BASE_URL}/sources`);
    if (!response.ok) return;
    const data = await response.json();
    for (const source of data.sources || []) {
      const option = document.createElement("option");
      option.value = source;
      option.textContent = source;
      selPdf.appendChild(option);
    }
  } catch {
    // El selector queda disponible con la opción "Todos".
  }
}

async function handleSubmit(event) {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question) return;

  appendMessage("user", question);
  questionEl.value = "";
  resizeQuestionBox();
  setInputEnabled(false);

  const typingEl = showTyping();
  const startedAt = performance.now();

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    const payload = {
      question,
      top_k: parseInt(inpTopK.value, 10) || 15,
      debug: chkDebug.checked,
    };
    if (selPdf.value) {
      payload.source_file = selPdf.value;
    }

    const response = await fetch(`${API_BASE_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();
    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    removeTyping(typingEl);
    appendBotMessage(data, elapsed);
  } catch (error) {
    removeTyping(typingEl);
    const message = error.name === "AbortError"
      ? "La API no respondió dentro del tiempo límite."
      : `Error: ${error.message}`;
    appendMessage("error", message);
  } finally {
    setInputEnabled(true);
    questionEl.focus();
  }
}

function appendMessage(type, text) {
  const messageEl = document.createElement("article");
  messageEl.className = `message ${type}`;

  const bodyEl = document.createElement("div");
  bodyEl.className = "message-body";
  bodyEl.textContent = text;
  messageEl.appendChild(bodyEl);

  chatEl.appendChild(messageEl);
  scrollToBottom();
}

function appendBotMessage(data, elapsedSec) {
  const messageEl = document.createElement("article");
  messageEl.className = "message bot";

  const copyButton = document.createElement("button");
  copyButton.className = "copy-button";
  copyButton.type = "button";
  copyButton.textContent = "Copiar";
  copyButton.addEventListener("click", () => copyAnswer(copyButton, data.answer));
  messageEl.appendChild(copyButton);

  const bodyEl = document.createElement("div");
  bodyEl.className = "message-body";
  bodyEl.innerHTML = formatAnswer(data.answer || "");
  messageEl.appendChild(bodyEl);

  const metaEl = document.createElement("div");
  metaEl.className = "message-meta";
  metaEl.textContent = `${elapsedSec}s`;
  messageEl.appendChild(metaEl);

  if (data.sources && data.sources.length > 0) {
    messageEl.appendChild(renderSources(data.sources));
  }
  if (data.debug) {
    messageEl.appendChild(renderDebug(data.debug));
  }

  chatEl.appendChild(messageEl);
  scrollToBottom();
}

function copyAnswer(button, answer) {
  navigator.clipboard.writeText(answer || "").then(() => {
    button.textContent = "Copiado";
    setTimeout(() => {
      button.textContent = "Copiar";
    }, 1400);
  });
}

function formatAnswer(text) {
  let safe = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/^(\s*)[*-]\s+/gm, "$1• ");
  return safe;
}

function renderSources(sources) {
  const details = document.createElement("details");
  details.className = "sources";
  details.open = true;

  const summary = document.createElement("summary");
  summary.textContent = `Fuentes (${sources.length})`;
  details.appendChild(summary);

  const list = document.createElement("ul");
  for (const source of sources) {
    const item = document.createElement("li");
    const pages = source.page_start === source.page_end
      ? `pág. ${source.page_start}`
      : `págs. ${source.page_start}-${source.page_end}`;
    const section = source.section_title && source.section_title !== "-"
      ? ` · ${source.section_title}`
      : "";
    const similarity = source.similarity == null
      ? ""
      : ` · sim. ${(source.similarity * 100).toFixed(0)}%`;
    item.textContent = `${source.source_file} · ${pages}${section}${similarity}`;
    list.appendChild(item);
  }
  details.appendChild(list);
  return details;
}

function renderDebug(debug) {
  const details = document.createElement("details");
  details.className = "debug-block";

  const summary = document.createElement("summary");
  summary.textContent = `Debug (${debug.context_chunks_used.length} chunks, ${debug.prompt_chars} chars)`;
  details.appendChild(summary);

  const pre = document.createElement("pre");
  pre.textContent = debug.context_chunks_used.map((chunk) => {
    const distance = chunk.distance == null ? "vecino" : chunk.distance.toFixed(4);
    return `${chunk.chunk_id} | ${chunk.source_file} p${chunk.pages} | ${chunk.section} | ${distance}`;
  }).join("\n");
  details.appendChild(pre);
  return details;
}

function showTyping() {
  const typingEl = document.createElement("div");
  typingEl.className = "typing";
  typingEl.textContent = "Generando respuesta";
  chatEl.appendChild(typingEl);
  scrollToBottom();
  return typingEl;
}

function removeTyping(element) {
  if (element && element.parentNode) {
    element.parentNode.removeChild(element);
  }
}

function resizeQuestionBox() {
  questionEl.style.height = "auto";
  questionEl.style.height = `${Math.min(questionEl.scrollHeight, 132)}px`;
}

function setInputEnabled(enabled) {
  questionEl.disabled = !enabled;
  btnSend.disabled = !enabled;
}

function clearChat() {
  chatEl.innerHTML = "";
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    chatEl.scrollTop = chatEl.scrollHeight;
  });
}
