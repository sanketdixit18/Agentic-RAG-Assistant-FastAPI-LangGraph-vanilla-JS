"use strict";
/* Agentic RAG Assistant: vanilla JS client for the FastAPI backend (REST + SSE). */

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

// Anonymous per-browser identity: the server only returns conversations owned by this id.
let clientId = store.get("clientId");
if (!clientId) { clientId = crypto.randomUUID(); store.set("clientId", clientId); }

const state = { threads: [], active: null, docs: [], busy: false, controller: null };
const TOOL_LABELS = {
  web_search: "Searching the web", calculator: "Calculating",
  get_stock_price: "Fetching stock quote", rag_tool: "Reading your PDF",
};

/* ---------------- helpers ---------------- */
async function api(path, opts = {}) {
  const res = await fetch("/api" + path, { ...opts, headers: { "X-Client-Id": clientId, ...(opts.headers || {}) } });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
    throw new Error(typeof detail === "string" ? detail : "Request failed");
  }
  return res.status === 204 ? null : res.json();
}

let toastTimer;
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3200);
}

/* Minimal, XSS-safe markdown: everything is HTML-escaped first, then formatted. */
function md(src) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const blocks = [];
  src = src.replace(/```[\w-]*\n?([\s\S]*?)(```|$)/g, (_, code) => {
    blocks.push(`<pre><code>${esc(code.replace(/\n$/, ""))}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });
  const inline = (s) => s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?]|$)/g, "$1<em>$2</em>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  const out = []; let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (const raw of esc(src).split("\n")) {
    const line = raw.trimEnd(); let m;
    if ((m = line.match(/^\s*[-*]\s+(.*)/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(m[1])}</li>`); }
    else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(m[1])}</li>`); }
    else {
      close();
      if (!line.trim()) continue;
      if ((m = line.match(/^#{1,6}\s+(.*)/))) out.push(`<h3>${inline(m[1])}</h3>`);
      else if ((m = line.match(/^&gt;\s?(.*)/))) out.push(`<blockquote>${inline(m[1])}</blockquote>`);
      else if (/^\u0000\d+\u0000$/.test(line)) out.push(line);
      else out.push(`<p>${inline(line)}</p>`);
    }
  }
  close();
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[+i]);
}

/* ---------------- rendering ---------------- */
function renderThreads() {
  const ul = $("threads"); ul.replaceChildren();
  for (const t of state.threads) {
    const li = el("li", t.id === state.active ? "active" : "");
    const open = el("button", "t", t.title); open.title = t.title;
    open.onclick = () => selectThread(t.id);
    const del = el("button", "icon del", "✕"); del.title = "Delete conversation"; del.setAttribute("aria-label", "Delete conversation");
    del.onclick = (e) => { e.stopPropagation(); removeThread(t.id); };
    li.append(open, del); ul.append(li);
  }
}

function renderDocs() {
  const ul = $("docs"); ul.replaceChildren();
  for (const d of state.docs) {
    const li = el("li"); li.append(el("span", "", "📄 " + d.name), el("small", "", `${d.pages}p · ${d.chunks} chunks`));
    li.title = d.name; ul.append(li);
  }
  renderStarters();
}

function renderStarters() {
  const box = $("starters"); box.replaceChildren();
  const prompts = state.docs.length
    ? ["Summarize the uploaded document", "What are the key takeaways?", "List the main topics covered"]
    : ["What is (12.5 * 4) / 3?", "What's the stock price of AAPL?", "Search the web for the latest LangGraph news", "What can you do?"];
  for (const p of prompts) { const b = el("button", "", p); b.onclick = () => send(p); box.append(b); }
}

function messageEl(role) {
  const wrap = el("div", `msg ${role}`);
  const chips = el("div", "chips"); const bubble = el("div", "bubble"); const sources = el("div", "chips");
  wrap.append(chips, bubble, sources); $("messages").append(wrap);
  $("app").classList.add("has-messages");
  return { wrap, chips, bubble, sources };
}

function addSources(box, sources) {
  box.replaceChildren(...sources.map((s) => el("span", "chip src", `📄 ${s.source} · p.${s.page}`)));
}

function renderHistory(messages) {
  $("messages").replaceChildren();
  $("app").classList.toggle("has-messages", messages.length > 0);
  for (const m of messages) {
    const ui = messageEl(m.role);
    if (m.role === "user") { ui.bubble.textContent = m.content; continue; }
    for (const name of m.tools || []) ui.chips.append(el("span", "chip ok", TOOL_LABELS[name] || name));
    ui.bubble.innerHTML = md(m.content); addSources(ui.sources, m.sources || []);
  }
  scrollDown(true);
}

function scrollDown(force) {
  const s = $("scroll");
  if (force || s.scrollHeight - s.scrollTop - s.clientHeight < 140) s.scrollTop = s.scrollHeight;
}

/* ---------------- data flow ---------------- */
async function loadThreads() { state.threads = await api("/threads"); renderThreads(); }

async function createThread() {
  const t = await api("/threads", { method: "POST" });
  state.threads.unshift(t); await selectThread(t.id); return t;
}

async function selectThread(id) {
  if (state.busy) return toast("Please wait for the current answer to finish.");
  state.active = id; renderThreads();
  const t = state.threads.find((x) => x.id === id);
  $("title").textContent = t ? t.title : "Agentic RAG Assistant";
  $("app").classList.remove("open");
  const [msgs, docs] = await Promise.all([api(`/threads/${id}/messages`), api(`/threads/${id}/documents`)]);
  state.docs = docs; renderHistory(msgs); renderDocs();
}

async function removeThread(id) {
  if (state.busy || !confirm("Delete this conversation and its documents?")) return;
  await api(`/threads/${id}`, { method: "DELETE" });
  state.threads = state.threads.filter((t) => t.id !== id);
  if (state.active === id) { state.threads.length ? await selectThread(state.threads[0].id) : await createThread(); }
  else renderThreads();
}

async function uploadFiles(fileList) {
  const files = [...fileList].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
  if (!files.length) return toast("Please choose PDF files.");
  if (!state.active) await createThread();
  const form = new FormData(); files.forEach((f) => form.append("files", f));
  toast("Indexing…");
  try {
    const { results } = await api(`/threads/${state.active}/documents`, { method: "POST", body: form });
    const bad = results.filter((r) => r.error);
    toast(bad.length ? `${bad[0].name}: ${bad[0].error}` : `Indexed ${results.length} PDF${results.length > 1 ? "s" : ""} ✓`);
    state.docs = await api(`/threads/${state.active}/documents`); renderDocs();
  } catch (e) { toast(e.message); }
}

/* Server-Sent Events over fetch (POST bodies are not possible with EventSource). */
async function* readSSE(res, signal) {
  const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const ev = block.match(/^event: (.*)$/m), data = block.match(/^data: (.*)$/m);
      if (ev && data) yield [ev[1], JSON.parse(data[1])];
    }
    if (signal.aborted) break;
  }
}

function setBusy(busy) {
  state.busy = busy;
  const b = $("sendBtn"); b.textContent = busy ? "■" : "➤"; b.classList.toggle("stop", busy);
  b.setAttribute("aria-label", busy ? "Stop generating" : "Send");
}

async function send(text) {
  text = (text || "").trim();
  if (!text || state.busy) return;
  if (!state.active) await createThread();
  $("input").value = ""; autosize();
  messageEl("user").bubble.textContent = text;
  const ui = messageEl("assistant"); ui.wrap.classList.add("streaming");
  let answer = "", afterTool = false, frame = 0;
  const paint = () => { frame = 0; ui.bubble.innerHTML = md(answer); scrollDown(false); };
  const chipFor = {};
  state.controller = new AbortController(); setBusy(true); scrollDown(true);
  try {
    const res = await fetch(`/api/threads/${state.active}/chat`, {
      method: "POST", signal: state.controller.signal,
      headers: { "Content-Type": "application/json", "X-Client-Id": clientId },
      body: JSON.stringify({ message: text }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Request failed");
    for await (const [event, data] of readSSE(res, state.controller.signal)) {
      if (event === "token") {
        if (afterTool && answer && !answer.endsWith("\n")) answer += "\n\n";
        afterTool = false; answer += data.text;
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (event === "tool_start") {
        const chip = el("span", "chip running", (TOOL_LABELS[data.name] || data.name) + "…");
        chipFor[data.id] = chip; ui.chips.append(chip);
      } else if (event === "tool_end") {
        const chip = chipFor[data.id];
        if (chip) { chip.className = "chip " + (data.ok ? "ok" : "fail"); chip.textContent = TOOL_LABELS[data.name] || data.name; chip.title = data.preview; }
        afterTool = true;
      } else if (event === "sources") addSources(ui.sources, data.sources);
      else if (event === "error") { answer += `\n\n⚠️ ${data.message}`; }
    }
  } catch (e) {
    if (e.name !== "AbortError") answer += `\n\n⚠️ ${e.message}`;
  } finally {
    cancelAnimationFrame(frame); paint();
    ui.wrap.classList.remove("streaming"); setBusy(false); state.controller = null;
    for (const c of ui.chips.querySelectorAll(".running")) c.className = "chip fail";
    loadThreads().then(() => { const t = state.threads.find((x) => x.id === state.active); if (t) $("title").textContent = t.title; });
  }
}

/* ---------------- wiring ---------------- */
function autosize() { const i = $("input"); i.style.height = "auto"; i.style.height = Math.min(i.scrollHeight, 180) + "px"; }

$("composer").addEventListener("submit", (e) => { e.preventDefault(); state.busy ? state.controller?.abort() : send($("input").value); });
$("input").addEventListener("input", autosize);
$("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); } });
$("newChat").onclick = () => (state.busy ? toast("Please wait for the current answer to finish.") : createThread());
$("scroll").addEventListener("click", () => $("app").classList.remove("open"));
$("menuBtn").onclick = () => $("app").classList.toggle("open");
$("fileInput").onchange = (e) => { uploadFiles(e.target.files); e.target.value = ""; };
const dz = $("dropzone");
["dragenter", "dragover"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));
$("themeBtn").onclick = () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light"; store.set("theme", dark ? "dark" : "light");
};
document.documentElement.dataset.theme = store.get("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

(async function init() {
  try {
    const h = await (await fetch("/api/health")).json();
    const b = $("modeBadge"); b.textContent = h.demo_mode ? "Demo mode" : h.model; b.classList.add(h.demo_mode ? "demo" : "live");
    b.title = h.demo_mode ? "No GROQ_API_KEY set: using a scripted demo model" : "Connected to Groq";
    await loadThreads();
    state.threads.length ? await selectThread(state.threads[0].id) : await createThread();
  } catch (e) { toast("Could not reach the server: " + e.message); }
})();
