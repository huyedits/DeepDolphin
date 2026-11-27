const $ = (id) => document.getElementById(id);
let conversationId = null;
let currentMode = "augmented";
let streaming = false;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  $("messages").appendChild(el);
  $("messages").scrollTop = $("messages").scrollHeight;
  return el;
}

function setStatus(html, cls = "") {
  const s = $("status");
  s.innerHTML = html;
  s.className = `status ${cls}`;
}

async function refreshMeta() {
  try {
    const [md, health] = await Promise.all([api("/api/metadata"), api("/api/health")]);
    const q = md.identity.layers.qwen, d = md.identity.layers.dart, hw = md.hardware;
    $("meta").innerHTML =
      `<div><b>${md.identity.name}</b> v${md.identity.version}</div>` +
      `<div>Qwen: <code>${q.model_id}</code></div>` +
      `<div>dtype ${q.dtype} · ${q.device || "not loaded"}</div>` +
      `<div>DART v${d.version} · ${d.status}</div>` +
      `<div>checkpoint <code>${(d.checkpoints && d.checkpoints["hybrid_long2.safetensors"]) || "—"}</code></div>` +
      `<div>GPU: ${hw.device || "cpu"} ${hw.vram_total_gib ? "· " + hw.vram_total_gib + " GiB" : ""}</div>`;
    const ok = health.qwen.loaded;
    setStatus(ok ? `● Qwen ready · DART ${health.dart.available ? "ready" : "unavailable"}` :
      `○ Qwen not loaded yet (loads on first message)`, ok ? "ok" : "");
  } catch (e) {
    setStatus("● backend error: " + e.message, "bad");
  }
}

async function refreshConvs() {
  const list = await api("/api/conversations");
  const box = $("conv-list");
  box.innerHTML = "";
  for (const c of list) {
    const el = document.createElement("div");
    el.className = "conv-item" + (c.id === conversationId ? " active" : "");
    el.textContent = c.title || "Untitled";
    el.onclick = () => openConversation(c.id);
    box.appendChild(el);
  }
}

async function openConversation(id) {
  const c = await api(`/api/conversations/${id}`);
  conversationId = id;
  $("messages").innerHTML = "";
  for (const m of c.messages) {
    if (m.role === "user" || m.role === "assistant") {
      const el = addMessage(m.role, m.content || "");
      if (m.role === "assistant" && m.meta_json) {
        try { const meta = JSON.parse(m.meta_json); if (meta.dart_used) markDart(meta); } catch {}
      }
    }
  }
  refreshConvs();
}

function markDart(meta) {
  const b = $("dart-badge");
  b.className = "badge on";
  b.textContent = "DART used";
  $("dart-out").textContent = JSON.stringify(meta.dart_output, null, 2);
}

function clearDart() {
  const b = $("dart-badge");
  b.className = "badge off";
  b.textContent = "not used";
  $("dart-out").textContent = "—";
}

async function send(ev) {
  ev.preventDefault();
  if (streaming) return;
  const text = $("input").value.trim();
  if (!text) return;
  $("input").value = "";
  $("error").classList.add("hidden");
  clearDart();
  addMessage("user", text);
  const bubble = addMessage("assistant", "");
  streaming = true;
  $("send").disabled = true;
  try {
    const res = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: conversationId, message: text, mode: currentMode }),
    });
    if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const part = buf.slice(0, idx); buf = buf.slice(idx + 2);
        if (!part.startsWith("data: ")) continue;
        const ev2 = JSON.parse(part.slice(6));
        if (ev2.type === "conversation") { conversationId = ev2.conversation_id; }
        else if (ev2.type === "meta") { if (ev2.dart_used) markDart(ev2); }
        else if (ev2.type === "token") { bubble.textContent += ev2.text; $("messages").scrollTop = $("messages").scrollHeight; }
        else if (ev2.type === "done") { if (ev2.dart_used) markDart(ev2); }
        else if (ev2.type === "error") { throw new Error(ev2.error); }
      }
    }
    if (!bubble.textContent) bubble.textContent = "(no output)";
    refreshConvs();
  } catch (e) {
    $("error").textContent = e.message;
    $("error").classList.remove("hidden");
    bubble.textContent = bubble.textContent || "(failed)";
  } finally {
    streaming = false; $("send").disabled = false;
  }
}

async function saveSettings() {
  const body = {
    mode: currentMode,
    max_new_tokens: parseInt($("set-max").value, 10),
    temperature: parseFloat($("set-temp").value),
    thinking: $("set-thinking").checked,
  };
  Object.keys(body).forEach((k) => body[k] === undefined || Number.isNaN(body[k]) ? delete body[k] : null);
  const s = await api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  $("save-note").textContent = "saved";
  setTimeout(() => ($("save-note").textContent = ""), 1500);
  return s;
}

async function init() {
  document.querySelectorAll('input[name="mode"]').forEach((r) =>
    r.addEventListener("change", () => { currentMode = r.value; }));
  $("new-chat").onclick = async () => {
    const c = await api("/api/conversations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: currentMode }) });
    conversationId = c.id; $("messages").innerHTML = ""; clearDart(); refreshConvs();
  };
  $("composer").addEventListener("submit", send);
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); }
  });
  $("save-settings").onclick = saveSettings;
  const s = await api("/api/settings");
  $("set-max").value = s.max_new_tokens; $("set-temp").value = s.temperature;
  $("set-thinking").checked = s.thinking;
  currentMode = s.default_mode || "augmented";
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.checked = r.value === currentMode);
  await refreshMeta(); await refreshConvs();
}
init();