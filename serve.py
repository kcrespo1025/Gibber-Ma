"""Local web chat for Gibber Ma, rendered in the real AlienAlphabet font.

  python serve.py --ckpt runs/sft/sft_best.pt --port 8000

Features:
  - Model swapper (switch between medium and large without restarting)
  - AI vs AI chat (watch the two models talk to each other)
  - Translate button (bottom-left, toggles English subtitles)
  - Streaming token-by-token generation
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import torch

import alien
import conversation
from chat import load_model
from text_tokenizer import load_tokenizer
from train import resolve_device

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "Language", "AlienAlphabet.woff2"),
    os.path.join(HERE, "Language", "AlienAlphabet.ttf"),
    os.path.join(HERE, "Language", "AlienAlphabet.otf"),
]

# Known checkpoint slots — served as options in the UI
KNOWN_CKPTS = {
    "medium (sft)":    os.path.join("runs", "sft",       "sft_best.pt"),
    "medium (pretrain)": os.path.join("runs", "pretrain", "best.pt"),
    "large (sft)":     os.path.join("runs", "sft_large", "sft_best.pt"),
    "large (pretrain)": os.path.join("runs", "pretrain_large", "best.pt"),
}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gibber Ma</title>
<style>
@font-face {
  font-family: "AlienAlphabet";
  src: url("/AlienAlphabet.woff2") format("woff2"),
       url("/AlienAlphabet.ttf") format("truetype");
  font-display: swap;
}
:root {
  --bg: #0b0f14;
  --panel: #111823;
  --line: #223044;
  --text: #d7e2f0;
  --dim: #7e8fa6;
  --glow: #6ee7ff;
  --alien: #a6ffcb;
  --accent2: #ffb347;
}
* { box-sizing: border-box; }
body {
  margin: 0; min-height: 100vh;
  background: radial-gradient(1200px 600px at 20% -10%, #12212e 0%, var(--bg) 55%);
  color: var(--text); font-family: "Segoe UI", system-ui, sans-serif;
  padding-bottom: 80px;
}
main { max-width: 980px; margin: 0 auto; padding: 28px 20px 20px; }
header { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
h1 { margin: 0; font-size: 26px; letter-spacing: .5px; }
.badge { color: var(--dim); font-size: 13px; }
.model-select-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
.model-select-row label { color: var(--dim); font-size: 13px; }
select {
  background: #0d141d; color: var(--text); border: 1px solid var(--line);
  border-radius: 8px; padding: 5px 10px; font-size: 13px; cursor: pointer;
}
select:focus { outline: 2px solid rgba(110,231,255,.25); }
.swap-btn {
  border: 1px solid #2c4860; background: linear-gradient(180deg,#163044,#10202d);
  color: var(--glow); border-radius: 8px; padding: 5px 14px; font-size: 13px;
  font-weight: 600; cursor: pointer;
}
.swap-btn:disabled { opacity: .4; cursor: default; }
.swap-status { color: var(--dim); font-size: 12px; min-width: 120px; }
.chat { display: grid; gap: 14px; min-height: 300px; }
.msg { border: 1px solid var(--line); background: var(--panel); border-radius: 14px; padding: 14px 16px; }
.msg .who { color: var(--dim); font-size: 12px; text-transform: uppercase; letter-spacing: .12em; margin-bottom: 8px; }
.msg.user .body { white-space: pre-wrap; }
.msg.assistant .alien {
  font-family: "AlienAlphabet", monospace; color: var(--alien); font-size: 30px; line-height: 1.55;
  min-height: 44px; white-space: pre-wrap; word-break: break-word;
  text-shadow: 0 0 18px rgba(110,231,255,.12);
}
.msg.assistant.gibber-b .alien { color: var(--accent2); text-shadow: 0 0 18px rgba(255,179,71,.12); }
.msg.assistant.gibber-b .who { color: var(--accent2); }
.msg.assistant .english {
  color: var(--dim); margin-top: 10px; white-space: pre-wrap; font-size: 14px;
  border-top: 1px dashed var(--line); padding-top: 10px;
}
body:not(.show-translate) .msg.assistant .english { display: none; }
.composer { display: flex; gap: 10px; margin-top: 18px; }
textarea {
  flex: 1; min-height: 56px; max-height: 200px; resize: vertical; padding: 12px 14px;
  border-radius: 12px; border: 1px solid var(--line); background: #0d141d;
  color: var(--text); font: inherit;
}
textarea:focus { outline: 2px solid rgba(110,231,255,.25); border-color: #2c4860; }
button {
  border: 1px solid #2c4860; background: linear-gradient(180deg,#163044,#10202d);
  color: var(--glow); border-radius: 12px; padding: 0 20px; font-weight: 600; cursor: pointer;
}
button:disabled { opacity: .5; cursor: default; }
.row { display: flex; gap: 16px; align-items: center; margin-top: 10px; color: var(--dim); font-size: 13px; flex-wrap: wrap; }
input[type=number] {
  width: 70px; background: #0d141d; color: var(--text);
  border: 1px solid var(--line); border-radius: 8px; padding: 5px 8px;
}
.hint { color: var(--dim); font-size: 13px; margin-top: 10px; min-height: 18px; }

/* ── AI vs AI panel ── */
.aivai-row { display: flex; gap: 10px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
#aivai-btn {
  background: linear-gradient(180deg,#1a1a3a,#0f0f22);
  border-color: #3a3a6a; color: #c0b0ff; border-radius: 12px;
  padding: 0 20px; font-weight: 600; cursor: pointer;
}
#aivai-btn.running { color: #ff8080; border-color: #6a2020; }
#aivai-rounds-label { color: var(--dim); font-size: 13px; }

/* ── Translate button — fixed bottom-left ── */
#translate-fab {
  position: fixed; bottom: 24px; left: 24px; z-index: 999;
  border: 1px solid #2c4860; background: linear-gradient(180deg,#163044,#10202d);
  color: var(--glow); border-radius: 50px; padding: 10px 20px;
  font-size: 14px; font-weight: 600; cursor: pointer;
  box-shadow: 0 4px 24px rgba(0,0,0,.5);
  transition: background .15s, color .15s;
}
#translate-fab.on {
  background: linear-gradient(180deg,#0d2e1a,#091a0f);
  color: var(--alien); border-color: #1a4a2a;
}
</style>
</head>
<body>
<main>
  <header>
    <h1>Gibber Ma</h1>
    <span class="badge" id="info">loading…</span>
  </header>

  <!-- Model swapper -->
  <div class="model-select-row">
    <label>Active model:</label>
    <select id="model-select"></select>
    <button class="swap-btn" id="swap-btn">Load</button>
    <span class="swap-status" id="swap-status"></span>
  </div>

  <div class="chat" id="chat"></div>

  <div class="composer">
    <textarea id="input" placeholder="Say something… (Enter to send, Shift+Enter for new line)"></textarea>
    <button id="send">Send</button>
  </div>

  <div class="row">
    <label>temperature <input type="number" id="temp" value="0.7" min="0" step="0.05"></label>
    <label>max glyphs <input type="number" id="maxnew" value="200" min="1" step="1"></label>
    <button id="reset" style="padding:4px 12px;font-size:12px;">reset chat</button>
  </div>

  <!-- AI vs AI -->
  <div class="aivai-row">
    <button id="aivai-btn">🤖 Make the AIs chat</button>
    <label id="aivai-rounds-label">rounds <input type="number" id="aivai-rounds" value="6" min="1" step="1" style="width:55px"></label>
    <span class="hint" id="aivai-hint"></span>
  </div>

  <div class="hint" id="hint"></div>
</main>

<!-- Translate FAB -->
<button id="translate-fab">🔤 Show Translation</button>

<script>
// ── State ──────────────────────────────────────────────────────────────────
const chat    = document.getElementById("chat");
const input   = document.getElementById("input");
const sendBtn = document.getElementById("send");
const hint    = document.getElementById("hint");
const info    = document.getElementById("info");
const history = [];   // conversation history for /api/chat

// ── Model info ─────────────────────────────────────────────────────────────
function refreshInfo() {
  fetch("/api/info").then(r => r.json()).then(d => {
    info.textContent = `${d.name} · ${(d.params/1e6).toFixed(2)}M params · step ${d.step ?? "?"} · ${d.stage ?? "pretrain"}`;
  }).catch(() => { info.textContent = "model info unavailable"; });
}
refreshInfo();

// ── Model swapper ──────────────────────────────────────────────────────────
const modelSelect  = document.getElementById("model-select");
const swapBtn      = document.getElementById("swap-btn");
const swapStatus   = document.getElementById("swap-status");

fetch("/api/models").then(r => r.json()).then(models => {
  models.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.key;
    opt.textContent = m.key + (m.loaded ? " ✓" : "") + (m.exists ? "" : " (not trained yet)");
    opt.disabled = !m.exists;
    if (m.loaded) opt.selected = true;
    modelSelect.appendChild(opt);
  });
}).catch(() => { swapStatus.textContent = "could not load model list"; });

swapBtn.addEventListener("click", async () => {
  const key = modelSelect.value;
  if (!key) return;
  swapBtn.disabled = true;
  swapStatus.textContent = "loading…";
  try {
    const r = await fetch("/api/swap", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ model: key }),
    });
    const d = await r.json();
    if (d.ok) {
      swapStatus.textContent = `✓ loaded ${key}`;
      // Update the checkmarks in the select
      Array.from(modelSelect.options).forEach(o => {
        o.textContent = o.textContent.replace(" ✓", "");
        if (o.value === key) o.textContent += " ✓";
      });
      history.length = 0;
      chat.innerHTML = "";
      refreshInfo();
    } else {
      swapStatus.textContent = "failed: " + (d.error || "unknown");
    }
  } catch (e) {
    swapStatus.textContent = "error: " + e.message;
  } finally {
    swapBtn.disabled = false;
  }
});

// ── Chat bubbles ───────────────────────────────────────────────────────────
function bubble(role, name, extraClass) {
  const el = document.createElement("div");
  el.className = "msg " + role + (extraClass ? " " + extraClass : "");
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = name || (role === "user" ? "you" : "gibber");
  el.appendChild(who);
  if (role === "user") {
    const body = document.createElement("div");
    body.className = "body";
    el.appendChild(body);
  } else {
    const alienEl = document.createElement("div"); alienEl.className = "alien";
    const englishEl = document.createElement("div"); englishEl.className = "english";
    el.appendChild(alienEl);
    el.appendChild(englishEl);
  }
  chat.appendChild(el);
  el.scrollIntoView({ block: "end", behavior: "smooth" });
  return el;
}

// ── Core send ──────────────────────────────────────────────────────────────
async function streamResponse(messages, assistantBubble) {
  const alienEl   = assistantBubble.querySelector(".alien");
  const englishEl = assistantBubble.querySelector(".english");
  let pua = "", english = "";

  const response = await fetch("/api/chat", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      messages,
      temperature: parseFloat(document.getElementById("temp").value),
      max_new_tokens: parseInt(document.getElementById("maxnew").value),
    }),
  });
  if (!response.ok) throw new Error(await response.text());

  const reader  = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line) continue;
      const ev = JSON.parse(line);
      if (ev.pua) pua += ev.pua;
      if (ev.en)  english += ev.en;
      alienEl.textContent   = pua;
      englishEl.textContent = english;
      assistantBubble.scrollIntoView({ block: "end", behavior: "smooth" });
    }
  }
  return { pua, english };
}

async function sendMessage() {
  const text = input.value.trim();
  if (!text || sendBtn.disabled) return;
  history.push({ role: "user", content: text });
  bubble("user").lastChild.textContent = text;
  input.value = "";
  sendBtn.disabled = true;
  hint.textContent = "gibber is thinking in glyphs…";
  const ab = bubble("assistant", "gibber");
  try {
    const { english } = await streamResponse(history.slice(-12), ab);
    if (!english) {
      ab.querySelector(".english").textContent = "(no response)";
    } else {
      history.push({ role: "assistant", content: english });
    }
    hint.textContent = "";
  } catch (err) {
    ab.querySelector(".english").textContent = "error: " + err.message;
    hint.textContent = "request failed";
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.addEventListener("click", sendMessage);
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
document.getElementById("reset").addEventListener("click", () => {
  history.length = 0;
  chat.innerHTML = "";
  hint.textContent = "context cleared";
});

// ── AI vs AI ───────────────────────────────────────────────────────────────
const aivaiBtn   = document.getElementById("aivai-btn");
const aivaiHint  = document.getElementById("aivai-hint");
let aivaiRunning = false;
let aivaiStop    = false;

aivaiBtn.addEventListener("click", async () => {
  if (aivaiRunning) {
    aivaiStop = true;
    aivaiBtn.textContent = "Stop AI chat";
    aivaiBtn.classList.remove("running");
    aivaiHint.textContent = "stopping after this message...";
    return;
  }
  const roundsRaw = parseInt(document.getElementById("aivai-rounds").value);
  const rounds = (Number.isFinite(roundsRaw) && roundsRaw > 0) ? roundsRaw : 6;
  aivaiRunning = true;
  aivaiStop    = false;
  aivaiBtn.textContent = "Stop AI chat";
  aivaiBtn.classList.add("running");
  sendBtn.disabled = true;
  history.length = 0;
  chat.innerHTML = "";

  // Seed: Gibber A starts (kept internal only so the UI stays alien-only)
  let currentMessage = "hello! let us have a conversation. tell me something interesting.";
  let turnA = true; // A uses the main model, B also uses main model (same weights, different temp)

  try {
    for (let i = 0; i < rounds * 2; i++) {
      if (aivaiStop) break;

      const respClass = turnA ? "" : "gibber-b";
      const name      = turnA ? "gibber a" : "gibber b";

      // Build a fresh 1-turn context (each AI ignores prior turns - keeps it lively)
      const ctx = [{ role: "user", content: currentMessage }];
      aivaiHint.textContent = `${name} is responding... (round ${Math.floor(i/2)+1}/${rounds})`;

      const ab = bubble("assistant", name, respClass);
      let english = "";
      let pua = "";
      try {
        // Slightly different temperature per turn to vary responses
        const tempEl = document.getElementById("temp");
        const baseTemp = parseFloat(tempEl.value);
        const safeTemp = (Number.isFinite(baseTemp) && baseTemp > 0) ? baseTemp : 0.7;
        const temp = turnA ? safeTemp : safeTemp + 0.15;
        const maxNewRaw = parseInt(document.getElementById("maxnew").value);
        const maxNew = (Number.isFinite(maxNewRaw) && maxNewRaw > 0) ? maxNewRaw : 200;

        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ messages: ctx, temperature: temp, max_new_tokens: maxNew }),
        });
        if (!response.ok) throw new Error(await response.text());
        const reader  = response.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
            if (!line) continue;
            const ev = JSON.parse(line);
            if (ev.error) throw new Error(ev.error);
            if (ev.done) continue;
            if (ev.pua) pua += ev.pua;
            if (ev.en)  english += ev.en;
            ab.querySelector(".alien").textContent = pua;
            // Keep English internal only (used to prompt the next turn). Do not render it.
            ab.querySelector(".english").textContent = "";
            ab.scrollIntoView({ block: "end", behavior: "smooth" });
          }
        }
        // flush trailing buffered line (if any)
        const tail = buf.trim();
        if (tail) {
          try {
            const ev = JSON.parse(tail);
            if (ev.error) throw new Error(ev.error);
            if (ev.pua) pua += ev.pua;
            if (ev.en)  english += ev.en;
            ab.querySelector(".alien").textContent = pua;
          } catch (_) { /* ignore partial trailing data */ }
        }
      } catch (err) {
        // Show errors visibly (english subtitle may be hidden).
        ab.querySelector(".english").textContent = "error: " + err.message;
        ab.querySelector(".alien").textContent = ab.querySelector(".alien").textContent || ("[error] " + err.message);
        aivaiHint.textContent = "error: " + err.message;
        break;
      }

      // Feed the next turn using the alien glyphs produced by the model (no English shown).
      // The backend now accepts PUA directly, so the AIs converse in alien end-to-end.
      let next = (pua && pua.trim()) ? pua : ((english && english.trim()) ? english : "");
      if (!next || !next.trim()) {
        // Keep the conversation moving even if the model emitted nothing.
        next = currentMessage;
        ab.querySelector(".alien").textContent = ab.querySelector(".alien").textContent || "(...)";
      }
      currentMessage = next;
      turnA = !turnA;

      // Small pause between turns so it feels like a real conversation
      await new Promise(r => setTimeout(r, 600));
    }
    aivaiHint.textContent = aivaiStop ? "AI conversation stopped." : "AI conversation ended.";
  } catch (err) {
    aivaiHint.textContent = "error: " + err.message;
  } finally {
    aivaiRunning = false;
    aivaiStop    = false;
    aivaiBtn.textContent = "Make the AIs chat";
    aivaiBtn.classList.remove("running");
    sendBtn.disabled = false;
  }
});

// ── Translate FAB (bottom-left) ────────────────────────────────────────────
const fab = document.getElementById("translate-fab");
let showTranslate = false;
function setTranslate(on) {
  showTranslate = on;
  document.body.classList.toggle("show-translate", on);
  fab.textContent = on ? "🔤 Hide Translation" : "🔤 Show Translation";
  fab.classList.toggle("on", on);
}
fab.addEventListener("click", () => setTranslate(!showTranslate));
</script>
</body>
</html>
"""


class State:
    model      = None
    tokenizer  = None
    config     = None
    checkpoint = None
    device     = None
    name       = "medium (sft)"
    special_stop: set[int] = set()
    lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version   = "GibberMa/1.0"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/info":
            ckpt = State.checkpoint or {}
            payload = {
                "name":   State.name,
                "params": sum(p.numel() for p in State.model.parameters()),
                "vocab":  State.tokenizer.vocab_size,
                "step":   ckpt.get("step"),
                "stage":  ckpt.get("stage", "pretrain"),
                "codec_hash": alien.CODEC_HASH[:12],
            }
            self._send(200, json.dumps(payload).encode(), "application/json")
            return

        if path == "/api/models":
            result = []
            for key, rel in KNOWN_CKPTS.items():
                full = os.path.join(HERE, rel)
                result.append({
                    "key":    key,
                    "path":   rel,
                    "exists": os.path.exists(full),
                    "loaded": key == State.name,
                })
            self._send(200, json.dumps(result).encode(), "application/json")
            return

        if path == "/AlienAlphabet.woff2":
            font = FONT_CANDIDATES[0]
            if not os.path.exists(font):
                self._send(404, b"font not found", "text/plain"); return
            with open(font, "rb") as f:
                self._send(200, f.read(), "font/woff2")
            return

        if path == "/AlienAlphabet.ttf":
            font = FONT_CANDIDATES[1]
            if not os.path.exists(font):
                self._send(404, b"font not found", "text/plain"); return
            with open(font, "rb") as f:
                self._send(200, f.read(), "font/ttf")
            return

        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        # ── Model swap ───────────────────────────────────────────────────────
        if path == "/api/swap":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                key = payload.get("model", "")
                if key not in KNOWN_CKPTS:
                    raise ValueError(f"unknown model key: {key}")
                ckpt_path = os.path.join(HERE, KNOWN_CKPTS[key])
                if not os.path.exists(ckpt_path):
                    raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
            except Exception as exc:
                self._send(400, json.dumps({"ok": False, "error": str(exc)}).encode(), "application/json")
                return

            def do_swap():
                try:
                    tokenizer = load_tokenizer(os.path.join(HERE, "artifacts", "tokenizer.json"))
                    model, config, checkpoint = load_model(ckpt_path, tokenizer, State.device)
                    with State.lock:
                        State.model      = model
                        State.tokenizer  = tokenizer
                        State.config     = config
                        State.checkpoint = checkpoint
                        State.name       = key
                        State.special_stop = {tokenizer.id(n) for n in alien.SPECIALS}
                    print(f"Model swapped to: {key}")
                except Exception as exc:
                    print(f"Swap failed: {exc}")

            # Run swap in background so request returns immediately
            threading.Thread(target=do_swap, daemon=True).start()
            self._send(200, json.dumps({"ok": True}).encode(), "application/json")
            return

        # ── Chat ─────────────────────────────────────────────────────────────
        if path == "/api/chat":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 20_000_000:
                    raise ValueError("invalid body size")
                payload    = json.loads(self.rfile.read(length))
                messages   = payload.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                cleaned = []
                for m in messages:
                    role    = m.get("role")
                    content = (m.get("content") or "").strip()
                    if role in ("user", "assistant") and content:
                        cleaned.append({"role": role, "content": content})
                if not cleaned or cleaned[-1]["role"] != "user":
                    raise ValueError("last message must be from user")
                try:
                    temperature = float(payload.get("temperature", 0.7) or 0.7)
                except Exception:
                    temperature = 0.7
                if not (temperature > 0):
                    temperature = 0.7
                try:
                    max_new = int(payload.get("max_new_tokens", 200) or 200)
                except Exception:
                    max_new = 200
                if max_new < 1:
                    max_new = 1
                # Cap to remaining context window (model hard limit).
                max_new = min(max_new, max(1, State.config.block_size - len(cleaned) - 8))
            except Exception as exc:
                self._send(400, f"bad request: {exc}".encode(), "text/plain")
                return

            prompt = conversation.build_chat_ids(
                State.tokenizer, cleaned, State.config.block_size - 1
            )
            if len(prompt) >= State.config.block_size - 2:
                self._send(413, b"conversation too long", "text/plain")
                return
            # Respect model context window.
            max_new = min(max_new, max(1, State.config.block_size - 1 - len(prompt)))

            body_parts: list[bytes] = []

            def send_event(obj: dict) -> None:
                body_parts.append((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

            try:
                with State.lock:
                    with torch.no_grad():
                        tensor   = torch.tensor([prompt], device=State.device)
                        generated: list[int] = []
                        prev_pua = ""
                        prev_en  = ""
                        for token in State.model.iter_generate(
                            tensor, max_new,
                            temperature=temperature,
                            top_k=40,
                            repetition_penalty=1.15,
                            no_repeat_ngram_size=3,
                            stop_ids=State.special_stop,
                        ):
                            if token in State.special_stop:
                                break
                            generated.append(token)
                            pua     = State.tokenizer.decode(generated)
                            d_pua   = pua[len(prev_pua):]
                            prev_pua = pua
                            english  = alien.pua_to_text(pua)
                            d_en     = english[len(prev_en):]
                            prev_en  = english
                            if not d_pua:
                                continue
                            send_event({
                                "pua": alien.display_alien(d_pua),
                                "en":  d_en,
                            })
                send_event({"done": True})
            except Exception as exc:
                send_event({"error": str(exc)})

            body = b"".join(body_parts)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self._send(404, b"not found", "text/plain")

    def finish(self):
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt",      default=os.path.join("runs", "sft", "sft_best.pt"))
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--host",      default="127.0.0.1")
    parser.add_argument("--port",      type=int, default=8000)
    parser.add_argument("--device",    default="auto", choices=["auto","cuda","cpu"])
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"Checkpoint not found: {args.ckpt}")

    device    = resolve_device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, config, checkpoint = load_model(args.ckpt, tokenizer, device)

    # Figure out which named slot this checkpoint corresponds to
    abs_ckpt = os.path.abspath(args.ckpt)
    loaded_name = "medium (sft)"
    for key, rel in KNOWN_CKPTS.items():
        if os.path.abspath(os.path.join(HERE, rel)) == abs_ckpt:
            loaded_name = key
            break

    State.model        = model
    State.tokenizer    = tokenizer
    State.config       = config
    State.checkpoint   = checkpoint
    State.device       = device
    State.name         = loaded_name
    State.special_stop = {tokenizer.id(n) for n in alien.SPECIALS}

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url    = f"http://{args.host}:{args.port}/"
    print(f"Gibber Ma serving at {url}  ({model.num_params()/1e6:.2f}M params, {device.type})")
    print(f"Loaded: {loaded_name}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
