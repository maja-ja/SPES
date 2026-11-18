#!/usr/bin/env python3
"""
SPES Dual-Channel Live Studio Web Playground (http://127.0.0.1:8767).

Interactive browser UI integrating all 4 tracks:
  1. Dual-Channel Bilingual Chat & Multi-Turn Resume (Code-Locked vs Lang-Unlocked)
  2. Static AST Dual-Channel Code Sandbox (Inquiry vs Locked-Exec contract verifier)
  3. M301 Questioner <-> Solver Pure-Code Adversarial Duel
  4. SPES-32 Hardware Dual-Channel VM Trap Demo (./vm dual_vm_demo.bin)
"""

import argparse
import gc
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from code_arena import run_live_duel, run_symbiosis_cycle
from code_lm import (
    SpesCodeGPT,
    build_masks,
    load_spes_checkpoint,
    run_dual_turn,
    run_multiturn_session,
)
from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import (
    DualProgramContext,
    DualStaticError,
    DualSuspended,
    SAFE_BUILTINS,
    run_resumable_program,
    verify_dual_ast,
)
from probe import SandboxedShellTerminal
from resource_guard import DEFAULT_BUDGET, get_macos_memory_mb

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

HTML_PAGE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPES Dual-Channel Code-Mind Studio</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #121826; --panel2: #0f1522; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4; --cyan: #38bdf8; --green: #34d399;
    --amber: #fbbf24; --purple: #a78bfa; --red: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 18px; background: var(--bg); color: var(--text); font-family: ui-sans-serif, -apple-system, sans-serif; }
  .wrap { max-width: 1200px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 14px; }
  h1 { margin: 0; font-size: 20px; }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--panel); color: var(--muted); }
  .badge.ok { border-color: var(--green); color: var(--green); background: rgba(52,211,153,0.1); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .panel h2 { margin: 0; font-size: 15px; color: var(--cyan); display: flex; justify-content: space-between; align-items: center; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  input, textarea, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-family: ui-monospace, monospace; font-size: 13px;
  }
  input { flex: 1; min-width: 160px; }
  textarea { width: 100%; min-height: 150px; resize: vertical; }
  button {
    background: #1e3a5f; color: #e0f2fe; border: 1px solid #38bdf8;
    border-radius: 8px; padding: 7px 12px; font-weight: 600; cursor: pointer; font-size: 12px;
  }
  button:hover { background: #264d7d; }
  button.sec { background: var(--panel2); border-color: var(--border); color: var(--muted); }
  button.sec:hover { color: var(--text); border-color: var(--cyan); }
  .log {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-family: ui-monospace, monospace; font-size: 12px;
    white-space: pre-wrap; max-height: 280px; overflow-y: auto; line-height: 1.45;
  }
  .ch-lang { color: var(--amber); font-weight: 700; }
  .ch-env  { color: var(--purple); font-weight: 700; }
  .ch-code { color: var(--cyan); font-weight: 700; }
  .ch-ok   { color: var(--green); font-weight: 700; }
  .ch-err  { color: var(--red); font-weight: 700; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SPES Dual-Channel Code-Mind Studio</h1>
    <div class="badges">
      <span id="b-model" class="badge">Model: loading...</span>
      <span id="b-arena" class="badge">Arena: loading...</span>
      <span id="b-vm" class="badge ok">SPES-32 VM Ready</span>
    </div>
  </header>

  <div class="grid">
    <!-- Panel 1: Dual-Channel Chat & Resumption -->
    <div class="panel">
      <h2>1. 雙通道對話 &amp; 中斷續跑 <span style="font-size:11px;color:var(--muted)">#Q_HUMAN / #Q_ENV / #CODE</span></h2>
      <div class="row">
        <button class="sec" onclick="quickChat('幫我算 1 到 7 的平方和')">明確 Python</button>
        <button class="sec" onclick="quickChat('幫我確認 probe_sample.txt 行數後乘以 4')">環境探針 #Q_ENV</button>
        <button class="sec" onclick="quickChat('幫我算平方和')">缺條件追問 #Q_HUMAN</button>
        <button class="sec" onclick="quickChat('幫我產生 1 至 9 再統計總行數')">Shell #CMD</button>
      </div>
      <div class="row">
        <input id="chat-ask" placeholder="輸入中文或英文需求..." value="幫我算平方和">
        <button onclick="sendChat(false)">送出</button>
      </div>
      <div id="resume-box" class="row" style="display:none">
        <input id="chat-ans" placeholder="輸入補充答案以從斷點續跑 (例如 6)...">
        <button onclick="sendChat(true)">回答並續跑 (#ANS)</button>
      </div>
      <div id="chat-log" class="log">等待輸入...</div>
    </div>

    <!-- Panel 2: AST Static Dual-Channel Code Verifier -->
    <div class="panel">
      <h2>2. AST 靜態雙通道編譯沙盒 <span style="font-size:11px;color:var(--muted)">verify_dual_ast()</span></h2>
      <div class="row">
        <button class="sec" onclick="loadAstPreset('valid')">合法：Inquiry 先問後鎖定執行</button>
        <button class="sec" onclick="loadAstPreset('bad')">違法：提問區偷寫狀態</button>
        <input id="ast-ans" style="max-width:110px" value="5" placeholder="答案 n">
        <button onclick="runAst()">編譯驗證並執行</button>
      </div>
      <textarea id="ast-code"></textarea>
      <div id="ast-log" class="log">點擊「編譯驗證並執行」查看 AST 靜態檢查與 Execution Trace...</div>
    </div>

    <!-- Panel 3: M301 Pure-Code Arena -->
    <div class="panel">
      <h2>3. M301 雙模型純碼對戰競技場 <span style="font-size:11px;color:var(--muted)">Questioner ↔ Solver</span></h2>
      <div class="row">
        <select id="duel-hint">
          <option value="# Q_SELF:&#10;">隨機出題 (# Q_SELF:)</option>
          <option value="# Q_SELF:&#10;# TASK: safe_div(a, b)&#10;">safe_div(a, b)</option>
          <option value="# Q_SELF:&#10;# TASK: max_safe(xs)&#10;">max_safe(xs)</option>
          <option value="# Q_SELF:&#10;# TASK: sq_sum(n)&#10;">sq_sum(n)</option>
          <option value="# Q_SELF:&#10;# TASK: rev_str(s)&#10;">rev_str(s)</option>
          <option value="# Q_SELF:&#10;# TASK: add_ints(xs)&#10;">add_ints(xs)</option>
        </select>
        <button onclick="runDuel()">開打一回合 (0% 人話)</button>
      </div>
      <div id="duel-log" class="log">點擊「開打一回合」現場看 Questioner 出隱藏邊界 assert 對決 Solver...</div>
    </div>

    <!-- Panel 4: SPES-32 Hardware Dual-Channel VM -->
    <div class="panel">
      <h2>4. SPES-32 VM 硬體雙通道鎖實測 <span style="font-size:11px;color:var(--muted)">./vm dual_vm_demo.bin</span></h2>
      <div class="row">
        <button onclick="runVm()">執行 SPES-32 硬體保護實測</button>
      </div>
      <div id="vm-log" class="log">點擊執行：在 CH=1 (Inquiry) 攔截非法 RAM 寫入與未驗證切換，MMIO_DUAL_ASSERT=1 後才允許寫入 0xCAFE...</div>
    </div>

    <!-- Panel 5: Symbiosis & Living Stdlib & Resource Guard -->
    <div class="panel" style="grid-column: 1 / -1">
      <h2>5. SPES 位元共生 × Living Stdlib 自演化工具庫 × 資源護城河 <span id="b-mem" style="font-size:11px;color:var(--green)">headroom: -- MB</span></h2>
      <div class="row">
        <button onclick="runSymbiosis()">執行共生演化（SPES 熵 → 雙腦純碼對打 → 長出 Living Stdlib）</button>
        <button class="sec" onclick="unloadWeights()">立即卸載模型權重釋放 RAM</button>
      </div>
      <div id="sym-log" class="log">點擊「執行共生演化」：讀取 :8765 培養皿 / spes.bin 位元熵，驅動 Questioner ↔ Solver 純碼交鋒並合成經雙斷言＋跨函式組合驗證的 living_stdlib.py...</div>
    </div>
  </div>
</div>

<script>
const AST_VALID = `def program(ctx):
    n = ctx.q_human("n", "請問平方和要算到幾？", parser=int)
    lines_raw = ctx.q_env("lines", "wc -l probe_sample.txt")
    lines = int(lines_raw.split()[0])
    ctx.q_assert(n >= 1 and lines >= 1, "must be positive")
    def _execute():
        return {"n": n, "lines": lines, "total": sum(i*i for i in range(1, n+1)) * lines}
    return ctx.commit_locked(_execute)`;

const AST_BAD = `def program(ctx):
    log = []
    log.append("illegal_side_effect_in_inquiry")
    ctx.q_assert(True)
    def _execute():
        return 1
    return ctx.commit_locked(_execute)`;

document.getElementById('ast-code').value = AST_VALID;
function loadAstPreset(kind) {
  document.getElementById('ast-code').value = kind === 'valid' ? AST_VALID : AST_BAD;
}
function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

async function refreshStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  const bm = document.getElementById('b-model');
  bm.textContent = d.model_ready ? `Model: ${(d.params/1e6).toFixed(1)}M (${d.best_solve_pct}%)` : 'Model: training / missing';
  bm.className = 'badge ' + (d.model_ready ? 'ok' : '');
  const ba = document.getElementById('b-arena');
  ba.textContent = d.arena_ready ? 'Arena Ckpt Ready' : 'Arena: using Dual Ckpt';
  ba.className = 'badge ' + (d.arena_ready ? 'ok' : '');
}

function quickChat(text) {
  document.getElementById('chat-ask').value = text;
  document.getElementById('chat-ans').value = '';
  document.getElementById('resume-box').style.display = 'none';
  sendChat(false);
}

async function sendChat(withAnswer) {
  const ask = document.getElementById('chat-ask').value.trim();
  const ans = withAnswer ? document.getElementById('chat-ans').value.trim() : '';
  const body = { ask, answers: ans ? [ans] : [] };
  const log = document.getElementById('chat-log');
  log.innerHTML = '推論中...';
  const r = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  if (d.error) { log.innerHTML = `<span class="ch-err">${esc(d.error)}</span>`; return; }
  let html = '';
  for (const [idx, t] of d.turns.entries()) {
    html += `<b>--- Turn ${idx+1}: ${esc(t.channel)} ---</b>\n`;
    if (t.channel.includes('Q_HUMAN')) {
      html += `<span class="ch-lang">[LANG UNLOCKED] ${esc(t.say)}</span>\n`;
    } else {
      if (t.env_probe) html += `<span class="ch-env">[Q_ENV READ-ONLY] ${esc(t.env_probe)} -> # ENV: ${esc(t.env_obs)}</span>\n`;
      if (t.assert_code) html += `<span class="ch-code">[CODE-LOCKED #ASSERT]\n${esc(t.assert_code)}</span>\n`;
      if (t.code) html += `<span class="ch-code">[CODE-LOCKED 0% PROSE]\n${esc(t.code)}</span>\n`;
      html += `<span class="${t.rc===0?'ch-ok':'ch-err'}">[SANDBOX rc=${t.rc}] out=${esc(t.out)}</span>\n`;
      html += `<span class="ch-lang">[LANG #SAY] ${esc(t.say)}</span>\n`;
    }
  }
  log.innerHTML = html;
  document.getElementById('resume-box').style.display = (d.status === 'SUSPENDED') ? 'flex' : 'none';
  refreshStatus();
}

async function runAst() {
  const code = document.getElementById('ast-code').value;
  const answer = document.getElementById('ast-ans').value;
  const log = document.getElementById('ast-log');
  const r = await fetch('/api/ast_verify', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ code, answer }) });
  const d = await r.json();
  if (d.ok) {
    log.innerHTML = `<span class="ch-ok">[AST STATIC CHECK PASSED]</span>\nResult: ${esc(JSON.stringify(d.result))}\nTrace:\n${esc(JSON.stringify(d.trace, null, 2))}`;
  } else {
    log.innerHTML = `<span class="ch-err">[COMPILE REJECTED: ${esc(d.stage)}]</span>\n${esc(d.error)}`;
  }
}

async function runDuel() {
  const q_prompt = document.getElementById('duel-hint').value;
  const log = document.getElementById('duel-log');
  log.innerHTML = '雙模型純碼對決中...';
  const r = await fetch('/api/duel', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ q_prompt }) });
  const d = await r.json();
  if (d.error) { log.innerHTML = `<span class="ch-err">${esc(d.error)}</span>`; return; }
  if (!d.valid) {
    log.innerHTML = `<span class="ch-err">[Questioner Invalid Challenge]</span>\n${esc(d.raw_q)}`;
    return;
  }
  const s = d.s_res;
  let html = `<span class="ch-code">[Questioner #Q_SELF]\nTASK: ${esc(d.ch.task)}\nPUB:  ${esc(d.ch.pub)}\nEDGE: ${esc(d.ch.edge)}</span>\n\n`;
  html += `<span class="ch-code">[Solver R1]\n${esc(s.code)}</span>\n`;
  html += `<span class="${s.round1?'ch-ok':'ch-err'}">Round-1 Pass: ${s.round1} (err=${esc(s.err)})</span>\n`;
  if (s.fix_code) {
    html += `\n<span class="ch-code">[Solver #FIX]\n${esc(s.fix_code)}</span>\n`;
    html += `<span class="${s.passed?'ch-ok':'ch-err'}">Final Pass: ${s.passed}</span>\n`;
  }
  log.innerHTML = html;
}

async function runVm() {
  const log = document.getElementById('vm-log');
  const r = await fetch('/api/vm_demo', { method: 'POST' });
  const d = await r.json();
  log.innerHTML = `<span class="${d.rc===0?'ch-ok':'ch-err'}">[./vm dual_vm_demo.bin rc=${d.rc}]</span>\n${esc(d.output)}`;
}

async function runSymbiosis() {
  const log = document.getElementById('sym-log');
  log.innerHTML = '正在擷取 SPES 熵並進行雙腦純碼共生對戰（長出 Living Stdlib）...';
  const r = await fetch('/api/evolve_stdlib', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
  const d = await r.json();
  if (d.error) { log.innerHTML = `<span class="ch-err">${esc(d.error)}</span>`; return; }
  const s = d.stdlib;
  let html = `<span class="ch-env">[SPES ENTROPY] source=${esc(d.entropy.source)} | shannon_bits=${d.entropy.shannon_bits} | ticks=${d.entropy.ticks}</span>\n`;
  html += `<span class="${s.ok?'ch-ok':'ch-err'}">[LIVING STDLIB ok=${s.ok}] functions=${esc(s.functions.join(', '))} | compositional_checks=${s.compositional_checks}</span>\n\n`;
  html += `<span class="ch-code">${esc(s.source)}</span>`;
  log.innerHTML = html;
  refreshStatus();
}

async function unloadWeights() {
  await fetch('/api/unload', { method: 'POST' });
  refreshStatus();
}

const origRefresh = refreshStatus;
refreshStatus = async function() {
  const r = await fetch('/api/status');
  const d = await r.json();
  const bm = document.getElementById('b-model');
  bm.textContent = d.model_ready ? `Model: ${(d.params/1e6).toFixed(2)}M (${d.best_solve_pct}%, ${d.device}, loaded=${d.weights_loaded})` : 'Model: missing';
  bm.className = 'badge ' + (d.model_ready ? 'ok' : '');
  const ba = document.getElementById('b-arena');
  ba.textContent = d.arena_ready ? 'Arena Ckpt Ready' : 'Arena: using Dual Ckpt';
  ba.className = 'badge ' + (d.arena_ready ? 'ok' : '');
  const bmem = document.getElementById('b-mem');
  if (bmem && d.mem) {
    bmem.textContent = `headroom=${d.mem.reclaimable_mb}MB | max_params=${(d.budget.max_params/1e6).toFixed(1)}M | max_batch=${d.budget.max_batch_size}`;
  }
};

refreshStatus();
</script>
</body>
</html>
"""


class StudioState:
    def __init__(self, data_dir, device_name="cpu", idle_ttl=180):
        self.data_dir = data_dir
        self.device = torch.device(device_name if (device_name == "cpu" or torch.backends.mps.is_available()) else "cpu")
        self.idle_ttl = idle_ttl
        self.last_used = time.monotonic()
        self.tok = CodeOnlyTokenizer()
        self.masks = build_masks(self.tok, self.device)
        self.sh_term = SandboxedShellTerminal()
        self.lock = threading.Lock()
        self.model = None
        self.model_mtime = 0.0
        self.model_meta = {}
        self.questioner = None
        self.solver = None
        self.arena_mtime = 0.0

    def _build_from_sd(self, sd):
        bs = sd["pos_emb.weight"].shape[0]
        ne = sd["tok_emb.weight"].shape[1]
        nl = sum(1 for k in sd if k.endswith(".ln1.weight"))
        m = SpesCodeGPT(self.tok.vocab_size, block_size=bs, n_layer=nl, n_head=8, n_embd=ne).to(self.device)
        m.load_state_dict(sd)
        m.eval()
        return m

    def unload_all(self):
        changed = (self.model is not None or self.questioner is not None or self.solver is not None)
        self.model = None
        self.questioner = None
        self.solver = None
        if changed:
            gc.collect()
            if self.device.type == "mps":
                torch.mps.empty_cache()
        return changed

    def _read_status_meta(self):
        dual_path = os.path.join(self.data_dir, "code_lm_dual.pt")
        arena_path = os.path.join(self.data_dir, "code_lm_arena.pt")
        dual_exists = os.path.exists(dual_path)
        arena_exists = os.path.exists(arena_path)
        if dual_exists:
            mt = os.path.getmtime(dual_path)
            if not self.model_meta or mt > self.model_mtime:
                ckpt = torch.load(dual_path, map_location="cpu")
                self.model_meta = {
                    "params": ckpt.get("params", 0),
                    "best_solve_pct": ckpt.get("best_solve_pct", 0.0),
                }
                self.model_mtime = mt
                del ckpt
                gc.collect()
        return dual_exists, arena_exists

    def ensure_chat_model(self):
        self.last_used = time.monotonic()
        dual_path = os.path.join(self.data_dir, "code_lm_dual.pt")
        if not os.path.exists(dual_path):
            return False
        mt = os.path.getmtime(dual_path)
        if self.model is None or mt > self.model_mtime:
            # Release arena models first so peak memory stays minimal
            self.questioner = None
            self.solver = None
            ckpt = torch.load(dual_path, map_location=self.device)
            self.model = self._build_from_sd(ckpt["model"])
            self.model_mtime = mt
            self.model_meta = {
                "params": ckpt.get("params", sum(p.numel() for p in self.model.parameters())),
                "best_solve_pct": ckpt.get("best_solve_pct", 0.0),
            }
            del ckpt
            gc.collect()
        return True

    def ensure_arena_models(self):
        self.last_used = time.monotonic()
        arena_path = os.path.join(self.data_dir, "code_lm_arena.pt")
        if not os.path.exists(arena_path):
            return self.ensure_chat_model()
        amt = os.path.getmtime(arena_path)
        if self.questioner is None or amt > self.arena_mtime:
            self.model = None
            ack = torch.load(arena_path, map_location=self.device)
            self.questioner = self._build_from_sd(ack["questioner"])
            self.solver = self._build_from_sd(ack["solver"])
            self.arena_mtime = amt
            del ack
            gc.collect()
        return True


def make_handler(state: StudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, obj, code=200):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self):
            ln = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}

        def do_GET(self):
            if self.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/status":
                with state.lock:
                    dual_ok, arena_ok = state._read_status_meta()
                    self._json({
                        "model_ready": dual_ok,
                        "arena_ready": arena_ok,
                        "weights_loaded": (state.model is not None or state.questioner is not None),
                        "device": state.device.type,
                        "mem": get_macos_memory_mb(),
                        "budget": DEFAULT_BUDGET,
                        **state.model_meta,
                    })
            else:
                self._json({"error": "Not found"}, 404)

        def do_POST(self):
            if self.path == "/api/unload":
                with state.lock:
                    freed = state.unload_all()
                return self._json({"unloaded": freed})

            if self.path == "/api/chat":
                req = self._read_json()
                ask = req.get("ask", "").strip()
                answers = req.get("answers", [])
                with state.lock:
                    if not state.ensure_chat_model():
                        return self._json({"error": "Checkpoint code_lm_dual.pt not ready yet"})
                    with torch.inference_mode():
                        sess = run_multiturn_session(state.model, state.tok, ask, answers, state.device, state.masks, state.sh_term, temperature=0.0)
                    turns = [{k: v for k, v in t.items() if k != "trace"} for t in sess["turns"]]
                    return self._json({"status": sess["status"], "turns": turns})

            if self.path == "/api/ast_verify":
                req = self._read_json()
                code = req.get("code", "")
                ans = req.get("answer", "5")
                ns = {}
                try:
                    verify_dual_ast(None, source=code)
                    exec(compile(code, "<ast_sandbox>", "exec"), {"__builtins__": SAFE_BUILTINS}, ns)
                    fn = ns.get("program")
                    if not callable(fn):
                        return self._json({"ok": False, "stage": "PARSE", "error": "請定義 def program(ctx):"})
                    ctx = DualProgramContext(answers={"n": ans}, sh_term=state.sh_term)
                    out = fn(ctx)
                    return self._json({"ok": True, "result": out, "trace": ctx.trace})
                except DualStaticError as e:
                    return self._json({"ok": False, "stage": "AST_STATIC_DENIED", "error": str(e)})
                except Exception as e:
                    return self._json({"ok": False, "stage": type(e).__name__, "error": str(e)})

            if self.path == "/api/duel":
                req = self._read_json()
                q_prompt = req.get("q_prompt", "# Q_SELF:\n")
                with state.lock:
                    if not state.ensure_arena_models():
                        return self._json({"error": "Model checkpoint not ready yet"})
                    q_mod = state.questioner or state.model
                    s_mod = state.solver or state.model
                    with torch.inference_mode():
                        duel = run_live_duel(q_mod, s_mod, state.tok, state.device, state.masks["code"], q_prompt=q_prompt)
                    if duel.get("s_res"):
                        duel["s_res"] = {k: v for k, v in duel["s_res"].items() if k not in ("seq",)}
                    duel.pop("q_seq", None)
                    return self._json(duel)

            if self.path == "/api/evolve_stdlib":
                with state.lock:
                    if not state.ensure_arena_models():
                        return self._json({"error": "Model checkpoint not ready yet"})
                    q_mod = state.questioner or state.model
                    s_mod = state.solver or state.model
                    with torch.inference_mode():
                        res = run_symbiosis_cycle(q_mod, s_mod, state.tok, state.device, state.masks["code"], data_dir=state.data_dir)
                    return self._json(res)

            if self.path == "/api/vm_demo":
                vm_bin = os.path.join(ROOT_DIR, "vm")
                img = os.path.join(ROOT_DIR, "dual_vm_demo.bin")
                proc = subprocess.run([vm_bin, img], capture_output=True, text=True, timeout=5)
                return self._json({"rc": proc.returncode, "output": proc.stdout + proc.stderr})

            self._json({"error": "Not found"}, 404)

    return Handler


def _idle_watchdog(state: StudioState):
    while True:
        time.sleep(30)
        if state.idle_ttl > 0 and (time.monotonic() - state.last_used) > state.idle_ttl:
            with state.lock:
                if (time.monotonic() - state.last_used) > state.idle_ttl:
                    state.unload_all()


def main():
    parser = argparse.ArgumentParser(description="SPES Dual-Channel Live Studio Web UI")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="cpu avoids ~1GB Metal GPU heap")
    parser.add_argument("--idle-ttl", type=int, default=180, help="Auto-unload model weights after N idle seconds")
    args = parser.parse_args()

    state = StudioState(args.data_dir, device_name=args.device, idle_ttl=args.idle_ttl)
    threading.Thread(target=_idle_watchdog, args=(state,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"SPES Dual-Channel Studio ({args.device}, idle_ttl={args.idle_ttl}s) running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
