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
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from function_cards import build_knowledge_cards, search_cards
from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import (
    DualProgramContext,
    DualStaticError,
    DualSuspended,
    SAFE_BUILTINS,
    get_lean_status,
    run_resumable_program,
    verify_code_by_lang,
    verify_dual_ast,
)
from explorer import DEFAULT_OUT_DIR as EXPLORE_DEFAULT_DIR, run_exploration_cycle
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
  .cards-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 10px; max-height: 520px; overflow-y: auto; padding-right: 4px; }
  .kcard { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px; display: flex; flex-direction: column; gap: 6px; }
  .kcard:hover { border-color: var(--cyan); }
  .kcard-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .kcard-name { font-family: ui-monospace, monospace; font-weight: 700; font-size: 14px; color: var(--cyan); }
  .kcard-loc { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); }
  .kcard-sig { font-family: ui-monospace, monospace; font-size: 11.5px; color: #cbd5e1; background: rgba(15,23,42,0.8); padding: 5px 7px; border-radius: 6px; border: 1px solid #1e293b; overflow-x: auto; white-space: nowrap; }
  .kcard-desc { font-size: 12.5px; color: var(--text); line-height: 1.45; }
  .kcard-tags { display: flex; flex-wrap: wrap; gap: 5px; }
  .ktag { font-size: 10.5px; padding: 2px 7px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
  .ktag.safe { border-color: var(--green); color: var(--green); background: rgba(52,211,153,0.08); }
  .ktag.builtin { border-color: var(--amber); color: var(--amber); background: rgba(251,191,36,0.08); }
  .ktag.cat { border-color: var(--purple); color: var(--purple); }
  .kcard-meta { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); line-height: 1.4; }
  .kcard-code { display: none; font-family: ui-monospace, monospace; font-size: 11px; background: #070b12; border: 1px solid var(--border); border-radius: 6px; padding: 7px; white-space: pre-wrap; overflow-x: auto; color: #bae6fd; margin-top: 2px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SPES Dual-Channel Code-Mind Studio</h1>
    <div class="badges">
      <span id="b-mode" class="badge ok">Mode: loading...</span>
      <span id="b-lean" class="badge">Lean 4: checking...</span>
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

    <!-- Panel 2: Multi-Language Static & Sandbox Verifier (Python Dual-AST / Lean 4 / SPES-32) -->
    <div class="panel">
      <h2>2. 多語言靜態與編譯沙盒 <span style="font-size:11px;color:var(--muted)">Python AST / Lean 4 / SPES-32</span></h2>
      <div class="row">
        <select id="verify-lang" onchange="loadLangPreset()" style="max-width:165px">
          <option value="python_ast">Python Dual-AST</option>
          <option value="lean">Lean 4 (單次驗證)</option>
          <option value="spes32">SPES-32 組合語言</option>
        </select>
        <button class="sec" onclick="loadAstPreset('valid')">合法範例</button>
        <button class="sec" onclick="loadAstPreset('bad')">違法/錯誤範例</button>
        <input id="ast-ans" style="max-width:95px" value="5" placeholder="答案 n">
        <button onclick="runAst()">驗證並執行</button>
      </div>
      <textarea id="ast-code"></textarea>
      <div id="ast-log" class="log">點擊「驗證並執行」查看 AST 靜態檢查、Lean 4 定理證明或 SPES-32 VM 結果...</div>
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

    <!-- Panel 5: Zero-PyTorch Autonomous Explorer & Recorder -->
    <div class="panel" style="grid-column: 1 / -1">
      <h2>5. 零 PyTorch 多語自主探索 × 資產記錄引擎 <span id="b-explore" style="font-size:11px;color:var(--green)">不載入神經網路，低耗累積程式庫與 SFT/DPO 語料</span></h2>
      <div class="row">
        <select id="exp-lang" style="max-width:190px">
          <option value="all">全部語言 (Python + Lean 4 + SPES-32)</option>
          <option value="python">Python 沙盒</option>
          <option value="lean">Lean 4 核心定理</option>
          <option value="spes32">SPES-32 組合語言</option>
        </select>
        <select id="exp-steps" style="max-width:130px">
          <option value="6">探索 6 步</option>
          <option value="12" selected>探索 12 步</option>
          <option value="24">探索 24 步</option>
        </select>
        <button onclick="runExplore()">執行自主探索並存檔</button>
      </div>
      <div id="exp-log" class="log">點擊「執行自主探索並存檔」：在指定語言中自動試跑、攔截錯誤並修復，將通過驗證的函式/定理寫入 explorations/ 供後續直接使用與訓練...</div>
    </div>

    <!-- Panel 6: Symbiosis & Living Stdlib & Resource Guard -->
    <div class="panel" style="grid-column: 1 / -1">
      <h2>6. SPES 位元共生 × Living Stdlib 自演化工具庫 × 資源護城河 <span id="b-mem" style="font-size:11px;color:var(--green)">headroom: -- MB</span></h2>
      <div class="row">
        <button onclick="runSymbiosis()">執行共生演化（SPES 熵 → 雙腦純碼對打 → 長出 Living Stdlib）</button>
        <button class="sec" onclick="unloadWeights()">立即卸載模型權重釋放 RAM</button>
      </div>
      <div id="sym-log" class="log">點擊「執行共生演化」：讀取 :8765 培養皿 / spes.bin 位元熵，驅動 Questioner ↔ Solver 純碼交鋒並合成經雙斷言＋跨函式組合驗證的 living_stdlib.py...</div>
    </div>

    <!-- Panel 6: Function Knowledge Cards -->
    <div class="panel" style="grid-column: 1 / -1">
      <h2>6. 程式碼函式知識卡 <span id="b-cards" style="font-size:11px;color:var(--muted)">載入中...</span></h2>
      <div class="row">
        <button class="sec" onclick="quickCard('print')">print()</button>
        <button class="sec" onclick="quickCard('len')">len()</button>
        <button class="sec" onclick="quickCard('verify_dual_ast')">verify_dual_ast()</button>
        <button class="sec" onclick="quickCard('run_py_verified')">run_py_verified()</button>
        <button class="sec" onclick="quickCard('synthesize_living_stdlib')">synthesize_living_stdlib()</button>
        <button class="sec" onclick="quickCard('', 'builtin', true)">SAFE_BUILTINS</button>
      </div>
      <div class="row">
        <input id="card-q" placeholder="搜尋函式名稱、檔案、用途（例如 print, dual, arena...）" onkeydown="if(event.key==='Enter')loadCards()">
        <select id="card-kind" onchange="loadCards()">
          <option value="all">全部函式</option>
          <option value="builtin">內建函式 (Builtins)</option>
          <option value="codebase">程式碼庫函式</option>
        </select>
        <select id="card-file" onchange="loadCards()">
          <option value="all">全部檔案</option>
        </select>
        <button onclick="loadCards()">搜尋知識卡</button>
      </div>
      <div id="cards-grid" class="cards-grid"></div>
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

const LEAN_VALID = `theorem add_zero_right (n : Nat) : n + 0 = n := by
  simp

def sqSum : Nat -> Nat
  | 0 => 0
  | n + 1 => sqSum n + (n + 1) * (n + 1)

#eval sqSum 4`;

const LEAN_BAD = `theorem bad_claim (n : Nat) : n + 1 = n := by
  rfl`;

const SPES_VALID = `.org 0x1000
LDI R10, 0xF000
LDI R1, 79
ST [R10], R1
LDI R1, 75
ST [R10], R1
HLT`;

const SPES_BAD = `.org 0x1000
BAD_OPCODE R1, 1`;

document.getElementById('ast-code').value = AST_VALID;
function loadLangPreset() {
  loadAstPreset('valid');
}
function loadAstPreset(kind) {
  const lang = document.getElementById('verify-lang').value;
  const presets = {
    python_ast: { valid: AST_VALID, bad: AST_BAD },
    lean: { valid: LEAN_VALID, bad: LEAN_BAD },
    spes32: { valid: SPES_VALID, bad: SPES_BAD },
  };
  document.getElementById('ast-code').value = (presets[lang] || presets.python_ast)[kind];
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
  const lang = document.getElementById('verify-lang').value;
  const code = document.getElementById('ast-code').value;
  const answer = document.getElementById('ast-ans').value;
  const log = document.getElementById('ast-log');
  log.innerHTML = '驗證執行中...';
  const r = await fetch('/api/ast_verify', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ lang, code, answer }) });
  const d = await r.json();
  if (d.ok) {
    const hdr = lang === 'python_ast' ? '[AST STATIC CHECK PASSED]' : `[${esc(lang.toUpperCase())} VERIFIED]`;
    log.innerHTML = `<span class="ch-ok">${hdr}</span>\nResult: ${esc(JSON.stringify(d.result))}${d.trace ? `\nTrace:\n${esc(JSON.stringify(d.trace, null, 2))}` : ''}`;
  } else {
    log.innerHTML = `<span class="ch-err">[REJECTED: ${esc(d.stage)}]</span>\n${esc(d.error)}`;
  }
}

async function runExplore() {
  const lang = document.getElementById('exp-lang').value;
  const steps = parseInt(document.getElementById('exp-steps').value, 10) || 12;
  const log = document.getElementById('exp-log');
  log.innerHTML = '正在執行零 PyTorch 多語自主探索與驗證...';
  const r = await fetch('/api/explore', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ lang, steps }) });
  const d = await r.json();
  if (d.error) { log.innerHTML = `<span class="ch-err">${esc(d.error)}</span>`; return; }
  const st = d.stats || {};
  let html = `<span class="ch-ok">[EXPLORE DONE] attempted=${st.attempted} | passed=${st.passed} | repaired=${st.repaired} | sft_added=${d.sft_added} | dpo_added=${d.dpo_added}</span>\n`;
  html += `<span class="ch-env">[TOTAL SKILLS] python=${d.total_skills.python} | lean=${d.total_skills.lean} | spes32=${d.total_skills.spes32} | out_dir=${esc(d.out_dir)}</span>\n\n`;
  for (const ev of (d.trace || [])) {
    const cls = ev.passed ? 'ch-ok' : 'ch-err';
    html += `<span class="${cls}">[${String(ev.step).padStart(2,'0')}] ${esc(ev.lang)} ${esc(ev.skill)} pass=${ev.passed} repaired=${ev.repaired} err=${esc(ev.err)}</span>\n`;
  }
  log.innerHTML = html;
  refreshStatus();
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
  const bmode = document.getElementById('b-mode');
  if (bmode) {
    bmode.textContent = d.lean_mode ? 'Mode: Lean (Zero-PyTorch)' : `Mode: Standard (torch_loaded=${d.torch_loaded})`;
    bmode.className = 'badge ok';
  }
  const blean = document.getElementById('b-lean');
  if (blean && d.lean4) {
    blean.textContent = d.lean4.available ? `Lean 4: ${d.lean4.version}` : 'Lean 4: 未安裝 (已就緒介面)';
    blean.className = 'badge ' + (d.lean4.available ? 'ok' : '');
  }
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

let _cardsSafeOnly = false;
function quickCard(q, kind='all', safeOnly=false) {
  document.getElementById('card-q').value = q;
  document.getElementById('card-kind').value = kind;
  document.getElementById('card-file').value = 'all';
  _cardsSafeOnly = safeOnly;
  loadCards();
}
function toggleCardCode(idx) {
  const el = document.getElementById('kcode-' + idx);
  if (el) el.style.display = (el.style.display === 'block') ? 'none' : 'block';
}
async function loadCards() {
  const q = document.getElementById('card-q').value.trim();
  const kind = document.getElementById('card-kind').value;
  const fileSel = document.getElementById('card-file');
  const fval = fileSel.value;
  const params = new URLSearchParams({ q, kind, file: fval, safe_only: _cardsSafeOnly ? '1' : '0', limit: '48' });
  _cardsSafeOnly = false;
  const r = await fetch('/api/cards?' + params.toString());
  const d = await r.json();
  if (fileSel.options.length <= 1 && d.files) {
    for (const f of d.files) {
      const opt = document.createElement('option');
      opt.value = f; opt.textContent = f;
      fileSel.appendChild(opt);
    }
  }
  const st = d.stats;
  document.getElementById('b-cards').textContent = `索引 ${st.total} 張（程式碼庫 ${st.codebase_count} + 內建 ${st.builtin_count}）｜符合 ${d.matched_total} 張`;
  const grid = document.getElementById('cards-grid');
  if (!d.cards.length) {
    grid.innerHTML = '<div style="color:var(--muted);font-size:13px">沒有符合條件的函式知識卡。</div>';
    return;
  }
  grid.innerHTML = d.cards.map((c, idx) => {
    const loc = c.kind === 'codebase' ? `${c.file}:${c.line_start}-${c.line_end}` : `used ${c.usage_count}x in codebase`;
    const tags = [
      `<span class="ktag cat">${esc(c.category)}</span>`,
      c.kind === 'builtin' ? '<span class="ktag builtin">Builtin</span>' : `<span class="ktag">${c.lines_count} lines</span>`,
      c.safe_builtin ? '<span class="ktag safe">SAFE_BUILTINS</span>' : ''
    ].join('');
    let meta = '';
    if (c.calls && c.calls.length) meta += `<div><b>呼叫：</b>${esc(c.calls.slice(0, 8).join(', '))}</div>`;
    if (c.called_by && c.called_by.length) {
      const lbl = c.kind === 'builtin' ? '出現檔案：' : '被呼叫於：';
      meta += `<div><b>${lbl}</b>${esc(c.called_by.slice(0, 5).join(', '))}</div>`;
    }
    if (c.examples && c.examples.length) {
      meta += `<div><b>範例：</b>${esc(c.examples[0].file)}:${c.examples[0].line} <code>${esc(c.examples[0].code)}</code></div>`;
    }
    return `<div class="kcard">
      <div class="kcard-head">
        <span class="kcard-name">${esc(c.qualname)}()</span>
        <span class="kcard-loc">${esc(loc)}</span>
      </div>
      <div class="kcard-tags">${tags}</div>
      <div class="kcard-sig">${esc(c.signature)}</div>
      <div class="kcard-desc">${esc(c.summary)}</div>
      <div class="kcard-meta">${meta}</div>
      ${c.snippet ? `<div><button class="sec" style="padding:3px 8px;font-size:11px" onclick="toggleCardCode(${idx})">檢視程式碼 / 範例</button><pre id="kcode-${idx}" class="kcard-code">${esc(c.snippet)}</pre></div>` : ''}
    </div>`;
  }).join('');
}

refreshStatus();
loadCards();
</script>
</body>
</html>
"""


class StudioState:
    def __init__(self, data_dir, device_name="cpu", idle_ttl=180, lean_mode=False, explore_dir=EXPLORE_DEFAULT_DIR):
        self.data_dir = data_dir
        self.device_name = device_name
        self.idle_ttl = idle_ttl
        self.lean_mode = lean_mode
        self.explore_dir = explore_dir
        self.last_used = time.monotonic()
        self.tok = CodeOnlyTokenizer()
        self.sh_term = SandboxedShellTerminal()
        self.lock = threading.Lock()
        self._torch = None
        self._code_lm = None
        self._code_arena = None
        self.device = None
        self.masks = None
        self.model = None
        self.model_mtime = 0.0
        self.model_meta = {}
        self.questioner = None
        self.solver = None
        self.arena_mtime = 0.0
        self.cards_index = None

    def _ensure_torch(self):
        if self.lean_mode:
            raise RuntimeError("Studio 處於 --lean 零 PyTorch 模式；若要啟用神經網路推論請移除 --lean 參數重啟。")
        if self._torch is None:
            import torch as _torch
            import code_arena as _code_arena
            import code_lm as _code_lm

            self._torch = _torch
            self._code_lm = _code_lm
            self._code_arena = _code_arena
            self.device = _torch.device(
                self.device_name if (self.device_name == "cpu" or _torch.backends.mps.is_available()) else "cpu"
            )
            self.masks = _code_lm.build_masks(self.tok, self.device)
        return self._torch

    def get_cards_index(self, refresh=False):
        if self.cards_index is None or refresh:
            self.cards_index = build_knowledge_cards(ROOT_DIR)
        return self.cards_index

    def _build_from_sd(self, sd):
        torch = self._ensure_torch()
        bs = sd["pos_emb.weight"].shape[0]
        ne = sd["tok_emb.weight"].shape[1]
        nl = sum(1 for k in sd if k.endswith(".ln1.weight"))
        m = self._code_lm.SpesCodeGPT(self.tok.vocab_size, block_size=bs, n_layer=nl, n_head=8, n_embd=ne).to(self.device)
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
            if self._torch is not None and self.device is not None and self.device.type == "mps":
                self._torch.mps.empty_cache()
        return changed

    def _read_status_meta(self):
        dual_path = os.path.join(self.data_dir, "code_lm_dual.pt")
        arena_path = os.path.join(self.data_dir, "code_lm_arena.pt")
        dual_exists = os.path.exists(dual_path)
        arena_exists = os.path.exists(arena_path)
        if dual_exists and self._torch is not None:
            mt = os.path.getmtime(dual_path)
            if not self.model_meta or mt > self.model_mtime:
                ckpt = self._torch.load(dual_path, map_location="cpu")
                self.model_meta = {
                    "params": ckpt.get("params", 0),
                    "best_solve_pct": ckpt.get("best_solve_pct", 0.0),
                }
                self.model_mtime = mt
                del ckpt
                gc.collect()
        return dual_exists, arena_exists

    def ensure_chat_model(self):
        torch = self._ensure_torch()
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
        torch = self._ensure_torch()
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
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif parsed.path == "/api/status":
                with state.lock:
                    dual_ok, arena_ok = state._read_status_meta()
                    self._json({
                        "model_ready": dual_ok,
                        "arena_ready": arena_ok,
                        "weights_loaded": (state.model is not None or state.questioner is not None),
                        "lean_mode": state.lean_mode,
                        "torch_loaded": (state._torch is not None or "torch" in sys.modules),
                        "lean4": get_lean_status(),
                        "device": state.device.type if state.device is not None else state.device_name,
                        "mem": get_macos_memory_mb(),
                        "budget": DEFAULT_BUDGET,
                        **state.model_meta,
                    })
            elif parsed.path == "/api/cards":
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                kind = qs.get("kind", ["all"])[0]
                file_filter = qs.get("file", ["all"])[0]
                safe_only = qs.get("safe_only", ["0"])[0] == "1"
                refresh = qs.get("refresh", ["0"])[0] == "1"
                try:
                    limit = max(1, min(200, int(qs.get("limit", ["48"])[0])))
                except ValueError:
                    limit = 48
                with state.lock:
                    idx = state.get_cards_index(refresh=refresh)
                self._json(search_cards(idx, query=q, kind=kind, file_filter=file_filter, safe_only=safe_only, limit=limit))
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
                    try:
                        torch = state._ensure_torch()
                    except RuntimeError as e:
                        return self._json({"error": str(e)})
                    if not state.ensure_chat_model():
                        return self._json({"error": "Checkpoint code_lm_dual.pt not ready yet"})
                    with torch.inference_mode():
                        sess = state._code_lm.run_multiturn_session(state.model, state.tok, ask, answers, state.device, state.masks, state.sh_term, temperature=0.0)
                    turns = [{k: v for k, v in t.items() if k != "trace"} for t in sess["turns"]]
                    return self._json({"status": sess["status"], "turns": turns})

            if self.path == "/api/ast_verify":
                req = self._read_json()
                lang = req.get("lang", "python_ast")
                code = req.get("code", "")
                ans = req.get("answer", "5")
                if lang in ("lean", "lean4", "spes32", "python", "shell"):
                    out, rc, err, meta = verify_code_by_lang(lang, code)
                    if rc == 0:
                        return self._json({"ok": True, "lang": lang, "result": out, "meta": meta})
                    return self._json({"ok": False, "lang": lang, "stage": err or f"EXIT_{rc}", "error": out or err or "Verification failed"})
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

            if self.path == "/api/explore":
                req = self._read_json()
                lang = req.get("lang", "all")
                steps = max(1, min(48, int(req.get("steps", 12))))
                langs = ("python", "lean", "spes32") if lang == "all" else (lang,)
                with state.lock:
                    res = run_exploration_cycle(langs=langs, steps=steps, out_dir=state.explore_dir)
                    state.cards_index = None
                return self._json(res)

            if self.path == "/api/duel":
                req = self._read_json()
                q_prompt = req.get("q_prompt", "# Q_SELF:\n")
                with state.lock:
                    try:
                        torch = state._ensure_torch()
                    except RuntimeError as e:
                        return self._json({"error": str(e)})
                    if not state.ensure_arena_models():
                        return self._json({"error": "Model checkpoint not ready yet"})
                    q_mod = state.questioner or state.model
                    s_mod = state.solver or state.model
                    with torch.inference_mode():
                        duel = state._code_arena.run_live_duel(q_mod, s_mod, state.tok, state.device, state.masks["code"], q_prompt=q_prompt)
                    if duel.get("s_res"):
                        duel["s_res"] = {k: v for k, v in duel["s_res"].items() if k not in ("seq",)}
                    duel.pop("q_seq", None)
                    return self._json(duel)

            if self.path == "/api/evolve_stdlib":
                with state.lock:
                    try:
                        torch = state._ensure_torch()
                    except RuntimeError as e:
                        return self._json({"error": str(e)})
                    if not state.ensure_arena_models():
                        return self._json({"error": "Model checkpoint not ready yet"})
                    q_mod = state.questioner or state.model
                    s_mod = state.solver or state.model
                    with torch.inference_mode():
                        res = state._code_arena.run_symbiosis_cycle(q_mod, s_mod, state.tok, state.device, state.masks["code"], data_dir=state.data_dir)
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
    parser.add_argument("--explore-dir", default=EXPLORE_DEFAULT_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="cpu avoids ~1GB Metal GPU heap")
    parser.add_argument("--idle-ttl", type=int, default=180, help="Auto-unload model weights after N idle seconds")
    parser.add_argument("--lean", action="store_true", help="Zero-PyTorch lean mode (Explorer + AST/Lean4/SPES32 + Cards)")
    args = parser.parse_args()

    state = StudioState(
        args.data_dir,
        device_name=args.device,
        idle_ttl=args.idle_ttl,
        lean_mode=args.lean,
        explore_dir=args.explore_dir,
    )
    threading.Thread(target=_idle_watchdog, args=(state,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    mode_lbl = "lean/no-torch" if args.lean else f"lazy-torch/{args.device}"
    print(f"SPES Dual-Channel Studio ({mode_lbl}, idle_ttl={args.idle_ttl}s) running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
