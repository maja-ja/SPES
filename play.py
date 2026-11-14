#!/usr/bin/env python3
"""
SPES Live Interactive Petri Dish & Telemetry Console.

Runs ./vm -s 0 spes.bin (or -s 42) in the background, periodically queries
'm' (16x16 wavefront) and 'h' (16x16 bit-flip heatmap), and serves a live
interactive web UI on http://127.0.0.1:8765.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

OP_NAMES = {
    0: "H0--", 1: "H0++", 2: "H1--", 3: "H1++",
    4: "*H0++", 5: "*H0--", 6: "*H1=*H0", 7: "*H0=*H1",
    8: "[", 9: "]",
}

HTML_PAGE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPES Live Petri Dish (16×16 Evolutionary 0/1 Field)</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --border: #232d42;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 16px;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.3px; }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel);
  }
  .badge.on { border-color: var(--green); color: var(--green); background: rgba(52,211,153,0.12); }
  .badge.wall { border-color: var(--amber); color: var(--amber); background: rgba(251,191,36,0.12); }
  .badge.paused { border-color: var(--red); color: var(--red); background: rgba(248,113,113,0.12); }

  .metrics {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px;
  }
  .card .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .card .v { font-size: 19px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }

  .main-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px;
  }
  @media (max-width: 860px) { .main-grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px;
  }
  .panel h2 {
    margin: 0 0 10px 0; font-size: 14px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center;
  }
  .dish {
    display: grid; grid-template-columns: repeat(16, 1fr); gap: 3px;
    aspect-ratio: 1 / 1; max-width: 420px; margin: 0 auto; position: relative;
  }
  .dish.walled::after {
    content: ""; position: absolute; top: 0; bottom: 0; left: 50%;
    width: 3px; margin-left: -1.5px; background: var(--amber);
    box-shadow: 0 0 10px var(--amber); pointer-events: none;
  }
  .cell {
    border-radius: 3px; display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-family: ui-monospace, monospace; user-select: none;
    transition: background-color 120ms ease;
  }
  /* Wavefront colors */
  .wf-dom { background: #38bdf8; color: #05131f; font-weight: 700; }
  .wf-hi  { background: #34d399; color: #041d15; font-weight: 700; }
  .wf-act { background: #1e293b; color: #64748b; }
  .wf-low { background: #0d1320; color: #334155; }
  /* Heatmap colors */
  .hm-hot  { background: #f87171; color: #240707; font-weight: 700; }
  .hm-warm { background: #fb923c; color: #241004; font-weight: 700; }
  .hm-cool { background: #1e3a5f; color: #60a5fa; }
  .hm-zero { background: #0d1320; color: #334155; }

  .legend { display: flex; gap: 12px; justify-content: center; margin-top: 10px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .sw { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px;
  }
  button {
    background: #1a2335; color: var(--text); border: 1px solid var(--border);
    padding: 8px 13px; border-radius: 8px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: 120ms;
  }
  button:hover { border-color: var(--accent); background: #202c42; }
  button.warn:hover { border-color: var(--red); color: var(--red); }
  button.active { border-color: var(--green); color: var(--green); background: rgba(52,211,153,0.14); }
  button.wall-on { border-color: var(--amber); color: var(--amber); background: rgba(251,191,36,0.14); }

  .genome-box {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    font-family: ui-monospace, monospace; font-size: 13px;
  }
  .op-pill {
    padding: 3px 8px; border-radius: 6px; background: #1c2538; border: 1px solid var(--border);
    color: var(--accent);
  }
  .spark-wrap svg { width: 100%; height: 120px; display: block; }
  .log-box {
    font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted);
    max-height: 110px; overflow-y: auto; background: #090d14; padding: 8px 10px;
    border-radius: 8px; border: 1px solid var(--border); margin-top: 10px;
  }
  .input-row { display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
  input[type=text] {
    background: #0d1320; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 13px; min-width: 200px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SPES Live Petri Dish <span style="font-size:13px;color:var(--muted);font-weight:400;">16×16 演化位元培養皿</span></h1>
    </div>
    <div class="badges">
      <span id="b-seed" class="badge">Seed: -s 0</span>
      <span id="b-eoc" class="badge">EoC: OFF</span>
      <span id="b-wall" class="badge">Wall: OFF</span>
      <span id="b-pause" class="badge">RUNNING</span>
    </div>
  </header>

  <div class="controls">
    <button id="btn-pause" onclick="postAction('toggle_pause')">⏸ 暫停 / 繼續</button>
    <button id="btn-eoc" onclick="sendKey('e')">🌡️ EoC 恆溫器 (e)</button>
    <button id="btn-wall" onclick="sendKey('b')">🧱 東西隔離牆 (b)</button>
    <button onclick="sendKey('+')">🔥 升溫突變 (+)</button>
    <button onclick="sendKey('-')">❄️ 降溫退火 (-)</button>
    <button class="warn" onclick="sendKey('n')">☄️ 宇宙射線 64b (n)</button>
    <button class="warn" onclick="sendKey('x')">💀 優勢物種滅絕 (x)</button>
    <button onclick="sendPeriodic()">🌊 餵週期波 (M68 預測)</button>
    <button onclick="resetVm(0)">🔄 新宇宙 (-s 0)</button>
    <button onclick="resetVm(42)">🎲 經典宇宙 (-s 42)</button>
  </div>

  <div class="metrics">
    <div class="card"><div class="k">Generation</div><div class="v" id="m-gen">-</div></div>
    <div class="card"><div class="k">Entropy H (EoC 3.2–5.0)</div><div class="v" id="m-h">-</div></div>
    <div class="card"><div class="k">Dominant / 256</div><div class="v" id="m-dom">-</div></div>
    <div class="card"><div class="k">Unique / 256</div><div class="v" id="m-uniq">-</div></div>
    <div class="card"><div class="k">Spatial Corr</div><div class="v" id="m-corr">-</div></div>
    <div class="card"><div class="k">Mutation Rate</div><div class="v" id="m-mut">-</div></div>
    <div class="card"><div class="k">Rule / TotE</div><div class="v" id="m-rule">-</div></div>
    <div class="card"><div class="k">Exact Rep / Pred</div><div class="v" id="m-rep">-</div></div>
  </div>

  <div class="main-grid">
    <div class="panel">
      <h2><span>空間波前場域 (Wavefront `m`)</span><span id="wf-sub"></span></h2>
      <div id="grid-wf" class="dish"></div>
      <div class="legend">
        <span><i class="sw" style="background:#38bdf8"></i> # 優勢物種</span>
        <span><i class="sw" style="background:#34d399"></i> + 高能活躍</span>
        <span><i class="sw" style="background:#1e293b"></i> . 中性湯</span>
        <span><i class="sw" style="background:#0d1320"></i> _ 低能區</span>
      </div>
    </div>
    <div class="panel">
      <h2><span>位元翻轉熱圖 (Flip Heatmap `h`)</span><span>寫入與突變熱點</span></h2>
      <div id="grid-hm" class="dish"></div>
      <div class="legend">
        <span><i class="sw" style="background:#f87171"></i> # ≥2×均熱</span>
        <span><i class="sw" style="background:#fb923c"></i> + ≥均熱</span>
        <span><i class="sw" style="background:#1e3a5f"></i> . 低頻改寫</span>
        <span><i class="sw" style="background:#0d1320"></i> _ 靜止核心</span>
      </div>
    </div>
  </div>

  <div class="main-grid">
    <div class="panel spark-wrap">
      <h2><span>熵值演化軌跡 H(t)</span><span>綠帶 = EoC 臨界區 (3.20–5.00)</span></h2>
      <svg id="spark-h" viewBox="0 0 500 120" preserveAspectRatio="none"></svg>
    </div>
    <div class="panel">
      <h2><span>優勢物種基因組與感官輸入</span><span id="m-ones"></span></h2>
      <div class="genome-box">
        <div>Seq: <strong id="m-seq" style="color:var(--green);letter-spacing:1px;">-</strong></div>
      </div>
      <div id="m-ops" class="genome-box" style="margin-top:8px;"></div>
      <div class="input-row">
        <input id="sens-txt" type="text" placeholder="輸入感官位元流（避開指令字元會直接進 Row-0）">
        <button onclick="sendSensory()">注入外部感官流</button>
      </div>
      <div id="events" class="log-box">等待 SPES VM 啟動...</div>
    </div>
  </div>
</div>

<script>
const wfEl = document.getElementById('grid-wf');
const hmEl = document.getElementById('grid-hm');
for (let i = 0; i < 256; i++) {
  const c1 = document.createElement('div'); c1.className = 'cell wf-act'; wfEl.appendChild(c1);
  const c2 = document.createElement('div'); c2.className = 'cell hm-cool'; hmEl.appendChild(c2);
}

async function sendKey(k) {
  await fetch('/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({action:'key', value:k})});
}
async function postAction(action, value=null) {
  await fetch('/cmd', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({action, value})});
}
async function resetVm(seed) { await postAction('reset', seed); }
async function sendPeriodic() { await postAction('periodic'); }
async function sendSensory() {
  const inp = document.getElementById('sens-txt');
  if (!inp.value) return;
  await postAction('sensory', inp.value);
  inp.value = '';
}

document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  if (['e','b','x','n','+','-','='].includes(k)) {
    sendKey(k === '=' ? '+' : k);
  } else if (k === ' ') {
    e.preventDefault(); postAction('toggle_pause');
  }
});

function drawSpark(hist) {
  const svg = document.getElementById('spark-h');
  if (!hist || hist.length < 2) return;
  const W = 500, H = 120;
  const yOf = (val) => H - (Math.max(0, Math.min(8, val)) / 8) * (H - 12) - 6;
  const yTop = yOf(5.0), yBot = yOf(3.2);
  let ptsH = '', ptsD = '';
  hist.forEach((p, idx) => {
    const x = (idx / Math.max(1, hist.length - 1)) * W;
    ptsH += `${x.toFixed(1)},${yOf(p.h).toFixed(1)} `;
    ptsD += `${x.toFixed(1)},${(H - (p.dom / 256) * (H - 12) - 6).toFixed(1)} `;
  });
  svg.innerHTML = `
    <rect x="0" y="${yTop}" width="${W}" height="${yBot - yTop}" fill="rgba(52,211,153,0.12)" />
    <line x1="0" y1="${yTop}" x2="${W}" y2="${yTop}" stroke="rgba(52,211,153,0.35)" stroke-dasharray="4 4"/>
    <line x1="0" y1="${yBot}" x2="${W}" y2="${yBot}" stroke="rgba(52,211,153,0.35)" stroke-dasharray="4 4"/>
    <polyline fill="none" stroke="#a78bfa" stroke-width="1.5" opacity="0.7" points="${ptsD}" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${ptsH}" />
  `;
}

async function poll() {
  try {
    const res = await fetch('/state');
    const s = await res.json();
    document.getElementById('b-seed').textContent = `Seed: -s ${s.seed}`;
    const eocEl = document.getElementById('b-eoc');
    eocEl.textContent = `EoC: ${s.eoc ? 'ON' : 'OFF'}`;
    eocEl.className = 'badge' + (s.eoc ? ' on' : '');
    document.getElementById('btn-eoc').className = s.eoc ? 'active' : '';

    const wallEl = document.getElementById('b-wall');
    wallEl.textContent = `Wall: ${s.wall ? 'ON' : 'OFF'}`;
    wallEl.className = 'badge' + (s.wall ? ' wall' : '');
    document.getElementById('btn-wall').className = s.wall ? 'wall-on' : '';
    wfEl.className = 'dish' + (s.wall ? ' walled' : '');
    hmEl.className = 'dish' + (s.wall ? ' walled' : '');

    const pEl = document.getElementById('b-pause');
    pEl.textContent = s.paused ? 'PAUSED' : 'RUNNING';
    pEl.className = 'badge' + (s.paused ? ' paused' : ' on');

    document.getElementById('m-gen').textContent = s.gen.toLocaleString();
    document.getElementById('m-h').textContent = s.h.toFixed(2);
    document.getElementById('m-dom').textContent = `${s.dom} / 256`;
    document.getElementById('m-uniq').textContent = `${s.uniq} / 256`;
    document.getElementById('m-corr').textContent = `${s.corr}%`;
    document.getElementById('m-mut').textContent = s.mut || '-';
    document.getElementById('m-rule').textContent = `R${s.rule} / ${s.tote}`;
    document.getElementById('m-rep').textContent = `${s.rep.toLocaleString()}${s.pred ? ' | ' + s.pred : ''}`;
    document.getElementById('m-ones').textContent = `Ones: ${s.ones}% | Cyc: ${s.cyc}`;
    document.getElementById('m-seq').textContent = s.seq || '-';

    if (s.ops && s.ops.length) {
      document.getElementById('m-ops').innerHTML = s.ops.map(o => `<span class="op-pill">${o}</span>`).join('');
    }

    if (s.wavefront && s.wavefront.length === 16) {
      const cells = wfEl.children;
      for (let y = 0; y < 16; y++) {
        const row = s.wavefront[y];
        for (let x = 0; x < 16; x++) {
          const ch = row[x] || '.';
          const el = cells[y * 16 + x];
          el.textContent = ch;
          el.className = 'cell ' + (ch === '#' ? 'wf-dom' : ch === '+' ? 'wf-hi' : ch === '_' ? 'wf-low' : 'wf-act');
        }
      }
    }
    if (s.heatmap && s.heatmap.length === 16) {
      const cells = hmEl.children;
      for (let y = 0; y < 16; y++) {
        const row = s.heatmap[y];
        for (let x = 0; x < 16; x++) {
          const ch = row[x] || '.';
          const el = cells[y * 16 + x];
          el.textContent = ch;
          el.className = 'cell ' + (ch === '#' ? 'hm-hot' : ch === '+' ? 'hm-warm' : ch === '_' ? 'hm-zero' : 'hm-cool');
        }
      }
    }
    drawSpark(s.history);
    if (s.events) {
      document.getElementById('events').innerHTML = s.events.map(e => `<div>${e}</div>`).join('');
    }
  } catch (err) {}
}
setInterval(poll, 220);
poll();
</script>
</body>
</html>
"""

GEN_RE = re.compile(
    r"Gen (\d+) \| Surv: (\d+) \| Flt: (\d+) \| Rep: (\d+) \| Cyc: (\d+) \| TotE: (\d+) \| "
    r"Ones: (\d+)% \| Uniq: (\d+)/256 \| H: ([\d.]+) \| Corr: (\d+)% \| Mut: (1/\d+) \| Rule: (\d+)"
)


def decode_seq_ops(seq_bin):
    if len(seq_bin) != 32:
        return []
    val = int(seq_bin, 2)
    ops = []
    for i in range(4):
        b = (val >> (i * 8)) & 0xFF
        op = b & 0xF
        ops.append(f"B{i}:{OP_NAMES.get(op, f'NOP({op})')}")
    return ops


class SpesController:
    def __init__(self, seed=0):
        self.lock = threading.Lock()
        self.proc = None
        self.seed = seed
        self.paused = False
        self.reader_thread = None
        self.stop_flag = False
        self.state = {
            "seed": seed, "gen": 0, "surv": 0, "flt": 0, "rep": 0, "cyc": 0,
            "tote": 25600, "ones": 50, "uniq": 256, "h": 8.0, "corr": 0,
            "mut": "1/128", "rule": 0, "pred": "", "eoc": False, "wall": False,
            "dom": 0, "seq": "", "ops": [], "paused": False,
            "wavefront": ["." * 16 for _ in range(16)],
            "heatmap": ["." * 16 for _ in range(16)],
            "history": [],
            "events": [],
        }
        self._hist = deque(maxlen=120)
        self._events = deque(maxlen=15)
        self.start_vm(seed)

    def start_vm(self, seed):
        with self.lock:
            self._kill_proc()
            self.seed = seed
            self.paused = False
            self._hist.clear()
            self.state["seed"] = seed
            self.state["paused"] = False
            self.state["eoc"] = False
            self.state["wall"] = False
            self.state["pred"] = ""
            self._events.appendleft(f"啟動新宇宙: ./vm -s {seed} spes.bin")
            self.state["events"] = list(self._events)
            self.proc = subprocess.Popen(
                ["./vm", "-s", str(seed), "spes.bin"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
            self.stop_flag = False
            self.reader_thread = threading.Thread(
                target=self._read_loop, args=(self.proc,), daemon=True
            )
            self.reader_thread.start()

    def _kill_proc(self):
        self.stop_flag = True
        if self.proc and self.proc.poll() is None:
            try:
                if self.paused:
                    self.proc.send_signal(signal.SIGCONT)
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None

    def send_bytes(self, data: bytes, note: str = ""):
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                return
            if self.paused:
                self.proc.send_signal(signal.SIGCONT)
                self.paused = False
                self.state["paused"] = False
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
                if note:
                    self._events.appendleft(note)
                    self.state["events"] = list(self._events)
            except Exception:
                pass

    def toggle_pause(self):
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                return
            if self.paused:
                self.proc.send_signal(signal.SIGCONT)
                self.paused = False
                self._events.appendleft("繼續演化 (SIGCONT)")
            else:
                self.proc.send_signal(signal.SIGSTOP)
                self.paused = True
                self._events.appendleft("已暫停演化 (SIGSTOP)")
            self.state["paused"] = self.paused
            self.state["events"] = list(self._events)

    def _read_loop(self, proc):
        mode = None
        grid_buf = []
        last_map_req = 0.0
        while proc.poll() is None:
            raw = proc.stdout.readline()
            if not raw:
                break
            line = raw.decode(errors="replace").rstrip("\r\n")
            if line.startswith("--- 16x16 Wavefront"):
                mode = "wf"
                grid_buf = []
                continue
            if line.startswith("--- 16x16 Bit-Flip Heatmap"):
                mode = "hm"
                grid_buf = []
                continue
            if mode in ("wf", "hm"):
                if len(line) == 16 and all(c in "#+._" for c in line):
                    grid_buf.append(line)
                    if len(grid_buf) == 16:
                        with self.lock:
                            if mode == "wf":
                                self.state["wavefront"] = list(grid_buf)
                            else:
                                self.state["heatmap"] = list(grid_buf)
                        mode = None
                    continue
                else:
                    mode = None

            m = GEN_RE.search(line)
            if m:
                dom_m = re.search(r"Dom: (\d+)/256 \| Seq: ([01]{32})", line)
                pred_m = re.search(r"Pred: (\d+/\d+)", line)
                with self.lock:
                    self.state["gen"] = int(m.group(1))
                    self.state["surv"] = int(m.group(2))
                    self.state["flt"] = int(m.group(3))
                    self.state["rep"] = int(m.group(4))
                    self.state["cyc"] = int(m.group(5))
                    self.state["tote"] = int(m.group(6))
                    self.state["ones"] = int(m.group(7))
                    self.state["uniq"] = int(m.group(8))
                    self.state["h"] = float(m.group(9))
                    self.state["corr"] = int(m.group(10))
                    self.state["mut"] = m.group(11)
                    self.state["rule"] = int(m.group(12))
                    self.state["eoc"] = "EoC: 1" in line
                    self.state["wall"] = "Wall: 1" in line
                    if pred_m:
                        self.state["pred"] = "Pred " + pred_m.group(1)
                    if dom_m:
                        self.state["dom"] = int(dom_m.group(1))
                        seq = dom_m.group(2)
                        self.state["seq"] = seq
                        self.state["ops"] = decode_seq_ops(seq)
                    self._hist.append({"gen": self.state["gen"], "h": self.state["h"], "dom": self.state["dom"]})
                    self.state["history"] = list(self._hist)
                now = time.monotonic()
                if now - last_map_req >= 0.25:
                    last_map_req = now
                    try:
                        proc.stdin.write(b"mh")
                        proc.stdin.flush()
                    except Exception:
                        pass
            elif line.startswith("["):
                with self.lock:
                    self._events.appendleft(line)
                    self.state["events"] = list(self._events)

    def snapshot(self):
        with self.lock:
            return dict(self.state)


def make_handler(ctrl: SpesController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/state":
                body = json.dumps(ctrl.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                req = {}
            act = req.get("action")
            val = req.get("value")
            if act == "key" and isinstance(val, str) and len(val) == 1:
                ctrl.send_bytes(val.encode("latin1", errors="ignore"), f"送出按鍵指令: '{val}'")
            elif act == "toggle_pause":
                ctrl.toggle_pause()
            elif act == "reset":
                ctrl.start_vm(int(val or 0))
            elif act == "periodic":
                ctrl.send_bytes(b"\x81\x82" * 64, "注入 64 週期感官波形 (0x81 0x82)")
            elif act == "sensory" and isinstance(val, str):
                safe = bytes(((ord(c) & 0x7F) | 0x80) for c in val)
                ctrl.send_bytes(safe, f"注入外部感官流 ({len(safe)} bytes)")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    return Handler


def main():
    parser = argparse.ArgumentParser(description="SPES Live Interactive Petri Dish")
    parser.add_argument("--seed", type=int, default=0, help="Initial VM seed (0=entropy)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument("--smoke", action="store_true", help="Run brief self-check without server")
    args = parser.parse_args()

    if args.smoke:
        ctrl = SpesController(seed=42)
        for _ in range(30):
            time.sleep(0.1)
            snap = ctrl.snapshot()
            if snap["gen"] >= 8192 and "#" in "".join(snap["wavefront"]) + "".join(snap["heatmap"]):
                break
        snap = ctrl.snapshot()
        ctrl._kill_proc()
        print(f"SMOKE gen={snap['gen']} h={snap['h']:.2f} dom={snap['dom']} wf_rows={len(snap['wavefront'])} hm_rows={len(snap['heatmap'])}")
        return

    ctrl = SpesController(seed=args.seed)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ctrl))
    print(f"SPES Live Petri Dish running at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl._kill_proc()
        server.server_close()


if __name__ == "__main__":
    main()
