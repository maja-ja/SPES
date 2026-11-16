#!/usr/bin/env python3
"""
SPES-Probe: Autonomous Terminal Prober, Feedback Engine & Causal Memory.

Instead of pure internal cell simulation, SPES-Probe treats an external terminal
as its environment:
  1. Target 'os': Blindly probes ./vm os.bin with zero preloaded OS commands,
     discovers 'help' and all OS commands from runtime terminal feedback, tests
     arguments, detects dynamic state counters (ticks/bg) and process halt/respawn.
  2. Target 'shell': Inventories safe non-destructive executables dynamically from
     /bin and /usr/bin inside an isolated jail directory, probes --help/-h/flags,
     extracts options from usage output, and evolves multi-stage pipelines (cmd1 | cmd2).

Every (action -> stdout/stderr, exit_code, template, novelty, learned_tokens)
record is stored in a live Causal Capability Map and JSONL trace log.
"""

import argparse
import hashlib
import json
import os
import random
import re
import select
import shutil
import string
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NUM_RE = re.compile(r"\b\d+\b")
HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
QUOTED_TOKEN_RE = re.compile(r"'([a-zA-Z_][a-zA-Z0-9_-]{1,20})'")
LINE_CMD_RE = re.compile(r"^\s{1,6}([a-zA-Z][a-zA-Z0-9_-]{1,20})(?:\s+<([^>]+)>)?\s+-\s+", re.MULTILINE)
LONG_FLAG_RE = re.compile(r"(?<![a-zA-Z0-9-])(--[a-zA-Z0-9][a-zA-Z0-9_-]{1,24})")
SHORT_CLUSTER_RE = re.compile(r"(?<![\w-])(-[a-zA-Z]{1,12})(?!\w)")
USAGE_BRACKET_RE = re.compile(r"\[(-[a-zA-Z0-9]+)\]")

# Explicit safety policy for host shell probing: only non-destructive, non-network,
# non-interactive diagnostic/text utilities discovered on disk are probed.
SAFE_SHELL_BINS = {
    "basename", "cal", "cat", "cksum", "cmp", "comm", "cut", "date", "df",
    "dirname", "du", "echo", "env", "expand", "expr", "factor", "false",
    "fmt", "fold", "groups", "head", "hostname", "id", "jot", "ls", "nl",
    "od", "paste", "printf", "pwd", "rev", "seq", "sort", "sw_vers", "tail",
    "tr", "true", "uname", "uniq", "uptime", "wc", "whoami",
}


def normalize_template(text):
    clean = ANSI_RE.sub("<ANSI>", text).strip()
    clean = HEX_RE.sub("<HEX>", clean)
    clean = NUM_RE.sub("<NUM>", clean)
    lines = [l.strip() for l in clean.splitlines() if l.strip()]
    return "\n".join(lines[:12])


def extract_tokens_from_output(text, is_shell=False):
    tokens = []
    flags = []
    arg_cmds = []
    if not text:
        return tokens, flags, arg_cmds

    for m in LINE_CMD_RE.finditer(text):
        cmd, arg = m.group(1), m.group(2)
        tokens.append(cmd)
        if arg:
            arg_cmds.append(cmd)

    for m in QUOTED_TOKEN_RE.finditer(text):
        tokens.append(m.group(1))

    if is_shell:
        for m in LONG_FLAG_RE.finditer(text):
            f = m.group(1)
            if len(f) <= 20:
                flags.append(f)
        for m in USAGE_BRACKET_RE.finditer(text):
            cluster = m.group(1)
            for ch in cluster[1:]:
                if ch.isalnum():
                    flags.append("-" + ch)
        for m in SHORT_CLUSTER_RE.finditer(text):
            cluster = m.group(1)[1:]
            if 1 <= len(cluster) <= 5:
                for ch in cluster:
                    flags.append("-" + ch)

    # Deduplicate preserving order
    def uniq(seq):
        seen = set()
        out = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return uniq(tokens), uniq(flags), uniq(arg_cmds)


class BlackboxOsTerminal:
    """Interactive stdio bridge to ./vm os.bin with prompt wait & auto-respawn."""

    def __init__(self, vm_path="./vm", img_path="os.bin"):
        self.vm_path = vm_path
        self.img_path = img_path
        self.proc = None
        self.respawns = 0
        self.io_lock = threading.Lock()
        self.spawn()

    def spawn(self):
        self.close()
        self.proc = subprocess.Popen(
            [self.vm_path, self.img_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        # Drain boot banner up to prompt "spes> "
        self._read_until_prompt(timeout=1.5)

    def _read_until_prompt(self, timeout=0.35):
        if not self.proc or not self.proc.stdout:
            return "", True
        fd = self.proc.stdout.fileno()
        buf = bytearray()
        deadline = time.monotonic() + timeout
        exited = False
        while time.monotonic() < deadline:
            rem = max(0.01, deadline - time.monotonic())
            r, _, _ = select.select([fd], [], [], min(rem, 0.05))
            if r:
                chunk = os.read(fd, 4096)
                if not chunk:
                    exited = True
                    break
                buf.extend(chunk)
                if buf.endswith(b"spes> "):
                    break
            elif self.proc.poll() is not None:
                # Drain any remaining bytes
                while True:
                    r2, _, _ = select.select([fd], [], [], 0.01)
                    if not r2:
                        break
                    c2 = os.read(fd, 4096)
                    if not c2:
                        break
                    buf.extend(c2)
                exited = True
                break
        text = buf.decode(errors="replace")
        if text.endswith("spes> "):
            text = text[:-6]
        return text.strip("\r\n"), exited

    def execute(self, cmd):
        with self.io_lock:
            t0 = time.monotonic()
            if not self.proc or self.proc.poll() is not None:
                self.spawn()
                self.respawns += 1
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8", errors="ignore"))
                self.proc.stdin.flush()
            except Exception:
                self.spawn()
                self.respawns += 1
                return {"output": "<PIPE_RESET>", "exit_code": -1, "exited": True, "latency_ms": 0.0}

            out, exited = self._read_until_prompt(timeout=0.35)
            # Strip terminal local echo of the submitted command line if present
            lines = out.splitlines()
            if lines and lines[0].strip() == cmd.strip():
                out = "\n".join(lines[1:]).strip("\r\n")
            exit_code = 0
            if exited:
                try:
                    exit_code = self.proc.wait(timeout=0.5)
                except Exception:
                    exit_code = -1
                self.spawn()
                self.respawns += 1
            dt = (time.monotonic() - t0) * 1000.0
            return {
                "output": out,
                "exit_code": exit_code,
                "exited": exited,
                "latency_ms": round(dt, 2),
            }

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=0.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None


class SandboxedShellTerminal:
    """Discovers real executables on PATH and safely probes them inside a jail dir."""

    def __init__(self, jail_dir="/tmp/spes_probe_jail"):
        self.jail_dir = jail_dir
        os.makedirs(self.jail_dir, exist_ok=True)
        note = os.path.join(self.jail_dir, "probe_sample.txt")
        if not os.path.exists(note):
            with open(note, "w", encoding="utf-8") as f:
                f.write("alpha 10\nbeta 20\nalpha 10\ngamma 30\n")
        self.binaries = self.inventory_binaries()

    def inventory_binaries(self):
        found = {}
        search_dirs = ["/bin", "/usr/bin"] + os.environ.get("PATH", "").split(":")
        seen_dirs = set()
        for d in search_dirs:
            if not d or d in seen_dirs or not os.path.isdir(d):
                continue
            seen_dirs.add(d)
            try:
                for name in sorted(os.listdir(d)):
                    if name in SAFE_SHELL_BINS and name not in found:
                        full = os.path.join(d, name)
                        if os.path.isfile(full) and os.access(full, os.X_OK):
                            found[name] = full
            except OSError:
                pass
        return found

    def _run_stage(self, argv, stdin_bytes=b""):
        bin_name = argv[0]
        if bin_name not in self.binaries:
            return None, f"Blocked/unknown binary: {bin_name}", 127
        # Block path traversal or outside-jail paths
        for arg in argv[1:]:
            if ".." in arg or (arg.startswith("/") and not arg.startswith(self.jail_dir)):
                return None, f"Sandbox path guard blocked arg: {arg}", 126
        full_argv = [self.binaries[bin_name]] + argv[1:]
        try:
            p = subprocess.run(
                full_argv,
                input=stdin_bytes,
                cwd=self.jail_dir,
                capture_output=True,
                timeout=0.6,
            )
            out = (p.stdout + p.stderr)[:4096].decode(errors="replace").strip()
            return p.stdout[:4096], out, p.returncode
        except subprocess.TimeoutExpired:
            return b"", "<TIMEOUT>", 124
        except Exception as e:
            return b"", f"<EXEC_ERR: {e}>", 125

    def execute(self, cmd):
        t0 = time.monotonic()
        stages = [s.strip() for s in cmd.split("|") if s.strip()]
        if not stages or len(stages) > 2:
            return {"output": "<INVALID_PIPE>", "exit_code": 2, "exited": False, "latency_ms": 0.0}

        cur_stdin = b""
        final_out = ""
        final_rc = 0
        for idx, st in enumerate(stages):
            argv = st.split()
            if not argv:
                return {"output": "<EMPTY_CMD>", "exit_code": 2, "exited": False, "latency_ms": 0.0}
            raw_stdout, text_out, rc = self._run_stage(argv, stdin_bytes=cur_stdin)
            final_rc = rc
            final_out = text_out
            if raw_stdout is None or rc != 0 and idx < len(stages) - 1:
                break
            cur_stdin = raw_stdout
        dt = (time.monotonic() - t0) * 1000.0
        return {
            "output": final_out[:1200],
            "exit_code": final_rc,
            "exited": False,
            "latency_ms": round(dt, 2),
        }


class SpesProbeEngine:
    """Closed-loop Action -> Terminal -> Feedback -> Memory evolutionary explorer."""

    def __init__(self, target="both", seed=42, trace_path="/tmp/spes_probe_trace.jsonl"):
        self.lock = threading.Lock()
        self.rng = random.Random(seed)
        self.target_mode = target
        self.trace_path = trace_path
        if os.path.exists(self.trace_path):
            os.unlink(self.trace_path)

        self.os_term = BlackboxOsTerminal() if target in ("os", "both") else None
        self.shell_term = SandboxedShellTerminal() if target in ("shell", "both") else None

        self.step_count = 0
        self.seen_templates = {}       # (target, template_hash) -> info
        self.exact_cache = {}          # (target, cmd) -> [outputs]
        self.os_queue = deque(["?", "-h", "--help", "ls", "a"])
        self.os_discovered_tokens = []
        self.os_arg_cmds = set()
        self.os_tried = set()

        self.shell_queue = deque()
        self.shell_flags = {}          # bin -> list of discovered flags
        self.shell_good_cmds = []      # working stage-1 commands for pipe evolution
        self.shell_tried = set()
        if self.shell_term:
            for b in sorted(self.shell_term.binaries):
                self.shell_queue.append(f"{b} --help")
                self.shell_queue.append(b)
                self.shell_flags[b] = []

        self.capabilities = {"os": {}, "shell": {}}
        self.history = deque(maxlen=150)
        self.dialogue = deque(maxlen=80)
        self.chords = deque(maxlen=60)
        self.round_count = 0
        self.sft_records = []
        self.dpo_records = []
        self.good_pool = {"os": deque(maxlen=30), "shell": deque(maxlen=30)}
        self.failed_pool = {"os": deque(maxlen=30), "shell": deque(maxlen=30)}
        self.executor = ThreadPoolExecutor(max_workers=4)

    def _pick_target(self):
        if self.target_mode == "os":
            return "os"
        if self.target_mode == "shell":
            return "shell"
        # Alternate or bias toward queued discoveries
        if self.os_queue and self.step_count % 2 == 0:
            return "os"
        if self.shell_queue and self.step_count % 2 == 1:
            return "shell"
        return "os" if self.step_count % 2 == 0 else "shell"

    def _next_os_cmd(self):
        # 1. Exhaust newly discovered tokens from terminal feedback first
        while self.os_queue:
            cand = self.os_queue.popleft()
            if cand not in self.os_tried:
                return cand, "discovered_queue"

        # 2. Re-probe known valid commands occasionally to detect dynamic counters (ticks/bg)
        valid_cmds = [c for c, info in self.capabilities["os"].items() if info.get("kind") != "error"]
        if valid_cmds and self.rng.random() < 0.25:
            c = self.rng.choice(valid_cmds)
            if c in self.os_arg_cmds:
                return f"{c} probe_{self.step_count}", "arg_mutate"
            return c, "repeat_state_check"

        # 3. Blind mutation / random ASCII probe (zero prior vocabulary fallback)
        if self.os_discovered_tokens and self.rng.random() < 0.45:
            base = self.rng.choice(self.os_discovered_tokens)
            return f"{base} tok_{self.rng.randint(0, 99)}", "token_recombine"
        length = self.rng.randint(2, 5)
        rand_s = "".join(self.rng.choice(string.ascii_lowercase) for _ in range(length))
        return rand_s, "blind_ascii_mutate"

    def _next_shell_cmd(self):
        # Interleave evolved pipelines/flags once we have >= 3 working commands
        if len(self.shell_good_cmds) >= 3 and self.rng.random() < 0.35:
            producers = [c for c in self.shell_good_cmds if not c.endswith("--help")]
            consumers = [b for b in ("wc", "sort", "uniq", "head", "tail", "nl", "rev", "cat") if b in self.shell_term.binaries]
            if producers and consumers:
                p = self.rng.choice(producers)
                c = self.rng.choice(consumers)
                fl = self.rng.choice(self.shell_flags.get(c, [""]) or [""])
                pipe_cmd = f"{p} | {c}" + (f" {fl}" if fl else "")
                if pipe_cmd not in self.shell_tried:
                    return pipe_cmd, "evolved_pipeline"

        while self.shell_queue:
            cand = self.shell_queue.popleft()
            if cand not in self.shell_tried:
                return cand, "inventory_or_flag_probe"

        bins = sorted(self.shell_term.binaries) if self.shell_term else []
        if not bins:
            return "echo empty", "fallback"

        # Evolve pipelines combining working producer + text/count consumer
        if len(self.shell_good_cmds) >= 2 and self.rng.random() < 0.65:
            producers = [c for c in self.shell_good_cmds if not c.endswith("--help")]
            consumers = [b for b in ("wc", "sort", "uniq", "head", "tail", "nl", "rev", "cat") if b in self.shell_term.binaries]
            if producers and consumers:
                p = self.rng.choice(producers)
                c = self.rng.choice(consumers)
                fl = self.rng.choice(self.shell_flags.get(c, [""]) or [""])
                pipe_cmd = f"{p} | {c}" + (f" {fl}" if fl else "")
                if pipe_cmd not in self.shell_tried:
                    return pipe_cmd, "evolved_pipeline"

        # Probe binary + file arg or flag mutation
        b = self.rng.choice(bins)
        fls = self.shell_flags.get(b, [])
        if fls and self.rng.random() < 0.6:
            fl = self.rng.choice(fls)
            cand = f"{b} {fl}"
        elif b in ("cat", "wc", "head", "tail", "sort", "uniq", "nl", "rev", "cut"):
            cand = f"{b} probe_sample.txt"
        elif b == "seq":
            cand = f"seq {self.rng.randint(3, 8)}"
        elif b == "echo":
            cand = f"echo spes_probe_{self.step_count}"
        else:
            cand = b
        return cand, "shell_flag_mutate"

    def _pick_action_locked(self, custom_target=None, custom_cmd=None, slot_idx=0):
        if custom_target:
            target = custom_target
        elif self.target_mode in ("os", "shell"):
            target = self.target_mode
        else:
            target = "os" if (self.step_count + slot_idx) % 2 == 0 else "shell"

        if custom_cmd is not None:
            return target, custom_cmd, "manual_inject"
        if target == "os":
            cmd, strategy = self._next_os_cmd()
        else:
            cmd, strategy = self._next_shell_cmd()
        return target, cmd, strategy

    def _evaluate_action_locked(self, target, cmd, strategy, res):
        self.step_count += 1
        out = res["output"]
        tmpl = normalize_template(out)
        thash = hashlib.sha1(tmpl.encode("utf-8")).hexdigest()[:12]
        tkey = (target, thash)
        is_novel = tkey not in self.seen_templates
        if is_novel:
            self.seen_templates[tkey] = {"first_cmd": cmd, "count": 1, "template": tmpl}
        else:
            self.seen_templates[tkey]["count"] += 1

        ckey = (target, cmd)
        prev_outs = self.exact_cache.setdefault(ckey, [])
        is_dynamic = bool(prev_outs and prev_outs[-1] != out)
        if len(prev_outs) < 5:
            prev_outs.append(out)

        toks, flags, arg_cmds = extract_tokens_from_output(out, is_shell=(target == "shell"))
        learned = []

        if target == "os":
            self.os_tried.add(cmd)
            for ac in arg_cmds:
                if ac not in self.os_arg_cmds:
                    self.os_arg_cmds.add(ac)
                    self.os_queue.append(f"{ac} hello_spes")
            for t in toks:
                if t not in self.os_discovered_tokens:
                    self.os_discovered_tokens.append(t)
                    learned.append(t)
                    if t not in self.os_tried:
                        self.os_queue.append(t)
            base_cmd = cmd.split()[0]
            is_err = ("Unknown command" in out) or (not out and not res["exited"])
            if not is_err:
                kind = "halt/exit" if res["exited"] else ("dynamic_state" if is_dynamic else ("stream_ansi" if "<ANSI>" in tmpl else "command"))
                self.capabilities["os"][base_cmd] = {
                    "cmd": cmd,
                    "kind": kind,
                    "sample": out[:180],
                    "hits": self.capabilities["os"].get(base_cmd, {}).get("hits", 0) + 1,
                }
        else:
            self.shell_tried.add(cmd)
            base_bin = cmd.split("|")[0].strip().split()[0]
            if base_bin in self.shell_flags:
                for fl in flags[:6]:
                    if fl not in self.shell_flags[base_bin]:
                        self.shell_flags[base_bin].append(fl)
                        learned.append(fl)
                        cand = f"{base_bin} {fl}"
                        if cand not in self.shell_tried:
                            self.shell_queue.append(cand)
            if res["exit_code"] == 0 and out:
                if cmd not in self.shell_good_cmds and "|" not in cmd and "--help" not in cmd:
                    self.shell_good_cmds.append(cmd)
                entry = self.capabilities["shell"].setdefault(
                    base_bin, {"flags": [], "working": [], "pipelines": [], "sample": ""}
                )
                entry["flags"] = list(self.shell_flags.get(base_bin, []))
                if "|" in cmd:
                    if cmd not in entry["pipelines"]:
                        entry["pipelines"].append(cmd)
                elif cmd not in entry["working"]:
                    entry["working"].append(cmd)
                entry["sample"] = out.splitlines()[0][:140]

        reward = (25 if is_novel else 0) + (15 if is_dynamic else 0) + 5 * len(learned) + (10 if res["exited"] else 0)
        record = {
            "step": self.step_count,
            "target": target,
            "cmd": cmd,
            "strategy": strategy,
            "exit_code": res["exit_code"],
            "exited": res["exited"],
            "latency_ms": res["latency_ms"],
            "novel": is_novel,
            "dynamic": is_dynamic,
            "reward": reward,
            "learned": learned,
            "template_hash": thash,
            "output": out[:400],
        }
        self.history.appendleft(record)
        if reward >= 15:
            self.good_pool[target].append(record)
        elif reward == 0:
            self.failed_pool[target].append(record)

        with open(self.trace_path, "a", encoding="utf-8") as tf:
            tf.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def step(self, custom_target=None, custom_cmd=None):
        with self.lock:
            target, cmd, strategy = self._pick_action_locked(custom_target, custom_cmd)
            term = self.os_term if target == "os" else self.shell_term
        res = term.execute(cmd)
        with self.lock:
            return self._evaluate_action_locked(target, cmd, strategy, res)

    def swarm_round(self, chord_size=3):
        """S1 + S11 + S21-S23: Dual-Agent dialogue driving concurrent multi-command chord."""
        with self.lock:
            self.round_count += 1
            rid = self.round_count
            planned = []
            seen_cmds = set()
            for idx in range(chord_size):
                t, cmd, strat = self._pick_action_locked(slot_idx=idx)
                if (t, cmd) in seen_cmds:
                    continue
                seen_cmds.add((t, cmd))
                planned.append((t, cmd, strat))

            known_os = sorted(self.capabilities["os"].keys())
            known_sh = sorted(self.capabilities["shell"].keys())
            hyp = (
                f"已知 OS 指令 {len(known_os)} 個、Shell 工具 {len(known_sh)} 個。"
                f"本輪併發 {len(planned)} 條試探："
                + " ‖ ".join(f"[{t}] {c}" for t, c, _ in planned)
            )

        # Execute all commands in the chord concurrently (S11)
        t0 = time.monotonic()
        futures = []
        for t, cmd, strat in planned:
            term = self.os_term if t == "os" else self.shell_term
            futures.append((t, cmd, strat, self.executor.submit(term.execute, cmd)))
        raw_results = [(t, cmd, strat, fut.result()) for t, cmd, strat, fut in futures]
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)

        with self.lock:
            records = [
                self._evaluate_action_locked(t, cmd, strat, res)
                for t, cmd, strat, res in raw_results
            ]
            active_discoveries = sum(1 for r in records if r["novel"] or r["dynamic"])
            synergy = 15 if active_discoveries >= 2 else 0
            total_reward = sum(r["reward"] for r in records) + synergy

            notes = []
            for r in records:
                tag = "新發現" if r["novel"] else ("動態變化" if r["dynamic"] else "重複/無效")
                extra = f" 學到{r['learned']}" if r["learned"] else ""
                preview = (r["output"].splitlines()[0][:45] if r["output"] else "<empty>")
                notes.append(f"[{r['target']}] `{r['cmd']}` → {tag}(rc={r['exit_code']}){extra}: {preview}")
            verdict = (
                f"併發完成（{wall_ms}ms, 協同獎勵+{synergy}, 總分+{total_reward}）："
                + "；".join(notes)
            )

            self.dialogue.appendleft({"round": rid, "speaker": "Agent A (Explorer)", "text": hyp, "chord": [f"{r['target']}:{r['cmd']}" for r in records]})
            self.dialogue.appendleft({"round": rid, "speaker": "Agent B (Verifier)", "text": verdict, "reward": total_reward})
            self.chords.appendleft({
                "round": rid,
                "wall_ms": wall_ms,
                "synergy": synergy,
                "total_reward": total_reward,
                "items": [
                    {
                        "target": r["target"], "cmd": r["cmd"], "rc": r["exit_code"],
                        "novel": r["novel"], "dynamic": r["dynamic"],
                        "latency_ms": r["latency_ms"], "learned": r["learned"],
                    }
                    for r in records
                ],
            })

            # S22: Build SFT Multi-Turn Agent Trajectory for high-signal rounds
            if total_reward > 0:
                obs_summary = f"OS已知={known_os}, Shell已驗證={len(known_sh)}"
                tool_obs = "\n".join(
                    f"[{r['target']}] $ {r['cmd']} (rc={r['exit_code']}, {r['latency_ms']}ms)\n{r['output'][:220]}"
                    for r in records
                )
                self.sft_records.append({
                    "messages": [
                        {"role": "system", "content": "你是自主終端試探 Agent，根據目前環境記憶提出並行指令組合，並依真實輸出更新能力圖譜。"},
                        {"role": "user", "content": f"目前觀測：{obs_summary}\n請決定下一組並行試探動作。"},
                        {"role": "assistant", "content": json.dumps({"hypothesis": hyp, "chord": [{"target": r["target"], "cmd": r["cmd"]} for r in records]}, ensure_ascii=False)},
                        {"role": "user", "content": f"終端機真實回饋：\n{tool_obs}"},
                        {"role": "assistant", "content": verdict},
                    ],
                    "reward": total_reward,
                    "round": rid,
                })

            # S23: Build DPO (Chosen vs Rejected) preference pairs from real outcomes
            for tgt in ("os", "shell"):
                if self.good_pool[tgt] and self.failed_pool[tgt]:
                    good = self.good_pool[tgt][-1]
                    bad = self.failed_pool[tgt][-1]
                    if good["cmd"] != bad["cmd"]:
                        self.dpo_records.append({
                            "prompt": f"目標環境為 {tgt}，請產生能取得有效或新資訊回饋的終端指令。",
                            "chosen": json.dumps({"cmd": good["cmd"], "observed_reward": good["reward"], "learned": good["learned"]}, ensure_ascii=False),
                            "rejected": json.dumps({"cmd": bad["cmd"], "observed_reward": 0, "reason": bad["output"][:100]}, ensure_ascii=False),
                        })

            return {
                "round": rid,
                "hypothesis": hyp,
                "verdict": verdict,
                "wall_ms": wall_ms,
                "synergy": synergy,
                "total_reward": total_reward,
                "records": records,
            }

    def export_datasets(self, sft_path="/tmp/spes_sft_dataset.jsonl", dpo_path="/tmp/spes_dpo_dataset.jsonl"):
        with self.lock:
            with open(sft_path, "w", encoding="utf-8") as fs:
                for row in self.sft_records:
                    fs.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(dpo_path, "w", encoding="utf-8") as fd:
                for row in self.dpo_records:
                    fd.write(json.dumps(row, ensure_ascii=False) + "\n")
            return {
                "sft_path": sft_path,
                "sft_count": len(self.sft_records),
                "dpo_path": dpo_path,
                "dpo_count": len(self.dpo_records),
                "sft_sample": self.sft_records[-1] if self.sft_records else None,
                "dpo_sample": self.dpo_records[-1] if self.dpo_records else None,
            }

    def snapshot(self):
        with self.lock:
            return {
                "step": self.step_count,
                "round": self.round_count,
                "target_mode": self.target_mode,
                "novel_templates": len(self.seen_templates),
                "os_discovered_tokens": list(self.os_discovered_tokens),
                "os_respawns": self.os_term.respawns if self.os_term else 0,
                "shell_inventory_count": len(self.shell_term.binaries) if self.shell_term else 0,
                "sft_count": len(self.sft_records),
                "dpo_count": len(self.dpo_records),
                "capabilities": self.capabilities,
                "dialogue": list(self.dialogue)[:30],
                "chords": list(self.chords)[:20],
                "history": list(self.history)[:50],
                "trace_path": self.trace_path,
            }

    def close(self):
        try:
            self.executor.shutdown(wait=False)
        except Exception:
            pass
        if self.os_term:
            self.os_term.close()


PROBE_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPES-Swarm | 雙腦自我對話 × 多指令並行 × LLM 飛輪</title>
<style>
  :root { --bg:#0a0e16; --panel:#121824; --border:#232f45; --text:#e6edf7; --muted:#8c9bb5; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --pur:#a78bfa; }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--text); font-family:ui-sans-serif,-apple-system,sans-serif; }
  .wrap { max-width:1320px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px; }
  h1 { margin:0; font-size:20px; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }
  button { background:#192336; color:var(--text); border:1px solid var(--border); padding:8px 13px; border-radius:8px; font-weight:600; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  button.on { border-color:var(--ok); color:var(--ok); background:rgba(52,211,153,0.12); }
  input[type=text], select { background:#0d1320; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); gap:10px; margin-bottom:14px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .card .k { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .card .v { font-size:20px; font-weight:700; margin-top:2px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
  @media (max-width:950px) { .grid { grid-template-columns:1fr; } }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }
  .panel h2 { margin:0 0 10px 0; font-size:14px; color:var(--muted); display:flex; justify-content:space-between; }
  .scroll { max-height:360px; overflow-y:auto; font-family:ui-monospace,monospace; font-size:12px; }
  .bubble { padding:8px 10px; margin-bottom:8px; border-radius:8px; border:1px solid var(--border); background:#0d1320; }
  .bubble.a { border-left:3px solid var(--acc); }
  .bubble.b { border-left:3px solid var(--ok); }
  .spk { font-weight:700; font-size:11px; margin-bottom:3px; }
  .spk.a { color:var(--acc); }
  .spk.b { color:var(--ok); }
  .row { border-bottom:1px solid #1b2436; padding:7px 4px; }
  .tag { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; margin-right:5px; border:1px solid var(--border); }
  .tag.novel { border-color:var(--ok); color:var(--ok); }
  .tag.dyn { border-color:var(--warn); color:var(--warn); }
  .tag.syn { border-color:var(--pur); color:var(--pur); }
  .cmd { color:var(--acc); font-weight:700; }
  .out { color:#9fb0c9; white-space:pre-wrap; margin-top:3px; font-size:11px; max-height:60px; overflow:hidden; }
  .cap-item { padding:6px 8px; margin-bottom:6px; background:#0d1320; border:1px solid var(--border); border-radius:8px; }
  pre.export-box { background:#090d14; border:1px solid var(--border); padding:8px; border-radius:8px; font-size:11px; max-height:130px; overflow:auto; color:#a5f3fc; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SPES-Swarm <span style="font-size:13px;color:var(--muted);font-weight:400;">雙腦自我對話 × 多指令並行 × LLM 訓練飛輪</span></h1>
    <div id="status-badge" style="font-size:13px;color:var(--ok);">AUTO SWARM ACTIVE</div>
  </header>
  <div class="controls">
    <button id="btn-auto" class="on" onclick="toggleAuto()">⏸ 暫停 / 繼續自動對話與併發</button>
    <button onclick="swarmOnce()">⚡ 單輪雙腦併發試探</button>
    <button onclick="exportData()">🧬 匯出 SFT / DPO 訓練集</button>
    <select id="man-tgt"><option value="os">Target: Blackbox OS</option><option value="shell">Target: Sandboxed Shell</option></select>
    <input id="man-cmd" type="text" placeholder="手動注入指令（如 help / uname -a）">
    <button onclick="sendManual()">執行並記錄</button>
  </div>
  <div class="stats">
    <div class="card"><div class="k">Dialogue Rounds</div><div class="v" id="s-round">0</div></div>
    <div class="card"><div class="k">Total Probes</div><div class="v" id="s-step">0</div></div>
    <div class="card"><div class="k">Novel Templates</div><div class="v" id="s-novel">0</div></div>
    <div class="card"><div class="k">OS / Shell Found</div><div class="v" id="s-caps">0 / 0</div></div>
    <div class="card"><div class="k">SFT Trajectories</div><div class="v" id="s-sft" style="color:var(--ok)">0</div></div>
    <div class="card"><div class="k">DPO Contrast Pairs</div><div class="v" id="s-dpo" style="color:var(--pur)">0</div></div>
  </div>

  <div class="grid">
    <div class="panel">
      <h2><span>💬 雙腦自我對話實況 (Explorer A ↔ Verifier B)</span><span>自己跟自己講話</span></h2>
      <div id="dialogue" class="scroll"></div>
    </div>
    <div class="panel">
      <h2><span>⚡ 多指令並行動作和弦 (Concurrent Chords)</span><span>同時觸發多條指令</span></h2>
      <div id="chords" class="scroll"></div>
    </div>
  </div>

  <div class="grid">
    <div class="panel">
      <h2><span>📜 即時單步回饋記錄 (Action-Feedback Trace)</span><span>/tmp/spes_probe_trace.jsonl</span></h2>
      <div id="trace" class="scroll"></div>
    </div>
    <div class="panel">
      <h2><span>🗺️ 已掌握能力圖譜 & LLM 資料集預覽</span><span id="export-msg" style="color:var(--ok)"></span></h2>
      <div id="cap-os" class="scroll" style="max-height:110px;margin-bottom:8px;"></div>
      <div id="cap-shell" class="scroll" style="max-height:120px;"></div>
      <pre id="export-preview" class="export-box">點擊「🧬 匯出 SFT / DPO 訓練集」可將實戰探索軌跡匯出為 JSONL...</pre>
    </div>
  </div>
</div>
<script>
let autoOn = true;
async function toggleAuto() {
  const r = await fetch('/api/toggle', {method:'POST'}); const d = await r.json();
  autoOn = d.auto;
  document.getElementById('btn-auto').className = autoOn ? 'on' : '';
  document.getElementById('status-badge').textContent = autoOn ? 'AUTO SWARM ACTIVE' : 'PAUSED';
}
async function swarmOnce() { await fetch('/api/swarm', {method:'POST'}); refresh(); }
async function exportData() {
  const r = await fetch('/api/export', {method:'POST'}); const d = await r.json();
  document.getElementById('export-msg').textContent = `已匯出 SFT:${d.sft_count} / DPO:${d.dpo_count}`;
  document.getElementById('export-preview').textContent =
    `SFT -> ${d.sft_path} (${d.sft_count} 條)\nDPO -> ${d.dpo_path} (${d.dpo_count} 對)\n\n最新 SFT 樣本:\n` +
    JSON.stringify(d.sft_sample, null, 2);
}
async function sendManual() {
  const cmd = document.getElementById('man-cmd').value; if (!cmd) return;
  const target = document.getElementById('man-tgt').value;
  await fetch('/api/step', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({target, cmd})});
  document.getElementById('man-cmd').value = '';
  refresh();
}
function esc(s) { return (s || '').replace(/</g, '&lt;'); }
async function refresh() {
  try {
    const d = await (await fetch('/api/state')).json();
    document.getElementById('s-round').textContent = d.round || 0;
    document.getElementById('s-step').textContent = d.step;
    document.getElementById('s-novel').textContent = d.novel_templates;
    const osKeys = Object.keys(d.capabilities.os || {});
    const shKeys = Object.keys(d.capabilities.shell || {});
    document.getElementById('s-caps').textContent = `${osKeys.length} / ${shKeys.length}`;
    document.getElementById('s-sft').textContent = d.sft_count || 0;
    document.getElementById('s-dpo').textContent = d.dpo_count || 0;

    document.getElementById('dialogue').innerHTML = (d.dialogue || []).map(m => {
      const isA = m.speaker.includes('Agent A');
      return `<div class="bubble ${isA?'a':'b'}"><div class="spk ${isA?'a':'b'}">[R${m.round}] ${m.speaker}</div><div>${esc(m.text)}</div></div>`;
    }).join('');

    document.getElementById('chords').innerHTML = (d.chords || []).map(c => `
      <div class="cap-item">
        <div><b>Round #${c.round}</b> <span class="tag">${c.wall_ms}ms</span>` +
        (c.synergy > 0 ? `<span class="tag syn">SYNERGY +${c.synergy}</span>` : '') +
        `<span class="tag novel">Total +${c.total_reward}</span></div>
        ${(c.items||[]).map(it => `<div style="margin-top:3px;"><span class="tag">${it.target}</span><span class="cmd">${esc(it.cmd)}</span> (rc=${it.rc}, ${it.latency_ms}ms) ${it.novel?'<span class="tag novel">NOVEL</span>':''} ${it.dynamic?'<span class="tag dyn">DYN</span>':''}</div>`).join('')}
      </div>
    `).join('');

    document.getElementById('trace').innerHTML = (d.history || []).map(r => `
      <div class="row">
        <div>
          <span class="tag">#${r.step}</span><span class="tag">${r.target.toUpperCase()}</span>
          ${r.novel ? '<span class="tag novel">NOVEL</span>' : ''}
          ${r.dynamic ? '<span class="tag dyn">DYNAMIC</span>' : ''}
          <span class="cmd">${esc(r.cmd)}</span>
          <span style="color:var(--muted);font-size:11px;"> (rc=${r.exit_code}, +${r.reward})</span>
        </div>
        <div class="out">${esc(r.output || '<empty>')}</div>
      </div>
    `).join('');

    document.getElementById('cap-os').innerHTML = osKeys.map(k => {
      const v = d.capabilities.os[k];
      return `<div class="cap-item"><b>${esc(v.cmd)}</b> <span class="tag">${v.kind}</span> (${v.hits}x)</div>`;
    }).join('');

    document.getElementById('cap-shell').innerHTML = shKeys.map(k => {
      const v = d.capabilities.shell[k];
      return `<div class="cap-item"><b>${k}</b> <span style="color:var(--acc)">${(v.flags||[]).slice(0,6).join(' ') || '-'}</span>` +
        (v.pipelines && v.pipelines.length ? ` <span style="color:var(--ok)">| ${v.pipelines.slice(0,2).join(' ; ')}</span>` : '') + `</div>`;
    }).join('');
  } catch (e) {}
}
setInterval(refresh, 450);
refresh();
</script>
</body>
</html>
"""


def serve_web(engine: SpesProbeEngine, port: int):
    state = {"auto": True}

    def auto_loop():
        while True:
            if state["auto"]:
                try:
                    engine.swarm_round(chord_size=3)
                except Exception:
                    pass
                time.sleep(0.55)
            else:
                time.sleep(0.15)

    threading.Thread(target=auto_loop, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/api/state":
                body = json.dumps(engine.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                body = PROBE_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            p = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                req = {}
            if p == "/api/toggle":
                state["auto"] = not state["auto"]
                resp = {"auto": state["auto"]}
            elif p == "/api/step":
                rec = engine.step(custom_target=req.get("target"), custom_cmd=req.get("cmd"))
                resp = {"record": rec}
            elif p == "/api/swarm":
                resp = engine.swarm_round(chord_size=3)
            elif p == "/api/export":
                resp = engine.export_datasets()
            else:
                resp = {"ok": False}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp, ensure_ascii=False).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"SPES-Probe Swarm Web UI running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="SPES-Probe Autonomous Terminal Prober & Swarm")
    parser.add_argument("--target", choices=("os", "shell", "both"), default="both")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--swarm", action="store_true", help="Run Dual-Agent dialogue + concurrent chords")
    parser.add_argument("--export", action="store_true", help="Export SFT and DPO JSONL datasets")
    parser.add_argument("--web", action="store_true", help="Run interactive web UI")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    engine = SpesProbeEngine(target=args.target, seed=args.seed)
    if args.web:
        serve_web(engine, args.port)
        return

    try:
        if args.swarm:
            for _ in range(args.steps):
                rnd = engine.swarm_round(chord_size=3)
                print(f"[R{rnd['round']:02d}][A] {rnd['hypothesis']}")
                print(f"[R{rnd['round']:02d}][B] {rnd['verdict']}")
        else:
            for _ in range(args.steps):
                rec = engine.step()
                tag = "*" if rec["novel"] else ("~" if rec["dynamic"] else ".")
                print(
                    f"[{rec['step']:03d}][{rec['target']:5s}]{tag} cmd={rec['cmd']!r} "
                    f"rc={rec['exit_code']} reward={rec['reward']:2d} learned={rec['learned']} | "
                    f"{rec['output'].splitlines()[0][:70] if rec['output'] else '<empty>'}"
                )
        snap = engine.snapshot()
        print("\n=== Discovered Capability Summary ===")
        print(f"OS discovered tokens: {snap['os_discovered_tokens']} (respawns={snap['os_respawns']})")
        print(f"OS verified capabilities: {sorted(snap['capabilities']['os'].keys())}")
        print(f"Shell binaries inventoried: {snap['shell_inventory_count']}")
        pipes = sum(len(v.get("pipelines", [])) for v in snap["capabilities"]["shell"].values())
        print(f"Shell binaries verified: {len(snap['capabilities']['shell'])} | evolved pipelines: {pipes}")
        print(f"Causal trace saved to: {snap['trace_path']}")
        if args.export or args.swarm:
            exp = engine.export_datasets()
            print(f"Exported SFT: {exp['sft_count']} -> {exp['sft_path']}")
            print(f"Exported DPO: {exp['dpo_count']} -> {exp['dpo_path']}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
