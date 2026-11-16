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
import ast
import hashlib
import json
import os
import random
import re
import select
import shlex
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

JAIL_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,40}$")
SPES_ENTROPY_ASM = """\
.org 0x0000
    .word 0x0000
.org 0x1000
_start:
    LDI R1, 0xF040
    LD R2, [R1]
    LDI R1, 0xF00C
    LD R3, [R1]
    XOR R2, R2, R3
    LDI R4, 0
    LDI R5, 8
    LDI R6, 0xF000
    LDI R9, 13
    LDI R10, 17
    LDI R11, 5
    LDI R12, 0x0F
ent_loop:
    SHL R7, R2, R9
    XOR R2, R2, R7
    SHR R7, R2, R10
    XOR R2, R2, R7
    SHL R7, R2, R11
    XOR R2, R2, R7
    AND R8, R2, R12
    ADDI R8, R8, 65
    ST [R6], R8
    ADDI R4, R4, 1
    CMP R4, R5
    JLT ent_loop
    LDI R1, 0xF010
    LDI R2, 1
    ST [R1], R2
    HLT
"""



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
        self.repo_dir = os.path.dirname(os.path.abspath(__file__))
        self.asm_path = os.path.join(self.repo_dir, "asm.py")
        self.vm_path = os.path.join(self.repo_dir, "vm")
        self.file_lock = threading.Lock()
        os.makedirs(self.jail_dir, exist_ok=True)
        note = os.path.join(self.jail_dir, "probe_sample.txt")
        if not os.path.exists(note):
            with open(note, "w", encoding="utf-8") as f:
                f.write("alpha 10\nbeta 20\nalpha 10\ngamma 30\n")
        stream_file = os.path.join(self.jail_dir, "s12_stream.txt")
        if not os.path.exists(stream_file):
            with open(stream_file, "w", encoding="utf-8") as f:
                f.write("seed_0\nseed_1\n")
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

    def _run_jail_producer(self, argv):
        """S12 safe sandboxed file producer confined strictly inside jail_dir."""
        op = argv[0]
        fname = argv[1] if len(argv) >= 2 else "s12_stream.txt"
        if not JAIL_FILENAME_RE.match(fname) or "/" in fname or ".." in fname:
            return b"", f"Blocked jail filename: {fname}", 126
        target_path = os.path.join(self.jail_dir, fname)
        with self.file_lock:
            if op == "jail_reset":
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write("seed_0\n")
                out = f"RESET {fname} lines=1"
                return (out + "\n").encode("utf-8"), out, 0
            token = " ".join(argv[2:]) if len(argv) >= 3 else f"pulse_{int(time.time() * 1000) % 100000}"
            existing = []
            if os.path.exists(target_path):
                with open(target_path, "r", encoding="utf-8", errors="replace") as f:
                    existing = [ln.rstrip("\n") for ln in f.readlines()]
            existing.append(token[:80])
            existing = existing[-40:]
            payload = "\n".join(existing) + "\n"
            with open(target_path, "w", encoding="utf-8") as f:
                f.write(payload)
            out = f"EMITTED {fname} lines={len(existing)} bytes={len(payload)} token={token[:40]}"
            return (out + "\n").encode("utf-8"), out, 0

    def _run_s32_asm(self, raw_code):
        """S32: Self-coding SPES-32 assembly probe compiled with asm.py and run on ./vm."""
        if not (os.path.exists(self.asm_path) and os.path.exists(self.vm_path)):
            return b"", "ASM_ERR: asm.py or vm not found", 127
        lines = [ln.strip() for ln in raw_code.split("~") if ln.strip()]
        if not lines or len(lines) > 24:
            return b"", "ASM_ERR: snippet empty or >24 lines", 2
        src_path = os.path.join(self.jail_dir, "s32_gen.spes")
        bin_path = os.path.join(self.jail_dir, "s32_gen.bin")
        with self.file_lock:
            with open(src_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            try:
                comp = subprocess.run(
                    [sys.executable, self.asm_path, src_path, bin_path],
                    cwd=self.jail_dir,
                    capture_output=True,
                    timeout=1.5,
                )
            except subprocess.TimeoutExpired:
                return b"", "ASM_ERR: assembler timeout", 124
            if comp.returncode != 0:
                err = (comp.stdout + comp.stderr).decode(errors="replace").strip().splitlines()
                msg = f"ASM_ERR: {err[-1] if err else 'syntax error'}"
                return b"", msg[:600], 2
            try:
                run = subprocess.run(
                    [self.vm_path, "-s", "0", bin_path],
                    stdin=subprocess.DEVNULL,
                    cwd=self.jail_dir,
                    capture_output=True,
                    timeout=0.8,
                )
                out = (run.stdout + run.stderr)[:1024].decode(errors="replace").strip()
                return run.stdout[:1024], (out or "<VM_SILENT_HALT>"), run.returncode
            except subprocess.TimeoutExpired:
                return b"", "VM_ERR: execution timeout", 124

    def _run_s32_py(self, raw_code):
        """S32: Sandboxed Python snippet execution with strict AST safety guard."""
        code = "\n".join(ln.strip() for ln in raw_code.split("~") if ln.strip())
        if not code or len(code) > 600:
            return b"", "PY_ERR: snippet empty or >600 chars", 2
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as e:
            return b"", f"PY_SYNTAX_ERR: {e.msg} (line {e.lineno})", 2
        banned_calls = {"open", "eval", "exec", "__import__", "compile", "input", "getattr", "setattr", "globals", "locals"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return b"", "PY_GUARD: imports blocked in sandbox", 126
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return b"", f"PY_GUARD: dunder blocked ({node.id})", 126
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                return b"", f"PY_GUARD: call blocked ({node.func.id})", 126
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", code],
                stdin=subprocess.DEVNULL,
                cwd=self.jail_dir,
                capture_output=True,
                timeout=0.6,
            )
            out = (p.stdout + p.stderr)[:1024].decode(errors="replace").strip()
            if p.returncode != 0:
                lines = out.splitlines()
                err_tail = lines[-1] if lines else "runtime error"
                return b"", f"PY_ERR: {err_tail[:400]}", p.returncode
            return p.stdout[:1024], (out or "<PY_SILENT_OK>"), 0
        except subprocess.TimeoutExpired:
            return b"", "PY_ERR: timeout", 124

    def _run_stage(self, argv, stdin_bytes=b""):
        bin_name = argv[0]
        if bin_name in ("jail_emit", "jail_reset"):
            return self._run_jail_producer(argv)
        if bin_name == "spes_asm":
            return self._run_s32_asm(" ".join(argv[1:]))
        if bin_name == "spes_py":
            return self._run_s32_py(" ".join(argv[1:]))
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
        if not stages or len(stages) > 3:
            return {"output": "<INVALID_PIPE>", "exit_code": 2, "exited": False, "latency_ms": 0.0}

        cur_stdin = b""
        final_out = ""
        final_rc = 0
        for idx, st in enumerate(stages):
            if st.startswith(("spes_py ", "spes_asm ")):
                head, rest = st.split(" ", 1)
                argv = [head, rest]
            else:
                try:
                    argv = shlex.split(st)
                except ValueError:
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


class SpesEntropySource:
    """S29: Harvests real bit-level jitter entropy from SPES-32 VM (-s 0) when available."""

    def __init__(self, vm_path="./vm", asm_path="asm.py"):
        self.vm_path = vm_path
        self.asm_path = asm_path
        self.ent_src = "/tmp/spes_entropy_probe.spes"
        self.ent_bin = "/tmp/spes_entropy_probe.bin"
        self.last_hex = ""
        self.last_source = "fallback_ns"

    def _ensure_bin(self):
        if os.path.exists(self.ent_bin):
            return True
        if not os.path.exists(self.asm_path):
            return False
        try:
            with open(self.ent_src, "w", encoding="utf-8") as f:
                f.write(SPES_ENTROPY_ASM)
            p = subprocess.run(
                [sys.executable, self.asm_path, self.ent_src, self.ent_bin],
                capture_output=True,
                timeout=2.0,
            )
            return p.returncode == 0 and os.path.exists(self.ent_bin)
        except Exception:
            return False

    def sample(self):
        raw = b""
        source = "fallback_ns"
        if os.path.exists(self.vm_path) and self._ensure_bin():
            try:
                p = subprocess.run(
                    [self.vm_path, "-s", "0", self.ent_bin],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=0.5,
                )
                if p.returncode == 0 and p.stdout:
                    raw = p.stdout
                    source = "spes_vm_s0"
            except Exception:
                pass
        mixer = hashlib.sha256(raw + f"{time.monotonic_ns()}:{os.getpid()}".encode("utf-8")).digest()
        seed_val = int.from_bytes(mixer[:8], "little")
        self.last_hex = mixer[:8].hex()
        self.last_source = source
        return seed_val, self.last_hex, source


class BrainAdapter:
    """S26: Pluggable strategy/dialogue brain interface (RuleEvolutionBrain or future LLM)."""

    name = "base"

    def plan_chord(self, engine, chord_size=3):
        raise NotImplementedError

    def synthesize_dialogue(self, engine, rid, planned, records, wall_ms, synergy, total_reward, meta):
        raise NotImplementedError


class RuleEvolutionBrain(BrainAdapter):
    """Default rule + curiosity + producer-observer evolutionary brain."""

    name = "rule_evolution"

    def __init__(self):
        self.macros = {}
        self.pending_py_fix = None
        self._next_fix_pair = None

    def _curiosity_probes(self, engine, target, count):
        """S4/S8: Boundary, reverse-pipe, and cross-target curiosity probes when bored."""
        probes = []
        os_toks = list(engine.os_discovered_tokens)
        os_caps = sorted(engine.capabilities["os"].keys())
        sh_bins = sorted(engine.shell_term.binaries.keys()) if engine.shell_term else []

        if target == "os":
            cands = ["", "   ", "!", "help ?", "ticks 0", "ticks -1", "mem 0", "mem 65535"]
            for c in os_caps:
                cands.extend([f"{c} ", f"{c} 0", f"{c} -1", f"{c} 999999"])
            for b in sh_bins[:6]:
                cands.append(b)
            for cand in cands:
                if cand not in engine.os_tried and len(probes) < count:
                    probes.append(("os", cand, "curiosity_boundary"))
            while len(probes) < count:
                tok = engine.rng.choice(os_toks) if os_toks else "z"
                cand = f"{tok} _{engine.step_count}_{engine.rng.randint(10, 99)}"
                probes.append(("os", cand, "curiosity_entropy_mutate"))
        else:
            cands = []
            # Boundary & empty-input probes
            for c in ('printf "" | wc -c', 'echo "" | rev', "head -n 0 probe_sample.txt", "tail -n 1 probe_sample.txt", "factor 0", "expr 0 + 0"):
                cands.append((c, "curiosity_boundary"))
            # Reverse-pipe probes (2-3 stages)
            for c in (
                "cat probe_sample.txt | rev | sort",
                "seq 5 | sort -r | head -n 2",
                "sort probe_sample.txt | uniq -c | head -n 3",
                "uname -a | tr a-z A-Z | wc -c",
                "cat s12_stream.txt | rev | wc -l",
            ):
                cands.append((c, "curiosity_reverse_pipe"))
            # Cross-target curiosity: feed OS tokens into shell pipelines
            for tok in os_toks[:5]:
                safe_tok = re.sub(r"[^a-zA-Z0-9_-]", "", tok)
                if safe_tok:
                    cands.append((f"printf {safe_tok} | cksum", "curiosity_cross_target"))
                    cands.append((f"echo {safe_tok} | rev | wc -c", "curiosity_cross_target"))
            engine.rng.shuffle(cands)
            for cand, strat in cands:
                if cand not in engine.shell_tried and len(probes) < count:
                    probes.append(("shell", cand, strat))
            while len(probes) < count:
                b = engine.rng.choice(sh_bins) if sh_bins else "echo"
                probes.append(("shell", f"{b} --version" if b != "echo" else f"echo cur_{engine.step_count}", "curiosity_fallback"))
        return probes

    def _producer_observer_chord(self, engine, rid, chord_size):
        """S12: Concurrent Producer-Observer file chord inside /tmp/spes_probe_jail."""
        tok = f"r{rid}_s{engine.step_count}_{engine.rng.randint(100, 999)}"
        observers = [
            "wc -l s12_stream.txt",
            "cksum s12_stream.txt",
            "sort s12_stream.txt | uniq -c",
            "head -n 4 s12_stream.txt",
        ]
        chosen_obs = engine.rng.sample(observers, k=min(max(1, chord_size - 1), len(observers)))
        planned = [("shell", f"jail_emit s12_stream.txt {tok}", "s12_producer")]
        for obs in chosen_obs:
            planned.append(("shell", obs, "s12_observer"))
        return planned

    def plan_chord(self, engine, chord_size=3):
        rid = engine.round_count
        curiosity_mode = engine.boredom_streak >= 3
        mode_tag = "normal"
        role_a = "Agent A (Wild Explorer)"
        role_b = "Agent B (Strict Verifier)"
        meta_extra = ""

        if curiosity_mode:
            engine.curiosity_triggers += 1
            engine.last_curiosity_round = rid
            mode_tag = "curiosity_escape"
            role_a = "Agent A (Boundary Provocateur)"
            role_b = "Agent B (Counterexample Judge)"
            if engine.spes_entropy:
                seed_val, _, _ = engine.entropy_source.sample()
                engine.rng.seed(seed_val ^ rid)
            planned = []
            if engine.target_mode == "both":
                planned.extend(self._curiosity_probes(engine, "os", max(1, chord_size // 2)))
                planned.extend(self._curiosity_probes(engine, "shell", chord_size - len(planned)))
            else:
                planned.extend(self._curiosity_probes(engine, engine.target_mode, chord_size))
        elif engine.shell_term and (rid % 5 == 0):
            # S32 Self-Coding: alternate SPES-32 Assembly (even*5) and Python + Auto-Repair (odd*5)
            mode_tag = "s32_self_coding"
            role_a = "Agent A (Self-Coder)"
            role_b = "Agent B (Compiler/VM Judge)"
            if rid % 10 == 5:
                n_lim = engine.rng.randint(4, 12)
                if self.pending_py_fix:
                    repaired, orig_err = self.pending_py_fix
                    self.pending_py_fix = None
                    good_py = f"spes_py {repaired}"
                    strat_a = "s32_py_auto_repair"
                    meta_extra = f"依上次報錯 ({orig_err}) 自動修復腳本"
                else:
                    good_py = f"spes_py xs = [i*i for i in range(1, {n_lim})] ~ print('sum_sq=', sum(xs), 'len=', len(xs))"
                    strat_a = "s32_py_emit"
                    meta_extra = ""
                bad_choice = engine.rng.choice([
                    ("spes_py x = 10 // 0 ~ print(x)", "x = 10 // 1 ~ print('fixed_div=', x)"),
                    ("spes_py print(sum([1, 'two']))", "print('fixed_sum=', sum([1, 2]))"),
                ])
                bad_py, fix_code = bad_choice
                self._next_fix_pair = (bad_py, fix_code)
                planned = [
                    ("shell", good_py, strat_a),
                    ("shell", bad_py, "s32_py_neg_probe"),
                ]
                if engine.os_term and chord_size >= 3:
                    planned.append(("os", "echo py_sync", "s32_cross_check"))
            else:
                ch_code = engine.rng.choice(range(75, 91))
                val_a = engine.rng.randint(1, 9)
                val_b = engine.rng.randint(1, 9)
                good_asm = (
                    f"spes_asm .org 0x1000 ~ LDI R1, {val_a} ~ LDI R2, {val_b} ~ "
                    f"ADD R3, R1, R2 ~ ADDI R3, R3, {ch_code - 10} ~ LDI R4, 0xF000 ~ "
                    f"ST [R4], R3 ~ LDI R4, 0xF010 ~ LDI R5, 1 ~ ST [R4], R5 ~ HLT"
                )
                bad_asm = f"spes_asm .org 0x1000 ~ LDI R99, {val_a} ~ HLT"
                planned = [
                    ("shell", good_asm, "s32_asm_emit"),
                    ("shell", bad_asm, "s32_asm_neg_probe"),
                ]
                if engine.os_term and chord_size >= 3:
                    planned.append(("os", "ticks", "s32_cross_check"))
        elif engine.os_term and engine.shell_term and (rid % 7 == 0):
            # S6 Cross-target functional translation (OS <-> Shell equivalence)
            mode_tag = "s6_cross_translate"
            role_a = "Agent A (Cross-Env Translator)"
            role_b = "Agent B (Equivalence Checker)"
            planned = [
                ("os", "echo xlat_token", "s6_os_echo"),
                ("shell", "spes_py print('xlat_token')", "s6_py_echo"),
                ("shell", "date +%s", "s6_shell_clock"),
            ]
        elif engine.shell_term and (rid % 4 == 2):
            # S12 Producer-Observer concurrent file chord
            mode_tag = "s12_producer_observer"
            role_a = "Agent A (Stream Producer)"
            role_b = "Agent B (Cross-Process Observer)"
            planned = self._producer_observer_chord(engine, rid, chord_size)
        else:
            if rid % 3 == 0:
                role_b = "Agent B (Pattern Synthesizer)"
            planned = []
            seen_cmds = set()
            for idx in range(chord_size):
                t, cmd, strat = engine._pick_action_locked(slot_idx=idx)
                if (t, cmd) in seen_cmds:
                    continue
                seen_cmds.add((t, cmd))
                planned.append((t, cmd, strat))

        meta = {
            "mode": mode_tag,
            "curiosity_triggered": curiosity_mode,
            "boredom_streak": engine.boredom_streak,
            "role_a": role_a,
            "role_b": role_b,
            "extra": meta_extra,
        }
        return planned, meta

    def synthesize_dialogue(self, engine, rid, planned, records, wall_ms, synergy, total_reward, meta):
        known_os = sorted(engine.capabilities["os"].keys())
        known_sh = sorted(engine.capabilities["shell"].keys())
        prefix = ""
        if meta["curiosity_triggered"]:
            prefix = f"[S4/S8 好奇心逃離: 連續 {meta['boredom_streak']} 輪無新發現 → 切換邊界/反向管線/跨目標探測] "
        elif meta["mode"] == "s12_producer_observer":
            prefix = "[S12 生產者-觀察者併發和弦: 即時改寫沙盒檔案並同步觀測狀態差] "
        elif meta["mode"] == "s32_self_coding":
            prefix = f"[S32 沙盒自我寫碼: 自動組譯/執行並驗證對錯 {meta.get('extra', '')}] "
        elif meta["mode"] == "s6_cross_translate":
            prefix = "[S6 跨環境互譯對話: 比對 OS 與 Shell 等價功能映射] "

        # Queue S32 Python auto-repair when a runtime error is observed
        for r in records:
            if r["cmd"].startswith("spes_py ") and "PY_ERR:" in r["output"] and self._next_fix_pair:
                bad_py, fix_code = self._next_fix_pair
                if r["cmd"] == bad_py:
                    self.pending_py_fix = (fix_code, r["output"][:40])

        # S5 Macro Compression: register high-reward chords as compact @M<k> macros
        macro_note = ""
        if total_reward >= 55 and len(self.macros) < 8:
            sig = " ‖ ".join(f"{r['target']}:{r['cmd']}" for r in records if r["reward"] > 0)
            if sig and sig not in self.macros.values():
                m_key = f"@M{len(self.macros) + 1}"
                self.macros[m_key] = sig
                macro_note = f" [S5 巨集壓縮 {m_key}={sig[:48]}]"

        hyp = (
            f"{prefix}已知 OS 指令 {len(known_os)} 個、Shell 工具 {len(known_sh)} 個。"
            f"本輪併發 {len(planned)} 條試探："
            + " ‖ ".join(f"[{t}] {c}" for t, c, _ in planned)
        )
        notes = []
        for r in records:
            tag = "新發現" if r["novel"] else ("動態變化" if r["dynamic"] else "重複/無效")
            extra = f" 學到{r['learned']}" if r["learned"] else ""
            preview = r["output"].splitlines()[0][:45] if r["output"] else "<empty>"
            notes.append(f"[{r['target']}] `{r['cmd']}` → {tag}(rc={r['exit_code']}){extra}: {preview}")
        verdict = (
            f"併發完成（{wall_ms}ms, 協同獎勵+{synergy}, 總分+{total_reward}{macro_note}）："
            + "；".join(notes)
        )
        return hyp, verdict


class LocalLLMBrainAdapter(BrainAdapter):
    """S26: Local LLM plug-in adapter with safe fallback to RuleEvolutionBrain."""

    name = "local_llm"

    def __init__(self, llm_fn=None):
        self.llm_fn = llm_fn
        self.fallback = RuleEvolutionBrain()

    def plan_chord(self, engine, chord_size=3):
        if self.llm_fn is None:
            planned, meta = self.fallback.plan_chord(engine, chord_size=chord_size)
            meta["adapter"] = "local_llm(fallback_rule)"
            return planned, meta
        try:
            prompt = json.dumps({
                "round": engine.round_count,
                "boredom_streak": engine.boredom_streak,
                "os_known": sorted(engine.capabilities["os"].keys()),
                "shell_known": sorted(engine.capabilities["shell"].keys())[:20],
                "chord_size": chord_size,
            }, ensure_ascii=False)
            raw = self.llm_fn(prompt)
            items = json.loads(raw)
            planned = []
            for it in items[:chord_size]:
                tgt = it.get("target", "shell")
                if tgt not in ("os", "shell"):
                    continue
                if tgt == "os" and not engine.os_term:
                    tgt = "shell"
                if tgt == "shell" and not engine.shell_term:
                    tgt = "os"
                planned.append((tgt, str(it.get("cmd", "")), "llm_proposed"))
            if planned:
                return planned, {
                    "mode": "llm_guided",
                    "curiosity_triggered": engine.boredom_streak >= 3,
                    "boredom_streak": engine.boredom_streak,
                    "role_a": "Agent A (LocalLLM Explorer)",
                    "role_b": "Agent B (Strict Verifier)",
                    "adapter": "local_llm",
                }
        except Exception:
            pass
        planned, meta = self.fallback.plan_chord(engine, chord_size=chord_size)
        meta["adapter"] = "local_llm(fallback_rule)"
        return planned, meta

    def synthesize_dialogue(self, engine, rid, planned, records, wall_ms, synergy, total_reward, meta):
        return self.fallback.synthesize_dialogue(engine, rid, planned, records, wall_ms, synergy, total_reward, meta)


class SpesProbeEngine:
    """Closed-loop Action -> Terminal -> Feedback -> Memory evolutionary explorer."""

    def __init__(
        self,
        target="both",
        seed=42,
        trace_path="/tmp/spes_probe_trace.jsonl",
        brain=None,
        spes_entropy=False,
    ):
        self.lock = threading.Lock()
        self.spes_entropy = spes_entropy
        self.entropy_source = SpesEntropySource()
        self.entropy_hex = ""
        self.entropy_kind = "deterministic_seed"
        eff_seed = seed
        if spes_entropy or seed == 0:
            s_val, s_hex, s_kind = self.entropy_source.sample()
            eff_seed = s_val ^ (seed if seed else 0)
            self.entropy_hex = s_hex
            self.entropy_kind = s_kind
        self.seed = eff_seed
        self.rng = random.Random(eff_seed)
        self.brain = brain if brain is not None else RuleEvolutionBrain()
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
        self.boredom_streak = 0
        self.curiosity_triggers = 0
        self.last_curiosity_round = 0
        self.s12_synergy_count = 0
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
                if cmd not in self.shell_good_cmds and "|" not in cmd and "--help" not in cmd and not cmd.startswith(("jail_", "spes_")):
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
        """S1/S2/S4/S8/S11/S12/S21-S26: BrainAdapter-driven dialogue + concurrent chords."""
        with self.lock:
            self.round_count += 1
            rid = self.round_count
            planned, meta = self.brain.plan_chord(self, chord_size=chord_size)
            known_os = sorted(self.capabilities["os"].keys())
            known_sh = sorted(self.capabilities["shell"].keys())

        # Execute all commands in the chord concurrently (S11/S12)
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
            if active_discoveries == 0:
                self.boredom_streak += 1
            else:
                self.boredom_streak = 0

            has_producer = any(r["strategy"] == "s12_producer" for r in records)
            obs_changed = any(
                r["strategy"] == "s12_observer" and (r["dynamic"] or r["novel"])
                for r in records
            )
            cross_process_synergy = bool(has_producer and obs_changed)
            if cross_process_synergy:
                self.s12_synergy_count += 1

            synergy = 15 if (active_discoveries >= 2 or cross_process_synergy) else 0
            total_reward = sum(r["reward"] for r in records) + synergy

            hyp, verdict = self.brain.synthesize_dialogue(
                self, rid, planned, records, wall_ms, synergy, total_reward, meta
            )

            self.dialogue.appendleft({
                "round": rid,
                "speaker": meta.get("role_a", "Agent A (Explorer)"),
                "text": hyp,
                "mode": meta.get("mode", "normal"),
                "chord": [f"{r['target']}:{r['cmd']}" for r in records],
            })
            self.dialogue.appendleft({
                "round": rid,
                "speaker": meta.get("role_b", "Agent B (Verifier)"),
                "text": verdict,
                "reward": total_reward,
                "cross_process_synergy": cross_process_synergy,
            })
            self.chords.appendleft({
                "round": rid,
                "mode": meta.get("mode", "normal"),
                "curiosity_triggered": meta.get("curiosity_triggered", False),
                "cross_process_synergy": cross_process_synergy,
                "wall_ms": wall_ms,
                "synergy": synergy,
                "total_reward": total_reward,
                "items": [
                    {
                        "target": r["target"], "cmd": r["cmd"], "strategy": r["strategy"],
                        "rc": r["exit_code"], "novel": r["novel"], "dynamic": r["dynamic"],
                        "latency_ms": r["latency_ms"], "learned": r["learned"],
                    }
                    for r in records
                ],
            })

            # S22: Build SFT Multi-Turn Agent Trajectory for high-signal rounds
            if total_reward > 0:
                obs_summary = f"OS已知={known_os}, Shell已驗證={len(known_sh)}, boredom_streak={meta.get('boredom_streak', 0)}"
                tool_obs = "\n".join(
                    f"[{r['target']}] $ {r['cmd']} (rc={r['exit_code']}, {r['latency_ms']}ms)\n{r['output'][:220]}"
                    for r in records
                )
                self.sft_records.append({
                    "messages": [
                        {"role": "system", "content": "你是自主終端試探 Agent，根據目前環境記憶提出並行指令組合，並依真實輸出更新能力圖譜。"},
                        {"role": "user", "content": f"目前觀測：{obs_summary}\n請決定下一組並行試探動作。"},
                        {"role": "assistant", "content": json.dumps({"hypothesis": hyp, "mode": meta.get("mode"), "chord": [{"target": r["target"], "cmd": r["cmd"]} for r in records]}, ensure_ascii=False)},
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
                "mode": meta.get("mode", "normal"),
                "curiosity_triggered": meta.get("curiosity_triggered", False),
                "cross_process_synergy": cross_process_synergy,
                "hypothesis": hyp,
                "verdict": verdict,
                "wall_ms": wall_ms,
                "synergy": synergy,
                "total_reward": total_reward,
                "records": records,
            }

    def _build_qa_records_locked(self):
        """S24: Generate grounded Self-QA pairs strictly from observed capabilities."""
        qa = []
        os_caps = sorted(self.capabilities["os"].items())
        if os_caps:
            qa.append({
                "id": "os_inventory",
                "target": "os",
                "question": "What valid commands have been discovered in the target OS terminal?",
                "answer": ", ".join(k for k, _ in os_caps),
                "evidence_count": len(os_caps),
            })
        for cmd_name, info in os_caps:
            qa.append({
                "id": f"os_cmd_{cmd_name}",
                "target": "os",
                "question": f"In the target OS terminal, what behavior and output does `{info['cmd']}` produce?",
                "answer": f"kind={info['kind']}, hits={info['hits']}, sample={info['sample']}",
                "cmd": info["cmd"],
            })

        sh_caps = sorted(self.capabilities["shell"].items())
        if sh_caps:
            qa.append({
                "id": "shell_inventory",
                "target": "shell",
                "question": "Which sandboxed shell utilities have been verified on this host?",
                "answer": ", ".join(k for k, _ in sh_caps),
                "evidence_count": len(sh_caps),
            })
        for bin_name, info in sh_caps:
            flags_str = " ".join(info.get("flags", [])[:10]) or "(no flags discovered)"
            pipes_str = " ; ".join(info.get("pipelines", [])[:3]) or "(none)"
            qa.append({
                "id": f"shell_bin_{bin_name}",
                "target": "shell",
                "question": f"What flags, working invocations, and pipelines were observed for `{bin_name}`?",
                "answer": f"flags=[{flags_str}]; working={info.get('working', [])[:3]}; pipelines=[{pipes_str}]; sample={info.get('sample', '')}",
                "bin": bin_name,
            })

        for c in list(self.chords):
            if c.get("cross_process_synergy"):
                qa.append({
                    "id": f"s12_synergy_r{c['round']}",
                    "target": "shell",
                    "question": f"What cross-process producer-observer behavior was observed in swarm round {c['round']}?",
                    "answer": json.dumps(c["items"], ensure_ascii=False),
                })
        return qa

    def export_datasets(
        self,
        sft_path="/tmp/spes_sft_dataset.jsonl",
        dpo_path="/tmp/spes_dpo_dataset.jsonl",
        qa_path="/tmp/spes_qa_dataset.jsonl",
    ):
        with self.lock:
            qa_records = self._build_qa_records_locked()
            with open(sft_path, "w", encoding="utf-8") as fs:
                for row in self.sft_records:
                    fs.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(dpo_path, "w", encoding="utf-8") as fd:
                for row in self.dpo_records:
                    fd.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(qa_path, "w", encoding="utf-8") as fq:
                for row in qa_records:
                    fq.write(json.dumps(row, ensure_ascii=False) + "\n")
            return {
                "sft_path": sft_path,
                "sft_count": len(self.sft_records),
                "dpo_path": dpo_path,
                "dpo_count": len(self.dpo_records),
                "qa_path": qa_path,
                "qa_count": len(qa_records),
                "sft_sample": self.sft_records[-1] if self.sft_records else None,
                "dpo_sample": self.dpo_records[-1] if self.dpo_records else None,
                "qa_sample": qa_records[-1] if qa_records else None,
            }

    def snapshot(self):
        with self.lock:
            return {
                "step": self.step_count,
                "round": self.round_count,
                "target_mode": self.target_mode,
                "brain": self.brain.name,
                "entropy_kind": self.entropy_kind,
                "entropy_hex": self.entropy_hex,
                "boredom_streak": self.boredom_streak,
                "curiosity_triggers": self.curiosity_triggers,
                "s12_synergy_count": self.s12_synergy_count,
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
    parser.add_argument("--brain", choices=("rule", "llm"), default="rule", help="S26 BrainAdapter backend")
    parser.add_argument("--spes-entropy", action="store_true", help="S29 Seed/perturb RNG from SPES VM entropy")
    parser.add_argument("--trace", default="/tmp/spes_probe_trace.jsonl", help="Trace JSONL output path")
    parser.add_argument("--swarm", action="store_true", help="Run Dual-Agent dialogue + concurrent chords")
    parser.add_argument("--export", action="store_true", help="Export SFT, DPO, and Self-QA JSONL datasets")
    parser.add_argument("--web", action="store_true", help="Run interactive web UI")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    brain = LocalLLMBrainAdapter() if args.brain == "llm" else RuleEvolutionBrain()
    engine = SpesProbeEngine(
        target=args.target,
        seed=args.seed,
        trace_path=args.trace,
        brain=brain,
        spes_entropy=args.spes_entropy,
    )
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
        print(f"Brain={snap['brain']} | Entropy={snap['entropy_kind']}({snap['entropy_hex'] or 'seed'})")
        print(f"Curiosity triggers={snap['curiosity_triggers']} | S12 cross-process synergies={snap['s12_synergy_count']}")
        macros = getattr(brain, "macros", {})
        if macros:
            print(f"S5 Macros compressed ({len(macros)}): {macros}")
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
            print(f"Exported QA:  {exp['qa_count']} -> {exp['qa_path']}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
