#!/usr/bin/env python3
"""
SPES-32 Chiptune Music Player — Dedicated macOS Desktop Window.
Zero external dependencies (stdlib tkinter + wave + afplay).

Features:
  - Play / Pause / Stop / Loop / Seek / Volume
  - Real-time PCM Waveform Oscilloscope synced to playback
  - Live 4-Channel SPES-32 Note & Drum Tracker display
  - One-click Recompile & Render (music.spes -> music.bin -> music.wav)
"""

import array
import os
import re
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog
import wave

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPES = os.path.join(BASE_DIR, "music.spes")
DEFAULT_BIN = os.path.join(BASE_DIR, "music.bin")
DEFAULT_WAV = os.path.join(BASE_DIR, "music.wav")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Theme palette
BG = "#0b1020"
PANEL = "#131b31"
PANEL_ALT = "#192340"
BORDER = "#263459"
TEXT = "#e6edf7"
MUTED = "#8b9bb4"
CYAN = "#38bdf8"
GREEN = "#34d399"
AMBER = "#fbbf24"
PINK = "#f472b6"
PURPLE = "#a78bfa"
RED = "#f87171"


def note_idx_to_name(idx: int) -> str:
    if idx == 0:
        return "---"
    if idx == 0xFF:
        return "..."
    if 1 <= idx <= 49:
        midi = 35 + idx
        return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"
    return f"#{idx:02X}"


def drum_mask_to_str(mask: int) -> str:
    parts = []
    if mask & 0x01:
        parts.append("KICK")
    if mask & 0x02:
        parts.append("SNARE")
    if mask & 0x08:
        parts.append("OPEN-HH")
    elif mask & 0x04:
        parts.append("HI-HAT")
    if mask & 0x10:
        parts.append("FADE")
    return " + ".join(parts) if parts else "---"


def parse_spes_score(spes_path: str):
    """Parse song_order and pattern .word steps from a .spes file for live tracker display."""
    if not os.path.exists(spes_path):
        return []
    with open(spes_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    patterns = {}
    order = []
    cur_label = None
    in_order = False

    for raw in lines:
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.endswith(":"):
            lbl = line[:-1].strip()
            in_order = (lbl == "song_order")
            cur_label = lbl if lbl.startswith("pat_") else None
            if cur_label:
                patterns[cur_label] = []
            continue
        if in_order and line.startswith(".word"):
            tok = line.split()[1].strip()
            if tok != "0":
                order.append(tok)
        elif cur_label and line.startswith(".word"):
            tok = line.split()[1].strip()
            try:
                val = int(tok, 0) & 0xFFFFFFFF
                if val != 0xFFFFFFFF:
                    patterns[cur_label].append(val)
            except ValueError:
                pass

    section_titles = {
        "pat_a_intro": "Section A — Intro Groove",
        "pat_b": "Section B — Soaring Bridge",
        "pat_a_full": "Section A — Full Arcade Drive",
        "pat_end": "Finale — A Minor Cadence",
    }

    steps = []
    last_l, last_h, last_b = "---", "---", "---"
    for pat_name in order:
        sec_title = section_titles.get(pat_name, pat_name)
        for i, word in enumerate(patterns.get(pat_name, [])):
            ll = word & 0xFF
            hh = (word >> 8) & 0xFF
            bb = (word >> 16) & 0xFF
            dd = (word >> 24) & 0xFF

            l_txt = last_l if ll == 0xFF else note_idx_to_name(ll)
            h_txt = last_h if hh == 0xFF else note_idx_to_name(hh)
            b_txt = last_b if bb == 0xFF else note_idx_to_name(bb)
            last_l, last_h, last_b = l_txt, h_txt, b_txt

            steps.append({
                "section": sec_title,
                "bar": (i // 8) + 1,
                "lead": l_txt,
                "lead_trig": ll not in (0, 0xFF),
                "harm": h_txt,
                "harm_trig": hh not in (0, 0xFF),
                "bass": b_txt,
                "bass_trig": bb not in (0, 0xFF),
                "drum": drum_mask_to_str(dd),
                "drum_mask": dd,
            })
    return steps


class FlatButton(tk.Label):
    """Dark-mode friendly clickable button that renders cleanly on macOS Aqua."""

    def __init__(self, master, text, command, bg=PANEL_ALT, fg=TEXT, hover=BORDER,
                 font=("Menlo", 12, "bold"), padx=14, pady=8, **kwargs):
        super().__init__(master, text=text, bg=bg, fg=fg, font=font,
                         padx=padx, pady=pady, cursor="pointinghand", **kwargs)
        self._bg = bg
        self._hover = hover
        self._cmd = command
        self._enabled = True
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _on_enter(self, _e):
        if self._enabled:
            self.configure(bg=self._hover)

    def _on_leave(self, _e):
        self.configure(bg=self._bg)

    def _on_click(self, _e):
        if self._enabled and self._cmd:
            self._cmd()

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self.configure(cursor="pointinghand" if enabled else "arrow",
                       fg=TEXT if enabled else MUTED)


class SpesMusicPlayer:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SPES-32 Chiptune Player")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        # Paths
        self.spes_path = DEFAULT_SPES
        self.bin_path = DEFAULT_BIN
        self.wav_path = DEFAULT_WAV

        # Audio data
        self.samples = array.array("h")
        self.sample_rate = 22050
        self.duration = 0.0
        self.steps = []

        # Playback state
        self.proc = None
        self.tmp_wav = None
        self.is_playing = False
        self.loop_enabled = tk.BooleanVar(value=True)
        self.volume = 0.85
        self.play_offset = 0.0        # seconds where current afplay started
        self.play_wall_start = 0.0    # time.monotonic() when afplay started
        self.current_pos = 0.0        # seconds
        self.seeking = False
        self.compiling = False

        self._build_ui()
        self._center_window(700, 540)

        # Keyboard shortcuts
        self.root.bind("<space>", lambda _e: self.toggle_play())
        self.root.bind("<Escape>", lambda _e: self.stop())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Load existing WAV or compile automatically if missing
        if os.path.exists(self.wav_path):
            self.load_audio_and_score()
        else:
            self.recompile_async()

        self._tick_ui()

    def _center_window(self, w: int, h: int):
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 3)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _build_ui(self):
        pad = 16

        # Header
        hdr = tk.Frame(self.root, bg=BG)
        hdr.pack(fill="x", padx=pad, pady=(14, 8))

        left_hdr = tk.Frame(hdr, bg=BG)
        left_hdr.pack(side="left")
        tk.Label(left_hdr, text="SPES-32 CHIPTUNE PLAYER", bg=BG, fg=CYAN,
                 font=("Menlo", 15, "bold")).pack(anchor="w")
        self.lbl_track = tk.Label(left_hdr, text="music.spes  •  Korobeiniki (4-Ch Assembly Synth)",
                                  bg=BG, fg=MUTED, font=("Menlo", 10))
        self.lbl_track.pack(anchor="w", pady=(2, 0))

        self.lbl_badge = tk.Label(hdr, text="22050 Hz • 16-bit PCM", bg=PANEL, fg=GREEN,
                                  font=("Menlo", 10, "bold"), padx=10, pady=5)
        self.lbl_badge.pack(side="right", anchor="n")

        # Oscilloscope Canvas
        scope_frame = tk.Frame(self.root, bg=BORDER, padx=1, pady=1)
        scope_frame.pack(fill="x", padx=pad, pady=(4, 10))
        self.canvas = tk.Canvas(scope_frame, width=666, height=160, bg="#070b16",
                                highlightthickness=0)
        self.canvas.pack()

        # Section & Bar Indicator
        sec_row = tk.Frame(self.root, bg=BG)
        sec_row.pack(fill="x", padx=pad, pady=(0, 8))
        self.lbl_section = tk.Label(sec_row, text="READY — 按播放鍵或空白鍵開始",
                                    bg=BG, fg=AMBER, font=("Menlo", 11, "bold"))
        self.lbl_section.pack(side="left")
        self.lbl_bar = tk.Label(sec_row, text="BAR --", bg=BG, fg=MUTED,
                                font=("Menlo", 10, "bold"))
        self.lbl_bar.pack(side="right")

        # 4-Channel Live Tracker Cards
        ch_row = tk.Frame(self.root, bg=BG)
        ch_row.pack(fill="x", padx=pad, pady=(0, 12))

        self.ch_cards = {}
        ch_specs = [
            ("lead", "CH1 LEAD", "25% Pulse", CYAN),
            ("harm", "CH2 HARM", "12.5% Pulse", PURPLE),
            ("bass", "CH3 BASS", "Triangle", GREEN),
            ("drum", "CH4 DRUM", "Kick/LFSR", PINK),
        ]
        for i, (key, title, desc, color) in enumerate(ch_specs):
            card = tk.Frame(ch_row, bg=PANEL, highlightbackground=BORDER,
                            highlightthickness=1, padx=10, pady=8)
            card.pack(side="left", fill="both", expand=True,
                      padx=(0 if i == 0 else 6, 0))
            tk.Label(card, text=title, bg=PANEL, fg=color,
                     font=("Menlo", 9, "bold")).pack(anchor="w")
            val_lbl = tk.Label(card, text="---", bg=PANEL, fg=TEXT,
                               font=("Menlo", 14, "bold"))
            val_lbl.pack(anchor="w", pady=(3, 2))
            tk.Label(card, text=desc, bg=PANEL, fg=MUTED,
                     font=("Menlo", 9)).pack(anchor="w")
            bar_bg = tk.Frame(card, bg="#0b1020", height=5)
            bar_bg.pack(fill="x", pady=(6, 0))
            bar_fg = tk.Frame(bar_bg, bg=color, height=5, width=0)
            bar_fg.place(x=0, y=0, relheight=1.0, relwidth=0.0)
            self.ch_cards[key] = (val_lbl, bar_fg, color)

        # Seek Bar + Timestamps
        seek_frame = tk.Frame(self.root, bg=BG)
        seek_frame.pack(fill="x", padx=pad, pady=(2, 8))

        self.lbl_time_cur = tk.Label(seek_frame, text="00:00", bg=BG, fg=TEXT,
                                     font=("Menlo", 10))
        self.lbl_time_cur.pack(side="left")

        self.seek_canvas = tk.Canvas(seek_frame, height=18, bg=BG,
                                     highlightthickness=0, cursor="pointinghand")
        self.seek_canvas.pack(side="left", fill="x", expand=True, padx=10)
        self.seek_canvas.bind("<Button-1>", self._on_seek_click)
        self.seek_canvas.bind("<B1-Motion>", self._on_seek_drag)
        self.seek_canvas.bind("<ButtonRelease-1>", self._on_seek_release)

        self.lbl_time_tot = tk.Label(seek_frame, text="00:00", bg=BG, fg=MUTED,
                                     font=("Menlo", 10))
        self.lbl_time_tot.pack(side="right")

        # Main Transport Controls
        ctrl = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER,
                        highlightthickness=1, padx=14, pady=12)
        ctrl.pack(fill="x", padx=pad, pady=(2, 10))

        self.btn_play = FlatButton(ctrl, text="▶  播放", command=self.toggle_play,
                                   bg="#0ea5e9", fg="#07101f", hover="#38bdf8",
                                   font=("Menlo", 12, "bold"), padx=18, pady=8)
        self.btn_play.pack(side="left")

        self.btn_stop = FlatButton(ctrl, text="⏹  停止", command=self.stop,
                                   bg=PANEL_ALT, fg=TEXT, hover=BORDER,
                                   font=("Menlo", 11, "bold"), padx=12, pady=8)
        self.btn_stop.pack(side="left", padx=(8, 0))

        self.btn_loop = FlatButton(ctrl, text="🔁 循環：開", command=self.toggle_loop,
                                   bg="#16352e", fg=GREEN, hover="#1e4a3f",
                                   font=("Menlo", 11, "bold"), padx=12, pady=8)
        self.btn_loop.pack(side="left", padx=(8, 0))

        # Volume control on right
        vol_box = tk.Frame(ctrl, bg=PANEL)
        vol_box.pack(side="right")
        self.lbl_vol = tk.Label(vol_box, text="🔊 85%", bg=PANEL, fg=TEXT,
                                font=("Menlo", 10), width=8, anchor="e")
        self.lbl_vol.pack(side="left", padx=(0, 6))
        self.vol_scale = tk.Scale(vol_box, from_=0, to=100, orient="horizontal",
                                  showvalue=False, length=120, bg=PANEL,
                                  fg=CYAN, troughcolor="#0b1020",
                                  highlightthickness=0, bd=0,
                                  command=self._on_volume_change)
        self.vol_scale.set(int(self.volume * 100))
        self.vol_scale.pack(side="left")

        # Bottom Action Bar (No Terminal Needed!)
        foot = tk.Frame(self.root, bg=BG)
        foot.pack(fill="x", padx=pad, pady=(2, 10))

        self.btn_compile = FlatButton(foot, text="⚡ 重新組譯並渲染 (.spes → .wav)",
                                      command=self.recompile_async,
                                      bg=PANEL_ALT, fg=AMBER, hover=BORDER,
                                      font=("Menlo", 10, "bold"), padx=12, pady=6)
        self.btn_compile.pack(side="left")

        self.btn_open = FlatButton(foot, text="📂 開啟其他 .spes",
                                   command=self.choose_spes_file,
                                   bg=PANEL_ALT, fg=TEXT, hover=BORDER,
                                   font=("Menlo", 10), padx=10, pady=6)
        self.btn_open.pack(side="left", padx=(8, 0))

        self.lbl_status = tk.Label(foot, text="就緒", bg=BG, fg=MUTED,
                                   font=("Menlo", 10))
        self.lbl_status.pack(side="right")

    # ------------------------------------------------------------------
    # Audio Loading & Compilation
    # ------------------------------------------------------------------
    def load_audio_and_score(self):
        self.steps = parse_spes_score(self.spes_path)
        if not os.path.exists(self.wav_path):
            self.lbl_status.configure(text="找不到 WAV，請按重新組譯", fg=RED)
            return

        try:
            with wave.open(self.wav_path, "rb") as wf:
                self.sample_rate = wf.getframerate()
                nframes = wf.getnframes()
                raw = wf.readframes(nframes)
            arr = array.array("h")
            arr.frombytes(raw)
            self.samples = arr
            self.duration = nframes / float(self.sample_rate)
            self.lbl_time_tot.configure(text=self._fmt_time(self.duration))
            self.lbl_badge.configure(text=f"{self.sample_rate} Hz • 16-bit PCM")
            base_name = os.path.basename(self.spes_path)
            self.lbl_track.configure(
                text=f"{base_name}  •  {len(self.steps)} steps ({self.duration:.1f}s)"
            )
            self.lbl_status.configure(text="已載入 WAV", fg=GREEN)
            self._draw_scope(0.0)
            self._draw_seek_bar()
        except Exception as exc:
            self.lbl_status.configure(text=f"載入失敗: {exc}", fg=RED)

    def choose_spes_file(self):
        path = filedialog.askopenfilename(
            initialdir=BASE_DIR,
            title="選擇 SPES-32 音樂組合語言檔案",
            filetypes=[("SPES-32 Assembly", "*.spes"), ("All Files", "*.*")],
        )
        if not path:
            return
        self.stop()
        self.spes_path = path
        stem = os.path.splitext(os.path.basename(path))[0]
        self.bin_path = os.path.join(BASE_DIR, f"{stem}.bin")
        self.wav_path = os.path.join(BASE_DIR, f"{stem}.wav")
        self.recompile_async()

    def recompile_async(self):
        if self.compiling:
            return
        self.stop()
        self.compiling = True
        self.btn_compile.set_enabled(False)
        self.btn_play.set_enabled(False)
        self.lbl_status.configure(text="組譯 & 渲染中...", fg=AMBER)

        def worker():
            t0 = time.monotonic()
            try:
                asm_py = os.path.join(BASE_DIR, "asm.py")
                vm_bin = os.path.join(BASE_DIR, "vm")
                if not os.path.exists(vm_bin):
                    subprocess.run(["make", "vm"], cwd=BASE_DIR, check=True,
                                   capture_output=True, text=True)

                r1 = subprocess.run(["python3", asm_py, self.spes_path, self.bin_path],
                                    cwd=BASE_DIR, capture_output=True, text=True)
                if r1.returncode != 0:
                    raise RuntimeError(r1.stderr.strip() or r1.stdout.strip())

                with open(self.wav_path, "wb") as out_f:
                    r2 = subprocess.run([vm_bin, self.bin_path],
                                        cwd=BASE_DIR, stdout=out_f,
                                        stderr=subprocess.PIPE)
                if r2.returncode != 0:
                    raise RuntimeError(r2.stderr.decode("utf-8", errors="ignore").strip())

                dt = time.monotonic() - t0
                self.root.after(0, lambda: self._on_compile_done(True, f"完成 ({dt:.2f}s)"))
            except Exception as exc:
                msg = str(exc).splitlines()[-1] if str(exc) else "未知錯誤"
                self.root.after(0, lambda: self._on_compile_done(False, msg[:48]))

        threading.Thread(target=worker, daemon=True).start()

    def _on_compile_done(self, ok: bool, msg: str):
        self.compiling = False
        self.btn_compile.set_enabled(True)
        self.btn_play.set_enabled(True)
        if ok:
            self.load_audio_and_score()
            self.lbl_status.configure(text=msg, fg=GREEN)
        else:
            self.lbl_status.configure(text=f"失敗: {msg}", fg=RED)

    # ------------------------------------------------------------------
    # Playback Control (macOS native afplay + instant PCM slice seeking)
    # ------------------------------------------------------------------
    def _kill_proc(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=0.3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.tmp_wav and os.path.exists(self.tmp_wav):
            try:
                os.remove(self.tmp_wav)
            except OSError:
                pass
            self.tmp_wav = None

    def _start_at(self, offset_sec: float):
        self._kill_proc()
        if not self.samples or self.duration <= 0:
            return

        offset_sec = max(0.0, min(offset_sec, max(0.0, self.duration - 0.05)))
        start_frame = int(offset_sec * self.sample_rate)

        if start_frame == 0 and os.path.exists(self.wav_path):
            play_target = self.wav_path
        else:
            fd, tmp_path = tempfile.mkstemp(prefix="spes_play_", suffix=".wav")
            os.close(fd)
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(self.samples[start_frame:].tobytes())
            self.tmp_wav = tmp_path
            play_target = tmp_path

        self.proc = subprocess.Popen(
            ["afplay", "-v", f"{self.volume:.2f}", play_target],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.play_offset = offset_sec
        self.play_wall_start = time.monotonic()
        self.current_pos = offset_sec
        self.is_playing = True
        self.btn_play.configure(text="⏸  暫停", bg=AMBER, fg="#07101f")
        self.lbl_status.configure(text="播放中", fg=CYAN)

    def toggle_play(self):
        if self.compiling or not self.samples:
            return
        if self.is_playing:
            self.current_pos = self._get_live_pos()
            self._kill_proc()
            self.is_playing = False
            self.btn_play.configure(text="▶  繼續", bg="#0ea5e9", fg="#07101f")
            self.lbl_status.configure(text="已暫停", fg=AMBER)
        else:
            pos = 0.0 if self.current_pos >= self.duration - 0.08 else self.current_pos
            self._start_at(pos)

    def stop(self):
        self._kill_proc()
        self.is_playing = False
        self.current_pos = 0.0
        self.play_offset = 0.0
        self.btn_play.configure(text="▶  播放", bg="#0ea5e9", fg="#07101f")
        self.lbl_status.configure(text="已停止", fg=MUTED)
        self.lbl_section.configure(text="READY — 按播放鍵或空白鍵開始")
        self.lbl_bar.configure(text="BAR --")
        for _k, (lbl, bar_fg, _c) in self.ch_cards.items():
            lbl.configure(text="---")
            bar_fg.place(relwidth=0.0)
        self._draw_scope(0.0)
        self._draw_seek_bar()

    def toggle_loop(self):
        val = not self.loop_enabled.get()
        self.loop_enabled.set(val)
        if val:
            self.btn_loop.configure(text="🔁 循環：開", bg="#16352e", fg=GREEN)
        else:
            self.btn_loop.configure(text="🔁 循環：關", bg=PANEL_ALT, fg=MUTED)

    def _on_volume_change(self, val):
        v = int(float(val))
        self.volume = v / 100.0
        self.lbl_vol.configure(text=f"🔊 {v}%")
        if self.is_playing:
            # Seamlessly apply new volume at current playback position
            pos = self._get_live_pos()
            self._start_at(pos)

    def _get_live_pos(self) -> float:
        if not self.is_playing:
            return self.current_pos
        return min(self.duration, self.play_offset + (time.monotonic() - self.play_wall_start))

    # ------------------------------------------------------------------
    # Seek Bar Interaction
    # ------------------------------------------------------------------
    def _seek_x_to_sec(self, x: int) -> float:
        w = max(1, self.seek_canvas.winfo_width())
        ratio = max(0.0, min(1.0, x / float(w)))
        return ratio * self.duration

    def _on_seek_click(self, event):
        if self.duration <= 0:
            return
        self.seeking = True
        self.current_pos = self._seek_x_to_sec(event.x)
        self._draw_seek_bar()

    def _on_seek_drag(self, event):
        if self.duration <= 0:
            return
        self.current_pos = self._seek_x_to_sec(event.x)
        self._draw_seek_bar()

    def _on_seek_release(self, event):
        if self.duration <= 0:
            return
        self.seeking = False
        target = self._seek_x_to_sec(event.x)
        self.current_pos = target
        if self.is_playing:
            self._start_at(target)
        else:
            self._draw_scope(target)
            self._update_tracker(target)

    # ------------------------------------------------------------------
    # Rendering Loop (~30 FPS)
    # ------------------------------------------------------------------
    def _fmt_time(self, sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _draw_seek_bar(self):
        c = self.seek_canvas
        c.delete("all")
        w = max(10, c.winfo_width())
        h = max(10, c.winfo_height())
        cy = h // 2
        ratio = (self.current_pos / self.duration) if self.duration > 0 else 0.0
        px = int(ratio * (w - 12)) + 6

        c.create_line(6, cy, w - 6, cy, fill=BORDER, width=4, capstyle="round")
        c.create_line(6, cy, px, cy, fill=CYAN, width=4, capstyle="round")
        c.create_oval(px - 6, cy - 6, px + 6, cy + 6, fill=TEXT, outline=CYAN, width=2)
        self.lbl_time_cur.configure(text=self._fmt_time(self.current_pos))

    def _draw_scope(self, pos_sec: float):
        c = self.canvas
        c.delete("all")
        w, h = 666, 160
        cy = h // 2

        # Subtle oscilloscope grid
        for gy in (40, 80, 120):
            c.create_line(0, gy, w, gy, fill="#111a30", width=1)
        for gx in range(0, w, 66):
            c.create_line(gx, 0, gx, h, fill="#111a30", width=1)

        if not self.samples:
            c.create_text(w // 2, cy, text="NO WAVEFORM LOADED", fill=MUTED,
                          font=("Menlo", 11))
            return

        # Window of 735 samples (~33 ms at 22050 Hz)
        win = 735
        start = int(pos_sec * self.sample_rate)
        n = len(self.samples)
        if start + win >= n:
            start = max(0, n - win)

        pts = []
        step = win / float(w)
        scale = (h * 0.44) / 32768.0
        for x in range(0, w, 2):
            idx = start + int(x * step)
            val = self.samples[idx] if idx < n else 0
            y = cy - val * scale
            pts.extend((x, y))

        if len(pts) >= 4:
            # Glow under-stroke + crisp main trace
            c.create_line(*pts, fill="#124e73", width=4, smooth=False)
            c.create_line(*pts, fill=CYAN, width=2, smooth=False)

    def _update_tracker(self, pos_sec: float):
        if not self.steps:
            return
        step_dur = 4410.0 / float(self.sample_rate)  # 0.2s per 8th note
        idx = int(pos_sec / step_dur)
        if idx < 0 or idx >= len(self.steps):
            return
        st = self.steps[idx]
        phase = (pos_sec % step_dur) / step_dur  # 0.0 .. 1.0 inside step
        decay = max(0.18, 1.0 - phase * 0.75)

        self.lbl_section.configure(text=st["section"])
        self.lbl_bar.configure(text=f"BAR {st['bar']:02d}  •  STEP {idx + 1:03d}/{len(self.steps)}")

        def set_card(key, text, active, level):
            lbl, bar_fg, _color = self.ch_cards[key]
            lbl.configure(text=text)
            bar_fg.place(relwidth=level if active else 0.0)

        set_card("lead", st["lead"], st["lead"] != "---", decay if st["lead_trig"] else 0.45)
        set_card("harm", st["harm"], st["harm"] != "---", decay * 0.85 if st["harm_trig"] else 0.35)
        set_card("bass", st["bass"], st["bass"] != "---", decay * 0.9 if st["bass_trig"] else 0.4)
        drum_lvl = max(0.0, 1.0 - phase * 1.8) if st["drum_mask"] else 0.0
        set_card("drum", st["drum"], st["drum_mask"] != 0, drum_lvl)

    def _tick_ui(self):
        if self.is_playing and not self.seeking:
            if self.proc is not None and self.proc.poll() is not None:
                # Playback reached end
                if self.loop_enabled.get():
                    self._start_at(0.0)
                else:
                    self.stop()
            else:
                self.current_pos = self._get_live_pos()
                self._draw_scope(self.current_pos)
                self._update_tracker(self.current_pos)
                self._draw_seek_bar()

        self.root.after(33, self._tick_ui)

    def on_close(self):
        self._kill_proc()
        self.root.destroy()


def main():
    root = tk.Tk()
    SpesMusicPlayer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
