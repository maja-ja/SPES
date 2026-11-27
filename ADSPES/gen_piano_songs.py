#!/usr/bin/env python3
"""Generate pure SPES-32 assembly piano pieces with a built-in wavetable + reverb piano synth."""

import math
import os

SR = 22050
NOTE_NAMES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]

# Build note name -> index map (1 = C2 .. 49 = C6)
NOTE_TO_IDX = {"--": 0, "..": 0xFF}
IDX_TO_NAME = {0: "--", 0xFF: ".."}
for idx in range(1, 50):
    midi = 35 + idx
    name = f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"
    NOTE_TO_IDX[name] = idx
    IDX_TO_NAME[idx] = name
    # Also support flat aliases
    flats = {"Cs": "Db", "Ds": "Eb", "Fs": "Gb", "Gs": "Ab", "As": "Bb"}
    pc = NOTE_NAMES[midi % 12]
    if pc in flats:
        NOTE_TO_IDX[f"{flats[pc]}{(midi // 12) - 1}"] = idx


def n(tok: str) -> int:
    if isinstance(tok, int):
        return tok
    if tok not in NOTE_TO_IDX:
        raise ValueError(f"Unknown note: {tok}")
    return NOTE_TO_IDX[tok]


def build_wavetable(harmonics, size=128):
    raw = []
    for i in range(size):
        theta = 2.0 * math.pi * i / size
        val = sum(amp * math.sin(k * theta) for k, amp in harmonics)
        raw.append(val)
    peak = max(abs(x) for x in raw) or 1.0
    return [int(round(127.0 * x / peak)) for x in raw]


def build_freq_table():
    tbl = [0]
    for idx in range(1, 50):
        midi = 35 + idx
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        inc = int(round(freq * (2**32) / SR))
        tbl.append(inc)
    return tbl


def format_u32_table(label: str, values, per_line=8):
    lines = [f"{label}:"]
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        hexes = ", ".join(f"0x{(v & 0xFFFFFFFF):08X}" for v in chunk)
        # asm.py expects one .word per line
        for v in chunk:
            lines.append(f"    .word 0x{(v & 0xFFFFFFFF):08X}")
    return "\n".join(lines)


def build_piano_engine_header(title: str, subtitle: str, bpm: int) -> str:
    sps = max(1100, round((SR * 30) / bpm))
    bps = sps * 2
    # Warm acoustic grand piano harmonics (melody/mid) and deep bass piano harmonics
    piano_wt = build_wavetable([(1, 1.0), (2, 0.42), (3, 0.18), (4, 0.08), (5, 0.03)], 128)
    bass_wt = build_wavetable([(1, 1.0), (2, 0.30), (3, 0.10), (4, 0.03)], 128)
    freqs = build_freq_table()

    freq_lines = ["freq_table:", "    .word 0                     ; 0: Rest"]
    for idx in range(1, 50):
        freq_lines.append(f"    .word 0x{freqs[idx]:08X}            ; {idx:2d}: {IDX_TO_NAME[idx]}")

    header = f"""; ============================================================================
; @title: {title}
; @subtitle: {subtitle}
; @instrument: piano
; ============================================================================
; 3-Voice Acoustic Piano Synthesizer + Hall Reverb in Pure SPES-32 Assembly
; Runs on UNCHANGED vm.c and assembles with asm.py!
;
; Architecture:
;   - 22050 Hz, 16-bit Signed PCM, Mono RIFF/WAVE emitted to MMIO_UART_TX
;   - 128-entry Additive Piano Wavetable (Ch1 RH Melody, Ch2 Mid Arpeggio)
;   - 128-entry Warm Grand Bass Wavetable (Ch3 LH Bass)
;   - Exponential piano string decay + click-free damper release
;   - 4096-sample (~186 ms) circular Hall Reverb feedback delay line @ 0x7000
; ============================================================================

.org 0x0000
    .word 0x0000                ; IVT_SYSCALL
    .word 0x0000                ; IVT_TIMER
    .word 0x0000                ; IVT_FAULT

.org 0x1000
_start:
    LDI SP, 0xEFFC              ; Initialize stack pointer
    LDI R13, 0xF000             ; R13 = MMIO_UART_TX (preserved globally)
    LDI R14, 0x6000             ; R14 = STATE_BASE   (preserved globally)

    ; Zero-initialize synth state block [0x6000 .. 0x6040]
    LDI R0, 0
    LDI R1, 0
init_state_loop:
    ADD R2, R14, R1
    ST [R2], R0
    ADDI R1, R1, 4
    CMPI R1, 64
    JLT init_state_loop

    ; Zero-initialize 4096-word circular reverb buffer [0x7000 .. 0xAFFC]
    LDI R1, 0x7000
    LDI R3, 0xB000
init_reverb_loop:
    ST [R1], R0
    ADDI R1, R1, 4
    CMP R1, R3
    JLT init_reverb_loop

    ; Pass 1: Count total steps across song_order
    CALL count_total_steps      ; Returns R0 = total_steps

    ; Emit 44-byte RIFF/WAVE header directly to UART TX
    CALL emit_wav_header

    ; Pass 2: Play all patterns in song_order
    LDI R9, song_order
order_loop:
    LD R10, [R9]
    CMPI R10, 0
    JEQ song_done

pat_loop:
    LD R0, [R10]
    CMPI R0, -1
    JEQ pat_done

    CALL trigger_step
    CALL render_step

    ADDI R10, R10, 4
    JMP pat_loop

pat_done:
    ADDI R9, R9, 4
    JMP order_loop

song_done:
    LDI R4, 0xF010              ; MMIO_SYS_HALT
    LDI R5, 1
    ST [R4], R5
    HLT

; ============================================================================
; count_total_steps -> R0 = total steps in song_order
; ============================================================================
count_total_steps:
    LDI R0, 0
    LDI R4, song_order
cnt_order_loop:
    LD R5, [R4]
    CMPI R5, 0
    JEQ cnt_done
cnt_pat_loop:
    LD R6, [R5]
    CMPI R6, -1
    JEQ cnt_pat_done
    ADDI R0, R0, 1
    ADDI R5, R5, 4
    JMP cnt_pat_loop
cnt_pat_done:
    ADDI R4, R4, 4
    JMP cnt_order_loop
cnt_done:
    RET

; ============================================================================
; emit_u16 / emit_u32 -> UART TX
; ============================================================================
emit_u16:
    STB [R13], R0
    LDI R1, 8
    SHR R2, R0, R1
    STB [R13], R2
    RET

emit_u32:
    STB [R13], R0
    LDI R1, 8
    SHR R2, R0, R1
    STB [R13], R2
    LDI R1, 16
    SHR R2, R0, R1
    STB [R13], R2
    LDI R1, 24
    SHR R2, R0, R1
    STB [R13], R2
    RET

; ============================================================================
; emit_wav_header (R0 = total_steps)
; ============================================================================
emit_wav_header:
    PUSH R9
    PUSH R10

    LDI R1, {bps}                ; {sps} samples * 2 bytes
    MUL R9, R0, R1
    ADDI R10, R9, 36

    LDI R3, c_riff
    LD R0, [R3]
    CALL emit_u32

    MOV R0, R10
    CALL emit_u32

    LDI R3, c_wave
    LD R0, [R3]
    CALL emit_u32

    LDI R3, c_fmt
    LD R0, [R3]
    CALL emit_u32

    LDI R0, 16
    CALL emit_u32

    LDI R0, 1
    CALL emit_u16

    LDI R0, 1
    CALL emit_u16

    LDI R0, 22050
    CALL emit_u32

    LDI R0, 44100
    CALL emit_u32

    LDI R0, 2
    CALL emit_u16

    LDI R0, 16
    CALL emit_u16

    LDI R3, c_data
    LD R0, [R3]
    CALL emit_u32

    MOV R0, R9
    CALL emit_u32

    POP R10
    POP R9
    RET

; ============================================================================
; trigger_step (R0 = packed step word 0xDD_BB_HH_LL)
; ============================================================================
trigger_step:
    LDI R1, 0xFF
    AND R2, R0, R1              ; R2 = Ch1 RH Melody
    LDI R3, 8
    SHR R4, R0, R3
    AND R4, R4, R1              ; R4 = Ch2 Mid Arpeggio
    LDI R3, 16
    SHR R5, R0, R3
    AND R5, R5, R1              ; R5 = Ch3 LH Bass
    LDI R3, 24
    SHR R6, R0, R3              ; R6 = Flags (0x10 = fade)

    ; --- Ch1: Right Hand Melody ---
    CMPI R2, 0xFF
    JEQ trig_ch1_done
    CMPI R2, 0
    JEQ trig_ch1_damp
    LDI R1, 2
    SHL R3, R2, R1
    LDI R7, freq_table
    ADD R7, R7, R3
    LD R8, [R7]
    ST [R14 + 4], R8            ; ch1_inc
    LDI R8, 11800
    ST [R14 + 8], R8            ; ch1_env
    LDI R8, 0
    ST [R14 + 12], R8           ; ch1_damp = 0
    JMP trig_ch1_done
trig_ch1_damp:
    LDI R8, 1
    ST [R14 + 12], R8           ; smooth damper release
trig_ch1_done:

    ; --- Ch2: Middle Arpeggio / Harmony ---
    CMPI R4, 0xFF
    JEQ trig_ch2_done
    CMPI R4, 0
    JEQ trig_ch2_damp
    LDI R1, 2
    SHL R3, R4, R1
    LDI R7, freq_table
    ADD R7, R7, R3
    LD R8, [R7]
    ST [R14 + 20], R8           ; ch2_inc
    LDI R8, 7400
    ST [R14 + 24], R8           ; ch2_env
    LDI R8, 0
    ST [R14 + 28], R8           ; ch2_damp = 0
    JMP trig_ch2_done
trig_ch2_damp:
    LDI R8, 1
    ST [R14 + 28], R8
trig_ch2_done:

    ; --- Ch3: Left Hand Bass ---
    CMPI R5, 0xFF
    JEQ trig_ch3_done
    CMPI R5, 0
    JEQ trig_ch3_damp
    LDI R1, 2
    SHL R3, R5, R1
    LDI R7, freq_table
    ADD R7, R7, R3
    LD R8, [R7]
    ST [R14 + 36], R8           ; ch3_inc
    LDI R8, 9600
    ST [R14 + 40], R8           ; ch3_env
    LDI R8, 0
    ST [R14 + 44], R8           ; ch3_damp = 0
    JMP trig_ch3_done
trig_ch3_damp:
    LDI R8, 1
    ST [R14 + 44], R8
trig_ch3_done:

    ; --- Fade-out Flag (bit 4 = 0x10) ---
    LDI R1, 0x10
    AND R7, R6, R1
    CMPI R7, 0
    JEQ trig_fade_off
    LDI R8, 1
    ST [R14 + 52], R8
    RET
trig_fade_off:
    LDI R8, 0
    ST [R14 + 52], R8
    RET

; ============================================================================
; render_step - Synthesize piano voices + hall reverb and emit PCM to UART TX
; ============================================================================
render_step:
    LDI R11, 0

sample_loop:
    LDI R0, 0                   ; Signed 32-bit mix accumulator

    ; === Voice 1: Right Hand Melody (Piano Wavetable) ===
    LD R2, [R14 + 8]
    CMPI R2, 0
    JEQ s_ch1_done
    LD R1, [R14 + 0]
    LD R3, [R14 + 4]
    ADD R1, R1, R3
    ST [R14 + 0], R1
    LDI R4, 25
    SHR R5, R1, R4
    LDI R4, 2
    SHL R5, R5, R4
    LDI R6, piano_wave
    ADD R6, R6, R5
    LD R5, [R6]
    LDI R4, 7
    SHR R6, R2, R4
    MUL R6, R5, R6
    ADD R0, R0, R6
s_ch1_done:

    ; === Voice 2: Middle Arpeggio (Piano Wavetable) ===
    LD R2, [R14 + 24]
    CMPI R2, 0
    JEQ s_ch2_done
    LD R1, [R14 + 16]
    LD R3, [R14 + 20]
    ADD R1, R1, R3
    ST [R14 + 16], R1
    LDI R4, 25
    SHR R5, R1, R4
    LDI R4, 2
    SHL R5, R5, R4
    LDI R6, piano_wave
    ADD R6, R6, R5
    LD R5, [R6]
    LDI R4, 7
    SHR R6, R2, R4
    MUL R6, R5, R6
    ADD R0, R0, R6
s_ch2_done:

    ; === Voice 3: Left Hand Bass (Warm Bass Wavetable) ===
    LD R2, [R14 + 40]
    CMPI R2, 0
    JEQ s_ch3_done
    LD R1, [R14 + 32]
    LD R3, [R14 + 36]
    ADD R1, R1, R3
    ST [R14 + 32], R1
    LDI R4, 25
    SHR R5, R1, R4
    LDI R4, 2
    SHL R5, R5, R4
    LDI R6, bass_wave
    ADD R6, R6, R5
    LD R5, [R6]
    LDI R4, 7
    SHR R6, R2, R4
    MUL R6, R5, R6
    ADD R0, R0, R6
s_ch3_done:

    ; === Circular Hall Reverb (4096 samples ~186 ms, 25% feedback) ===
    LD R1, [R14 + 48]           ; reverb_pos (0..0x3FFC)
    LDI R2, 0x7000
    ADD R3, R2, R1              ; addr = 0x7000 + pos
    LD R4, [R3]                 ; delayed sample
    ADDI R5, R4, 32768          ; bias to unsigned
    LDI R6, 2
    SHR R5, R5, R6              ; / 4
    ADDI R5, R5, -8192          ; unbias -> delayed / 4
    ADD R0, R0, R5              ; wet = dry + 0.25 * delayed

    ; === Soft Clamp to [-32767, +32767] ===
    CMPI R0, 32767
    JGT s_clamp_hi
    CMPI R0, -32767
    JLT s_clamp_lo
    JMP s_store_rev
s_clamp_hi:
    LDI R0, 32767
    JMP s_store_rev
s_clamp_lo:
    LDI R0, -32767

s_store_rev:
    ST [R3], R0                 ; write wet sample into delay line
    ADDI R1, R1, 4
    LDI R6, 0x3FFC
    AND R1, R1, R6
    ST [R14 + 48], R1

    ; === Emit 16-bit Signed Little-Endian PCM Sample ===
    STB [R13], R0
    LDI R1, 8
    SHR R2, R0, R1
    STB [R13], R2

    ; === Update Piano Envelopes every 64 samples (~344 Hz) ===
    LDI R1, 63
    AND R2, R11, R1
    CMPI R2, 0
    JNE s_next_sample

    LD R7, [R14 + 52]           ; fade_flag

    ; --- Ch1 Decay ---
    LD R2, [R14 + 8]
    CMPI R2, 0
    JEQ env_ch2
    LDI R4, 8                   ; natural singing piano decay
    CMPI R7, 0
    JNE env_ch1_fade
    LD R3, [R14 + 12]           ; ch1_damp
    CMPI R3, 0
    JEQ env_ch1_run
    LDI R4, 4                   ; smooth damper
    JMP env_ch1_run
env_ch1_fade:
    LDI R4, 6
env_ch1_run:
    SHR R5, R2, R4
    CMPI R5, 0
    JNE env_ch1_sub
    LDI R5, 1
env_ch1_sub:
    SUB R2, R2, R5
    CMPI R2, 0
    JGT env_ch1_st
    LDI R2, 0
env_ch1_st:
    ST [R14 + 8], R2

    ; --- Ch2 Decay ---
env_ch2:
    LD R2, [R14 + 24]
    CMPI R2, 0
    JEQ env_ch3
    LDI R4, 8
    CMPI R7, 0
    JNE env_ch2_fade
    LD R3, [R14 + 28]
    CMPI R3, 0
    JEQ env_ch2_run
    LDI R4, 4
    JMP env_ch2_run
env_ch2_fade:
    LDI R4, 6
env_ch2_run:
    SHR R5, R2, R4
    CMPI R5, 0
    JNE env_ch2_sub
    LDI R5, 1
env_ch2_sub:
    SUB R2, R2, R5
    CMPI R2, 0
    JGT env_ch2_st
    LDI R2, 0
env_ch2_st:
    ST [R14 + 24], R2

    ; --- Ch3 Decay (longer resonant bass sustain) ---
env_ch3:
    LD R2, [R14 + 40]
    CMPI R2, 0
    JEQ s_next_sample
    LDI R4, 9
    CMPI R7, 0
    JNE env_ch3_fade
    LD R3, [R14 + 44]
    CMPI R3, 0
    JEQ env_ch3_run
    LDI R4, 5
    JMP env_ch3_run
env_ch3_fade:
    LDI R4, 6
env_ch3_run:
    SHR R5, R2, R4
    CMPI R5, 0
    JNE env_ch3_sub
    LDI R5, 1
env_ch3_sub:
    SUB R2, R2, R5
    CMPI R2, 0
    JGT env_ch3_st
    LDI R2, 0
env_ch3_st:
    ST [R14 + 40], R2

s_next_sample:
    ADDI R11, R11, 1
    CMPI R11, {sps}
    JLT sample_loop
    RET

; ============================================================================
; Constants, Wavetables & Frequency Table
; ============================================================================
c_riff:     .word 0x46464952
c_wave:     .word 0x45564157
c_fmt:      .word 0x20746D66
c_data:     .word 0x61746164

{format_u32_table("piano_wave", piano_wt)}

{format_u32_table("bass_wave", bass_wt)}

{chr(10).join(freq_lines)}
"""
    return header


def format_song(title: str, subtitle: str, bpm: int, order, patterns, bar_size=8) -> str:
    parts = [build_piano_engine_header(title, subtitle, bpm), "", "song_order:"]
    for p in order:
        parts.append(f"    .word {p}")
    parts.append("    .word 0                     ; End of song")
    parts.append("")

    for name, steps in patterns.items():
        parts.append(f"{name}:")
        for i, (l_tok, h_tok, b_tok, d_val) in enumerate(steps):
            if i % bar_size == 0:
                parts.append(f"    ; --- Bar {(i // bar_size) + 1} ---")
            lv = n(l_tok)
            hv = n(h_tok)
            bv = n(b_tok)
            dv = d_val & 0xFF
            word = (dv << 24) | (bv << 16) | (hv << 8) | lv
            l_str = IDX_TO_NAME[lv].ljust(3)
            h_str = IDX_TO_NAME[hv].ljust(3)
            b_str = IDX_TO_NAME[bv].ljust(3)
            d_str = "F" if (dv & 0x10) else "-"
            parts.append(f"    .word 0x{word:08X}  ; L:{l_str} H:{h_str} B:{b_str} D:{d_str}")
        parts.append("    .word 0xFFFFFFFF  ; End of pattern")
        parts.append("")

    return "\n".join(parts)


# ============================================================================
# Helper to combine three voice token lists into steps
# ============================================================================
def zip_voices(lead, harm, bass, fade_last=0):
    assert len(lead) == len(harm) == len(bass), f"Length mismatch: {len(lead)}, {len(harm)}, {len(bass)}"
    total = len(lead)
    out = []
    for i in range(total):
        d = 0x10 if (fade_last > 0 and i >= total - fade_last) else 0x00
        out.append((lead[i], harm[i], bass[i], d))
    return out


# ============================================================================
# 1. Idea 22 (Gibran Alcocer Style) — C minor, 6/8 rolling neoclassical piano
# ============================================================================
def make_idea_22():
    # Rolling 6/8 accompaniment (48 steps = 8 bars of 6/8):
    # Progression: Cm -> Abmaj7 -> Fm9 -> G7sus4/G (x2)
    arp_cycle = (
        # Bar 1: Cm
        ["G3", "C4", "Eb4", "G4", "Eb4", "C4"] +
        # Bar 2: Abmaj7
        ["Eb3", "Ab3", "C4", "G4", "C4", "Ab3"] +
        # Bar 3: Fm9
        ["C3", "F3", "Ab3", "G4", "Ab3", "F3"] +
        # Bar 4: G7sus4 -> G
        ["D3", "G3", "C4", "B3", "G3", "D3"]
    )
    bass_cycle = (
        ["C2", "..", "..", "G2", "..", ".."] +
        ["Ab2", "..", "..", "Eb3", "..", ".."] +
        ["F2", "..", "..", "C3", "..", ".."] +
        ["G2", "..", "..", "D3", "..", ".."]
    )

    # Intro: hypnotic ostinato + sparse floating bell-like melody
    intro_lead = (
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["G5", "..", "..", "..", "..", "F5"] +
        ["Eb5", "..", "..", "D5", "..", ".."] +
        ["C5", "..", "..", "..", "D5", "Eb5"] +
        ["G5", "..", "..", "..", "F5", "Eb5"] +
        ["F5", "..", "..", "..", "Eb5", "D5"] +
        ["D5", "..", "..", "..", "..", ".."]
    )

    # Theme A: iconic melancholic yearning melody
    theme_a_lead = (
        ["G5", "..", "F5", "Eb5", "..", "D5"] +
        ["C5", "..", "..", "G4", "C5", "Eb5"] +
        ["Ab5", "..", "G5", "F5", "..", "Eb5"] +
        ["D5", "..", "..", "..", "C5", "D5"] +
        ["Eb5", "..", "F5", "G5", "..", "F5"] +
        ["Eb5", "..", "D5", "C5", "..", "G4"] +
        ["Ab4", "..", "C5", "Eb5", "..", "D5"] +
        ["D5", "..", "..", "G4", "B4", "D5"]
    )

    # Theme B: emotional climax in upper register
    theme_b_lead = (
        ["C6", "..", "Bb5", "Ab5", "..", "G5"] +
        ["G5", "..", "F5", "Eb5", "..", "G5"] +
        ["Ab5", "..", "G5", "F5", "..", "Eb5"] +
        ["D5", "..", "Eb5", "F5", "..", "D5"] +
        ["G5", "..", "Ab5", "G5", "F5", "Eb5"] +
        ["Eb5", "..", "D5", "C5", "D5", "Eb5"] +
        ["F5", "..", "Eb5", "D5", "C5", "B4"] +
        ["C5", "..", "..", "..", "..", ".."]
    )
    theme_b_arp = (
        ["G3", "C4", "Eb4", "G4", "C5", "G4"] +
        ["Eb3", "Ab3", "C4", "Eb4", "G4", "Eb4"] +
        ["C3", "F3", "Ab3", "C4", "F4", "C4"] +
        ["D3", "G3", "B3", "D4", "G4", "D4"]
    ) * 2

    # Outro: gentle deconstruction and fade-out on Cm9
    outro_lead = (
        ["G5", "..", "..", "F5", "..", "Eb5"] +
        ["C5", "..", "..", "..", "..", ".."] +
        ["F5", "..", "..", "Eb5", "..", "D5"] +
        ["D5", "..", "..", "B4", "..", ".."] +
        ["C5", "..", "..", "..", "..", ".."] +
        ["D5", "..", "..", "..", "..", ".."] +
        ["Eb5", "..", "..", "D5", "..", ".."] +
        ["C5", "..", "..", "..", "..", ".."]
    )
    outro_arp = (
        arp_cycle +
        ["G3", "C4", "Eb4", "G4", "Eb4", "C4"] +
        ["Eb3", "Ab3", "C4", "G4", "C4", "Ab3"] +
        ["G3", "C4", "D4", "G4", "..", ".."] +
        ["G4", "..", "..", "..", "..", ".."]
    )
    outro_bass = (
        bass_cycle +
        ["C2", "..", "..", "G2", "..", ".."] +
        ["Ab2", "..", "..", "Eb3", "..", ".."] +
        ["G2", "..", "..", "..", "..", ".."] +
        ["C2", "..", "..", "..", "..", ".."]
    )

    patterns = {
        "pat_intro": zip_voices(intro_lead, arp_cycle * 2, bass_cycle * 2),
        "pat_theme_a": zip_voices(theme_a_lead, arp_cycle * 2, bass_cycle * 2),
        "pat_theme_b": zip_voices(theme_b_lead, theme_b_arp, bass_cycle * 2),
        "pat_outro": zip_voices(outro_lead, outro_arp, outro_bass, fade_last=8),
    }
    order = ["pat_intro", "pat_theme_a", "pat_theme_b", "pat_theme_a", "pat_outro"]
    return format_song(
        "Idea 22 (Gibran Alcocer 風格)",
        "C Minor • 6/8 Neoclassical Piano • 138 BPM",
        bpm=138,
        order=order,
        patterns=patterns,
        bar_size=6,
    )


# ============================================================================
# 2. River Flows in You (Yiruma) — A major / F# minor, 4/4
# ============================================================================
def make_river_flows():
    # 32 steps = 4 bars (8 eighth-notes per bar): F#m - D - A - E
    bass_std = (
        ["Fs2", "..", "Cs3", "..", "Fs3", "..", "..", ".."] +
        ["D2",  "..", "A2",  "..", "D3",  "..", "..", ".."] +
        ["A2",  "..", "E3",  "..", "A3",  "..", "..", ".."] +
        ["E2",  "..", "B2",  "..", "E3",  "..", "..", ".."]
    )
    harm_soft = (
        ["--", "A3", "Cs4", "..", "A3", "..", "Cs4", ".."] +
        ["--", "Fs3", "A3", "..", "Fs3", "..", "A3", ".."] +
        ["--", "Cs4", "E4", "..", "Cs4", "..", "E4", ".."] +
        ["--", "Gs3", "B3", "..", "Gs3", "..", "B3", ".."]
    )

    intro_lead = (
        ["A5", "Gs5", "A5", "Gs5", "A5", "E5", "A5", "D5"] +
        ["..", "..", "..", "A4", "Cs5", "E5", "A5", "B5"] +
        ["..", "..", "E5", "Cs5", "B4", "A4", "Gs4", ".."] +
        ["..", "..", "..", "E4", "A4", "B4", "Cs5", ".."]
    )

    theme_a_lead = (
        ["A5", "Gs5", "A5", "Gs5", "A5", "E5", "A5", "D5"] +
        ["..", "A4", "B4", "Cs5", "D5", "E5", "Cs5", "B4"] +
        ["A4", "..", "A5", "Gs5", "A5", "E5", "Cs5", "A4"] +
        ["B4", "..", "..", "Gs4", "B4", "E5", "Gs5", ".."]
    )

    theme_b_lead = (
        ["A5", "B5", "A5", "Gs5", "A5", "E5", "A5", "D5"] +
        ["Fs5", "E5", "D5", "Cs5", "D5", "E5", "Fs5", "A5"] +
        ["E5", "Cs5", "B4", "A4", "Cs5", "E5", "A5", "Gs5"] +
        ["B5", "..", "Gs5", "E5", "B4", "E5", "Gs5", ".."]
    )
    harm_flow = (
        ["Cs4", "Fs4", "A4", "Cs4", "Fs4", "A4", "Cs4", "Fs4"] +
        ["A3",  "D4",  "Fs4","A3",  "D4",  "Fs4","A3",  "D4"] +
        ["E4",  "A4",  "Cs4","E4",  "A4",  "Cs4","E4",  "A4"] +
        ["B3",  "E4",  "Gs4","B3",  "E4",  "Gs4","B3",  "E4"]
    )

    outro_lead = (
        ["A5", "Gs5", "A5", "Gs5", "A5", "E5", "A5", "D5"] +
        ["..", "..", "Cs5", "D5", "E5", "..", "Cs5", "B4"] +
        ["A4", "..", "..", "..", "Cs5", "..", "E5", ".."] +
        ["A5", "..", "..", "..", "..", "..", "..", ".."]
    )
    outro_harm = (
        ["--", "A3", "Cs4", "..", "A3", "..", "Cs4", ".."] +
        ["--", "Fs3", "A3", "..", "Fs3", "..", "A3", ".."] +
        ["--", "Cs4", "E4", "..", "A4", "..", "..", ".."] +
        ["E4", "..", "..", "..", "..", "..", "..", ".."]
    )
    outro_bass = (
        ["Fs2", "..", "Cs3", "..", "Fs3", "..", "..", ".."] +
        ["D2",  "..", "A2",  "..", "D3",  "..", "..", ".."] +
        ["A2",  "..", "E3",  "..", "A3",  "..", "..", ".."] +
        ["A2",  "..", "..",  "..", "..",  "..", "..", ".."]
    )

    patterns = {
        "pat_intro": zip_voices(intro_lead, harm_soft, bass_std),
        "pat_theme_a": zip_voices(theme_a_lead, harm_soft, bass_std),
        "pat_theme_b": zip_voices(theme_b_lead, harm_flow, bass_std),
        "pat_outro": zip_voices(outro_lead, outro_harm, outro_bass, fade_last=8),
    }
    order = ["pat_intro", "pat_theme_a", "pat_theme_b", "pat_theme_a", "pat_outro"]
    return format_song(
        "River Flows in You (Yiruma)",
        "A Major / F#m • Romantic Piano • 136 BPM",
        bpm=136,
        order=order,
        patterns=patterns,
        bar_size=8,
    )


# ============================================================================
# 3. Canon in D (Johann Pachelbel) — D major, 4/4
# ============================================================================
def make_canon_in_d():
    # Ground bass: D - A - Bm - F#m - G - D - G - A (4 steps per chord = 32 steps)
    bass = (
        ["D2", "..", "A2", ".."] +
        ["A2", "..", "E3", ".."] +
        ["B2", "..", "Fs3", ".."] +
        ["Fs2", "..", "Cs3", ".."] +
        ["G2", "..", "D3", ".."] +
        ["D2", "..", "A2", ".."] +
        ["G2", "..", "D3", ".."] +
        ["A2", "..", "E3", ".."]
    )

    chorale_lead = (
        ["Fs5", "..", "..", ".."] +
        ["E5",  "..", "..", ".."] +
        ["D5",  "..", "..", ".."] +
        ["Cs5", "..", "..", ".."] +
        ["B4",  "..", "..", ".."] +
        ["A4",  "..", "..", ".."] +
        ["B4",  "..", "..", ".."] +
        ["Cs5", "..", "..", ".."]
    )
    chorale_harm = (
        ["D4",  "..", "A4", ".."] +
        ["Cs4", "..", "A4", ".."] +
        ["B3",  "..", "Fs4", ".."] +
        ["A3",  "..", "Fs4", ".."] +
        ["G3",  "..", "D4", ".."] +
        ["Fs3", "..", "D4", ".."] +
        ["G3",  "..", "D4", ".."] +
        ["A3",  "..", "E4", ".."]
    )

    melody_lead = (
        ["D5", "..", "Fs5", ".."] +
        ["A5", "..", "G5",  ".."] +
        ["Fs5", "..", "D5", ".."] +
        ["Fs5", "..", "E5", ".."] +
        ["D5", "..", "B4",  ".."] +
        ["D5", "..", "A5",  ".."] +
        ["G5", "..", "B5",  ".."] +
        ["A5", "..", "G5",  ".."]
    )
    melody_harm = (
        ["Fs4", "A4", "D4", "A4"] +
        ["E4",  "A4", "Cs4","A4"] +
        ["D4",  "Fs4","B3", "Fs4"] +
        ["Cs4", "Fs4","A3", "Fs4"] +
        ["B3",  "D4", "G3", "D4"] +
        ["A3",  "D4", "Fs3","D4"] +
        ["B3",  "D4", "G3", "D4"] +
        ["Cs4", "E4", "A3", "E4"]
    )

    arp_lead = (
        ["Fs5", "E5", "Fs5", "D5"] +
        ["E5",  "Cs5","A4",  "Cs5"] +
        ["D5",  "Cs5","D5",  "B4"] +
        ["Cs5", "A4", "Fs4", "A4"] +
        ["B4",  "D5", "G5",  "Fs5"] +
        ["Fs5", "E5", "D5",  "Fs5"] +
        ["G5",  "Fs5","E5",  "D5"] +
        ["E5",  "Fs5","G5",  "E5"]
    )

    outro_lead = (
        ["Fs5", "..", "..", ".."] +
        ["E5",  "..", "..", ".."] +
        ["D5",  "..", "..", ".."] +
        ["Cs5", "..", "..", ".."] +
        ["B4",  "..", "D5", ".."] +
        ["A4",  "..", "D5", ".."] +
        ["E5",  "..", "Cs5",".."] +
        ["D5",  "..", "..", ".."]
    )
    outro_harm = (
        ["D4",  "..", "A4", ".."] +
        ["Cs4", "..", "A4", ".."] +
        ["B3",  "..", "Fs4",".."] +
        ["A3",  "..", "Fs4",".."] +
        ["G3",  "..", "D4", ".."] +
        ["Fs3", "..", "A3", ".."] +
        ["A3",  "..", "E4", ".."] +
        ["Fs4", "..", "..", ".."]
    )
    outro_bass = (
        ["D2", "..", "A2", ".."] +
        ["A2", "..", "E3", ".."] +
        ["B2", "..", "Fs3",".."] +
        ["Fs2","..", "Cs3",".."] +
        ["G2", "..", "D3", ".."] +
        ["D2", "..", "A2", ".."] +
        ["A2", "..", "E3", ".."] +
        ["D2", "..", "..", ".."]
    )

    patterns = {
        "pat_chorale": zip_voices(chorale_lead, chorale_harm, bass),
        "pat_melody": zip_voices(melody_lead, melody_harm, bass),
        "pat_arpeggio": zip_voices(arp_lead, melody_harm, bass),
        "pat_outro": zip_voices(outro_lead, outro_harm, outro_bass, fade_last=6),
    }
    order = ["pat_chorale", "pat_melody", "pat_arpeggio", "pat_outro"]
    return format_song(
        "Canon in D (Pachelbel)",
        "D Major • Classical Piano • 104 BPM",
        bpm=104,
        order=order,
        patterns=patterns,
        bar_size=8,
    )


# ============================================================================
# 4. Für Elise (Beethoven) — A minor, 3/8 (6 steps per bar, 48 steps)
# ============================================================================
def make_fur_elise():
    # 8 bars of 3/8 = 48 steps
    a1_lead = (
        ["--", "--", "--", "--", "E5", "Ds5"] +
        ["E5", "Ds5", "E5", "B4", "D5", "C5"] +
        ["A4", "..", "--", "C4", "E4", "A4"] +
        ["B4", "..", "--", "E4", "Gs4", "B4"] +
        ["C5", "..", "--", "E4", "E5", "Ds5"] +
        ["E5", "Ds5", "E5", "B4", "D5", "C5"] +
        ["A4", "..", "--", "C4", "E4", "A4"] +
        ["B4", "..", "--", "E4", "C5", "B4"]
    )
    a1_harm = (
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "E3", "Gs3", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "E3", "Gs3", "--", "--", "--"]
    )
    a1_bass = (
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["E2", "..", "..", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["E2", "..", "..", "--", "--", "--"]
    )

    # Bridge B (C major -> G -> Am -> E)
    b_lead = (
        ["A4", "..", "--", "B4", "C5", "D5"] +
        ["E5", "..", "G4", "F5", "E5", "D5"] +
        ["..", "..", "F4", "E5", "D5", "C5"] +
        ["..", "..", "E4", "D5", "C5", "B4"] +
        ["..", "..", "E4", "E5", "E4", "E5"] +
        ["Ds5", "E5", "Ds5", "E5", "Ds5", "E5"] +
        ["E5", "Ds5", "E5", "B4", "D5", "C5"] +
        ["A4", "..", "--", "C4", "E4", "A4"]
    )
    b_harm = (
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "G3", "C4", "--", "--", "--"] +
        ["--", "G3", "B3", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "E3", "Gs3", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"]
    )
    b_bass = (
        ["A2", "..", "..", "--", "--", "--"] +
        ["C3", "..", "..", "--", "--", "--"] +
        ["G2", "..", "..", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["E2", "..", "..", "--", "--", "--"] +
        ["E2", "..", "..", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"]
    )

    # Final resolution
    outro_lead = (
        ["B4", "..", "--", "E4", "Gs4", "B4"] +
        ["C5", "..", "--", "E4", "E5", "Ds5"] +
        ["E5", "Ds5", "E5", "B4", "D5", "C5"] +
        ["A4", "..", "--", "C4", "E4", "A4"] +
        ["B4", "..", "--", "E4", "C5", "B4"] +
        ["A4", "..", "..", "..", "..", ".."] +
        ["A4", "..", "..", "..", "..", ".."] +
        ["..", "..", "..", "..", "..", ".."]
    )
    outro_harm = (
        ["--", "E3", "Gs3", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["--", "E3", "A3", "--", "--", "--"] +
        ["--", "E3", "Gs3", "--", "--", "--"] +
        ["C4", "..", "E4", "..", "..", ".."] +
        ["E4", "..", "..", "..", "..", ".."] +
        ["..", "..", "..", "..", "..", ".."]
    )
    outro_bass = (
        ["E2", "..", "..", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["--", "--", "--", "--", "--", "--"] +
        ["A2", "..", "..", "--", "--", "--"] +
        ["E2", "..", "..", "--", "--", "--"] +
        ["A2", "..", "..", "..", "..", ".."] +
        ["A2", "..", "..", "..", "..", ".."] +
        ["..", "..", "..", "..", "..", ".."]
    )

    patterns = {
        "pat_a1": zip_voices(a1_lead, a1_harm, a1_bass),
        "pat_b": zip_voices(b_lead, b_harm, b_bass),
        "pat_outro": zip_voices(outro_lead, outro_harm, outro_bass, fade_last=10),
    }
    order = ["pat_a1", "pat_b", "pat_outro"]
    return format_song(
        "Für Elise (Beethoven)",
        "A Minor • 3/8 Classical Piano • 132 BPM",
        bpm=132,
        order=order,
        patterns=patterns,
        bar_size=6,
    )


# ============================================================================
# 5. Gymnopédie No. 1 (Erik Satie) — D major, 3/4 (6 steps per bar)
# ============================================================================
def make_gymnopedie():
    # 24 steps = 4 bars of 3/4 (Gmaj7 - Dmaj7 - Gmaj7 - Dmaj7)
    intro_lead = ["--"] * 24
    intro_harm = (
        ["--", "--", "B3", "..", "D4", ".."] +
        ["--", "--", "A3", "..", "Cs4", ".."]
    ) * 2
    intro_bass = (
        ["G2", "..", "..", "..", "..", ".."] +
        ["D2", "..", "..", "..", "..", ".."]
    ) * 2

    # Theme A (48 steps = 8 bars of 3/4)
    a_lead = (
        ["--", "--", "Fs5", "..", "A5", ".."] +
        ["G5", "..", "Fs5", "..", "Cs5", ".."] +
        ["B4", "..", "Cs5", "..", "D5", ".."] +
        ["A4", "..", "..", "..", "..", ".."] +
        ["Fs4", "..", "..", "..", "..", ".."] +
        ["Fs4", "..", "..", "..", "..", ".."] +
        ["Fs4", "..", "..", "..", "..", ".."] +
        ["Fs4", "..", "..", "..", "..", ".."]
    )
    a_harm = (
        ["--", "--", "B3", "..", "Fs4", ".."] +
        ["--", "--", "A3", "..", "Fs4", ".."] +
        ["--", "--", "B3", "..", "Fs4", ".."] +
        ["--", "--", "A3", "..", "Cs4", ".."] +
        ["--", "--", "B3", "..", "D4", ".."] +
        ["--", "--", "A3", "..", "Cs4", ".."] +
        ["--", "--", "B3", "..", "D4", ".."] +
        ["--", "--", "A3", "..", "Cs4", ".."]
    )
    a_bass = (
        ["G2", "..", "..", "..", "..", ".."] +
        ["D2", "..", "..", "..", "..", ".."]
    ) * 4

    # Theme B (48 steps = 8 bars, gentle lyrical lift & fade-out)
    b_lead = (
        ["--", "--", "Fs5", "..", "A5", ".."] +
        ["G5", "..", "Fs5", "..", "Cs5", ".."] +
        ["B4", "..", "Cs5", "..", "D5", ".."] +
        ["A4", "..", "..", "..", "..", ".."] +
        ["Cs5", "..", "..", "..", "..", ".."] +
        ["Fs5", "..", "..", "..", "..", ".."] +
        ["E5", "..", "D5", "..", "Cs5", ".."] +
        ["D5", "..", "..", "..", "..", ".."]
    )
    b_harm = (
        ["--", "--", "B3", "..", "Fs4", ".."] +
        ["--", "--", "A3", "..", "Fs4", ".."] +
        ["--", "--", "B3", "..", "Fs4", ".."] +
        ["--", "--", "A3", "..", "Cs4", ".."] +
        ["--", "--", "A3", "..", "E4", ".."] +
        ["--", "--", "A3", "..", "D4", ".."] +
        ["--", "--", "G3", "..", "A3", ".."] +
        ["Fs4", "..", "..", "..", "..", ".."]
    )
    b_bass = (
        ["G2", "..", "..", "..", "..", ".."] +
        ["D2", "..", "..", "..", "..", ".."] +
        ["G2", "..", "..", "..", "..", ".."] +
        ["D2", "..", "..", "..", "..", ".."] +
        ["Fs2", "..", "..", "..", "..", ".."] +
        ["B2", "..", "..", "..", "..", ".."] +
        ["E2", "..", "..", "..", "..", ".."] +
        ["D2", "..", "..", "..", "..", ".."]
    )

    patterns = {
        "pat_intro": zip_voices(intro_lead, intro_harm, intro_bass),
        "pat_theme_a": zip_voices(a_lead, a_harm, a_bass),
        "pat_theme_b": zip_voices(b_lead, b_harm, b_bass, fade_last=8),
    }
    order = ["pat_intro", "pat_theme_a", "pat_theme_b"]
    return format_song(
        "Gymnopédie No. 1 (Erik Satie)",
        "D Major • 3/4 Ambient Piano • 84 BPM",
        bpm=84,
        order=order,
        patterns=patterns,
        bar_size=6,
    )


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "songs")
    os.makedirs(out_dir, exist_ok=True)
    songs = [
        ("idea_22.spes", make_idea_22),
        ("river_flows_in_you.spes", make_river_flows),
        ("canon_in_d.spes", make_canon_in_d),
        ("fur_elise.spes", make_fur_elise),
        ("gymnopedie_no1.spes", make_gymnopedie),
    ]
    for fname, fn in songs:
        path = os.path.join(out_dir, fname)
        content = fn()
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Wrote {path} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
