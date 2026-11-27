#!/usr/bin/env python3
"""
SPES-Kadus — Offline Formula-Grounded AI Tutor powered by 13 KB Pure ARM64 Assembly
Combines:
  1. Formula Grounding (retrieves Top-3 matching formulas from 全科公式表.json if available)
  2. Pure Native ARM64 Hardware-SDOT Qwen2.5 Engine (build/libspes_qwen.dylib)
     Auto-selects Qwen2.5-1.5B (data/qwen15/qwen15.spq9) if present, else Qwen2.5-0.5B!

Usage:
  python3 spes_kadus.py "已知廣義角θ的終邊通過點P(-4, 3)，請問tanθ的值為何？"
  python3 spes_kadus.py --repl
"""

import ctypes
import json
import os
import sys
import time
import spes_qwen_chat

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(ROOT_DIR, "build", "libspes_qwen.dylib")
QWEN15_PATH = os.path.join(ROOT_DIR, "data", "qwen15", "qwen15.spq9")
QWEN05_PATH = os.path.join(ROOT_DIR, "data", "qwen05", "qwen05.spq9")
TOK_PATH = os.path.join(ROOT_DIR, "data", "qwen05", "tokenizer.json")
DEFAULT_FORMULA_DB = os.path.expanduser("~/Developer/自己用/output/全科公式表.json")


def load_formulas(path: str):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("formulas", [])


def char_ngrams(text: str) -> set[str]:
    s = "".join(ch for ch in text if not ch.isspace())
    grams = set(s)
    for i in range(len(s) - 1):
        grams.add(s[i : i + 2])
    return grams


def retrieve_formulas(question: str, formulas: list[dict], k: int = 3):
    if not formulas:
        return []
    q_grams = char_ngrams(question)
    scored = []
    for item in formulas:
        blob = f"{item.get('subject','')} {item.get('chapter','')} {item.get('name','')} {item.get('formula','')}"
        overlap = len(q_grams & char_ngrams(blob))
        if overlap > 0:
            score = overlap / (len(q_grams) ** 0.5 + 1e-6)
            scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def ask_kadus(lib, tok, im_end, max_seq, formulas, question: str, max_new: int = 320,
              rep_pen: float = 1.08, temp: float = 0.0):
    hits = retrieve_formulas(question, formulas, k=3)
    ctx_lines = []
    if hits:
        print("  [參考公式命中]")
        for i, (sc, item) in enumerate(hits, 1):
            f_txt = item.get("formula", "").replace("\n", " ")[:120]
            print(f"    {i}. [{item.get('subject')}/{item.get('chapter')}] {item.get('name')}: {f_txt}")
            ctx_lines.append(f"- {item.get('name')}: {f_txt}")

    sys_prompt = "你是 Kadus 離線 AI 助教，請一律使用繁體中文，根據以下參考公式簡潔且精確地逐步解答問題：\n" + "\n".join(ctx_lines)
    prompt_ids = tok.encode_chat(question, system=sys_prompt)

    lib.spes_reset_kv()
    print("\nKadus (ARM64)> ", end="", flush=True)

    t0 = time.perf_counter()
    for pos, tid in enumerate(prompt_ids):
        if pos >= max_seq - 1:
            break
        lib.spes_forward(tid, pos, None)

    gen_ids = []
    pos = len(prompt_ids)
    printed_len = 0
    for _ in range(max_new):
        if pos >= max_seq:
            break
        recent = gen_ids[-64:]
        if recent:
            c_rec = (ctypes.c_int * len(recent))(*recent)
            next_tok = lib.spes_sample(c_rec, len(recent), ctypes.c_float(rep_pen), ctypes.c_float(temp))
        else:
            next_tok = lib.spes_sample(None, 0, ctypes.c_float(rep_pen), ctypes.c_float(temp))
        if next_tok == im_end:
            break
        gen_ids.append(next_tok)
        full_txt = tok.decode(gen_ids)
        if not full_txt.endswith("\ufffd") and len(full_txt) > printed_len:
            print(full_txt[printed_len:], end="", flush=True)
            printed_len = len(full_txt)
        if pos < max_seq - 1:
            lib.spes_forward(next_tok, pos, None)
        pos += 1

    full_txt = tok.decode(gen_ids)
    if len(full_txt) > printed_len:
        print(full_txt[printed_len:], end="", flush=True)

    dt = time.perf_counter() - t0
    tot = len(prompt_ids) + len(gen_ids)
    print(f"\n\n[Perf: {len(gen_ids)} new ({tot} total) tokens in {dt:.2f} s -> {tot/dt:.2f} tok/s]\n")


def main():
    args = [a for a in sys.argv[1:] if a != "--repl"]
    repl = "--repl" in sys.argv[1:] or len(args) == 0
    model_path = QWEN15_PATH if os.path.exists(QWEN15_PATH) else QWEN05_PATH
    model_tag = "Qwen2.5-1.5B INT8" if model_path == QWEN15_PATH else "Qwen2.5-0.5B INT8"

    formulas = load_formulas(DEFAULT_FORMULA_DB)
    tok = spes_qwen_chat.QwenBPE(TOK_PATH)
    im_end = tok.added["<|im_end|>"]

    lib = ctypes.CDLL(LIB_PATH)
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_seq_len.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.spes_forward.restype = ctypes.c_int
    lib.spes_sample.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.spes_sample.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_free.argtypes = []

    t0 = time.perf_counter()
    assert lib.spes_load(model_path.encode("utf-8")) == 0, f"Failed to load {model_path}"
    max_seq = lib.spes_seq_len()
    print(f"=== SPES-Kadus Offline AI Tutor [{model_tag} | 13KB ARM64 SDOT | {len(formulas):,} Formulas] ===")
    print(f"Loaded in {(time.perf_counter()-t0)*1000:.0f} ms (seq_len={max_seq})\n")

    if repl:
        print("Interactive Kadus Tutor — enter a question (or 'quit'):\n")
        try:
            while True:
                q = input("You> ").strip()
                if not q or q.lower() in ("quit", "exit", "/quit"):
                    break
                ask_kadus(lib, tok, im_end, max_seq, formulas, q)
        except (EOFError, KeyboardInterrupt):
            print()
    else:
        ask_kadus(lib, tok, im_end, max_seq, formulas, args[0])

    lib.spes_free()


if __name__ == "__main__":
    main()
