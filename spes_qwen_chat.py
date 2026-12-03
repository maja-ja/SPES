#!/usr/bin/env python3
"""
SPES-Qwen Chat — Talk in Traditional Chinese / English / Math directly with
Qwen2.5-0.5B-Instruct running on your 12KB Pure ARM64 Hardware-SDOT library!

Zero external packages (pure Python stdlib Byte-Level BPE + ctypes -> libspes_qwen.dylib).
Usage:
  python3 spes_qwen_chat.py "用繁體中文簡短解釋什麼是催化劑？" [max_new_tokens]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import argparse

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_HETERO_Q4_PATH = os.path.join(ROOT_DIR, "build", "libspes_hetero_q4.dylib")
LIB_Q4_PATH = os.path.join(ROOT_DIR, "build", "libspes_q4.dylib")
LIB_Q8_PATH = os.path.join(ROOT_DIR, "build", "libspes_qwen.dylib")
DEFAULT_TOK_PATH = os.path.join(ROOT_DIR, "data", "qwen05", "tokenizer.json")


def resolve_spes_model(model_arg: str | None = None, cpu_only: bool = False) -> tuple[str, str, str, str]:
    """Return (lib_path, model_path, tok_path, label) for --model or best local model."""
    data_dir = os.path.join(ROOT_DIR, "data")
    candidates: list[str] = []
    for dirpath, _, filenames in os.walk(data_dir, followlinks=True):
        for fname in filenames:
            if fname.endswith((".spq4", ".spq9")):
                candidates.append(os.path.join(dirpath, fname))

    def score(p: str) -> tuple[int, int]:
        name = os.path.basename(p).lower()
        if "8b" in name:
            size_rank = 5
        elif "7b" in name:
            size_rank = 4
        elif "3b" in name or "32" in name:
            size_rank = 3
        elif "15" in name or "1.5b" in name:
            size_rank = 2
        else:
            size_rank = 1
        fmt_rank = 2 if p.endswith(".spq4") else 1
        return (size_rank, fmt_rank)

    chosen: str | None = None
    if model_arg:
        if os.path.exists(model_arg):
            chosen = os.path.abspath(model_arg)
        else:
            needle = model_arg.lower()
            matched = [c for c in candidates if needle in os.path.basename(c).lower() or needle in os.path.basename(os.path.dirname(c)).lower()]
            if matched:
                matched.sort(key=score, reverse=True)
                chosen = matched[0]
    elif candidates:
        candidates.sort(key=score, reverse=True)
        chosen = candidates[0]

    if not chosen:
        chosen = os.path.join(data_dir, "qwen05", "qwen05.spq9")

    is_q4 = chosen.endswith(".spq4")
    if is_q4:
        use_hetero = (not cpu_only) and os.path.isfile(LIB_HETERO_Q4_PATH)
        lib_path = LIB_HETERO_Q4_PATH if use_hetero else LIB_Q4_PATH
    else:
        lib_path = LIB_Q8_PATH
    sibling_tok = os.path.join(os.path.dirname(chosen), "tokenizer.json")
    tok_path = sibling_tok if os.path.exists(sibling_tok) else DEFAULT_TOK_PATH
    fmt_tag = "4-bit Q4_0" if is_q4 else "INT8"
    label = f"{os.path.basename(chosen)} ({fmt_tag})"
    return lib_path, chosen, tok_path, label


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class QwenBPE:
    def __init__(self, tok_json_path: str):
        with open(tok_json_path, encoding="utf-8") as f:
            tj = json.load(f)
        self.vocab = tj["model"]["vocab"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.added = {}
        for item in tj.get("added_tokens", []):
            self.added[item["content"]] = item["id"]
            self.id_to_tok[item["id"]] = item["content"]
        merges = tj["model"]["merges"]
        self.bpe_ranks = {}
        for i, m in enumerate(merges):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = i
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def _bpe(self, word_str: str) -> list[str]:
        word = tuple(word_str)
        if len(word) <= 1:
            return list(word)
        while True:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                r = self.bpe_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return list(word)

    def encode_text(self, text: str) -> list[int]:
        if not text:
            return []
        u = "".join(self.b2u[b] for b in text.encode("utf-8"))
        # Simple chunking by spaces/newlines keeps BPE fast and accurate
        ids = []
        # Process entire piece (or split on whitespace boundaries)
        for tok in self._bpe(u):
            tid = self.vocab.get(tok)
            if tid is not None:
                ids.append(tid)
        return ids

    def chat_eos_id(self) -> int:
        for tok in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
            if tok in self.added:
                return self.added[tok]
        return 151645

    def encode_chat(self, user_prompt: str, system: str = "你是一個精準簡潔的繁體中文AI助理。") -> list[int]:
        if "<|start_header_id|>" in self.added and "<|eot_id|>" in self.added:
            bos = self.added.get("<|begin_of_text|>", 128000)
            sh = self.added["<|start_header_id|>"]
            eh = self.added["<|end_header_id|>"]
            eot = self.added["<|eot_id|>"]
            nl2 = self.encode_text("\n\n")
            return (
                [bos, sh] + self.encode_text("system") + [eh] + nl2 + self.encode_text(system) + [eot]
                + [sh] + self.encode_text("user") + [eh] + nl2 + self.encode_text(user_prompt) + [eot]
                + [sh] + self.encode_text("assistant") + [eh] + nl2
            )
        im_start = self.added["<|im_start|>"]
        im_end = self.added["<|im_end|>"]
        nl = self.encode_text("\n")
        ids = (
            [im_start] + self.encode_text("system") + nl + self.encode_text(system) + [im_end] + nl
            + [im_start] + self.encode_text("user") + nl + self.encode_text(user_prompt) + [im_end] + nl
            + [im_start] + self.encode_text("assistant") + nl
        )
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for tid in ids:
            t = self.id_to_tok.get(tid, "")
            if t in self.added:
                continue
            for ch in t:
                b = self.u2b.get(ch)
                if b is not None:
                    raw.append(b)
        return raw.decode("utf-8", errors="replace")


def run_turn(lib, tok, im_end, max_seq, prompt: str, max_new: int, rep_pen: float, temp: float):
    lib.spes_reset_kv()
    prompt_ids = tok.encode_chat(prompt)
    print("SPES-Qwen: ", end="", flush=True)

    t_gen = time.perf_counter()
    has_batch = hasattr(lib, "spes_prefill_batch")
    has_kv = hasattr(lib, "spes_forward_kv")
    capped_prompt = prompt_ids[: max_seq - 1]
    if has_batch and len(capped_prompt) > 1:
        c_pref = (ctypes.c_int * (len(capped_prompt) - 1))(*capped_prompt[:-1])
        lib.spes_prefill_batch(c_pref, len(capped_prompt) - 1, 0)
        lib.spes_forward(capped_prompt[-1], len(capped_prompt) - 1, None)
    else:
        last_idx = len(capped_prompt) - 1
        for pos, tid in enumerate(capped_prompt):
            if has_kv and pos < last_idx and pos < max_seq - 2:
                lib.spes_forward_kv(tid, pos)
            else:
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

    dt = time.perf_counter() - t_gen
    total_toks = len(prompt_ids) + len(gen_ids)
    print(f"\n[Perf: {len(gen_ids)} new tokens ({total_toks} total) in {dt:.2f} s -> {total_toks/dt:.2f} tok/s]\n")


def main():
    parser = argparse.ArgumentParser(description="SPES-1 Pure ARM64 Qwen2.5 Chat Runner")
    parser.add_argument("prompt", nargs="?", help="User prompt (omit for --repl)")
    parser.add_argument("max_new", nargs="?", type=int, default=256, help="Max new tokens")
    parser.add_argument("--model", help="Model name or .spq4/.spq9 path (default: auto-detect best)")
    parser.add_argument("--cpu-only", action="store_true", help="Force pure ARM64 CPU libspes_q4.dylib")
    parser.add_argument("--gpu-pct", type=int, default=None, help="Override Metal GPU row split percentage (0..100)")
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding (temp=0)")
    parser.add_argument("--repl", action="store_true", help="Interactive REPL mode")
    args = parser.parse_args()

    repl = args.repl or args.prompt is None
    temp = 0.0 if args.greedy else 0.7
    rep_pen = 1.0 if args.greedy else 1.18

    lib_path, model_path, tok_path, label = resolve_spes_model(args.model, cpu_only=args.cpu_only)
    tok = QwenBPE(tok_path)
    im_end = tok.chat_eos_id()

    lib = ctypes.CDLL(lib_path)
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_seq_len.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.spes_forward.restype = ctypes.c_int
    if hasattr(lib, "spes_forward_kv"):
        lib.spes_forward_kv.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.spes_forward_kv.restype = ctypes.c_int
    if hasattr(lib, "spes_prefill_batch"):
        lib.spes_prefill_batch.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.spes_prefill_batch.restype = ctypes.c_int
    lib.spes_sample.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float, ctypes.c_float
    ]
    lib.spes_sample.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_free.argtypes = []

    backend_desc = "Pure ARM64 SDOT + 4-P-Core Lock-Free Pool"
    if hasattr(lib, "spes_hetero_device_name"):
        lib.spes_hetero_gpu_available.restype = ctypes.c_int
        lib.spes_hetero_gpu_pct.restype = ctypes.c_int
        lib.spes_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
        lib.spes_hetero_device_name.restype = ctypes.c_char_p
        if args.gpu_pct is not None:
            lib.spes_hetero_set_gpu_pct(args.gpu_pct)
        dev_name = lib.spes_hetero_device_name().decode("utf-8", errors="replace")
        gpu_avail = lib.spes_hetero_gpu_available()
        gpu_pct = lib.spes_hetero_gpu_pct()
        backend_desc = f"{dev_name} (gpu_avail={gpu_avail}, gpu_pct={gpu_pct}%)"

    t0 = time.perf_counter()
    rc = lib.spes_load(model_path.encode("utf-8"))
    assert rc == 0, f"spes_load failed ({rc}): {model_path}"
    max_seq = lib.spes_seq_len()
    print(f"=== SPES-1 ({backend_desc} | seq_len={max_seq}) ===")
    print(f"Loaded {label} in {(time.perf_counter()-t0)*1000:.0f} ms")

    if repl:
        print("Interactive mode — type your question (or 'quit' to exit).\n")
        try:
            while True:
                q = input("You> ").strip()
                if not q or q.lower() in ("quit", "exit", "/quit"):
                    break
                run_turn(lib, tok, im_end, max_seq, q, args.max_new, rep_pen, temp)
        except (EOFError, KeyboardInterrupt):
            print()
    else:
        print(f"User: {args.prompt}")
        run_turn(lib, tok, im_end, max_seq, args.prompt, args.max_new, rep_pen, temp)

    lib.spes_free()


if __name__ == "__main__":
    main()
