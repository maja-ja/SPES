#!/usr/bin/env python3
"""
SPES-Qwen Chat — Talk in Traditional Chinese / English / Math directly with
Qwen2.5-0.5B-Instruct running on your 12KB Pure ARM64 Hardware-SDOT library!

Zero external packages (pure Python stdlib Byte-Level BPE + ctypes -> libspes_qwen.dylib).
Usage:
  python3 spes_qwen_chat.py "用繁體中文簡短解釋什麼是催化劑？" [max_new_tokens]
"""

import ctypes
import json
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(ROOT_DIR, "build", "libspes_qwen.dylib")
MODEL_DIR = os.path.join(ROOT_DIR, "data", "qwen05")
SPQ9_PATH = os.path.join(MODEL_DIR, "qwen05.spq9")
TOK_PATH = os.path.join(MODEL_DIR, "tokenizer.json")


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

    def encode_chat(self, user_prompt: str, system: str = "你是一個精準簡潔的繁體中文AI助理。") -> list[int]:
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


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "用繁體中文兩句話解釋什麼是催化劑？"
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 80

    tok = QwenBPE(TOK_PATH)
    im_end = tok.added["<|im_end|>"]
    prompt_ids = tok.encode_chat(prompt)

    lib = ctypes.CDLL(LIB_PATH)
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.spes_forward.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_free.argtypes = []

    t0 = time.perf_counter()
    rc = lib.spes_load(SPQ9_PATH.encode("utf-8"))
    assert rc == 0, f"spes_load failed: {rc}"
    print(f"=== SPES-Qwen (12KB Pure ARM64 SDOT Library) ===")
    print(f"Loaded Qwen2.5-0.5B INT8 in {(time.perf_counter()-t0)*1000:.0f} ms | Prompt tokens: {len(prompt_ids)}")
    print(f"User: {prompt}\nSPES-Qwen: ", end="", flush=True)

    # Prefill prompt
    t_gen = time.perf_counter()
    next_tok = 0
    for pos, tid in enumerate(prompt_ids):
        next_tok = lib.spes_forward(tid, pos, None)

    # Autoregressive decode
    gen_ids = []
    pos = len(prompt_ids)
    for _ in range(max_new):
        if next_tok == im_end:
            break
        gen_ids.append(next_tok)
        next_tok = lib.spes_forward(next_tok, pos, None)
        pos += 1

    dt = time.perf_counter() - t_gen
    total_toks = len(prompt_ids) + len(gen_ids)
    print(tok.decode(gen_ids))
    print(f"\n[Perf: {len(gen_ids)} new tokens ({total_toks} total) in {dt:.2f} s -> {total_toks/dt:.2f} tok/s]")
    lib.spes_free()


if __name__ == "__main__":
    main()
