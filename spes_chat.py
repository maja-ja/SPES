#!/usr/bin/env python3
"""
SPES-Chat — Decode & Talk directly with your Pure ARM64 Assembly Transformer!
Uses zero-dependency Llama-2 tokenizer.bin to encode prompt -> run build/spes_tf
(FP32 NEON) or build/spes_tf_moe (INT8 Hardware-SDOT) -> decode real text!

Usage:
  python3 spes_chat.py "Once upon a time" [steps] [--q8]
"""

import os
import re
import struct
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TOK_PATH = os.path.join(ROOT_DIR, "data", "tokenizer.bin")
FP32_MODEL = os.path.join(ROOT_DIR, "data", "stories15M.bin")
Q8_MODEL = os.path.join(ROOT_DIR, "data", "stories15M.spq8")
BIN_FP32 = os.path.join(ROOT_DIR, "build", "spes_tf")
BIN_Q8 = os.path.join(ROOT_DIR, "build", "spes_tf_moe")


def load_tokenizer(path: str, vocab_size: int = 32000):
    vocab = []
    scores = []
    with open(path, "rb") as f:
        _max_len = struct.unpack("<i", f.read(4))[0]
        for _ in range(vocab_size):
            sc = struct.unpack("<f", f.read(4))[0]
            slen = struct.unpack("<i", f.read(4))[0]
            piece = f.read(slen).decode("utf-8", errors="replace")
            vocab.append(piece)
            scores.append(sc)
    piece_to_id = {p: i for i, p in enumerate(vocab)}
    return vocab, scores, piece_to_id


def encode_bpe(text: str, vocab, scores, piece_to_id) -> list[int]:
    tokens = [1]  # BOS = 1
    if text:
        # Match llama2.c dummy prefix space convention
        if " " + text[0] in piece_to_id:
            pass
        for ch in text:
            if ch in piece_to_id:
                tokens.append(piece_to_id[ch])
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(b + 3)
        # Greedy BPE merge
        while len(tokens) >= 2:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = vocab[tokens[i]] + vocab[tokens[i + 1]]
                mid = piece_to_id.get(merged)
                if mid is not None and scores[mid] > best_score:
                    best_score = scores[mid]
                    best_id = mid
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            tokens.pop(best_idx + 1)
    return tokens


def decode_tokens(tokens: list[int], vocab) -> str:
    parts = []
    for i, t in enumerate(tokens):
        if t == 1:  # BOS
            continue
        if t == 2:  # EOS
            break
        piece = vocab[t]
        if i == 1 and piece.startswith(" "):
            piece = piece[1:]
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            piece = bytes([int(piece[3:5], 16)]).decode("utf-8", errors="replace")
        parts.append(piece)
    return "".join(parts)


def main():
    args = [a for a in sys.argv[1:] if a != "--q8"]
    use_q8 = "--q8" in sys.argv[1:]
    prompt = args[0] if len(args) > 0 else "Once upon a time, a little robot"
    steps = int(args[1]) if len(args) > 1 else 100

    vocab, scores, p2i = load_tokenizer(TOK_PATH)
    prompt_ids = encode_bpe(prompt, vocab, scores, p2i)

    binary = BIN_Q8 if use_q8 else BIN_FP32
    model = Q8_MODEL if use_q8 else FP32_MODEL
    mode = "INT8 Hardware-SDOT (SPES-TF-MoE-Q8)" if use_q8 else "FP32 NEON (SPES-TF)"

    cmd = [binary, model, str(steps)] + [str(t) for t in prompt_ids]
    out = subprocess.check_output(cmd, text=True)

    m_tok = re.search(r"TOKENS:\s*(.*)", out)
    m_perf = re.search(r"PERF:\s*(.*)", out)
    gen_ids = [int(x) for x in m_tok.group(1).strip().split()] if m_tok else []
    text = decode_tokens(gen_ids, vocab)

    print(f"=== SPES Native ARM64 Generation [{mode}] ===")
    print(f"Prompt : {prompt}")
    print(f"Perf   : {m_perf.group(1).strip() if m_perf else ''}")
    print("-" * 60)
    print(text)
    print("-" * 60)


if __name__ == "__main__":
    main()
