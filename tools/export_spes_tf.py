#!/usr/bin/env python3
"""
Convert a standard llama2.c / SPES-TF fp32 checkpoint (.bin) into
SPES-TF-MoE-Q8 (.spq8) per-row INT8 format for ARM64 Hardware-SDOT acceleration.

Reduces model size ~4x and accelerates memory-bound inference via ARMv8.2-A SDOT.
Usage:
  python3 tools/export_spes_tf.py <input_fp32.bin> <output_int8.spq8>
"""

from array import array
import os
import struct
import sys

SPQ8_MAGIC = 0x53505138


def read_f32(f, count: int) -> array:
    a = array("f")
    a.frombytes(f.read(count * 4))
    return a


def quantize_and_write(fout, arr: array, rows: int, cols: int):
    qbytes = bytearray(rows * cols)
    scales = array("f", [0.0]) * rows
    for r in range(rows):
        base = r * cols
        mx = 0.0
        for c in range(cols):
            v = abs(arr[base + c])
            if v > mx:
                mx = v
        if mx < 1e-8:
            scales[r] = 1.0
            continue
        scales[r] = mx / 127.0
        inv = 127.0 / mx
        for c in range(cols):
            q = int(round(arr[base + c] * inv))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            qbytes[base + c] = q & 0xFF
    fout.write(qbytes)
    fout.write(scales.tobytes())


def convert_fp32_to_spq8(in_path: str, out_path: str):
    with open(in_path, "rb") as fin:
        dim, hidden, layers, heads, kv_heads, vocab_hdr, seq_len = struct.unpack("<7i", fin.read(28))
        shared_cls = vocab_hdr > 0
        vocab = abs(vocab_hdr)
        head_dim = dim // heads
        kv_dim = head_dim * kv_heads

        tok_emb = read_f32(fin, vocab * dim)
        rms_att = read_f32(fin, layers * dim)
        wq = [read_f32(fin, dim * dim) for _ in range(layers)]
        wk = [read_f32(fin, kv_dim * dim) for _ in range(layers)]
        wv = [read_f32(fin, kv_dim * dim) for _ in range(layers)]
        wo = [read_f32(fin, dim * dim) for _ in range(layers)]
        rms_ffn = read_f32(fin, layers * dim)
        w1 = [read_f32(fin, hidden * dim) for _ in range(layers)]
        w2 = [read_f32(fin, dim * hidden) for _ in range(layers)]
        w3 = [read_f32(fin, hidden * dim) for _ in range(layers)]
        rms_final = read_f32(fin, dim)
        wcls = tok_emb if shared_cls else read_f32(fin, vocab * dim)

    with open(out_path, "wb") as fout:
        fout.write(struct.pack("<9i", SPQ8_MAGIC, dim, hidden, layers, heads, kv_heads, vocab, seq_len, 1))
        fout.write(tok_emb.tobytes())
        fout.write(rms_att.tobytes())
        for m in wq:
            quantize_and_write(fout, m, dim, dim)
        for m in wk:
            quantize_and_write(fout, m, kv_dim, dim)
        for m in wv:
            quantize_and_write(fout, m, kv_dim, dim)
        for m in wo:
            quantize_and_write(fout, m, dim, dim)
        fout.write(rms_ffn.tobytes())
        for m in w1:
            quantize_and_write(fout, m, hidden, dim)
        for m in w2:
            quantize_and_write(fout, m, dim, hidden)
        for m in w3:
            quantize_and_write(fout, m, hidden, dim)
        fout.write(rms_final.tobytes())
        quantize_and_write(fout, wcls, vocab, dim)

    in_mb = os.path.getsize(in_path) / (1024 * 1024)
    out_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Converted {in_path} ({in_mb:.2f} MB fp32) -> {out_path} ({out_mb:.2f} MB INT8 SPQ8, {in_mb/out_mb:.2f}x smaller)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 tools/export_spes_tf.py <input_fp32.bin> <output_int8.spq8>")
        sys.exit(1)
    convert_fp32_to_spq8(sys.argv[1], sys.argv[2])
