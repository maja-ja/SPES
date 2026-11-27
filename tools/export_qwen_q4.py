#!/usr/bin/env python3
"""
Convert HuggingFace Qwen2.5 (0.5B / 1.5B / 3B / 7B / 14B) BF16 model.safetensors
into SPQ4 (4-bit block quantization, group=32) for SPES-Q4 (13KB ARM64 SDOT engine).

Size: ~0.625 bytes/param -> Qwen2.5-1.5B = ~915 MB, Qwen2.5-14B = ~8.8 GB!
"""

import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile

SPQ4_MAGIC = 0x53505134

FAST_Q4_C = r"""
#include <stdint.h>
#include <math.h>

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

void bf16_to_f32_arr(const uint16_t *src, float *dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(src[i]);
}

void permute_rope_bf16(const uint16_t *src, uint16_t *dst, int64_t n_heads, int64_t head_dim, int64_t cols) {
    int64_t half = head_dim / 2;
    for (int64_t h = 0; h < n_heads; h++) {
        for (int64_t i = 0; i < half; i++) {
            const uint16_t *r0 = src + (h * head_dim + i) * cols;
            const uint16_t *r1 = src + (h * head_dim + half + i) * cols;
            uint16_t *d0 = dst + (h * head_dim + 2 * i) * cols;
            uint16_t *d1 = dst + (h * head_dim + 2 * i + 1) * cols;
            for (int64_t c = 0; c < cols; c++) {
                d0[c] = r0[c];
                d1[c] = r1[c];
            }
        }
    }
}

/* Quantize [rows, cols] (cols % 32 == 0) into:
 *   dst_nib[rows * cols/2]: for each 32-weight group, 16 bytes where
 *     low nibble  = weight[0..15] + 8  (in 0..15)
 *     high nibble = weight[16..31] + 8 (in 0..15)
 *   dst_sc[rows * cols/32]: float32 scale per 32-weight group
 */
void quantize_bf16_q4(const uint16_t *src, uint8_t *dst_nib, float *dst_sc, int64_t rows, int64_t cols) {
    int64_t n_grp = cols / 32;
    for (int64_t r = 0; r < rows; r++) {
        const uint16_t *row = src + r * cols;
        uint8_t *qrow = dst_nib + r * (cols / 2);
        float *srow = dst_sc + r * n_grp;
        for (int64_t g = 0; g < n_grp; g++) {
            const uint16_t *grp = row + g * 32;
            uint8_t *qgrp = qrow + g * 16;
            float mx = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = fabsf(bf16_to_f32(grp[i]));
                if (v > mx) mx = v;
            }
            if (mx < 1e-8f) {
                srow[g] = 1.0f;
                for (int i = 0; i < 16; i++) qgrp[i] = 0x88; // 8 & 8 -> 0 & 0
            } else {
                float sc = mx / 7.0f;
                float inv = 7.0f / mx;
                srow[g] = sc;
                for (int i = 0; i < 16; i++) {
                    int q0 = (int)lrintf(bf16_to_f32(grp[i]) * inv);
                    int q1 = (int)lrintf(bf16_to_f32(grp[i + 16]) * inv);
                    if (q0 > 7) q0 = 7; else if (q0 < -8) q0 = -8;
                    if (q1 > 7) q1 = 7; else if (q1 < -8) q1 = -8;
                    qgrp[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
                }
            }
        }
    }
}
"""


def build_helper(tmp_dir: str):
    c_path = os.path.join(tmp_dir, "q4helper.c")
    so_path = os.path.join(tmp_dir, "libq4helper.dylib")
    with open(c_path, "w") as f:
        f.write(FAST_Q4_C)
    subprocess.check_call(["clang", "-O3", "-dynamiclib", c_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.bf16_to_f32_arr.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.quantize_bf16_q4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.permute_rope_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    return lib


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root_dir, "data", "qwen15")
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(model_dir, "qwen15.spq4")
    seq_len = int(sys.argv[3]) if len(sys.argv) > 3 else 2048

    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    dim = cfg["hidden_size"]
    hidden = cfg["intermediate_size"]
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    vocab = cfg["vocab_size"]
    head_dim = dim // heads
    kv_dim = head_dim * kv_heads
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))

    st_path = os.path.join(model_dir, "model.safetensors")
    with open(st_path, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len
        has_qkv_bias = 1 if "model.layers.0.self_attn.q_proj.bias" in hdr else 0
        print(f"Exporting Q4_0 SPQ4: dim={dim} hidden={hidden} layers={layers} heads={heads} kv={kv_heads} vocab={vocab}")

        def read_raw(name: str) -> bytes:
            s, e = hdr[name]["data_offsets"]
            fin.seek(data_offset + s)
            return fin.read(e - s)

        with tempfile.TemporaryDirectory() as tmp:
            lib = build_helper(tmp)

            def write_f32(fout, name: str, perm_heads: int = 0):
                raw = read_raw(name)
                n = len(raw) // 2
                src = ctypes.create_string_buffer(raw, len(raw))
                if perm_heads > 0:
                    perm = ctypes.create_string_buffer(len(raw))
                    lib.permute_rope_bf16(src, perm, perm_heads, head_dim, 1)
                    src = perm
                dst = (ctypes.c_float * n)()
                lib.bf16_to_f32_arr(src, dst, n)
                fout.write(bytes(dst))

            def write_q4(fout, name: str, rows: int, cols: int, perm_heads: int = 0):
                raw = read_raw(name)
                src = ctypes.create_string_buffer(raw, len(raw))
                if perm_heads > 0:
                    perm = ctypes.create_string_buffer(len(raw))
                    lib.permute_rope_bf16(src, perm, perm_heads, head_dim, cols)
                    src = perm
                qbuf = (ctypes.c_uint8 * (rows * (cols // 2)))()
                sbuf = (ctypes.c_float * (rows * (cols // 32)))()
                lib.quantize_bf16_q4(src, qbuf, sbuf, rows, cols)
                fout.write(bytes(qbuf))
                fout.write(bytes(sbuf))

            with open(out_path, "wb") as fout:
                fout.write(struct.pack(
                    "<9iffi",
                    SPQ4_MAGIC, dim, hidden, layers, heads, kv_heads, vocab, seq_len,
                    has_qkv_bias, rope_theta, rms_eps, 0
                ))
                write_q4(fout, "model.embed_tokens.weight", vocab, dim)
                for l in range(layers):
                    write_f32(fout, f"model.layers.{l}.input_layernorm.weight")
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.self_attn.q_proj.weight", dim, dim, perm_heads=heads)
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.self_attn.k_proj.weight", kv_dim, dim, perm_heads=kv_heads)
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.self_attn.v_proj.weight", kv_dim, dim)
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.self_attn.o_proj.weight", dim, dim)
                if has_qkv_bias:
                    for l in range(layers):
                        write_f32(fout, f"model.layers.{l}.self_attn.q_proj.bias", perm_heads=heads)
                    for l in range(layers):
                        write_f32(fout, f"model.layers.{l}.self_attn.k_proj.bias", perm_heads=kv_heads)
                    for l in range(layers):
                        write_f32(fout, f"model.layers.{l}.self_attn.v_proj.bias")
                for l in range(layers):
                    write_f32(fout, f"model.layers.{l}.post_attention_layernorm.weight")
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.mlp.gate_proj.weight", hidden, dim)
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.mlp.down_proj.weight", dim, hidden)
                for l in range(layers):
                    write_q4(fout, f"model.layers.{l}.mlp.up_proj.weight", hidden, dim)
                write_f32(fout, "model.norm.weight")

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"DONE! Wrote {out_path} ({mb:.2f} MB 4-bit SPQ4)")


if __name__ == "__main__":
    main()
