#!/usr/bin/env python3
"""
Convert HuggingFace Qwen2.5 (0.5B / 1.5B / 3B / 7B) model.safetensors -> SPQ9 INT8
for SPES-Qwen (12KB pure ARM64 Hardware-SDOT library: build/libspes_qwen.dylib).

Handles:
  - Direct safetensors parsing (zero torch/safetensors dependency!)
  - BF16 -> FP32 + Split-Half RoPE -> Interleaved RoPE permutation on wq/wk/bq/bk
  - Ultra-fast per-row INT8 quantization via clang -O3 helper (< 1 sec for 0.5B!)
"""

import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile

SPQ9_MAGIC = 0x53505139

FAST_QUANT_C = r"""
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

void quantize_bf16_rows(const uint16_t *src, int8_t *dst_q, float *dst_s, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++) {
        const uint16_t *row = src + r * cols;
        int8_t *qrow = dst_q + r * cols;
        float mx = 0.0f;
        for (int64_t c = 0; c < cols; c++) {
            float v = fabsf(bf16_to_f32(row[c]));
            if (v > mx) mx = v;
        }
        if (mx < 1e-8f) {
            dst_s[r] = 1.0f;
            for (int64_t c = 0; c < cols; c++) qrow[c] = 0;
        } else {
            float sc = mx / 127.0f;
            float inv = 127.0f / mx;
            dst_s[r] = sc;
            for (int64_t c = 0; c < cols; c++) {
                float v = bf16_to_f32(row[c]) * inv;
                int q = (int)lrintf(v);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qrow[c] = (int8_t)q;
            }
        }
    }
}

/* Permute rows of [n_heads * head_dim, cols] from HF split-half to interleaved RoPE */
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
"""


def build_helper(tmp_dir: str):
    c_path = os.path.join(tmp_dir, "qhelper.c")
    so_path = os.path.join(tmp_dir, "libqhelper.dylib")
    with open(c_path, "w") as f:
        f.write(FAST_QUANT_C)
    subprocess.check_call(["clang", "-O3", "-dynamiclib", c_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.bf16_to_f32_arr.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.quantize_bf16_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.permute_rope_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    return lib


def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root_dir, "data", "qwen05")
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(model_dir, "qwen05.spq9")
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
        print(f"Exporting Qwen2.5: dim={dim} hidden={hidden} layers={layers} heads={heads} kv={kv_heads} vocab={vocab} qkv_bias={has_qkv_bias} rope_theta={rope_theta}")

        def read_raw(name: str) -> bytes:
            info = hdr[name]
            assert info["dtype"] == "BF16", f"Expected BF16 for {name}, got {info['dtype']}"
            s, e = info["data_offsets"]
            fin.seek(data_offset + s)
            return fin.read(e - s)

        with tempfile.TemporaryDirectory() as tmp:
            lib = build_helper(tmp)

            def write_f32_tensor(fout, name: str, perm_heads: int = 0):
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

            def write_q8_tensor(fout, name: str, rows: int, cols: int, perm_heads: int = 0):
                raw = read_raw(name)
                src = ctypes.create_string_buffer(raw, len(raw))
                if perm_heads > 0:
                    perm = ctypes.create_string_buffer(len(raw))
                    lib.permute_rope_bf16(src, perm, perm_heads, head_dim, cols)
                    src = perm
                qbuf = (ctypes.c_int8 * (rows * cols))()
                sbuf = (ctypes.c_float * rows)()
                lib.quantize_bf16_rows(src, qbuf, sbuf, rows, cols)
                fout.write(bytes(qbuf))
                fout.write(bytes(sbuf))

            with open(out_path, "wb") as fout:
                fout.write(struct.pack(
                    "<9iffi",
                    SPQ9_MAGIC, dim, hidden, layers, heads, kv_heads, vocab, seq_len,
                    has_qkv_bias, rope_theta, rms_eps, 0
                ))
                # Shared INT8 embed_tokens & lm_head
                print("  [1/6] Quantizing shared embed_tokens / lm_head (INT8)...")
                write_q8_tensor(fout, "model.embed_tokens.weight", vocab, dim)

                print("  [2/6] Exporting rms_att...")
                for l in range(layers):
                    write_f32_tensor(fout, f"model.layers.{l}.input_layernorm.weight")

                print("  [3/6] Quantizing Q/K/V/O (with HF->Interleaved RoPE permutation)...")
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.self_attn.q_proj.weight", dim, dim, perm_heads=heads)
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.self_attn.k_proj.weight", kv_dim, dim, perm_heads=kv_heads)
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.self_attn.v_proj.weight", kv_dim, dim)
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.self_attn.o_proj.weight", dim, dim)

                if has_qkv_bias:
                    print("  [4/6] Exporting QKV biases (with RoPE permutation on bq/bk)...")
                    for l in range(layers):
                        write_f32_tensor(fout, f"model.layers.{l}.self_attn.q_proj.bias", perm_heads=heads)
                    for l in range(layers):
                        write_f32_tensor(fout, f"model.layers.{l}.self_attn.k_proj.bias", perm_heads=kv_heads)
                    for l in range(layers):
                        write_f32_tensor(fout, f"model.layers.{l}.self_attn.v_proj.bias")

                print("  [5/6] Quantizing SwiGLU FFN (w1/w2/w3)...")
                for l in range(layers):
                    write_f32_tensor(fout, f"model.layers.{l}.post_attention_layernorm.weight")
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.mlp.gate_proj.weight", hidden, dim)
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.mlp.down_proj.weight", dim, hidden)
                for l in range(layers):
                    write_q8_tensor(fout, f"model.layers.{l}.mlp.up_proj.weight", hidden, dim)

                print("  [6/6] Exporting final norm...")
                write_f32_tensor(fout, "model.norm.weight")

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"DONE! Wrote {out_path} ({mb:.2f} MB INT8 SPQ9)")


if __name__ == "__main__":
    main()
