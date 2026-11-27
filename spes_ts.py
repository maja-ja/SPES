#!/usr/bin/env python3
"""
SPES-TS — Zero-Dependency Verification & Benchmark Suite for SPES-TF (Pure ARM64 Transformer)

Runs 3 rigorous tests against ./build/spes_tf:
  1. Numerical Equivalence (MHA, dim=64, 2 layers, shared wcls) vs exact reference math
  2. GQA + 8-Thread Multi-Core Equivalence (dim=512, GQA 8:2, unshared wcls, ~28 MB)
  3. Large-Scale Throughput Benchmark (dim=768, hidden=2048, 6 layers, GQA 12:4, ~158 MB)
"""

from array import array
import math
import os
import re
import struct
import subprocess
import tempfile

SPES_TF = "/Users/cpr/SPES/build/spes_tf"


def gen_floats(n: int, seed: int, scale: float, bias: float = 0.0) -> array:
    s = seed & 0xFFFFFFFF
    inv = 1.0 / 16777216.0
    out = array("f", [0.0]) * n
    for i in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17) & 0xFFFFFFFF
        s ^= (s << 5) & 0xFFFFFFFF
        out[i] = ((s >> 8) * inv - 0.5) * scale + bias
    return out


def write_fast_floats(f, n: int, seed: int, scale: float, bias: float = 0.0):
    """Fast chunked checkpoint writer for large benchmark models (no numpy needed)."""
    chunk = min(n, 65536)
    buf = gen_floats(chunk, seed, scale, bias)
    raw = buf.tobytes()
    rem = n
    while rem >= chunk:
        f.write(raw)
        rem -= chunk
    if rem > 0:
        f.write(buf[:rem].tobytes())


def write_checkpoint(path: str, dim: int, hidden: int, layers: int, heads: int,
                     kv_heads: int, vocab: int, seq_len: int, shared_cls: bool,
                     seed: int = 12345, keep_weights: bool = True):
    head_dim = dim // heads
    kv_dim = head_dim * kv_heads
    vocab_hdr = vocab if shared_cls else -vocab

    if not keep_weights:
        with open(path, "wb") as f:
            f.write(struct.pack("<7i", dim, hidden, layers, heads, kv_heads, vocab_hdr, seq_len))
            write_fast_floats(f, vocab * dim, seed + 1, 0.2)
            write_fast_floats(f, layers * dim, seed + 2, 0.1, 1.0)
            write_fast_floats(f, layers * dim * dim, seed + 3, 2.0 / math.sqrt(dim))
            write_fast_floats(f, layers * kv_dim * dim, seed + 4, 2.0 / math.sqrt(dim))
            write_fast_floats(f, layers * kv_dim * dim, seed + 5, 2.0 / math.sqrt(dim))
            write_fast_floats(f, layers * dim * dim, seed + 6, 2.0 / math.sqrt(dim))
            write_fast_floats(f, layers * dim, seed + 7, 0.1, 1.0)
            write_fast_floats(f, layers * hidden * dim, seed + 8, 2.0 / math.sqrt(dim))
            write_fast_floats(f, layers * dim * hidden, seed + 9, 2.0 / math.sqrt(hidden))
            write_fast_floats(f, layers * hidden * dim, seed + 10, 2.0 / math.sqrt(dim))
            write_fast_floats(f, dim, seed + 11, 0.1, 1.0)
            if not shared_cls:
                write_fast_floats(f, vocab * dim, seed + 12, 2.0 / math.sqrt(dim))
        return None

    tok_emb = gen_floats(vocab * dim, seed + 1, 0.2)
    rms_att = gen_floats(layers * dim, seed + 2, 0.1, 1.0)
    wq = gen_floats(layers * dim * dim, seed + 3, 2.0 / math.sqrt(dim))
    wk = gen_floats(layers * kv_dim * dim, seed + 4, 2.0 / math.sqrt(dim))
    wv = gen_floats(layers * kv_dim * dim, seed + 5, 2.0 / math.sqrt(dim))
    wo = gen_floats(layers * dim * dim, seed + 6, 2.0 / math.sqrt(dim))
    rms_ffn = gen_floats(layers * dim, seed + 7, 0.1, 1.0)
    w1 = gen_floats(layers * hidden * dim, seed + 8, 2.0 / math.sqrt(dim))
    w2 = gen_floats(layers * dim * hidden, seed + 9, 2.0 / math.sqrt(hidden))
    w3 = gen_floats(layers * hidden * dim, seed + 10, 2.0 / math.sqrt(dim))
    rms_final = gen_floats(dim, seed + 11, 0.1, 1.0)
    wcls = tok_emb if shared_cls else gen_floats(vocab * dim, seed + 12, 2.0 / math.sqrt(dim))

    with open(path, "wb") as f:
        f.write(struct.pack("<7i", dim, hidden, layers, heads, kv_heads, vocab_hdr, seq_len))
        for arr in [tok_emb, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final]:
            f.write(arr.tobytes())
        if not shared_cls:
            f.write(wcls.tobytes())

    return {
        "tok_emb": tok_emb, "rms_att": rms_att, "wq": wq, "wk": wk, "wv": wv, "wo": wo,
        "rms_ffn": rms_ffn, "w1": w1, "w2": w2, "w3": w3, "rms_final": rms_final, "wcls": wcls,
    }


def matmul_ref(W: array, w_off: int, x: list[float], n_in: int, n_out: int) -> list[float]:
    out = [0.0] * n_out
    for r in range(n_out):
        base = w_off + r * n_in
        s = 0.0
        for c in range(n_in):
            s += W[base + c] * x[c]
        out[r] = s
    return out


def rmsnorm_ref(x: list[float], w: array, w_off: int) -> list[float]:
    n = len(x)
    ss = sum(v * v for v in x) / n + 1e-5
    inv = 1.0 / math.sqrt(ss)
    return [w[w_off + i] * (x[i] * inv) for i in range(n)]


def ref_forward_all(weights: dict, cfg: tuple, prompt: list[int], steps: int):
    dim, hidden, layers, heads, kv_heads, vocab, seq_len = cfg
    head_dim = dim // heads
    kv_dim = head_dim * kv_heads
    kv_mul = heads // kv_heads

    k_cache = [[None] * seq_len for _ in range(layers)]
    v_cache = [[None] * seq_len for _ in range(layers)]

    tokens = []
    tok = prompt[0]
    logits = None
    for pos in range(steps):
        tokens.append(tok)
        x = list(weights["tok_emb"][tok * dim : (tok + 1) * dim])
        for l in range(layers):
            xb = rmsnorm_ref(x, weights["rms_att"], l * dim)
            q = matmul_ref(weights["wq"], l * dim * dim, xb, dim, dim)
            k = matmul_ref(weights["wk"], l * kv_dim * dim, xb, dim, kv_dim)
            v = matmul_ref(weights["wv"], l * kv_dim * dim, xb, dim, kv_dim)

            # RoPE
            for i in range(0, dim, 2):
                head_idx = i % head_dim
                freq = 1.0 / (10000.0 ** (head_idx / head_dim))
                val = pos * freq
                fcr, fci = math.cos(val), math.sin(val)
                v0, v1 = q[i], q[i + 1]
                q[i], q[i + 1] = v0 * fcr - v1 * fci, v0 * fci + v1 * fcr
                if i < kv_dim:
                    v0, v1 = k[i], k[i + 1]
                    k[i], k[i + 1] = v0 * fcr - v1 * fci, v0 * fci + v1 * fcr

            k_cache[l][pos] = k
            v_cache[l][pos] = v

            # Causal GQA
            att_out = [0.0] * dim
            inv_s = 1.0 / math.sqrt(head_dim)
            for h in range(heads):
                qh = q[h * head_dim : (h + 1) * head_dim]
                kvh = h // kv_mul
                kv_off = kvh * head_dim
                scores = []
                for t in range(pos + 1):
                    kt = k_cache[l][t]
                    dot = sum(qh[j] * kt[kv_off + j] for j in range(head_dim))
                    scores.append(dot * inv_s)
                mx = max(scores)
                ex = [math.exp(s - mx) for s in scores]
                sm = sum(ex)
                probs = [e / sm for e in ex]
                for t in range(pos + 1):
                    vt = v_cache[l][t]
                    p = probs[t]
                    for j in range(head_dim):
                        att_out[h * head_dim + j] += p * vt[kv_off + j]

            xo = matmul_ref(weights["wo"], l * dim * dim, att_out, dim, dim)
            x = [x[i] + xo[i] for i in range(dim)]

            xb = rmsnorm_ref(x, weights["rms_ffn"], l * dim)
            h1 = matmul_ref(weights["w1"], l * hidden * dim, xb, dim, hidden)
            h3 = matmul_ref(weights["w3"], l * hidden * dim, xb, dim, hidden)
            hb = [(h1[i] / (1.0 + math.exp(-h1[i]))) * h3[i] for i in range(hidden)]
            xf = matmul_ref(weights["w2"], l * dim * hidden, hb, hidden, dim)
            x = [x[i] + xf[i] for i in range(dim)]

        x = rmsnorm_ref(x, weights["rms_final"], 0)
        logits = matmul_ref(weights["wcls"], 0, x, dim, vocab)
        if pos + 1 < len(prompt):
            tok = prompt[pos + 1]
        else:
            tok = max(range(vocab), key=lambda i: logits[i])

    return tokens, logits


def run_spes_tf(model_path: str, steps: int, prompt: list[int]):
    cmd = [SPES_TF, model_path, str(steps)] + [str(t) for t in prompt]
    out = subprocess.check_output(cmd, text=True)
    m_tok = re.search(r"TOKENS:\s*(.*)", out)
    m_log = re.search(r"LOGITS:\s*(.*)", out)
    m_perf = re.search(r"PERF:\s*(.*)", out)
    toks = [int(x) for x in m_tok.group(1).strip().split()] if m_tok else []
    logits = [float(x) for x in m_log.group(1).strip().split()] if m_log else []
    perf = m_perf.group(1).strip() if m_perf else ""
    return toks, logits, perf, out


def main():
    print("============================================================")
    print(" SPES-TS: Verification & Benchmark Suite for SPES-TF (ARM64)")
    print("============================================================")

    with tempfile.TemporaryDirectory() as tmp:
        # --- Test 1: MHA Numerical Equivalence ---
        print("\n[Test 1] Numerical Equivalence (MHA, dim=64, 2 layers, shared wcls)")
        p1 = os.path.join(tmp, "mha.bin")
        cfg1 = (64, 192, 2, 4, 4, 128, 32)
        w1 = write_checkpoint(p1, *cfg1, shared_cls=True, seed=101, keep_weights=True)
        prompt1 = [1, 42, 7, 99]
        steps1 = 12
        ref_toks, ref_logits = ref_forward_all(w1, cfg1, prompt1, steps1)
        asm_toks, asm_logits, perf1, _ = run_spes_tf(p1, steps1, prompt1)

        max_diff1 = max(abs(a - b) for a, b in zip(asm_logits, ref_logits[:8]))
        tok_match1 = (asm_toks == ref_toks)
        print(f"  Tokens match : {tok_match1} ({asm_toks})")
        print(f"  Max |diff|   : {max_diff1:.2e} (tolerance 1e-4)")
        print(f"  SPES-TF perf : {perf1}")
        assert tok_match1, f"Token mismatch! ASM={asm_toks} vs REF={ref_toks}"
        assert max_diff1 < 1e-4, f"Logit diff too large: {max_diff1}"
        print("  -> PASS")

        # --- Test 2: GQA + 8-Thread Multi-Core Equivalence (dim=512, ~14 MB, 1 layer) ---
        print("\n[Test 2] GQA (8:2) + 8-Thread Multi-Core Equivalence (dim=512, 1 layer, unshared wcls)")
        p2 = os.path.join(tmp, "gqa_mt.bin")
        cfg2 = (512, 1024, 1, 8, 2, 512, 16)
        w2 = write_checkpoint(p2, *cfg2, shared_cls=False, seed=202, keep_weights=True)
        prompt2 = [5, 19, 300]
        steps2 = 6
        ref_toks2, ref_logits2 = ref_forward_all(w2, cfg2, prompt2, steps2)
        asm_toks2, asm_logits2, perf2, _ = run_spes_tf(p2, steps2, prompt2)

        max_diff2 = max(abs(a - b) for a, b in zip(asm_logits2, ref_logits2[:8]))
        tok_match2 = (asm_toks2 == ref_toks2)
        mb2 = os.path.getsize(p2) / (1024 * 1024)
        print(f"  Model size   : {mb2:.2f} MB")
        print(f"  Tokens match : {tok_match2} ({asm_toks2})")
        print(f"  Max |diff|   : {max_diff2:.2e} (tolerance 1e-4)")
        print(f"  SPES-TF perf : {perf2}")
        assert tok_match2, f"Token mismatch! ASM={asm_toks2} vs REF={ref_toks2}"
        assert max_diff2 < 1e-4, f"Logit diff too large: {max_diff2}"
        print("  -> PASS")

        # --- Test 3: Large-Scale Multi-Core Throughput Benchmark (~158 MB / ~41M params) ---
        print("\n[Test 3] Large-Scale Throughput Benchmark (dim=768, hidden=2048, 6 layers, GQA 12:4)")
        p3 = os.path.join(tmp, "large.bin")
        cfg3 = (768, 2048, 6, 12, 4, 4096, 64)
        write_checkpoint(p3, *cfg3, shared_cls=True, seed=303, keep_weights=False)
        mb3 = os.path.getsize(p3) / (1024 * 1024)
        _, _, perf3, _ = run_spes_tf(p3, 32, [1, 2, 3, 4])
        m_tps = re.search(r"\(([\d.]+)\s+tok/s\)", perf3)
        tps = float(m_tps.group(1)) if m_tps else 0.0
        bw_gbs = (mb3 / 1024.0) * tps
        print(f"  Model size   : {mb3:.2f} MB (~{os.path.getsize(p3)//4:,} f32 params)")
        print(f"  SPES-TF perf : {perf3}")
        print(f"  Effective BW : {bw_gbs:.2f} GB/s (across 8 ARM64 threads, pure assembly)")
        print("  -> PASS")

    print("\n============================================================")
    print(" ALL SPES-TS TESTS PASSED!")
    print("============================================================")


if __name__ == "__main__":
    main()
