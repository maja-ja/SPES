#!/usr/bin/env python3
"""Benchmark libspes_hetero_q4.dylib (Batched Prefill + FP16-Scale Metal Decode) vs libspes_q4.dylib."""

from __future__ import annotations

import argparse
import ctypes
import time
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parent.parent
HETERO_LIB = SPES_ROOT / "build" / "libspes_hetero_q4.dylib"
CPU_LIB = SPES_ROOT / "build" / "libspes_q4.dylib"


def _default_model() -> Path:
    candidates = [
        SPES_ROOT / "data" / "llama32_3b" / "llama32_3b.spq4",
        SPES_ROOT.parent / "SPES_models" / "qwen15" / "qwen15.spq4",
        SPES_ROOT / "data" / "llama31_8b" / "llama31_8b.spq4",
    ]
    for p in candidates:
        try:
            if p.is_file():
                return p
        except PermissionError:
            continue
    raise FileNotFoundError("No .spq4 model found under data/ or ../SPES_models/")


def _bind(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_vocab_size.restype = ctypes.c_int
    lib.spes_seq_len.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.spes_forward.restype = ctypes.c_int
    lib.spes_forward_kv.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.spes_forward_kv.restype = ctypes.c_int
    if hasattr(lib, "spes_prefill_batch"):
        lib.spes_prefill_batch.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.spes_prefill_batch.restype = ctypes.c_int
    lib.spes_free.argtypes = []
    return lib


def _run_bench(lib: ctypes.CDLL, prompt_len: int, decode_steps: int) -> tuple[float, float, float, list[int]]:
    lib.spes_reset_kv()
    prompt_tokens = [1 + (i * 37) % 10000 for i in range(prompt_len)]

    t0 = time.perf_counter()
    if hasattr(lib, "spes_prefill_batch") and prompt_len > 1:
        c_toks = (ctypes.c_int * (prompt_len - 1))(*prompt_tokens[:-1])
        lib.spes_prefill_batch(c_toks, prompt_len - 1, 0)
    else:
        for pos, tok in enumerate(prompt_tokens[:-1]):
            lib.spes_forward_kv(tok, pos)
    next_tok = lib.spes_forward(prompt_tokens[-1], prompt_len - 1, None)
    t1 = time.perf_counter()

    generated = [next_tok]
    pos = prompt_len
    for _ in range(decode_steps - 1):
        next_tok = lib.spes_forward(next_tok, pos, None)
        generated.append(next_tok)
        pos += 1
    t2 = time.perf_counter()

    prefill_tps = prompt_len / max(1e-6, t1 - t0)
    decode_tps = decode_steps / max(1e-6, t2 - t1)
    total_tps = (prompt_len + decode_steps) / max(1e-6, t2 - t0)
    return prefill_tps, decode_tps, total_tps, generated


def _bench_model(model_path: Path, prompt_len: int, decode_steps: int, pcts: list[int]) -> None:
    print(f"\nModel: {model_path} ({model_path.stat().st_size / (1024**3):.2f} GB)")
    print(f"Workload: prefill={prompt_len} tok, decode={decode_steps} tok")

    cpu = _bind(CPU_LIB)
    rc = cpu.spes_load(str(model_path).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"CPU spes_load failed: {rc}")
    try:
        cpu.spes_forward(1, 0, None)
        cpu_pre, cpu_dec, cpu_tot, cpu_gen = _run_bench(cpu, prompt_len, decode_steps)
    finally:
        cpu.spes_free()

    print(
        f"[CPU ASM baseline]  prefill={cpu_pre:6.2f} tok/s | decode={cpu_dec:6.2f} tok/s | total={cpu_tot:6.2f} tok/s"
    )

    het = _bind(HETERO_LIB)
    het.spes_hetero_gpu_available.restype = ctypes.c_int
    het.spes_hetero_gpu_pct.restype = ctypes.c_int
    het.spes_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
    het.spes_hetero_device_name.restype = ctypes.c_char_p

    gpu_avail = het.spes_hetero_gpu_available()
    dev_name = het.spes_hetero_device_name().decode("utf-8")
    print(f"[Hetero device]     gpu_available={gpu_avail} | {dev_name}")

    rc = het.spes_load(str(model_path).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"Hetero spes_load failed: {rc}")
    try:
        het.spes_forward(1, 0, None)
        best_pct = 0
        best_dec = 0.0
        best_pre = 0.0
        print("\n gpu_pct | prefill tok/s | decode tok/s | total tok/s | prefill_x | decode_x")
        print("---------+---------------+--------------+-------------+-----------+---------")
        for pct in pcts:
            het.spes_hetero_set_gpu_pct(pct)
            pre, dec, tot, gen = _run_bench(het, prompt_len, decode_steps)
            pre_x = pre / max(1e-6, cpu_pre)
            dec_x = dec / max(1e-6, cpu_dec)
            if dec > best_dec:
                best_dec = dec
                best_pct = pct
            if pre > best_pre:
                best_pre = pre
            print(
                f"  {pct:4d}%  |     {pre:8.2f}  |    {dec:8.2f}  |   {tot:8.2f}  |   {pre_x:6.2f}x |  {dec_x:6.2f}x"
            )
            if gen[:8] != cpu_gen[:8]:
                print(f"    CPU first 8: {cpu_gen[:8]}")
                print(f"    HET first 8: {gen[:8]}")
        print(
            f"\nPeak prefill: {best_pre:.2f} tok/s ({best_pre / max(1e-6, cpu_pre):.2f}x) | "
            f"Best decode: gpu_pct={best_pct}% -> {best_dec:.2f} tok/s ({best_dec / max(1e-6, cpu_dec):.2f}x)"
        )
    finally:
        het.spes_free()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SPES Metal GPU + ARM64 CPU Q4 co-execution")
    parser.add_argument("--model", type=Path, default=None, help="Path to .spq4 model file")
    parser.add_argument("--prompt-len", type=int, default=64, help="Prompt prefill tokens")
    parser.add_argument("--decode-steps", type=int, default=24, help="Autoregressive decode tokens")
    parser.add_argument("--pcts", default="0,65,80,100", help="Comma-separated GPU percentage sweep list")
    parser.add_argument("--include-8b", action="store_true", help="Include llama31_8b.spq4 benchmark (enabled by default)")
    parser.add_argument("--no-8b", action="store_true", help="Skip llama31_8b.spq4 benchmark")
    args = parser.parse_args()

    pcts = [int(x.strip()) for x in args.pcts.split(",") if x.strip()]
    model_path = args.model or _default_model()
    _bench_model(model_path, args.prompt_len, args.decode_steps, pcts)

    if not args.no_8b:
        m8b = SPES_ROOT / "data" / "llama31_8b" / "llama31_8b.spq4"
        if m8b.is_file() and m8b.resolve() != model_path.resolve():
            _bench_model(m8b, args.prompt_len, 16, [0, 80, 100])


if __name__ == "__main__":
    main()
