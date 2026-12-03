#!/usr/bin/env python3
"""Phase H2 Benchmark: Pure ARM64 ASM (libspes_moe.dylib) vs Metal GPU + ARM64 NEON (libspes_hetero_moe.dylib)."""

import ctypes
import os
import struct
import tempfile
import time
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parents[1]
CPU_DYLIB = SPES_ROOT / "build" / "libspes_moe.dylib"
HETERO_DYLIB = SPES_ROOT / "build" / "libspes_hetero_moe.dylib"


def bind_cpu(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.spes_moe_load.argtypes = [ctypes.c_char_p]
    lib.spes_moe_load.restype = ctypes.c_int
    lib.spes_moe_infer.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer.restype = ctypes.c_int
    lib.spes_moe_infer_v2.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_v2.restype = ctypes.c_int
    lib.spes_moe_train_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.spes_moe_train_file.restype = ctypes.c_int
    lib.spes_moe_free.argtypes = []
    lib.spes_moe_free.restype = None
    return lib


def bind_hetero(lib: ctypes.CDLL) -> ctypes.CDLL:
    bind_cpu(lib)
    lib.spes_moe_infer_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_batch.restype = ctypes.c_int
    lib.spes_moe_infer_v2_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_moe_infer_v2_batch.restype = ctypes.c_int
    lib.spes_moe_hetero_gpu_available.argtypes = []
    lib.spes_moe_hetero_gpu_available.restype = ctypes.c_int
    lib.spes_moe_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
    lib.spes_moe_hetero_set_gpu_pct.restype = None
    lib.spes_moe_hetero_device_name.argtypes = []
    lib.spes_moe_hetero_device_name.restype = ctypes.c_char_p
    return lib


def bench_v2_inference(cpu: ctypes.CDLL, het: ctypes.CDLL) -> None:
    ds_path = SPES_ROOT / "data" / "track_a_router_2048.bin"
    spmoe_path = SPES_ROOT / "data" / "track_a_router.spmoe"
    if not (ds_path.exists() and spmoe_path.exists()):
        print("[skip] track_a_router_2048.bin or track_a_router.spmoe missing")
        return

    with open(ds_path, "rb") as f:
        _, _, nt, nte, dim, nr, ntg, edim = struct.unpack("<8I", f.read(32))
        f.seek(32 + nt * dim * 4)
        x_raw = f.read(nte * dim * 4)

    x_buf = (ctypes.c_float * (nte * dim)).from_buffer_copy(x_raw)
    cpu.spes_moe_load(os.fsencode(spmoe_path))
    het.spes_moe_load(os.fsencode(spmoe_path))

    print(f"\n=== 1. Batched Inference Benchmark: track_a_router.spmoe v2 (N={nte}, dim={dim}) ===")
    rp_1 = (ctypes.c_float * nr)()
    tp_1 = (ctypes.c_float * ntg)()
    eb_1 = (ctypes.c_float * edim)()
    rc_1, tc_1 = ctypes.c_int(), ctypes.c_int()

    # Warmup & time pure ASM single-sample loop
    t0 = time.perf_counter()
    for i in range(nte):
        ptr = ctypes.cast(ctypes.addressof(x_buf) + i * dim * 4, ctypes.POINTER(ctypes.c_float))
        cpu.spes_moe_infer_v2(ptr, rp_1, tp_1, eb_1, ctypes.byref(rc_1), ctypes.byref(tc_1), None, None)
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    cpu_sps = nte / (cpu_ms / 1000.0)
    print(f"  Pure ARM64 ASM (libspes_moe.dylib)    : {cpu_ms:7.2f} ms | {cpu_sps:9.1f} samples/s (1.00x)")

    out_rp = (ctypes.c_float * (nte * nr))()
    out_tp = (ctypes.c_float * (nte * ntg))()
    out_eb = (ctypes.c_float * (nte * edim))()
    out_r = (ctypes.c_int * nte)()
    out_t = (ctypes.c_int * nte)()

    for pct in (0, 50, 80, 100):
        het.spes_moe_hetero_set_gpu_pct(pct)
        # Warmup
        het.spes_moe_infer_v2_batch(x_buf, nte, out_rp, out_tp, out_eb, out_r, out_t, None, None)
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            het.spes_moe_infer_v2_batch(x_buf, nte, out_rp, out_tp, out_eb, out_r, out_t, None, None)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        sps = nte / (ms / 1000.0)
        print(f"  Hetero MoE batch (gpu_pct={pct:3d}%)       : {ms:7.2f} ms | {sps:9.1f} samples/s ({sps / cpu_sps:.2f}x)")

    cpu.spes_moe_free()
    het.spes_moe_free()


def bench_training(cpu: ctypes.CDLL, het: ctypes.CDLL) -> None:
    ds_path = SPES_ROOT / "data" / "track_a_router_2048.bin"
    if not ds_path.exists():
        print("[skip] track_a_router_2048.bin missing")
        return

    epochs = 8
    print(f"\n=== 2. Training Benchmark: track_a_router_2048.bin ({epochs} epochs) ===")
    with tempfile.TemporaryDirectory() as tmp:
        out_cpu = Path(tmp) / "cpu.spmoe"
        out_het = Path(tmp) / "het.spmoe"

        acc_cpu = ctypes.c_float(0.0)
        t0 = time.perf_counter()
        cpu.spes_moe_train_file(os.fsencode(ds_path), os.fsencode(out_cpu), epochs, ctypes.byref(acc_cpu))
        cpu_s = time.perf_counter() - t0
        cpu.spes_moe_free()

        for pct in (80, 100):
            het.spes_moe_hetero_set_gpu_pct(pct)
            acc_het = ctypes.c_float(0.0)
            t0 = time.perf_counter()
            het.spes_moe_train_file(os.fsencode(ds_path), os.fsencode(out_het), epochs, ctypes.byref(acc_het))
            het_s = time.perf_counter() - t0
            het.spes_moe_free()
            print(
                f"  [SUMMARY] ASM 8-thread: {cpu_s:.2f}s (best={acc_cpu.value:.2f}%) | "
                f"Hetero gpu_pct={pct}%: {het_s:.2f}s (best={acc_het.value:.2f}%) | "
                f"Speedup: {cpu_s / het_s:.2f}x"
            )


def main() -> None:
    cpu = bind_cpu(ctypes.CDLL(str(CPU_DYLIB)))
    het = bind_hetero(ctypes.CDLL(str(HETERO_DYLIB)))
    dev = het.spes_moe_hetero_device_name().decode("utf-8")
    print(f"[SPES Phase H2 Benchmark] Device: {dev} (gpu_available={het.spes_moe_hetero_gpu_available()})")
    bench_v2_inference(cpu, het)
    bench_training(cpu, het)


if __name__ == "__main__":
    main()
