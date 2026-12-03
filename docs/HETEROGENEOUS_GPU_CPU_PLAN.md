# SPES Heterogeneous GPU + CPU Architecture Plan (No Longer CPU-Only)

## 1. Why CPU-Only Hit a Wall (Measured on Apple M4 16 GB)

Empirical benchmarks on our K-9 knowledge card generation workload (`Llama-3.1-8B Q4_0` and `Qwen2.5-1.5B Q4_0` via `libspes_q4.dylib`) confirmed the exact limits of single-device CPU-only execution:

- **Bandwidth Ceiling**: On Apple M4 unified memory (`~120 GB/s` peak), 4 ARM64 CPU P-cores executing `ARMv8.2-A SDOT` saturate at **`~65–70 GB/s`**, leaving **`~45–50 GB/s`** of memory bandwidth completely idle when the Metal GPU sits unused.
- **Per-Token Latency on Larger Models**: `llama31_8b.spq4` runs at **`9.98–12.03 tok/s`** CPU-only (`~131s` for a single K-9 card), making 1,810-card offline batch runs prohibitively slow (~65+ hours sequentially).
- **Platform Scope**: SPES is designed not only for Apple Silicon (macOS/iOS) but also cross-platform servers and desktops (Linux/Windows with NVIDIA CUDA, AMD/Intel Vulkan Compute, or AVX-VNNI CPUs).

---

## 2. Core Heterogeneous Architecture: Zero-Copy Split Co-Execution

Instead of choosing "either CPU or GPU", SPES splits every memory-bound GEMV/GEMM operator concurrently across **GPU + CPU** on the exact same weight tensor:

```text
                ┌──────────────────────────────────────────┐
                │   SPES Compute Dispatch (Q4_0 / Q8 / FP) │
                └────────────────────┬─────────────────────┘
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼ (rows [0 .. gpu_rows))                                ▼ (rows [gpu_rows .. n_out))
┌─────────────────────────────┐                        ┌─────────────────────────────┐
│   GPU Compute Backend       │                        │   CPU SIMD Backend          │
│ • Apple: Metal SIMD-Group   │  Shared Zero-Copy RAM  │ • ARM64: NEON + DotProd SDOT│
│   (`MTLResourceStorageShared│ ◄────────────────────► │ • x86_64: AVX2 / AVX-VNNI   │
│ • Linux/Win: CUDA / Vulkan  │   Disjoint row writes  │ • Persistent thread pool    │
└─────────────────────────────┘                        └─────────────────────────────┘
```

### Key Architectural Invariants
1. **Zero-Copy Shared Weight Pool**: `.spq4` / `.spq9` / `.spmoe` model weights are loaded directly into `MTLResourceStorageModeShared` (`buf_weights`) on Apple Silicon (or pinned host/device staging buffers on discrete GPUs), avoiding double memory residency inside 16 GB unified memory.
2. **Disjoint Row Partitioning (`gpu_pct`)**: Every large matrix projection (`wq`, `wo`, `w1`, `w2`, `w3`, `lm_head`) sends `[0, gpu_rows)` to the GPU command buffer asynchronously while CPU worker threads execute `[gpu_rows, n_out)` concurrently on `buf_out`. Disjoint row offsets eliminate lock/atomic contention.
3. **Multi-Dispatch Command Batching**: Independent projections sharing the same quantized activation input `qx` (`Q/K/V` in attention, and `W1/W3` in SwiGLU FFN) are encoded into a **single GPU command buffer** before `[cb commit]`, cutting kernel submission latency by 2x–3x.
4. **Tiny-Matrix Threshold & Graceful Fallback**:
   - Matrices with `< 256` output rows (or tiny KV heads when `gpu_rows < 64`) execute pure CPU `SDOT` to avoid GPU launch overhead.
   - If no GPU runtime is available (e.g., restricted sandbox, headless CI, `SPES_GPU_PCT=0`), SPES automatically routes 100% of rows to the persistent CPU worker pool with identical numerical ABI.

---

## 3. Phased Execution Roadmap

### Phase H1 (This Change): Apple Silicon Metal GPU + ARM64 SDOT Inference (`libspes_hetero_q4.dylib`)
- Implement `spes_hetero_q4.m` matching the exact `.spq4` format (`0x53505134`) and `include/spes.h` C ABI.
- Implement Metal SIMD-group `matmul_q4_range` kernel (32-thread `simd_sum`, 4-byte aligned nibble unpack matching `dot_q4_sdot`).
- Batch `wq/wk/wv` (3 dispatches/CB) and `w1/w3` (2 dispatches/CB) with concurrent 4-P-core ARM64 `vdotq_s32` execution.
- Expose runtime controls (`spes_hetero_gpu_available`, `spes_hetero_gpu_pct`, `spes_hetero_set_gpu_pct`, `spes_hetero_device_name`) and wire into `/Volumes/512/自己用/backend/services/spes_pipeline_bridge.py`.

### Phase H2: Heterogeneous Sparse MoE + Training (`spes_moe` GPU+CPU)
- Port `spes_moe.s` dense expert GEMM (`top-2` active experts, batch mini-batch training forward/backward) to a shared `MTLBuffer` / Vulkan compute pass while CPU updates router gate and sparse gradient scatter.
- Add multi-sequence **batched prefill** (`[seq_tile, n_in] @ [n_out, n_in]^T`) using Metal `simdgroup_matrix` / Tensor Cores so prompt ingestion scales to hundreds of tokens/s.

### Phase H3: Non-Apple Cross-Platform Backends (CUDA + Vulkan Compute + x86 AVX-VNNI)
- Introduce a minimal `spes_hal.h` device interface (`alloc_shared`, `dispatch_q4_range`, `sync`):
  - **NVIDIA Linux/Windows**: CUDA PTX / `__dp4a` INT8/Q4 warp-reduce kernel.
  - **Cross-vendor Linux/Windows (AMD/Intel/Qualcomm)**: Vulkan SPIR-V subgroup-add compute shader (`VK_KHR_shader_integer_dot_product`).
  - **x86_64 CPU sibling**: `_mm256_dpbusd_epi32` (`AVX-VNNI`) / `AVX2` fallback replacing ARM64 `SDOT` when building outside `arm64`.
