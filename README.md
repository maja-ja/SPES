# SPES — Pure Native ARM64 Assembly Neural Network & Transformer Engine

**Zero PyTorch. Zero C compute code. Zero ML frameworks.**  
SPES is a bare-metal neural network, Sparse Mixture-of-Experts (MoE), and Llama/Qwen2.5 Transformer engine handwritten in **Apple Silicon ARM64 assembly** (`NEON` + `ARMv8.2-A DotProd SDOT` + 8-thread POSIX parallelism).

Compiled into a **12 KB–15 KB static library (`libspes_qwen.a` / `libspes.a`)**, it runs real open-weight LLMs (`Qwen2.5-0.5B-Instruct`, `TinyStories-15M`) completely offline on macOS Apple Silicon and iOS/iPhone CPUs, and saturates **~70 GB/s** of CPU memory bandwidth on 70B-scale Transformer layers.

---

## Highlights & Verified Benchmarks (Apple Silicon, 16 GB RAM, CPU-only)

| Engine / Binary | Architecture & Precision | Library / Model Size | Measured Performance | Numerical Verification (`SPES-TS`) |
|---|---|---|---|---|
| `spes_tf.s` (`SPES-TF`) | Llama FP32, 16-wide NEON, 8 threads | `stories15M.bin` (58 MB) | **911.66 tok/s** | Max logit diff **`4.43e-07`** |
| `spes_lib.s` (`libspes.a`) | Llama / MoE INT8 Hardware `SDOT`, 8 threads | **15 KB lib** + `stories15M.spq8` | **2,669.9 tok/s** (30 ms / 80 tok) | Max logit diff **`1.16e-06`** |
| `spes_qwen.s` (`libspes_qwen.a`) | **Qwen2.5-0.5B** INT8 `SDOT`, 4-P-Core lock-free pool, shared INT8 151k vocab | **13 KB lib** + `qwen05.spq9` (473 MB) | **101.63 tok/s** (24 layers, CPU-only) | Live Chinese/Math Q&A verified |
| `spes_qwen.s` (`libspes_qwen.a`) | **Qwen2.5-1.5B** INT8 `SDOT`, same 13 KB binary (zero code change!) | **13 KB lib** + `qwen15.spq9` (1.44 GB) | **31.91 tok/s** (28 layers, CPU-only) | Kadus 1,639-formula grounded tutor |
| `spes_q4.s` (`libspes_q4.a`) | **Qwen2.5-1.5B 4-bit (`Q4_0`)** Hardware `SDOT`, 4-P-Core lock-free pool | **15 KB lib** + `qwen15.spq4` (920 MB) | **51.29 tok/s** (311 ms load, **+61% vs INT8!**) | Live Traditional Chinese math verified |
| `spes_tf_moe.s` (MoE-230M) | 6-Layer GQA 12:4, **8 Experts Top-2** INT8 `SDOT` | 241 MB INT8 (~230M params) | **222.72 tok/s** | 8/8 exact token match |
| `bench_70b.py` (70B Geometry) | **Llama-3-70B** (`dim=8192, hidden=28672, GQA 64:8`), 80 layers | 63.98 GB weight traffic/tok | **1.09 tok/s**, **69.77 GB/s**, **139.5 GOPS** | — |
| `moe_mt.s` (From-Scratch Training) | 8-Thread **16-Expert Top-2 Sparse MoE** + Aux-Loss-Free Load Balancing | 20.06 MB total (6.06 MB active) | 16 epochs in **6.78 s** (562% CPU) | **76.85%** test acc (baseline 28.94%) |

---

## Architecture Overview

```text
                       ┌───────────────────────────────────────────┐
                       │    C / Swift / Python FFI (include/spes.h)│
                       └─────────────────────┬─────────────────────┘
                                             ▼
 ┌─────────────────────────────────────────────────────────────────────────────────┐
 │                    SPES Pure ARM64 Assembly Core (12–15 KB)                     │
 │                                                                                 │
 │  • dot_i8_sdot     : 64-wide unrolled ARMv8.2-A hardware SDOT (4x v0..v3 pipes) │
 │  • quantize_f32_i8 : 16-wide NEON dynamic activation quantization (fcvtas/sqxtn)│
 │  • rmsnorm_neon    : NEON vectorized RMSNorm with configurable eps              │
 │  • apply_rope      : Rotary Positional Embedding (configurable rope_theta)      │
 │  • causal_gqa      : Grouped-Query Attention with contiguous KV Cache           │
 │  • swiglu_moe      : Dense SwiGLU or Sparse Top-2 MoE FFN per Transformer layer │
 │  • matmul_q8       : 8-thread POSIX parallel GEMV dispatch (_pthread_create)    │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (macOS Apple Silicon)

Zero external Python packages required (`clang` + Python 3 stdlib only).

### 1. Build All Engines & Run Numerical Equivalence Suite (`SPES-TS`)
```bash
make all
make test
```
`make test` builds `build/spes_tf` and `build/spes_tf_moe` and verifies:
- MHA FP32 equivalence vs. independent mathematical reference (`max |diff| < 1e-4`)
- GQA 8:2 + 8-thread parallel equivalence (`max |diff| < 1e-4`)
- 156 MB FP32 throughput benchmark
- INT8 hardware `SDOT` 4-Expert Top-2 MoE equivalence (`max |diff| < 1e-4`)
- 241 MB (~230M param) 8-Expert Top-2 INT8 MoE throughput benchmark

### 2. Run Real Open-Weight `Qwen2.5-0.5B-Instruct` in Pure ARM64 Assembly
```bash
# Download Qwen2.5-0.5B-Instruct (HuggingFace)
mkdir -p data/qwen05
curl -fSL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/config.json -o data/qwen05/config.json
curl -fSL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json -o data/qwen05/tokenizer.json
curl -fSL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors -o data/qwen05/model.safetensors

# Convert BF16 safetensors -> INT8 SPQ9 (~473 MB, takes ~3 seconds)
python3 tools/export_qwen.py

# Run live streaming inference (or omit prompt for interactive REPL!)
python3 spes_qwen_chat.py "已知廣義角θ的終邊通過點P(-4, 3)，請問tanθ的值為何？" 256
python3 spes_qwen_chat.py --repl

# Or build & run the standalone C integration demo linked against libspes_qwen.a:
make demo
```

### 3. Run Real `TinyStories-15M` (FP32 @ 911 tok/s & INT8 SDOT @ 2,670 tok/s)
```bash
mkdir -p data
curl -fSL https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin -o data/stories15M.bin
curl -fSL https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin -o data/tokenizer.bin

python3 tools/export_spes_tf.py data/stories15M.bin data/stories15M.spq8
python3 spes_chat.py "Once upon a time, a little robot" 120 --q8
python3 test_libspes.py
```

### 4. Run 70B-Scale (80-Layer Llama-3-70B Geometry) Bandwidth Benchmark
```bash
python3 bench_70b.py
```

---

## Embedding into macOS / iOS (Swift / C / C++)

Link `build/libspes_qwen.a` (12 KB) or `build/libspes.a` (15 KB) with `include/spes.h`:

```c
#include "spes.h"

spes_load("qwen05.spq9");
int prompt[] = { /* token IDs */ };
int out[128];
spes_generate(prompt, 8, 128, out);
spes_free();
```

---

## Repository Structure

| File | Description |
|---|---|
| `nn.s` | Stage 1: Pure ARM64 `2 -> 8 -> 1` MLP with Xorshift32 PRNG, forward/backprop & SGD |
| `interpreter.s` / `interpreter_mb.s` | Stage 2: Pure ARM64 + 16-wide NEON Encoder-Core-Decoder (150 KB $\rightarrow$ 6.03 MB) |
| `moe_mt.s` | Stage 3: 8-Thread 20.06 MB 16-Expert Top-2 Sparse MoE with per-step aux-loss-free load balancing |
| `spes_tf.s` | Stage 4: `SPES-TF` FP32 NEON + 8-thread Llama Transformer engine |
| `spes_tf_moe.s` | Stage 5: `SPES-TF-MoE-Q8` Hardware-SDOT INT8 Dense/MoE Transformer engine |
| `spes_lib.s` / `spes_qwen.s` | Embeddable static (`libspes*.a`) & dynamic (`libspes*.dylib`) ARM64 libraries |
| `include/spes.h` | Clean C / Swift FFI header for macOS & iOS integration |
| `spes_ts.py` | `SPES-TS` zero-dependency numerical verification & throughput test suite |
| `tools/export_qwen.py` | Zero-dependency BF16 `safetensors` $\rightarrow$ INT8 `.spq9` converter (with RoPE permutation) |
| `tools/export_spes_tf.py` | FP32 `llama2.c` `.bin` $\rightarrow$ INT8 `.spq8` converter |
| `spes_chat.py` / `spes_qwen_chat.py` | Zero-dependency BPE tokenizers & interactive inference runners |
| `bench_70b.py` | 80-layer Llama-3-70B geometry memory bandwidth & compute benchmark |
| `ADSPES/` | Archived earlier SPES-32 VM & artificial-life experiments |

---

## License

MIT License — see [LICENSE](LICENSE).
