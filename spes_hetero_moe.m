// ============================================================================
// SPES Phase H2 — Heterogeneous Apple Silicon Metal GPU + ARM64 NEON Sparse MoE
// Zero-Copy Shared Memory (MTLResourceStorageModeShared)
//
// 100% ABI & .spmoe v1/v2 binary-format compatible with libspes_moe.dylib, plus:
//   - Zero-copy shared weight tensors (GPU + CPU read/write same unified RAM)
//   - Metal simdgroup_float8x8 tiled GEMMs for Encoder & Bucketed Top-2 Experts
//   - Batched inference (spes_moe_infer_batch / spes_moe_infer_v2_batch) with
//     heterogeneous GPU + CPU batch splitting (SPES_GPU_PCT)
//   - Heterogeneous Mini-Batch Training (spes_moe_train_file):
//       * Metal GPU: Encoder GEMM, Bucketed Expert Fwd/Bwd/Weight-Update GEMMs,
//         Encoder Weight-Update GEMM (disjoint rows [0, gpu_rows))
//       * ARM64 NEON CPU: Router gate update, Head backprop, Expert bucketing,
//         Aux-loss-free load balancing, and concurrent Encoder rows [gpu_rows, 512)
//   - Graceful 100% ARM64 NEON CPU fallback when Metal is unavailable or gpu_pct==0
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "include/spes.h"

#define Z_DIM           512
#define N_EXPERTS       16
#define MAX_IN_DIM      8192
#define MAX_CLASSES     64
#define MAX_EMB_DIM     128
#define N_THREADS       8
#define N_SUBSTEPS      8
#define DEF_EPOCHS      16
#define SPMOE_MAGIC     0x4F4D5053u /* "SPMO" */
#define SPBIN2_MAGIC    0x32425053u /* "SPB2" */

#define LEAKY_SLOPE     0.1f
#define EPS_VAL         1.0e-7f
#define EMB_W_VAL       0.60f
#define LR_INIT         0.04f
#define LR_DECAY        0.90f
#define WD_VAL          0.0008f
#define BAL_LR_INIT     0.12f
#define BAL_DECAY       0.90f
#define BAL_CAP         4.0f

#define MAX_BATCH_CHUNK 256
#define TRAIN_MINI_BATCH 32

// ============================================================================
// Embedded Metal Shading Language (MSL) Kernels — Hardware simdgroup_float8x8
// ============================================================================
static NSString *const kMoeMetalSource = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int kZDim = 512;
constant int kNExperts = 16;
constant float kLeaky = 0.1f;
constant float kEps = 1.0e-7f;

// ----------------------------------------------------------------------------
// 1. Encoder Forward GEMM: Z0_pre[B, 512] = X[B, K] @ W_enc[512, K]^T + b_enc
//    Z0 = LeakyReLU(Z0_pre, 0.1)
//    Threadgroup: 128 threads (4 simdgroups), tile 32x32, K-step 32
// ----------------------------------------------------------------------------
kernel void moe_enc_fwd_gemm(
    device const float *X        [[buffer(0)]],
    device const float *W_enc    [[buffer(1)]],
    device const float *b_enc    [[buffer(2)]],
    device float       *Z0_pre   [[buffer(3)]],
    device float       *Z0       [[buffer(4)]],
    constant uint      &B        [[buffer(5)]],
    constant uint      &K        [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg_id                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];

    uint n0 = tgid.x * 32;
    uint m0 = tgid.y * 32;

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32) {
        for (uint e = 0; e < 8; e++) {
            uint idx = tid + e * 128;
            uint r = idx >> 5;
            uint c = idx & 31;
            uint gm = m0 + r;
            uint gk = k0 + c;
            As[r * 32 + c] = (gm < B && gk < K) ? X[gm * K + gk] : 0.0f;

            uint gn = n0 + r;
            Bs[c * 32 + r] = (gn < (uint)kZDim && gk < K) ? W_enc[gn * K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * 32 + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8) * 32 + ks, 32);
            simdgroup_load(b0, Bs + ks * 32 + (sg_n + 0), 32);
            simdgroup_load(b1, Bs + ks * 32 + (sg_n + 8), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as output staging tile
    simdgroup_store(acc00, As + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc01, As + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc10, As + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc11, As + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0; e < 8; e++) {
        uint idx = tid + e * 128;
        uint r = idx >> 5;
        uint c = idx & 31;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < B && gn < (uint)kZDim) {
            float pre = As[r * 32 + c] + b_enc[gn];
            float act = (pre > 0.0f) ? pre : (pre * kLeaky);
            Z0_pre[gm * kZDim + gn] = pre;
            Z0[gm * kZDim + gn] = act;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Router + Top-2 Selection (1 simdgroup = 32 threads per sample)
// ----------------------------------------------------------------------------
kernel void moe_router_topk(
    device const float *Z0       [[buffer(0)]],
    device const float *W_rtr    [[buffer(1)]],
    device const float *b_rtr    [[buffer(2)]],
    device const float *rtr_bal  [[buffer(3)]],
    device int         *out_e1   [[buffer(4)]],
    device int         *out_e2   [[buffer(5)]],
    device float       *out_g1   [[buffer(6)]],
    device float       *out_g2   [[buffer(7)]],
    constant uint      &B        [[buffer(8)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tgid >= B) return;
    threadgroup float raw_sh[16];
    threadgroup float scr_sh[16];

    if (tid < 16) {
        device const float4 *z4 = (device const float4 *)(Z0 + tgid * kZDim);
        device const float4 *w4 = (device const float4 *)(W_rtr + tid * kZDim);
        float4 acc = float4(0.0f);
        for (int i = 0; i < kZDim / 4; i++) {
            acc = fma(z4[i], w4[i], acc);
        }
        float v = (acc.x + acc.y) + (acc.z + acc.w) + b_rtr[tid];
        raw_sh[tid] = v;
        scr_sh[tid] = v + rtr_bal[tid];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float best1 = -1.0e30f;
        float best2 = -1.0e30f;
        int e1 = 0;
        int e2 = 1;
        for (int e = 0; e < kNExperts; e++) {
            float s = scr_sh[e];
            if (s > best1) {
                best2 = best1;
                e2 = e1;
                best1 = s;
                e1 = e;
            } else if (s > best2) {
                best2 = s;
                e2 = e;
            }
        }
        float r1 = raw_sh[e1];
        float r2 = raw_sh[e2];
        float g1, g2;
        if (r1 >= r2) {
            float ex = exp(r2 - r1);
            float inv = 1.0f / (1.0f + ex);
            g1 = inv;
            g2 = ex * inv;
        } else {
            float ex = exp(r1 - r2);
            float inv = 1.0f / (1.0f + ex);
            g1 = ex * inv;
            g2 = inv;
        }
        out_e1[tgid] = e1;
        out_e2[tgid] = e2;
        out_g1[tgid] = g1;
        out_g2[tgid] = g2;
    }
}

// ----------------------------------------------------------------------------
// 3. Bucketed Top-2 Expert Forward GEMM (simdgroup_float8x8)
//    Each tile_y covers up to 32 tasks routed to the same expert `e`.
//    Reads W_exp[e] ONCE per tile across all tasks in the bucket!
// ----------------------------------------------------------------------------
struct ExpertTile {
    uint expert_id;
    uint task_offset;
    uint task_count;
    uint _pad;
};

kernel void moe_expert_fwd_bucketed(
    device const float      *Z0          [[buffer(0)]],
    device const float      *W_exp       [[buffer(1)]],
    device const float      *b_exp       [[buffer(2)]],
    device const ExpertTile *tiles       [[buffer(3)]],
    device const uint       *task_sample [[buffer(4)]],
    device const uint       *task_slot   [[buffer(5)]],
    device float            *E1_pre      [[buffer(6)]],
    device float            *E1_act      [[buffer(7)]],
    device float            *E2_pre      [[buffer(8)]],
    device float            *E2_act      [[buffer(9)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  sg_id                          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];

    ExpertTile tile = tiles[tgid.y];
    uint e_id = tile.expert_id;
    uint t0   = tile.task_offset;
    uint cnt  = tile.task_count;
    uint n0   = tgid.x * 32;

    device const float *We = W_exp + (ulong)e_id * (ulong)(kZDim * kZDim);
    device const float *be = b_exp + (ulong)e_id * (ulong)kZDim;

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < (uint)kZDim; k0 += 32) {
        for (uint e = 0; e < 8; e++) {
            uint idx = tid + e * 128;
            uint r = idx >> 5;
            uint c = idx & 31;
            if (r < cnt) {
                uint smp = task_sample[t0 + r];
                As[r * 32 + c] = Z0[smp * kZDim + k0 + c];
            } else {
                As[r * 32 + c] = 0.0f;
            }
            Bs[c * 32 + r] = We[(n0 + r) * kZDim + k0 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * 32 + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8) * 32 + ks, 32);
            simdgroup_load(b0, Bs + ks * 32 + (sg_n + 0), 32);
            simdgroup_load(b1, Bs + ks * 32 + (sg_n + 8), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc01, As + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc10, As + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc11, As + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0; e < 8; e++) {
        uint idx = tid + e * 128;
        uint r = idx >> 5;
        uint c = idx & 31;
        if (r < cnt) {
            uint smp  = task_sample[t0 + r];
            uint slot = task_slot[t0 + r];
            uint gn   = n0 + c;
            float pre = As[r * 32 + c] + be[gn];
            float act = (pre > 0.0f) ? pre : (pre * kLeaky);
            if (slot == 0) {
                E1_pre[smp * kZDim + gn] = pre;
                E1_act[smp * kZDim + gn] = act;
            } else {
                E2_pre[smp * kZDim + gn] = pre;
                E2_act[smp * kZDim + gn] = act;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Residual Combine + All Output Heads (Risk + optional Tag + optional Embed)
//    1 threadgroup (128 threads) per sample. Keeps z_out hot in threadgroup SRAM.
// ----------------------------------------------------------------------------
struct HeadParams {
    uint B;
    uint n_cls;
    uint n_tag;
    uint emb_dim;
};

kernel void moe_combine_and_heads(
    device const float      *Z0          [[buffer(0)]],
    device const float      *E1_act      [[buffer(1)]],
    device const float      *E2_act      [[buffer(2)]],
    device const float      *G1          [[buffer(3)]],
    device const float      *G2          [[buffer(4)]],
    device float            *Zout        [[buffer(5)]],
    device const float      *W_dec       [[buffer(6)]],
    device const float      *b_dec       [[buffer(7)]],
    device float            *out_probs   [[buffer(8)]],
    device int              *out_preds   [[buffer(9)]],
    device const float      *W_tag       [[buffer(10)]],
    device const float      *b_tag       [[buffer(11)]],
    device float            *out_tprobs  [[buffer(12)]],
    device int              *out_tpreds  [[buffer(13)]],
    device const float      *W_emb       [[buffer(14)]],
    device const float      *b_emb       [[buffer(15)]],
    device float            *out_emb     [[buffer(16)]],
    device float            *out_invnorm [[buffer(17)]],
    constant HeadParams     &hp          [[buffer(18)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]]
) {
    if (tgid >= hp.B) return;
    threadgroup float z_sh[512];
    threadgroup float logits_sh[64];
    threadgroup float emb_sh[128];

    float g1 = G1[tgid];
    float g2 = G2[tgid];
    uint base = tgid * kZDim;

    for (uint i = tid; i < (uint)kZDim; i += 128) {
        float v = Z0[base + i] + g1 * E1_act[base + i] + g2 * E2_act[base + i];
        z_sh[i] = v;
        Zout[base + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Head 1: Primary / Risk
    if (tid < hp.n_cls) {
        device const float4 *w4 = (device const float4 *)(W_dec + tid * kZDim);
        threadgroup const float4 *z4 = (threadgroup const float4 *)z_sh;
        float4 acc = float4(0.0f);
        for (int i = 0; i < kZDim / 4; i++) {
            acc = fma(w4[i], z4[i], acc);
        }
        logits_sh[tid] = (acc.x + acc.y) + (acc.z + acc.w) + b_dec[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float mx = logits_sh[0];
        int arg = 0;
        for (uint c = 1; c < hp.n_cls; c++) {
            if (logits_sh[c] > mx) { mx = logits_sh[c]; arg = (int)c; }
        }
        float sum = 0.0f;
        for (uint c = 0; c < hp.n_cls; c++) {
            float ex = exp(logits_sh[c] - mx);
            logits_sh[c] = ex;
            sum += ex;
        }
        float inv = 1.0f / sum;
        for (uint c = 0; c < hp.n_cls; c++) {
            out_probs[tgid * hp.n_cls + c] = logits_sh[c] * inv;
        }
        out_preds[tgid] = arg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Head 2: Tag (optional v2)
    if (hp.n_tag > 0) {
        if (tid < hp.n_tag) {
            device const float4 *w4 = (device const float4 *)(W_tag + tid * kZDim);
            threadgroup const float4 *z4 = (threadgroup const float4 *)z_sh;
            float4 acc = float4(0.0f);
            for (int i = 0; i < kZDim / 4; i++) {
                acc = fma(w4[i], z4[i], acc);
            }
            logits_sh[tid] = (acc.x + acc.y) + (acc.z + acc.w) + b_tag[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float mx = logits_sh[0];
            int arg = 0;
            for (uint c = 1; c < hp.n_tag; c++) {
                if (logits_sh[c] > mx) { mx = logits_sh[c]; arg = (int)c; }
            }
            float sum = 0.0f;
            for (uint c = 0; c < hp.n_tag; c++) {
                float ex = exp(logits_sh[c] - mx);
                logits_sh[c] = ex;
                sum += ex;
            }
            float inv = 1.0f / sum;
            for (uint c = 0; c < hp.n_tag; c++) {
                out_tprobs[tgid * hp.n_tag + c] = logits_sh[c] * inv;
            }
            out_tpreds[tgid] = arg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Head 3: L2-normalized Retrieval Embedding (optional v2)
    if (hp.emb_dim > 0) {
        if (tid < hp.emb_dim) {
            device const float4 *w4 = (device const float4 *)(W_emb + tid * kZDim);
            threadgroup const float4 *z4 = (threadgroup const float4 *)z_sh;
            float4 acc = float4(0.0f);
            for (int i = 0; i < kZDim / 4; i++) {
                acc = fma(w4[i], z4[i], acc);
            }
            emb_sh[tid] = (acc.x + acc.y) + (acc.z + acc.w) + b_emb[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float inv_nrm_sh;
        if (tid == 0) {
            float sq = 0.0f;
            for (uint k = 0; k < hp.emb_dim; k++) {
                sq = fma(emb_sh[k], emb_sh[k], sq);
            }
            float inv_nrm = rsqrt(sq + kEps);
            inv_nrm_sh = inv_nrm;
            out_invnorm[tgid] = inv_nrm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < hp.emb_dim) {
            out_emb[tgid * hp.emb_dim + tid] = emb_sh[tid] * inv_nrm_sh;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Bucketed Expert Backward Input Gradient: dZ0_slot[t] = dE_pre[t] @ W_exp[e]
//    (i.e. W_exp[e]^T @ dE_pre[t], simdgroup_float8x8)
// ----------------------------------------------------------------------------
kernel void moe_expert_bwd_dz0_bucketed(
    device const float      *dE1_pre     [[buffer(0)]],
    device const float      *dE2_pre     [[buffer(1)]],
    device const float      *W_exp       [[buffer(2)]],
    device const ExpertTile *tiles       [[buffer(3)]],
    device const uint       *task_sample [[buffer(4)]],
    device const uint       *task_slot   [[buffer(5)]],
    device float            *dZ0_e1      [[buffer(6)]],
    device float            *dZ0_e2      [[buffer(7)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  sg_id                          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];

    ExpertTile tile = tiles[tgid.y];
    uint e_id = tile.expert_id;
    uint t0   = tile.task_offset;
    uint cnt  = tile.task_count;
    uint n0   = tgid.x * 32;

    device const float *We = W_exp + (ulong)e_id * (ulong)(kZDim * kZDim);

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < (uint)kZDim; k0 += 32) {
        for (uint e = 0; e < 8; e++) {
            uint idx = tid + e * 128;
            uint r = idx >> 5;
            uint c = idx & 31;
            if (r < cnt) {
                uint smp  = task_sample[t0 + r];
                uint slot = task_slot[t0 + r];
                As[r * 32 + c] = (slot == 0) ? dE1_pre[smp * kZDim + k0 + c]
                                             : dE2_pre[smp * kZDim + k0 + c];
            } else {
                As[r * 32 + c] = 0.0f;
            }
            // Bs[k_local * 32 + n_local] = We[(k0 + k_local) * 512 + (n0 + n_local)]
            Bs[r * 32 + c] = We[(k0 + r) * kZDim + n0 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * 32 + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8) * 32 + ks, 32);
            simdgroup_load(b0, Bs + ks * 32 + (sg_n + 0), 32);
            simdgroup_load(b1, Bs + ks * 32 + (sg_n + 8), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc01, As + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc10, As + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc11, As + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0; e < 8; e++) {
        uint idx = tid + e * 128;
        uint r = idx >> 5;
        uint c = idx & 31;
        if (r < cnt) {
            uint smp  = task_sample[t0 + r];
            uint slot = task_slot[t0 + r];
            uint gn   = n0 + c;
            if (slot == 0) {
                dZ0_e1[smp * kZDim + gn] = As[r * 32 + c];
            } else {
                dZ0_e2[smp * kZDim + gn] = As[r * 32 + c];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Bucketed Expert Weight + Bias Update GEMM (simdgroup_float8x8)
//    W_exp[e, r, c] = W_exp[e, r, c] * decay - lr * sum_{t in bucket[e]} dE_pre[t, r] * Z0[t, c]
//    Grid: (16, 16, num_active_experts)
// ----------------------------------------------------------------------------
struct ExpertBucket {
    uint expert_id;
    uint task_offset;
    uint task_count;
    uint _pad;
};

struct UpdateParams {
    float lr;
    float wd;
    uint  M;
    uint  K;
    uint  row_offset;
    uint  row_end;
};

kernel void moe_expert_update_bucketed(
    device float              *W_exp       [[buffer(0)]],
    device float              *b_exp       [[buffer(1)]],
    device const float        *dE1_pre     [[buffer(2)]],
    device const float        *dE2_pre     [[buffer(3)]],
    device const float        *Z0          [[buffer(4)]],
    device const ExpertBucket *buckets     [[buffer(5)]],
    device const uint         *task_sample [[buffer(6)]],
    device const uint         *task_slot   [[buffer(7)]],
    constant UpdateParams     &up          [[buffer(8)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]],
    uint  sg_id                            [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];

    ExpertBucket bk = buckets[tgid.z];
    uint e_id = bk.expert_id;
    uint t0   = bk.task_offset;
    uint cnt  = bk.task_count;

    uint c0 = tgid.x * 32;
    uint r0 = tgid.y * 32;

    device float *We = W_exp + (ulong)e_id * (ulong)(kZDim * kZDim);
    device float *be = b_exp + (ulong)e_id * (ulong)kZDim;

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float eff_lr = up.lr / (float)cnt;
    // Update bias once when tgid.x == 0
    if (tgid.x == 0 && tid < 32) {
        float bgrad = 0.0f;
        uint gr = r0 + tid;
        for (uint t = 0; t < cnt; t++) {
            uint smp  = task_sample[t0 + t];
            uint slot = task_slot[t0 + t];
            bgrad += (slot == 0) ? dE1_pre[smp * kZDim + gr] : dE2_pre[smp * kZDim + gr];
        }
        be[gr] -= eff_lr * bgrad;
    }

    for (uint k0 = 0; k0 < cnt; k0 += 32) {
        for (uint e = 0; e < 8; e++) {
            uint idx = tid + e * 128;
            uint r = idx >> 5;
            uint c = idx & 31;
            uint tk = k0 + r; // task index in [0, cnt)
            if (tk < cnt) {
                uint smp  = task_sample[t0 + tk];
                uint slot = task_slot[t0 + tk];
                // As[r_local * 32 + k_local] = dE_pre[tk, r0 + r_local]
                float dv = (slot == 0) ? dE1_pre[smp * kZDim + r0 + c]
                                       : dE2_pre[smp * kZDim + r0 + c];
                As[c * 32 + r] = dv;
                // Bs[k_local * 32 + c_local] = Z0[tk, c0 + c_local]
                Bs[r * 32 + c] = Z0[smp * kZDim + c0 + c];
            } else {
                As[c * 32 + r] = 0.0f;
                Bs[r * 32 + c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0) * 32 + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8) * 32 + ks, 32);
            simdgroup_load(b0, Bs + ks * 32 + (sg_n + 0), 32);
            simdgroup_load(b1, Bs + ks * 32 + (sg_n + 8), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc01, As + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc10, As + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc11, As + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = 1.0f - eff_lr * up.wd;
    for (uint e = 0; e < 8; e++) {
        uint idx = tid + e * 128;
        uint r = idx >> 5;
        uint c = idx & 31;
        uint gr = r0 + r;
        uint gc = c0 + c;
        float w = We[gr * kZDim + gc];
        We[gr * kZDim + gc] = w * decay - eff_lr * As[r * 32 + c];
    }
}

// ----------------------------------------------------------------------------
// 7. Combine dZ0 & LeakyReLU backward -> dZ0_pre[B, 512]
// ----------------------------------------------------------------------------
kernel void moe_finalize_dz0_pre(
    device const float *dZout   [[buffer(0)]],
    device const float *dZ0_e1  [[buffer(1)]],
    device const float *dZ0_e2  [[buffer(2)]],
    device const float *Z0_pre  [[buffer(3)]],
    device float       *dZ0_pre [[buffer(4)]],
    constant uint      &total   [[buffer(5)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float dz = dZout[gid] + dZ0_e1[gid] + dZ0_e2[gid];
    dZ0_pre[gid] = (Z0_pre[gid] > 0.0f) ? dz : (dz * kLeaky);
}

// ----------------------------------------------------------------------------
// 8. Encoder Weight + Bias Update GEMM (simdgroup_float8x8, supports row split!)
//    W_enc[r, c] = W_enc[r, c] * decay - lr * sum_{b=0..B-1} dZ0_pre[b, r] * X[b, c]
// ----------------------------------------------------------------------------
kernel void moe_enc_update_gemm(
    device float          *W_enc   [[buffer(0)]],
    device float          *b_enc   [[buffer(1)]],
    device const float    *dZ0_pre [[buffer(2)]],
    device const float    *X       [[buffer(3)]],
    constant UpdateParams &up      [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg_id                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];

    uint c0 = tgid.x * 32;
    uint r0 = up.row_offset + tgid.y * 32;
    if (r0 >= up.row_end) return;

    uint B = up.M;
    uint K = up.K; // in_dim

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float eff_lr = up.lr / (float)B;
    if (tgid.x == 0 && tid < 32) {
        uint gr = r0 + tid;
        if (gr < up.row_end) {
            float bgrad = 0.0f;
            for (uint b = 0; b < B; b++) {
                bgrad += dZ0_pre[b * kZDim + gr];
            }
            b_enc[gr] -= eff_lr * bgrad;
        }
    }

    for (uint b0 = 0; b0 < B; b0 += 32) {
        for (uint e = 0; e < 8; e++) {
            uint idx = tid + e * 128;
            uint r = idx >> 5;
            uint c = idx & 31;
            uint gb = b0 + r;
            uint gr = r0 + c;
            uint gc = c0 + c;
            As[c * 32 + r] = (gb < B && gr < up.row_end) ? dZ0_pre[gb * kZDim + gr] : 0.0f;
            Bs[r * 32 + c] = (gb < B && gc < K) ? X[gb * K + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_float8x8 a0, a1, b0m, b1m;
            simdgroup_load(a0, As + (sg_m + 0) * 32 + ks, 32);
            simdgroup_load(a1, As + (sg_m + 8) * 32 + ks, 32);
            simdgroup_load(b0m, Bs + ks * 32 + (sg_n + 0), 32);
            simdgroup_load(b1m, Bs + ks * 32 + (sg_n + 8), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0m, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1m, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0m, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1m, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc01, As + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(acc10, As + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(acc11, As + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = 1.0f - eff_lr * up.wd;
    for (uint e = 0; e < 8; e++) {
        uint idx = tid + e * 128;
        uint r = idx >> 5;
        uint c = idx & 31;
        uint gr = r0 + r;
        uint gc = c0 + c;
        if (gr < up.row_end && gc < K) {
            float w = W_enc[gr * K + gc];
            W_enc[gr * K + gc] = w * decay - eff_lr * As[r * 32 + c];
        }
    }
}
)";

// ============================================================================
// Shared Buffer Wrapper (Zero-Copy MTLBuffer or aligned CPU calloc)
// ============================================================================
typedef struct {
    id<MTLBuffer> mtl;
    float *ptr;
    size_t bytes;
} SharedBuf;

typedef struct {
    uint32_t expert_id;
    uint32_t task_offset;
    uint32_t task_count;
    uint32_t _pad;
} ExpertTileC;

typedef struct {
    uint32_t B;
    uint32_t n_cls;
    uint32_t n_tag;
    uint32_t emb_dim;
} HeadParamsC;

typedef struct {
    float    lr;
    float    wd;
    uint32_t M;
    uint32_t K;
    uint32_t row_offset;
    uint32_t row_end;
} UpdateParamsC;

// ============================================================================
// Global Metal & Model State
// ============================================================================
static id<MTLDevice>               g_dev = nil;
static id<MTLCommandQueue>         g_queue = nil;
static id<MTLComputePipelineState> g_pso_enc_fwd = nil;
static id<MTLComputePipelineState> g_pso_router = nil;
static id<MTLComputePipelineState> g_pso_exp_fwd = nil;
static id<MTLComputePipelineState> g_pso_heads = nil;
static id<MTLComputePipelineState> g_pso_exp_bwd_dz0 = nil;
static id<MTLComputePipelineState> g_pso_exp_upd = nil;
static id<MTLComputePipelineState> g_pso_fin_dz0 = nil;
static id<MTLComputePipelineState> g_pso_enc_upd = nil;

static int  g_metal_inited = 0;
static int  g_gpu_available = 0;
static int  g_gpu_pct = 80;
static char g_device_name[128] = "CPU-Only (ARM64 NEON)";

static int      g_model_ready = 0;
static uint32_t g_version = 1;
static uint32_t g_in_dim = 0;
static uint32_t g_n_cls = 0;
static uint32_t g_n_tag = 0;
static uint32_t g_emb_dim = 0;
static float    g_best_acc = 0.0f;
static uint32_t g_rng_state = 0x53504553u;

// Zero-copy model weights
static SharedBuf g_enc_w = {nil, NULL, 0};
static SharedBuf g_enc_b = {nil, NULL, 0};
static SharedBuf g_rtr_w = {nil, NULL, 0};
static SharedBuf g_rtr_b = {nil, NULL, 0};
static SharedBuf g_rtr_bal = {nil, NULL, 0};
static SharedBuf g_exp_w = {nil, NULL, 0};
static SharedBuf g_exp_b = {nil, NULL, 0};
static SharedBuf g_dec_w = {nil, NULL, 0};
static SharedBuf g_dec_b = {nil, NULL, 0};
static SharedBuf g_tag_w = {nil, NULL, 0};
static SharedBuf g_tag_b = {nil, NULL, 0};
static SharedBuf g_emb_w = {nil, NULL, 0};
static SharedBuf g_emb_b = {nil, NULL, 0};

// Reusable GPU batch workspace buffers (sized for MAX_BATCH_CHUNK)
static SharedBuf g_ws_x = {nil, NULL, 0};
static SharedBuf g_ws_z0_pre = {nil, NULL, 0};
static SharedBuf g_ws_z0 = {nil, NULL, 0};
static SharedBuf g_ws_e1 = {nil, NULL, 0};
static SharedBuf g_ws_e2 = {nil, NULL, 0};
static SharedBuf g_ws_g1 = {nil, NULL, 0};
static SharedBuf g_ws_g2 = {nil, NULL, 0};
static SharedBuf g_ws_e1_pre = {nil, NULL, 0};
static SharedBuf g_ws_e1_act = {nil, NULL, 0};
static SharedBuf g_ws_e2_pre = {nil, NULL, 0};
static SharedBuf g_ws_e2_act = {nil, NULL, 0};
static SharedBuf g_ws_zout = {nil, NULL, 0};
static SharedBuf g_ws_probs = {nil, NULL, 0};
static SharedBuf g_ws_preds = {nil, NULL, 0};
static SharedBuf g_ws_tprobs = {nil, NULL, 0};
static SharedBuf g_ws_tpreds = {nil, NULL, 0};
static SharedBuf g_ws_emb = {nil, NULL, 0};
static SharedBuf g_ws_invnorm = {nil, NULL, 0};
static SharedBuf g_ws_tiles = {nil, NULL, 0};
static SharedBuf g_ws_buckets = {nil, NULL, 0};
static SharedBuf g_ws_tsample = {nil, NULL, 0};
static SharedBuf g_ws_tslot = {nil, NULL, 0};
// Training backward workspace
static SharedBuf g_ws_dzout = {nil, NULL, 0};
static SharedBuf g_ws_de1_pre = {nil, NULL, 0};
static SharedBuf g_ws_de2_pre = {nil, NULL, 0};
static SharedBuf g_ws_dz0_e1 = {nil, NULL, 0};
static SharedBuf g_ws_dz0_e2 = {nil, NULL, 0};
static SharedBuf g_ws_dz0_pre = {nil, NULL, 0};

// ============================================================================
// Metal Initialization & Shared Buffer Helpers
// ============================================================================
static void init_metal_once(void) {
    if (g_metal_inited) return;
    g_metal_inited = 1;

    const char *env_pct = getenv("SPES_GPU_PCT");
    if (env_pct && env_pct[0] != '\0') {
        int v = atoi(env_pct);
        if (v < 0) v = 0;
        if (v > 100) v = 100;
        g_gpu_pct = v;
    }

    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            g_gpu_available = 0;
            snprintf(g_device_name, sizeof(g_device_name), "CPU-Only (ARM64 NEON)");
            return;
        }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) {
            g_dev = nil;
            g_gpu_available = 0;
            return;
        }
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:kMoeMetalSource options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[spes_hetero_moe] Metal compile error: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            g_dev = nil;
            g_queue = nil;
            g_gpu_available = 0;
            return;
        }

        id<MTLComputePipelineState> (^make_pso)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            NSError *perr = nil;
            id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                fprintf(stderr, "[spes_hetero_moe] PSO %s error: %s\n",
                        [name UTF8String], perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        g_pso_enc_fwd     = make_pso(@"moe_enc_fwd_gemm");
        g_pso_router      = make_pso(@"moe_router_topk");
        g_pso_exp_fwd     = make_pso(@"moe_expert_fwd_bucketed");
        g_pso_heads       = make_pso(@"moe_combine_and_heads");
        g_pso_exp_bwd_dz0 = make_pso(@"moe_expert_bwd_dz0_bucketed");
        g_pso_exp_upd     = make_pso(@"moe_expert_update_bucketed");
        g_pso_fin_dz0     = make_pso(@"moe_finalize_dz0_pre");
        g_pso_enc_upd     = make_pso(@"moe_enc_update_gemm");

        if (!g_pso_enc_fwd || !g_pso_router || !g_pso_exp_fwd || !g_pso_heads ||
            !g_pso_exp_bwd_dz0 || !g_pso_exp_upd || !g_pso_fin_dz0 || !g_pso_enc_upd) {
            g_dev = nil;
            g_queue = nil;
            g_gpu_available = 0;
            return;
        }

        g_gpu_available = 1;
        snprintf(g_device_name, sizeof(g_device_name), "%s (Metal GPU + ARM64 NEON)",
                 [[g_dev name] UTF8String]);
    }
}

static void shared_free(SharedBuf *sb) {
    if (sb->mtl) {
        sb->mtl = nil;
        sb->ptr = NULL;
        sb->bytes = 0;
    } else if (sb->ptr) {
        free(sb->ptr);
        sb->ptr = NULL;
        sb->bytes = 0;
    }
}

static int shared_alloc(SharedBuf *sb, size_t bytes) {
    shared_free(sb);
    if (bytes == 0) bytes = 64;
    if (g_gpu_available && g_dev) {
        size_t aligned = (bytes + 15) & ~(size_t)15;
        id<MTLBuffer> buf = [g_dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!buf) return -1;
        memset([buf contents], 0, aligned);
        sb->mtl = buf;
        sb->ptr = (float *)[buf contents];
        sb->bytes = aligned;
        return 0;
    } else {
        void *p = NULL;
        size_t aligned = (bytes + 63) & ~(size_t)63;
        if (posix_memalign(&p, 64, aligned) != 0 || !p) return -1;
        memset(p, 0, aligned);
        sb->mtl = nil;
        sb->ptr = (float *)p;
        sb->bytes = aligned;
        return 0;
    }
}

static void init_rand_buf(float *ptr, size_t count, float scale) {
    uint32_t s = g_rng_state;
    const float inv24 = 5.9604645e-8f;
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float u = (float)(s >> 8) * inv24 - 0.5f;
        ptr[i] = u * scale;
    }
    g_rng_state = s;
}

// ============================================================================
// ARM64 NEON Micro-Kernels (Matching spes_moe.s)
// ============================================================================
static inline float dot_neon(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float sum = vaddvq_f32(s0);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static inline void axpy_neon(float *dst, const float *src, float alpha, int n) {
    float32x4_t va = vdupq_n_f32(alpha);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i,      vfmaq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i),      va));
        vst1q_f32(dst + i + 4,  vfmaq_f32(vld1q_f32(dst + i + 4),  vld1q_f32(src + i + 4),  va));
        vst1q_f32(dst + i + 8,  vfmaq_f32(vld1q_f32(dst + i + 8),  vld1q_f32(src + i + 8),  va));
        vst1q_f32(dst + i + 12, vfmaq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), va));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
}

static inline void axpy_wd_neon(float *dst, const float *src, float alpha, float decay, int n) {
    float32x4_t va = vdupq_n_f32(alpha);
    float32x4_t vd = vdupq_n_f32(decay);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vmulq_f32(vld1q_f32(dst + i),      vd);
        float32x4_t d1 = vmulq_f32(vld1q_f32(dst + i + 4),  vd);
        float32x4_t d2 = vmulq_f32(vld1q_f32(dst + i + 8),  vd);
        float32x4_t d3 = vmulq_f32(vld1q_f32(dst + i + 12), vd);
        vst1q_f32(dst + i,      vfmaq_f32(d0, vld1q_f32(src + i),      va));
        vst1q_f32(dst + i + 4,  vfmaq_f32(d1, vld1q_f32(src + i + 4),  va));
        vst1q_f32(dst + i + 8,  vfmaq_f32(d2, vld1q_f32(src + i + 8),  va));
        vst1q_f32(dst + i + 12, vfmaq_f32(d3, vld1q_f32(src + i + 12), va));
    }
    for (; i < n; i++) dst[i] = dst[i] * decay + alpha * src[i];
}

// ============================================================================
// CPU Single-Sample Forward & Backward (Exact spes_moe.s Semantics)
// ============================================================================
typedef struct {
    float z0_pre[Z_DIM];
    float z0[Z_DIM];
    float glog[N_EXPERTS];
    float e1_pre[Z_DIM];
    float e1_act[Z_DIM];
    float e2_pre[Z_DIM];
    float e2_act[Z_DIM];
    float zout[Z_DIM];
    float logits[MAX_CLASSES];
    float probs[MAX_CLASSES];
    float tag_logits[MAX_CLASSES];
    float tag_probs[MAX_CLASSES];
    float emb_out[MAX_EMB_DIM];
    float dlog[MAX_CLASSES];
    float tag_dlog[MAX_CLASSES];
    float dzout[Z_DIM];
    float depre[Z_DIM];
    float dz0[Z_DIM];
    float demb[MAX_EMB_DIM];
    float g1, g2, inv_norm;
    int   e1, e2, tag_pred;
    uint32_t hits[N_EXPERTS];
} CpuCtx;

static int head_linear_softmax_cpu(
    int n_cls, const float *W, const float *b, const float *zout,
    float *logits, float *probs
) {
    float mx = -1.0e30f;
    int arg = 0;
    for (int c = 0; c < n_cls; c++) {
        float v = dot_neon(W + (size_t)c * Z_DIM, zout, Z_DIM) + b[c];
        logits[c] = v;
        if (v > mx) { mx = v; arg = c; }
    }
    float sum = 0.0f;
    for (int c = 0; c < n_cls; c++) {
        float ex = expf(logits[c] - mx);
        probs[c] = ex;
        sum += ex;
    }
    float inv = 1.0f / sum;
    for (int c = 0; c < n_cls; c++) probs[c] *= inv;
    return arg;
}

static int moe_forward_cpu(CpuCtx *ctx, const float *x) {
    const int in_dim = (int)g_in_dim;
    const float *ew = g_enc_w.ptr;
    const float *eb = g_enc_b.ptr;
    for (int r = 0; r < Z_DIM; r++) {
        float pre = dot_neon(ew + (size_t)r * in_dim, x, in_dim) + eb[r];
        ctx->z0_pre[r] = pre;
        ctx->z0[r] = (pre > 0.0f) ? pre : (pre * LEAKY_SLOPE);
    }

    const float *rw = g_rtr_w.ptr;
    const float *rb = g_rtr_b.ptr;
    const float *rbal = g_rtr_bal.ptr;
    float best1 = -1.0e30f, best2 = -1.0e30f;
    int e1 = 0, e2 = 1;
    for (int e = 0; e < N_EXPERTS; e++) {
        float raw = dot_neon(rw + (size_t)e * Z_DIM, ctx->z0, Z_DIM) + rb[e];
        ctx->glog[e] = raw;
        float sc = raw + rbal[e];
        if (sc > best1) {
            best2 = best1; e2 = e1;
            best1 = sc; e1 = e;
        } else if (sc > best2) {
            best2 = sc; e2 = e;
        }
    }
    ctx->e1 = e1;
    ctx->e2 = e2;
    ctx->hits[e1]++;
    ctx->hits[e2]++;

    float r1 = ctx->glog[e1], r2 = ctx->glog[e2];
    if (r1 >= r2) {
        float ex = expf(r2 - r1);
        float inv = 1.0f / (1.0f + ex);
        ctx->g1 = inv;
        ctx->g2 = ex * inv;
    } else {
        float ex = expf(r1 - r2);
        float inv = 1.0f / (1.0f + ex);
        ctx->g1 = ex * inv;
        ctx->g2 = inv;
    }

    // Top-2 Experts
    const float *xe1_w = g_exp_w.ptr + (size_t)e1 * Z_DIM * Z_DIM;
    const float *xe1_b = g_exp_b.ptr + (size_t)e1 * Z_DIM;
    const float *xe2_w = g_exp_w.ptr + (size_t)e2 * Z_DIM * Z_DIM;
    const float *xe2_b = g_exp_b.ptr + (size_t)e2 * Z_DIM;
    for (int r = 0; r < Z_DIM; r++) {
        float p1 = dot_neon(xe1_w + (size_t)r * Z_DIM, ctx->z0, Z_DIM) + xe1_b[r];
        ctx->e1_pre[r] = p1;
        ctx->e1_act[r] = (p1 > 0.0f) ? p1 : (p1 * LEAKY_SLOPE);
        float p2 = dot_neon(xe2_w + (size_t)r * Z_DIM, ctx->z0, Z_DIM) + xe2_b[r];
        ctx->e2_pre[r] = p2;
        ctx->e2_act[r] = (p2 > 0.0f) ? p2 : (p2 * LEAKY_SLOPE);
    }

    float32x4_t vg1 = vdupq_n_f32(ctx->g1);
    float32x4_t vg2 = vdupq_n_f32(ctx->g2);
    for (int i = 0; i < Z_DIM; i += 4) {
        float32x4_t v = vld1q_f32(ctx->z0 + i);
        v = vfmaq_f32(v, vld1q_f32(ctx->e1_act + i), vg1);
        v = vfmaq_f32(v, vld1q_f32(ctx->e2_act + i), vg2);
        vst1q_f32(ctx->zout + i, v);
    }

    int pred = head_linear_softmax_cpu((int)g_n_cls, g_dec_w.ptr, g_dec_b.ptr,
                                       ctx->zout, ctx->logits, ctx->probs);

    if (g_n_tag > 0) {
        ctx->tag_pred = head_linear_softmax_cpu((int)g_n_tag, g_tag_w.ptr, g_tag_b.ptr,
                                                ctx->zout, ctx->tag_logits, ctx->tag_probs);
    }
    if (g_emb_dim > 0) {
        int ed = (int)g_emb_dim;
        for (int k = 0; k < ed; k++) {
            ctx->emb_out[k] = dot_neon(g_emb_w.ptr + (size_t)k * Z_DIM, ctx->zout, Z_DIM) + g_emb_b.ptr[k];
        }
        float sq = dot_neon(ctx->emb_out, ctx->emb_out, ed);
        float inv = 1.0f / sqrtf(sq + EPS_VAL);
        ctx->inv_norm = inv;
        for (int k = 0; k < ed; k++) ctx->emb_out[k] *= inv;
    }
    return pred;
}

// ============================================================================
// Allocation & Workspace Management
// ============================================================================
static int alloc_batch_workspace(uint32_t in_dim, uint32_t n_cls, uint32_t n_tag, uint32_t emb_dim) {
    uint32_t B = MAX_BATCH_CHUNK;
    if (shared_alloc(&g_ws_x,       (size_t)B * in_dim * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_z0_pre,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_z0,      (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_e1,      (size_t)B * sizeof(int)) != 0) return -1;
    if (shared_alloc(&g_ws_e2,      (size_t)B * sizeof(int)) != 0) return -1;
    if (shared_alloc(&g_ws_g1,      (size_t)B * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_g2,      (size_t)B * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_e1_pre,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_e1_act,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_e2_pre,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_e2_act,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_zout,    (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_probs,   (size_t)B * (n_cls > 0 ? n_cls : 1) * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_preds,   (size_t)B * sizeof(int)) != 0) return -1;
    if (shared_alloc(&g_ws_tprobs,  (size_t)B * (n_tag > 0 ? n_tag : 1) * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_tpreds,  (size_t)B * sizeof(int)) != 0) return -1;
    if (shared_alloc(&g_ws_emb,     (size_t)B * (emb_dim > 0 ? emb_dim : 1) * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_invnorm, (size_t)B * sizeof(float)) != 0) return -1;
    // Max possible tiles: N_EXPERTS + (2 * B) / 32
    if (shared_alloc(&g_ws_tiles,   (size_t)(N_EXPERTS + 2 * B) * sizeof(ExpertTileC)) != 0) return -1;
    if (shared_alloc(&g_ws_buckets, (size_t)N_EXPERTS * sizeof(ExpertTileC)) != 0) return -1;
    if (shared_alloc(&g_ws_tsample, (size_t)(2 * B) * sizeof(uint32_t)) != 0) return -1;
    if (shared_alloc(&g_ws_tslot,   (size_t)(2 * B) * sizeof(uint32_t)) != 0) return -1;
    // Backward workspace
    if (shared_alloc(&g_ws_dzout,   (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_de1_pre, (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_de2_pre, (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_dz0_e1,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_dz0_e2,  (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_ws_dz0_pre, (size_t)B * Z_DIM * sizeof(float)) != 0) return -1;
    return 0;
}

static int alloc_model_buffers(int init_random) {
    if (shared_alloc(&g_enc_w,   (size_t)Z_DIM * g_in_dim * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_enc_b,   (size_t)Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_rtr_w,   (size_t)N_EXPERTS * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_rtr_b,   (size_t)N_EXPERTS * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_rtr_bal, (size_t)N_EXPERTS * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_exp_w,   (size_t)N_EXPERTS * Z_DIM * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_exp_b,   (size_t)N_EXPERTS * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_dec_w,   (size_t)g_n_cls * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_dec_b,   (size_t)g_n_cls * sizeof(float)) != 0) return -1;

    // Always allocate dummy non-nil Metal buffers for optional v2 heads so Metal bindings stay valid
    if (shared_alloc(&g_tag_w, (size_t)(g_n_tag > 0 ? g_n_tag : 1) * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_tag_b, (size_t)(g_n_tag > 0 ? g_n_tag : 1) * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_emb_w, (size_t)(g_emb_dim > 0 ? g_emb_dim : 1) * Z_DIM * sizeof(float)) != 0) return -1;
    if (shared_alloc(&g_emb_b, (size_t)(g_emb_dim > 0 ? g_emb_dim : 1) * sizeof(float)) != 0) return -1;

    if (init_random) {
        init_rand_buf(g_enc_w.ptr, (size_t)Z_DIM * g_in_dim, 0.06f);
        init_rand_buf(g_rtr_w.ptr, (size_t)N_EXPERTS * Z_DIM, 0.10f);
        init_rand_buf(g_exp_w.ptr, (size_t)N_EXPERTS * Z_DIM * Z_DIM, 0.08f);
        init_rand_buf(g_dec_w.ptr, (size_t)g_n_cls * Z_DIM, 0.10f);
        if (g_n_tag > 0) init_rand_buf(g_tag_w.ptr, (size_t)g_n_tag * Z_DIM, 0.10f);
        if (g_emb_dim > 0) init_rand_buf(g_emb_w.ptr, (size_t)g_emb_dim * Z_DIM, 0.10f);
    }

    return alloc_batch_workspace(g_in_dim, g_n_cls, g_n_tag, g_emb_dim);
}

// ============================================================================
// Expert Bucketing Helper (CPU, ~5 us)
// Groups all 2*B (sample, slot) pairs by expert_id [0..15] into 32-task tiles.
// ============================================================================
static uint32_t build_expert_buckets(
    uint32_t B,
    const int *e1,
    const int *e2,
    uint32_t *out_num_buckets,
    uint32_t *opt_hits_accum
) {
    uint32_t counts[N_EXPERTS] = {0};
    for (uint32_t b = 0; b < B; b++) {
        counts[e1[b]]++;
        counts[e2[b]]++;
    }
    uint32_t offsets[N_EXPERTS + 1];
    offsets[0] = 0;
    for (int e = 0; e < N_EXPERTS; e++) {
        offsets[e + 1] = offsets[e] + counts[e];
        if (opt_hits_accum) opt_hits_accum[e] += counts[e];
    }

    uint32_t cursor[N_EXPERTS];
    memcpy(cursor, offsets, sizeof(cursor));
    uint32_t *tsmp = (uint32_t *)g_ws_tsample.ptr;
    uint32_t *tslt = (uint32_t *)g_ws_tslot.ptr;
    for (uint32_t b = 0; b < B; b++) {
        int id1 = e1[b];
        uint32_t p1 = cursor[id1]++;
        tsmp[p1] = b;
        tslt[p1] = 0;

        int id2 = e2[b];
        uint32_t p2 = cursor[id2]++;
        tsmp[p2] = b;
        tslt[p2] = 1;
    }

    ExpertTileC *tiles   = (ExpertTileC *)g_ws_tiles.ptr;
    ExpertTileC *buckets = (ExpertTileC *)g_ws_buckets.ptr;
    uint32_t n_tiles = 0;
    uint32_t n_buckets = 0;
    for (int e = 0; e < N_EXPERTS; e++) {
        uint32_t c = counts[e];
        if (c == 0) continue;
        buckets[n_buckets].expert_id   = (uint32_t)e;
        buckets[n_buckets].task_offset = offsets[e];
        buckets[n_buckets].task_count  = c;
        buckets[n_buckets]._pad        = 0;
        n_buckets++;

        uint32_t off = offsets[e];
        while (c > 0) {
            uint32_t take = (c > 32) ? 32 : c;
            tiles[n_tiles].expert_id   = (uint32_t)e;
            tiles[n_tiles].task_offset = off;
            tiles[n_tiles].task_count  = take;
            tiles[n_tiles]._pad        = 0;
            n_tiles++;
            off += take;
            c -= take;
        }
    }
    if (out_num_buckets) *out_num_buckets = n_buckets;
    return n_tiles;
}

// ============================================================================
// Metal GPU Batched Forward Pass (B <= MAX_BATCH_CHUNK)
// Executes CB1 (Encoder GEMM + Router Top-2) -> CPU Bucketing ->
// CB2 (Bucketed Expert GEMM + Combine & Heads).
// ============================================================================
static uint32_t gpu_forward_batch(
    const float *x_batch,
    uint32_t B,
    uint32_t *out_num_buckets,
    uint32_t *opt_hits_accum
) {
    memcpy(g_ws_x.ptr, x_batch, (size_t)B * g_in_dim * sizeof(float));

    @autoreleasepool {
        // --- CB 1: Encoder GEMM + Router Top-2 ---
        id<MTLCommandBuffer> cb1 = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

        uint32_t B_u = B;
        uint32_t K_u = g_in_dim;

        [enc1 setComputePipelineState:g_pso_enc_fwd];
        [enc1 setBuffer:g_ws_x.mtl      offset:0 atIndex:0];
        [enc1 setBuffer:g_enc_w.mtl     offset:0 atIndex:1];
        [enc1 setBuffer:g_enc_b.mtl     offset:0 atIndex:2];
        [enc1 setBuffer:g_ws_z0_pre.mtl offset:0 atIndex:3];
        [enc1 setBuffer:g_ws_z0.mtl     offset:0 atIndex:4];
        [enc1 setBytes:&B_u length:sizeof(uint32_t) atIndex:5];
        [enc1 setBytes:&K_u length:sizeof(uint32_t) atIndex:6];
        [enc1 dispatchThreadgroups:MTLSizeMake(Z_DIM / 32, (B + 31) / 32, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc1 setComputePipelineState:g_pso_router];
        [enc1 setBuffer:g_ws_z0.mtl    offset:0 atIndex:0];
        [enc1 setBuffer:g_rtr_w.mtl    offset:0 atIndex:1];
        [enc1 setBuffer:g_rtr_b.mtl    offset:0 atIndex:2];
        [enc1 setBuffer:g_rtr_bal.mtl  offset:0 atIndex:3];
        [enc1 setBuffer:g_ws_e1.mtl    offset:0 atIndex:4];
        [enc1 setBuffer:g_ws_e2.mtl    offset:0 atIndex:5];
        [enc1 setBuffer:g_ws_g1.mtl    offset:0 atIndex:6];
        [enc1 setBuffer:g_ws_g2.mtl    offset:0 atIndex:7];
        [enc1 setBytes:&B_u length:sizeof(uint32_t) atIndex:8];
        [enc1 dispatchThreadgroups:MTLSizeMake(B, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc1 endEncoding];
        [cb1 commit];
        [cb1 waitUntilCompleted];

        // --- CPU Expert Bucketing (~5 us) ---
        uint32_t n_tiles = build_expert_buckets(
            B, (const int *)g_ws_e1.ptr, (const int *)g_ws_e2.ptr,
            out_num_buckets, opt_hits_accum
        );

        // --- CB 2: Bucketed Expert GEMM + Combine & Heads ---
        id<MTLCommandBuffer> cb2 = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];

        if (n_tiles > 0) {
            [enc2 setComputePipelineState:g_pso_exp_fwd];
            [enc2 setBuffer:g_ws_z0.mtl      offset:0 atIndex:0];
            [enc2 setBuffer:g_exp_w.mtl      offset:0 atIndex:1];
            [enc2 setBuffer:g_exp_b.mtl      offset:0 atIndex:2];
            [enc2 setBuffer:g_ws_tiles.mtl   offset:0 atIndex:3];
            [enc2 setBuffer:g_ws_tsample.mtl offset:0 atIndex:4];
            [enc2 setBuffer:g_ws_tslot.mtl   offset:0 atIndex:5];
            [enc2 setBuffer:g_ws_e1_pre.mtl  offset:0 atIndex:6];
            [enc2 setBuffer:g_ws_e1_act.mtl  offset:0 atIndex:7];
            [enc2 setBuffer:g_ws_e2_pre.mtl  offset:0 atIndex:8];
            [enc2 setBuffer:g_ws_e2_act.mtl  offset:0 atIndex:9];
            [enc2 dispatchThreadgroups:MTLSizeMake(Z_DIM / 32, n_tiles, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        HeadParamsC hp = { B, g_n_cls, g_n_tag, g_emb_dim };
        [enc2 setComputePipelineState:g_pso_heads];
        [enc2 setBuffer:g_ws_z0.mtl      offset:0 atIndex:0];
        [enc2 setBuffer:g_ws_e1_act.mtl  offset:0 atIndex:1];
        [enc2 setBuffer:g_ws_e2_act.mtl  offset:0 atIndex:2];
        [enc2 setBuffer:g_ws_g1.mtl      offset:0 atIndex:3];
        [enc2 setBuffer:g_ws_g2.mtl      offset:0 atIndex:4];
        [enc2 setBuffer:g_ws_zout.mtl    offset:0 atIndex:5];
        [enc2 setBuffer:g_dec_w.mtl      offset:0 atIndex:6];
        [enc2 setBuffer:g_dec_b.mtl      offset:0 atIndex:7];
        [enc2 setBuffer:g_ws_probs.mtl   offset:0 atIndex:8];
        [enc2 setBuffer:g_ws_preds.mtl   offset:0 atIndex:9];
        [enc2 setBuffer:g_tag_w.mtl      offset:0 atIndex:10];
        [enc2 setBuffer:g_tag_b.mtl      offset:0 atIndex:11];
        [enc2 setBuffer:g_ws_tprobs.mtl  offset:0 atIndex:12];
        [enc2 setBuffer:g_ws_tpreds.mtl  offset:0 atIndex:13];
        [enc2 setBuffer:g_emb_w.mtl      offset:0 atIndex:14];
        [enc2 setBuffer:g_emb_b.mtl      offset:0 atIndex:15];
        [enc2 setBuffer:g_ws_emb.mtl     offset:0 atIndex:16];
        [enc2 setBuffer:g_ws_invnorm.mtl offset:0 atIndex:17];
        [enc2 setBytes:&hp length:sizeof(HeadParamsC) atIndex:18];
        [enc2 dispatchThreadgroups:MTLSizeMake(B, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        return n_tiles;
    }
}

// ============================================================================
// Multi-Threaded CPU Batch Inference Worker (for Hetero GPU+CPU Split)
// ============================================================================
typedef struct {
    const float *x_batch;
    int start;
    int end;
    float *out_probs;
    float *out_tprobs;
    float *out_emb;
    int   *out_preds;
    int   *out_tpreds;
    int   *out_e1;
    int   *out_e2;
} CpuInferRangeArg;

static void *cpu_infer_range_worker(void *arg_p) {
    CpuInferRangeArg *a = (CpuInferRangeArg *)arg_p;
    CpuCtx *ctx = (CpuCtx *)calloc(1, sizeof(CpuCtx));
    if (!ctx) return NULL;
    for (int i = a->start; i < a->end; i++) {
        int pred = moe_forward_cpu(ctx, a->x_batch + (size_t)i * g_in_dim);
        if (a->out_preds) a->out_preds[i] = pred;
        if (a->out_probs) memcpy(a->out_probs + (size_t)i * g_n_cls, ctx->probs, g_n_cls * sizeof(float));
        if (a->out_tpreds && g_n_tag > 0) a->out_tpreds[i] = ctx->tag_pred;
        if (a->out_tprobs && g_n_tag > 0) memcpy(a->out_tprobs + (size_t)i * g_n_tag, ctx->tag_probs, g_n_tag * sizeof(float));
        if (a->out_emb && g_emb_dim > 0) memcpy(a->out_emb + (size_t)i * g_emb_dim, ctx->emb_out, g_emb_dim * sizeof(float));
        if (a->out_e1) a->out_e1[i] = ctx->e1;
        if (a->out_e2) a->out_e2[i] = ctx->e2;
    }
    free(ctx);
    return NULL;
}

static int run_infer_batch_internal(
    const float *x_batch,
    int n_samples,
    float *out_probs,
    float *out_tprobs,
    float *out_emb,
    int *out_preds,
    int *out_tpreds,
    int *out_e1,
    int *out_e2
) {
    if (!g_model_ready || !x_batch || n_samples <= 0) return -1;

    int use_gpu = (g_gpu_available && g_gpu_pct > 0 && n_samples >= 4);
    int n_gpu = use_gpu ? (n_samples * g_gpu_pct) / 100 : 0;
    if (use_gpu && n_gpu == 0) n_gpu = n_samples;
    int n_cpu = n_samples - n_gpu;

    // Spawn CPU worker threads concurrently for [n_gpu, n_samples)
    pthread_t threads[N_THREADS];
    CpuInferRangeArg args[N_THREADS];
    int n_cpu_threads = 0;
    if (n_cpu > 0) {
        n_cpu_threads = (n_cpu < N_THREADS) ? n_cpu : N_THREADS;
        for (int t = 0; t < n_cpu_threads; t++) {
            int s = n_gpu + (t * n_cpu) / n_cpu_threads;
            int e = n_gpu + ((t + 1) * n_cpu) / n_cpu_threads;
            args[t] = (CpuInferRangeArg){
                x_batch, s, e, out_probs, out_tprobs, out_emb,
                out_preds, out_tpreds, out_e1, out_e2
            };
            pthread_create(&threads[t], NULL, cpu_infer_range_worker, &args[t]);
        }
    }

    // Run Metal GPU in chunks of MAX_BATCH_CHUNK for [0, n_gpu)
    for (int off = 0; off < n_gpu; off += MAX_BATCH_CHUNK) {
        uint32_t chunk = (uint32_t)((n_gpu - off > MAX_BATCH_CHUNK) ? MAX_BATCH_CHUNK : (n_gpu - off));
        gpu_forward_batch(x_batch + (size_t)off * g_in_dim, chunk, NULL, NULL);

        if (out_preds)  memcpy(out_preds + off, g_ws_preds.ptr, chunk * sizeof(int));
        if (out_probs)  memcpy(out_probs + (size_t)off * g_n_cls, g_ws_probs.ptr, (size_t)chunk * g_n_cls * sizeof(float));
        if (out_tpreds && g_n_tag > 0) memcpy(out_tpreds + off, g_ws_tpreds.ptr, chunk * sizeof(int));
        if (out_tprobs && g_n_tag > 0) memcpy(out_tprobs + (size_t)off * g_n_tag, g_ws_tprobs.ptr, (size_t)chunk * g_n_tag * sizeof(float));
        if (out_emb && g_emb_dim > 0)  memcpy(out_emb + (size_t)off * g_emb_dim, g_ws_emb.ptr, (size_t)chunk * g_emb_dim * sizeof(float));
        if (out_e1)     memcpy(out_e1 + off, g_ws_e1.ptr, chunk * sizeof(int));
        if (out_e2)     memcpy(out_e2 + off, g_ws_e2.ptr, chunk * sizeof(int));
    }

    for (int t = 0; t < n_cpu_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    return 0;
}

// ============================================================================
// CPU Concurrent Encoder Weight Update Helper (for Hetero Training Split)
// ============================================================================
typedef struct {
    int r_start;
    int r_end;
    uint32_t B;
    float lr;
    float decay;
    const float *dZ0_pre;
    const float *X;
} CpuEncUpdArg;

static void *cpu_enc_upd_worker(void *arg_p) {
    CpuEncUpdArg *a = (CpuEncUpdArg *)arg_p;
    int in_dim = (int)g_in_dim;
    for (int r = a->r_start; r < a->r_end; r++) {
        float *w_row = g_enc_w.ptr + (size_t)r * in_dim;
        float bgrad = 0.0f;
        // Scale row by decay once, then accumulate -lr * dZ0_pre[b, r] * X[b]
        float32x4_t vd = vdupq_n_f32(a->decay);
        for (int c = 0; c < in_dim; c += 4) {
            vst1q_f32(w_row + c, vmulq_f32(vld1q_f32(w_row + c), vd));
        }
        for (uint32_t b = 0; b < a->B; b++) {
            float g = a->dZ0_pre[b * Z_DIM + r];
            bgrad += g;
            axpy_neon(w_row, a->X + (size_t)b * in_dim, -a->lr * g, in_dim);
        }
        g_enc_b.ptr[r] -= a->lr * bgrad;
    }
    return NULL;
}

// ============================================================================
// Pure CPU 8-Thread Training (Exact spes_moe.s Fallback for small dims / cpu-only)
// ============================================================================
typedef struct {
    int start;
    int end;
    const float    *X;
    const uint32_t *Y;
    const uint32_t *Y_tag;
    const float    *Y_emb;
    float cur_lr;
    float cur_decay;
    int   correct;
    float loss;
    uint32_t hits[N_EXPERTS];
} CpuTrainWorkerArg;

static float head_ce_backward_cpu(
    int target, int n_cls, float *W, float *b,
    const float *probs, float *dlog, const float *zout, float *dzout,
    float cur_lr, float cur_decay
) {
    float loss = -logf(probs[target] + EPS_VAL);
    for (int c = 0; c < n_cls; c++) {
        dlog[c] = probs[c] - ((c == target) ? 1.0f : 0.0f);
    }
    for (int c = 0; c < n_cls; c++) {
        float *wc = W + (size_t)c * Z_DIM;
        axpy_neon(dzout, wc, dlog[c], Z_DIM);
        float step = cur_lr * dlog[c];
        b[c] -= step;
        axpy_wd_neon(wc, zout, -step, cur_decay, Z_DIM);
    }
    return loss;
}

static void *cpu_train_worker(void *arg_p) {
    CpuTrainWorkerArg *a = (CpuTrainWorkerArg *)arg_p;
    CpuCtx *ctx = (CpuCtx *)calloc(1, sizeof(CpuCtx));
    if (!ctx) return NULL;
    float loss_sum = 0.0f;
    int corr = 0;

    for (int i = a->start; i < a->end; i++) {
        const float *x = a->X + (size_t)i * g_in_dim;
        int y_risk = (int)a->Y[i];
        int pred = moe_forward_cpu(ctx, x);
        if (pred == y_risk) corr++;

        memset(ctx->dzout, 0, sizeof(ctx->dzout));
        float l = head_ce_backward_cpu(y_risk, (int)g_n_cls, g_dec_w.ptr, g_dec_b.ptr,
                                       ctx->probs, ctx->dlog, ctx->zout, ctx->dzout,
                                       a->cur_lr, a->cur_decay);
        if (g_n_tag > 0 && a->Y_tag) {
            l += head_ce_backward_cpu((int)a->Y_tag[i], (int)g_n_tag, g_tag_w.ptr, g_tag_b.ptr,
                                      ctx->tag_probs, ctx->tag_dlog, ctx->zout, ctx->dzout,
                                      a->cur_lr, a->cur_decay);
        }
        if (g_emb_dim > 0 && a->Y_emb) {
            int ed = (int)g_emb_dim;
            const float *te = a->Y_emb + (size_t)i * ed;
            float sim = dot_neon(ctx->emb_out, te, ed);
            float scale = EMB_W_VAL * ctx->inv_norm;
            for (int k = 0; k < ed; k++) {
                ctx->demb[k] = scale * (sim * ctx->emb_out[k] - te[k]);
            }
            for (int k = 0; k < ed; k++) {
                float *wk = g_emb_w.ptr + (size_t)k * Z_DIM;
                axpy_neon(ctx->dzout, wk, ctx->demb[k], Z_DIM);
                float step = a->cur_lr * ctx->demb[k];
                g_emb_b.ptr[k] -= step;
                axpy_wd_neon(wk, ctx->zout, -step, a->cur_decay, Z_DIM);
            }
            l += EMB_W_VAL * (1.0f - sim);
        }
        loss_sum += l;

        memcpy(ctx->dz0, ctx->dzout, sizeof(ctx->dz0));

        // Router Top-2 grad
        float dg1 = dot_neon(ctx->dzout, ctx->e1_act, Z_DIM);
        float dg2 = dot_neon(ctx->dzout, ctx->e2_act, Z_DIM);
        float dm1 = (dg1 - dg2) * ctx->g1 * ctx->g2;
        float rstep = a->cur_lr * dm1;
        g_rtr_b.ptr[ctx->e1] -= rstep;
        g_rtr_b.ptr[ctx->e2] += rstep;
        axpy_wd_neon(g_rtr_w.ptr + (size_t)ctx->e1 * Z_DIM, ctx->z0, -rstep, a->cur_decay, Z_DIM);
        axpy_wd_neon(g_rtr_w.ptr + (size_t)ctx->e2 * Z_DIM, ctx->z0,  rstep, a->cur_decay, Z_DIM);

        // Top-2 Expert backward
        int eids[2] = { ctx->e1, ctx->e2 };
        float gs[2] = { ctx->g1, ctx->g2 };
        const float *epres[2] = { ctx->e1_pre, ctx->e2_pre };
        for (int s = 0; s < 2; s++) {
            float *ew = g_exp_w.ptr + (size_t)eids[s] * Z_DIM * Z_DIM;
            float *eb = g_exp_b.ptr + (size_t)eids[s] * Z_DIM;
            for (int r = 0; r < Z_DIM; r++) {
                float d = ctx->dzout[r] * gs[s];
                ctx->depre[r] = (epres[s][r] > 0.0f) ? d : (d * LEAKY_SLOPE);
            }
            for (int r = 0; r < Z_DIM; r++) {
                float *wr = ew + (size_t)r * Z_DIM;
                axpy_neon(ctx->dz0, wr, ctx->depre[r], Z_DIM);
                float step = a->cur_lr * ctx->depre[r];
                eb[r] -= step;
                axpy_wd_neon(wr, ctx->z0, -step, a->cur_decay, Z_DIM);
            }
        }

        // Shared Encoder backward
        int in_dim = (int)g_in_dim;
        for (int r = 0; r < Z_DIM; r++) {
            float d = (ctx->z0_pre[r] > 0.0f) ? ctx->dz0[r] : (ctx->dz0[r] * LEAKY_SLOPE);
            float step = a->cur_lr * d;
            g_enc_b.ptr[r] -= step;
            axpy_wd_neon(g_enc_w.ptr + (size_t)r * in_dim, x, -step, a->cur_decay, in_dim);
        }
    }

    a->correct = corr;
    a->loss = loss_sum;
    memcpy(a->hits, ctx->hits, sizeof(a->hits));
    free(ctx);
    return NULL;
}

// ============================================================================
// Aux-Loss-Free Load Balancing (Exact DeepSeek-V3 / spes_moe.s Formula)
// ============================================================================
static void update_load_balance(const uint32_t sub_hits[N_EXPERTS], uint32_t ep_hits[N_EXPERTS],
                                int sub_cnt, float cur_bal_lr) {
    for (int e = 0; e < N_EXPERTS; e++) ep_hits[e] += sub_hits[e];
    float target = (float)sub_cnt * 0.125f; // 2 / 16
    float denom = (target > 1.0f) ? target : 1.0f;
    float mean = 0.0f;
    for (int e = 0; e < N_EXPERTS; e++) {
        float err = (target - (float)sub_hits[e]) / denom;
        if (err > 1.0f) err = 1.0f;
        if (err < -1.0f) err = -1.0f;
        g_rtr_bal.ptr[e] += err * cur_bal_lr;
        mean += g_rtr_bal.ptr[e];
    }
    mean *= 0.0625f;
    for (int e = 0; e < N_EXPERTS; e++) {
        float v = g_rtr_bal.ptr[e] - mean;
        if (v > BAL_CAP) v = BAL_CAP;
        if (v < -BAL_CAP) v = -BAL_CAP;
        g_rtr_bal.ptr[e] = v;
    }
}

// ============================================================================
// Heterogeneous GPU + CPU Mini-Batch Training Step (B <= TRAIN_MINI_BATCH)
//   - GPU CB1 + CPU Bucketing + GPU CB2: Forward pass
//   - CPU (NEON): Heads backward, Router gate update, dE1_pre / dE2_pre
//   - GPU CB3: Expert dZ0 GEMM, Expert Weight Update GEMM, dZ0_pre finalize,
//              Encoder Weight Update GEMM [0, gpu_rows)
//   - CPU Threads (concurrent with CB3): Encoder Weight Update [gpu_rows, 512)
// ============================================================================
static void hetero_train_minibatch(
    const float *X_mb,
    const uint32_t *Y_mb,
    const uint32_t *Y_tag_mb,
    const float *Y_emb_mb,
    uint32_t B,
    float cur_lr,
    uint32_t sub_hits[N_EXPERTS],
    int *out_corr,
    float *out_loss
) {
    uint32_t n_buckets = 0;
    uint32_t n_tiles = gpu_forward_batch(X_mb, B, &n_buckets, sub_hits);

    // --- CPU: Heads backward + Router gate update + dE_pre ---
    const int *e1_arr   = (const int *)g_ws_e1.ptr;
    const int *e2_arr   = (const int *)g_ws_e2.ptr;
    const float *g1_arr = g_ws_g1.ptr;
    const float *g2_arr = g_ws_g2.ptr;
    const int *preds    = (const int *)g_ws_preds.ptr;
    float decay_one     = 1.0f - cur_lr * WD_VAL;

    float dlog[MAX_CLASSES];
    float demb[MAX_EMB_DIM];
    int corr = 0;
    float loss_sum = 0.0f;

    for (uint32_t b = 0; b < B; b++) {
        int y_risk = (int)Y_mb[b];
        if (preds[b] == y_risk) corr++;

        float *dzout_b = g_ws_dzout.ptr + (size_t)b * Z_DIM;
        const float *zout_b = g_ws_zout.ptr + (size_t)b * Z_DIM;
        memset(dzout_b, 0, Z_DIM * sizeof(float));

        loss_sum += head_ce_backward_cpu(
            y_risk, (int)g_n_cls, g_dec_w.ptr, g_dec_b.ptr,
            g_ws_probs.ptr + (size_t)b * g_n_cls, dlog, zout_b, dzout_b,
            cur_lr, decay_one
        );

        if (g_n_tag > 0 && Y_tag_mb) {
            loss_sum += head_ce_backward_cpu(
                (int)Y_tag_mb[b], (int)g_n_tag, g_tag_w.ptr, g_tag_b.ptr,
                g_ws_tprobs.ptr + (size_t)b * g_n_tag, dlog, zout_b, dzout_b,
                cur_lr, decay_one
            );
        }

        if (g_emb_dim > 0 && Y_emb_mb) {
            int ed = (int)g_emb_dim;
            const float *u = g_ws_emb.ptr + (size_t)b * ed;
            const float *te = Y_emb_mb + (size_t)b * ed;
            float sim = dot_neon(u, te, ed);
            float scale = EMB_W_VAL * g_ws_invnorm.ptr[b];
            for (int k = 0; k < ed; k++) demb[k] = scale * (sim * u[k] - te[k]);
            for (int k = 0; k < ed; k++) {
                float *wk = g_emb_w.ptr + (size_t)k * Z_DIM;
                axpy_neon(dzout_b, wk, demb[k], Z_DIM);
                float step = cur_lr * demb[k];
                g_emb_b.ptr[k] -= step;
                axpy_wd_neon(wk, zout_b, -step, decay_one, Z_DIM);
            }
            loss_sum += EMB_W_VAL * (1.0f - sim);
        }

        // Router Top-2 gradient update
        const float *e1_act = g_ws_e1_act.ptr + (size_t)b * Z_DIM;
        const float *e2_act = g_ws_e2_act.ptr + (size_t)b * Z_DIM;
        const float *z0_b   = g_ws_z0.ptr + (size_t)b * Z_DIM;
        float dg1 = dot_neon(dzout_b, e1_act, Z_DIM);
        float dg2 = dot_neon(dzout_b, e2_act, Z_DIM);
        float dm1 = (dg1 - dg2) * g1_arr[b] * g2_arr[b];
        float rstep = cur_lr * dm1;
        int id1 = e1_arr[b], id2 = e2_arr[b];
        g_rtr_b.ptr[id1] -= rstep;
        g_rtr_b.ptr[id2] += rstep;
        axpy_wd_neon(g_rtr_w.ptr + (size_t)id1 * Z_DIM, z0_b, -rstep, decay_one, Z_DIM);
        axpy_wd_neon(g_rtr_w.ptr + (size_t)id2 * Z_DIM, z0_b,  rstep, decay_one, Z_DIM);

        // Prepare dE1_pre & dE2_pre for GPU expert backward
        const float *e1_pre = g_ws_e1_pre.ptr + (size_t)b * Z_DIM;
        const float *e2_pre = g_ws_e2_pre.ptr + (size_t)b * Z_DIM;
        float *de1 = g_ws_de1_pre.ptr + (size_t)b * Z_DIM;
        float *de2 = g_ws_de2_pre.ptr + (size_t)b * Z_DIM;
        float g1 = g1_arr[b], g2 = g2_arr[b];
        for (int r = 0; r < Z_DIM; r++) {
            float d1 = dzout_b[r] * g1;
            de1[r] = (e1_pre[r] > 0.0f) ? d1 : (d1 * LEAKY_SLOPE);
            float d2 = dzout_b[r] * g2;
            de2[r] = (e2_pre[r] > 0.0f) ? d2 : (d2 * LEAKY_SLOPE);
        }
    }

    *out_corr += corr;
    *out_loss += loss_sum;

    // --- GPU CB3a: Expert Bwd dZ0 + Expert Weight Update + Finalize dZ0_pre ---
    uint32_t gpu_enc_rows = ((uint32_t)((Z_DIM * g_gpu_pct) / 100) + 31u) & ~31u;
    if (gpu_enc_rows > Z_DIM) gpu_enc_rows = Z_DIM;
    if (g_gpu_pct == 100) gpu_enc_rows = Z_DIM;

    @autoreleasepool {
        id<MTLCommandBuffer> cb3 = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];

        if (n_tiles > 0) {
            [enc3 setComputePipelineState:g_pso_exp_bwd_dz0];
            [enc3 setBuffer:g_ws_de1_pre.mtl offset:0 atIndex:0];
            [enc3 setBuffer:g_ws_de2_pre.mtl offset:0 atIndex:1];
            [enc3 setBuffer:g_exp_w.mtl      offset:0 atIndex:2];
            [enc3 setBuffer:g_ws_tiles.mtl   offset:0 atIndex:3];
            [enc3 setBuffer:g_ws_tsample.mtl offset:0 atIndex:4];
            [enc3 setBuffer:g_ws_tslot.mtl   offset:0 atIndex:5];
            [enc3 setBuffer:g_ws_dz0_e1.mtl  offset:0 atIndex:6];
            [enc3 setBuffer:g_ws_dz0_e2.mtl  offset:0 atIndex:7];
            [enc3 dispatchThreadgroups:MTLSizeMake(Z_DIM / 32, n_tiles, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        float lr_exp = cur_lr * 4.5f;
        float lr_enc = cur_lr * 6.0f;

        if (n_buckets > 0) {
            UpdateParamsC up_exp = { lr_exp, WD_VAL, B, Z_DIM, 0, Z_DIM };
            [enc3 setComputePipelineState:g_pso_exp_upd];
            [enc3 setBuffer:g_exp_w.mtl      offset:0 atIndex:0];
            [enc3 setBuffer:g_exp_b.mtl      offset:0 atIndex:1];
            [enc3 setBuffer:g_ws_de1_pre.mtl offset:0 atIndex:2];
            [enc3 setBuffer:g_ws_de2_pre.mtl offset:0 atIndex:3];
            [enc3 setBuffer:g_ws_z0.mtl      offset:0 atIndex:4];
            [enc3 setBuffer:g_ws_buckets.mtl offset:0 atIndex:5];
            [enc3 setBuffer:g_ws_tsample.mtl offset:0 atIndex:6];
            [enc3 setBuffer:g_ws_tslot.mtl   offset:0 atIndex:7];
            [enc3 setBytes:&up_exp length:sizeof(UpdateParamsC) atIndex:8];
            [enc3 dispatchThreadgroups:MTLSizeMake(Z_DIM / 32, Z_DIM / 32, n_buckets)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        uint32_t total_z = B * Z_DIM;
        [enc3 setComputePipelineState:g_pso_fin_dz0];
        [enc3 setBuffer:g_ws_dzout.mtl   offset:0 atIndex:0];
        [enc3 setBuffer:g_ws_dz0_e1.mtl  offset:0 atIndex:1];
        [enc3 setBuffer:g_ws_dz0_e2.mtl  offset:0 atIndex:2];
        [enc3 setBuffer:g_ws_z0_pre.mtl  offset:0 atIndex:3];
        [enc3 setBuffer:g_ws_dz0_pre.mtl offset:0 atIndex:4];
        [enc3 setBytes:&total_z length:sizeof(uint32_t) atIndex:5];
        [enc3 dispatchThreadgroups:MTLSizeMake((total_z + 255) / 256, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (gpu_enc_rows == Z_DIM) {
            // Pure GPU Encoder Weight Update in the same Command Buffer (zero extra sync!)
            UpdateParamsC up_enc = { lr_enc, WD_VAL, B, g_in_dim, 0, Z_DIM };
            [enc3 setComputePipelineState:g_pso_enc_upd];
            [enc3 setBuffer:g_enc_w.mtl      offset:0 atIndex:0];
            [enc3 setBuffer:g_enc_b.mtl      offset:0 atIndex:1];
            [enc3 setBuffer:g_ws_dz0_pre.mtl offset:0 atIndex:2];
            [enc3 setBuffer:g_ws_x.mtl       offset:0 atIndex:3];
            [enc3 setBytes:&up_enc length:sizeof(UpdateParamsC) atIndex:4];
            [enc3 dispatchThreadgroups:MTLSizeMake((g_in_dim + 31) / 32, Z_DIM / 32, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc3 endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
        } else {
            // Wait for dZ0_pre, then co-execute GPU [0, gpu_enc_rows) + CPU [gpu_enc_rows, 512)
            [enc3 endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];

            id<MTLCommandBuffer> cb4 = nil;
            if (gpu_enc_rows > 0) {
                cb4 = [g_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
                UpdateParamsC up_enc = { lr_enc, WD_VAL, B, g_in_dim, 0, gpu_enc_rows };
                [enc4 setComputePipelineState:g_pso_enc_upd];
                [enc4 setBuffer:g_enc_w.mtl      offset:0 atIndex:0];
                [enc4 setBuffer:g_enc_b.mtl      offset:0 atIndex:1];
                [enc4 setBuffer:g_ws_dz0_pre.mtl offset:0 atIndex:2];
                [enc4 setBuffer:g_ws_x.mtl       offset:0 atIndex:3];
                [enc4 setBytes:&up_enc length:sizeof(UpdateParamsC) atIndex:4];
                [enc4 dispatchThreadgroups:MTLSizeMake((g_in_dim + 31) / 32, gpu_enc_rows / 32, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc4 endEncoding];
                [cb4 commit];
            }

            // Concurrently run ARM64 NEON CPU threads on [gpu_enc_rows, Z_DIM)
            int rem_rows = Z_DIM - (int)gpu_enc_rows;
            int n_thr = (rem_rows >= 4) ? 4 : rem_rows;
            pthread_t th[4];
            CpuEncUpdArg uargs[4];
            float eff_enc_lr = lr_enc / (float)B;
            float decay_mb = 1.0f - eff_enc_lr * WD_VAL;
            for (int t = 0; t < n_thr; t++) {
                int rs = (int)gpu_enc_rows + (t * rem_rows) / n_thr;
                int re = (int)gpu_enc_rows + ((t + 1) * rem_rows) / n_thr;
                uargs[t] = (CpuEncUpdArg){ rs, re, B, eff_enc_lr, decay_mb, g_ws_dz0_pre.ptr, g_ws_x.ptr };
                pthread_create(&th[t], NULL, cpu_enc_upd_worker, &uargs[t]);
            }
            for (int t = 0; t < n_thr; t++) pthread_join(th[t], NULL);
            if (cb4) [cb4 waitUntilCompleted];
        }
    }
}

// ============================================================================
// Public C API Implementation (100% ABI Compatible with libspes_moe.dylib)
// ============================================================================
void spes_moe_free(void) {
    g_model_ready = 0;
    shared_free(&g_enc_w);   shared_free(&g_enc_b);
    shared_free(&g_rtr_w);   shared_free(&g_rtr_b); shared_free(&g_rtr_bal);
    shared_free(&g_exp_w);   shared_free(&g_exp_b);
    shared_free(&g_dec_w);   shared_free(&g_dec_b);
    shared_free(&g_tag_w);   shared_free(&g_tag_b);
    shared_free(&g_emb_w);   shared_free(&g_emb_b);

    shared_free(&g_ws_x);       shared_free(&g_ws_z0_pre); shared_free(&g_ws_z0);
    shared_free(&g_ws_e1);      shared_free(&g_ws_e2);
    shared_free(&g_ws_g1);      shared_free(&g_ws_g2);
    shared_free(&g_ws_e1_pre);  shared_free(&g_ws_e1_act);
    shared_free(&g_ws_e2_pre);  shared_free(&g_ws_e2_act);
    shared_free(&g_ws_zout);    shared_free(&g_ws_probs);  shared_free(&g_ws_preds);
    shared_free(&g_ws_tprobs);  shared_free(&g_ws_tpreds);
    shared_free(&g_ws_emb);     shared_free(&g_ws_invnorm);
    shared_free(&g_ws_tiles);   shared_free(&g_ws_buckets);
    shared_free(&g_ws_tsample); shared_free(&g_ws_tslot);
    shared_free(&g_ws_dzout);   shared_free(&g_ws_de1_pre); shared_free(&g_ws_de2_pre);
    shared_free(&g_ws_dz0_e1);  shared_free(&g_ws_dz0_e2);  shared_free(&g_ws_dz0_pre);

    g_version = 1;
    g_in_dim = 0;
    g_n_cls = 0;
    g_n_tag = 0;
    g_emb_dim = 0;
}

int spes_moe_save(const char *model_path) {
    if (!g_model_ready || !model_path) return -1;
    FILE *fp = fopen(model_path, "wb");
    if (!fp) return -1;

    uint32_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = SPMOE_MAGIC;
    hdr[1] = g_version;
    hdr[2] = g_in_dim;
    hdr[3] = Z_DIM;
    hdr[4] = N_EXPERTS;
    hdr[5] = g_n_cls;
    hdr[6] = g_n_tag;
    hdr[7] = g_emb_dim;
    memcpy(&hdr[8], &g_best_acc, sizeof(float));

    fwrite(hdr, 1, 64, fp);
    fwrite(g_enc_w.ptr, sizeof(float), (size_t)Z_DIM * g_in_dim, fp);
    fwrite(g_enc_b.ptr, sizeof(float), Z_DIM, fp);
    fwrite(g_rtr_w.ptr, sizeof(float), (size_t)N_EXPERTS * Z_DIM, fp);
    fwrite(g_rtr_b.ptr, sizeof(float), N_EXPERTS, fp);
    fwrite(g_rtr_bal.ptr, sizeof(float), N_EXPERTS, fp);
    fwrite(g_exp_w.ptr, sizeof(float), (size_t)N_EXPERTS * Z_DIM * Z_DIM, fp);
    fwrite(g_exp_b.ptr, sizeof(float), (size_t)N_EXPERTS * Z_DIM, fp);
    fwrite(g_dec_w.ptr, sizeof(float), (size_t)g_n_cls * Z_DIM, fp);
    fwrite(g_dec_b.ptr, sizeof(float), g_n_cls, fp);
    if (g_n_tag > 0) {
        fwrite(g_tag_w.ptr, sizeof(float), (size_t)g_n_tag * Z_DIM, fp);
        fwrite(g_tag_b.ptr, sizeof(float), g_n_tag, fp);
    }
    if (g_emb_dim > 0) {
        fwrite(g_emb_w.ptr, sizeof(float), (size_t)g_emb_dim * Z_DIM, fp);
        fwrite(g_emb_b.ptr, sizeof(float), g_emb_dim, fp);
    }
    fclose(fp);
    return 0;
}

int spes_moe_load(const char *model_path) {
    init_metal_once();
    if (!model_path) return -1;
    spes_moe_free();

    FILE *fp = fopen(model_path, "rb");
    if (!fp) return -1;

    uint32_t hdr[16];
    if (fread(hdr, 1, 64, fp) != 64) { fclose(fp); return -1; }
    if (hdr[0] != SPMOE_MAGIC) { fclose(fp); return -1; }
    if (hdr[1] < 1 || hdr[1] > 2) { fclose(fp); return -1; }
    if (hdr[2] < 16 || hdr[2] > MAX_IN_DIM || (hdr[2] & 15u)) { fclose(fp); return -1; }
    if (hdr[3] != Z_DIM || hdr[4] != N_EXPERTS) { fclose(fp); return -1; }
    if (hdr[5] < 2 || hdr[5] > MAX_CLASSES) { fclose(fp); return -1; }
    if (hdr[6] > MAX_CLASSES) { fclose(fp); return -1; }
    if (hdr[7] > MAX_EMB_DIM || (hdr[7] & 15u)) { fclose(fp); return -1; }

    g_version = hdr[1];
    g_in_dim  = hdr[2];
    g_n_cls   = hdr[5];
    g_n_tag   = hdr[6];
    g_emb_dim = hdr[7];
    memcpy(&g_best_acc, &hdr[8], sizeof(float));

    if (alloc_model_buffers(0) != 0) {
        fclose(fp);
        spes_moe_free();
        return -1;
    }

    size_t ok = 1;
    ok &= (fread(g_enc_w.ptr,   sizeof(float), (size_t)Z_DIM * g_in_dim, fp) == (size_t)Z_DIM * g_in_dim);
    ok &= (fread(g_enc_b.ptr,   sizeof(float), Z_DIM, fp) == Z_DIM);
    ok &= (fread(g_rtr_w.ptr,   sizeof(float), (size_t)N_EXPERTS * Z_DIM, fp) == (size_t)N_EXPERTS * Z_DIM);
    ok &= (fread(g_rtr_b.ptr,   sizeof(float), N_EXPERTS, fp) == N_EXPERTS);
    ok &= (fread(g_rtr_bal.ptr, sizeof(float), N_EXPERTS, fp) == N_EXPERTS);
    ok &= (fread(g_exp_w.ptr,   sizeof(float), (size_t)N_EXPERTS * Z_DIM * Z_DIM, fp) == (size_t)N_EXPERTS * Z_DIM * Z_DIM);
    ok &= (fread(g_exp_b.ptr,   sizeof(float), (size_t)N_EXPERTS * Z_DIM, fp) == (size_t)N_EXPERTS * Z_DIM);
    ok &= (fread(g_dec_w.ptr,   sizeof(float), (size_t)g_n_cls * Z_DIM, fp) == (size_t)g_n_cls * Z_DIM);
    ok &= (fread(g_dec_b.ptr,   sizeof(float), g_n_cls, fp) == g_n_cls);
    if (g_n_tag > 0) {
        ok &= (fread(g_tag_w.ptr, sizeof(float), (size_t)g_n_tag * Z_DIM, fp) == (size_t)g_n_tag * Z_DIM);
        ok &= (fread(g_tag_b.ptr, sizeof(float), g_n_tag, fp) == g_n_tag);
    }
    if (g_emb_dim > 0) {
        ok &= (fread(g_emb_w.ptr, sizeof(float), (size_t)g_emb_dim * Z_DIM, fp) == (size_t)g_emb_dim * Z_DIM);
        ok &= (fread(g_emb_b.ptr, sizeof(float), g_emb_dim, fp) == g_emb_dim);
    }
    fclose(fp);
    if (!ok) {
        spes_moe_free();
        return -1;
    }

    g_model_ready = 1;
    return 0;
}

int spes_moe_infer(const float *x, float *out_probs, int *out_e1, int *out_e2) {
    if (!g_model_ready || !x) return -1;
    CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    int pred = moe_forward_cpu(&ctx, x);
    if (out_probs) memcpy(out_probs, ctx.probs, g_n_cls * sizeof(float));
    if (out_e1) *out_e1 = ctx.e1;
    if (out_e2) *out_e2 = ctx.e2;
    return pred;
}

int spes_moe_infer_v2(
    const float *x,
    float *out_risk_probs,
    float *out_tag_probs,
    float *out_embed,
    int *out_risk_cls,
    int *out_tag_cls,
    int *out_e1,
    int *out_e2
) {
    if (!g_model_ready || !x) return -1;
    CpuCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    int pred = moe_forward_cpu(&ctx, x);
    if (out_risk_cls) *out_risk_cls = pred;
    if (out_tag_cls)  *out_tag_cls  = ctx.tag_pred;
    if (out_e1)       *out_e1       = ctx.e1;
    if (out_e2)       *out_e2       = ctx.e2;
    if (out_risk_probs) memcpy(out_risk_probs, ctx.probs, g_n_cls * sizeof(float));
    if (out_tag_probs && g_n_tag > 0) memcpy(out_tag_probs, ctx.tag_probs, g_n_tag * sizeof(float));
    if (out_embed && g_emb_dim > 0) memcpy(out_embed, ctx.emb_out, g_emb_dim * sizeof(float));
    return 0;
}

int spes_moe_infer_batch(
    const float *x_batch,
    int n_samples,
    float *out_probs,
    int *out_preds,
    int *out_e1,
    int *out_e2
) {
    return run_infer_batch_internal(
        x_batch, n_samples, out_probs, NULL, NULL, out_preds, NULL, out_e1, out_e2
    );
}

int spes_moe_infer_v2_batch(
    const float *x_batch,
    int n_samples,
    float *out_risk_probs,
    float *out_tag_probs,
    float *out_embed,
    int *out_risk_cls,
    int *out_tag_cls,
    int *out_e1,
    int *out_e2
) {
    return run_infer_batch_internal(
        x_batch, n_samples, out_risk_probs, out_tag_probs, out_embed,
        out_risk_cls, out_tag_cls, out_e1, out_e2
    );
}

int spes_moe_in_dim(void)    { return g_model_ready ? (int)g_in_dim  : 0; }
int spes_moe_n_classes(void) { return g_model_ready ? (int)g_n_cls   : 0; }
int spes_moe_n_experts(void) { return g_model_ready ? N_EXPERTS      : 0; }
int spes_moe_n_tags(void)    { return g_model_ready ? (int)g_n_tag   : 0; }
int spes_moe_embed_dim(void) { return g_model_ready ? (int)g_emb_dim : 0; }
int spes_moe_version(void)   { return g_model_ready ? (int)g_version : 0; }

int spes_moe_hetero_gpu_available(void) {
    init_metal_once();
    return g_gpu_available;
}

int spes_moe_hetero_gpu_pct(void) {
    init_metal_once();
    return g_gpu_pct;
}

void spes_moe_hetero_set_gpu_pct(int pct) {
    init_metal_once();
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    g_gpu_pct = pct;
}

const char *spes_moe_hetero_device_name(void) {
    init_metal_once();
    return g_device_name;
}

// ============================================================================
// Heterogeneous Training Pipeline (spes_moe_train_file)
// ============================================================================
int spes_moe_train_file(const char *dataset_path, const char *out_spmoe_path,
                        int epochs, float *out_best_acc) {
    init_metal_once();
    if (!dataset_path) return -1;
    if (epochs < 1) epochs = DEF_EPOCHS;

    spes_moe_free();
    g_rng_state = 0x53504553u;
    g_best_acc = 0.0f;

    FILE *fp = fopen(dataset_path, "rb");
    if (!fp) {
        printf("ERROR: cannot open dataset %s\n", dataset_path);
        return -1;
    }

    uint32_t h0[8] = {0};
    if (fread(h0, sizeof(uint32_t), 4, fp) != 4) { fclose(fp); return -1; }

    uint32_t ver = 1, n_train = 0, n_test = 0, in_dim = 0, n_cls = 0, n_tag = 0, emb_dim = 0;
    if (h0[0] == SPBIN2_MAGIC) {
        if (fread(h0 + 4, sizeof(uint32_t), 4, fp) != 4) { fclose(fp); return -1; }
        ver     = h0[1];
        n_train = h0[2];
        n_test  = h0[3];
        in_dim  = h0[4];
        n_cls   = h0[5];
        n_tag   = h0[6];
        emb_dim = h0[7];
        if (ver != 2) { fclose(fp); return -1; }
    } else {
        ver     = 1;
        n_train = h0[0];
        n_test  = h0[1];
        in_dim  = h0[2];
        n_cls   = h0[3];
    }

    if (in_dim < 16 || in_dim > MAX_IN_DIM || (in_dim & 15u) ||
        n_cls < 2 || n_cls > MAX_CLASSES ||
        (ver == 2 && (n_tag < 2 || n_tag > MAX_CLASSES || emb_dim < 16 || emb_dim > MAX_EMB_DIM || (emb_dim & 15u)))) {
        printf("ERROR: invalid dataset dims (in_dim=%u, classes=%u, tags=%u, emb=%u)\n",
               in_dim, n_cls, n_tag, emb_dim);
        fclose(fp);
        return -1;
    }

    g_version = ver;
    g_in_dim  = in_dim;
    g_n_cls   = n_cls;
    g_n_tag   = n_tag;
    g_emb_dim = emb_dim;

    uint32_t n_total = n_train + n_test;
    float    *X     = (float *)malloc((size_t)n_total * in_dim * sizeof(float));
    uint32_t *Y     = (uint32_t *)malloc((size_t)n_total * sizeof(uint32_t));
    uint32_t *Y_tag = (ver == 2) ? (uint32_t *)malloc((size_t)n_total * sizeof(uint32_t)) : NULL;
    float    *Y_emb = (ver == 2) ? (float *)malloc((size_t)n_total * emb_dim * sizeof(float)) : NULL;

    if (!X || !Y || (ver == 2 && (!Y_tag || !Y_emb))) {
        free(X); free(Y); free(Y_tag); free(Y_emb);
        fclose(fp);
        return -1;
    }

    size_t ok = 1;
    ok &= (fread(X, sizeof(float), (size_t)n_total * in_dim, fp) == (size_t)n_total * in_dim);
    ok &= (fread(Y, sizeof(uint32_t), n_total, fp) == n_total);
    if (ver == 2) {
        ok &= (fread(Y_tag, sizeof(uint32_t), n_total, fp) == n_total);
        ok &= (fread(Y_emb, sizeof(float), (size_t)n_total * emb_dim, fp) == (size_t)n_total * emb_dim);
    }
    fclose(fp);
    if (!ok || alloc_model_buffers(1) != 0) {
        free(X); free(Y); free(Y_tag); free(Y_emb);
        spes_moe_free();
        return -1;
    }
    g_model_ready = 1;

    int use_gpu_train = (g_gpu_available && g_gpu_pct > 0 && in_dim >= 128 && n_train >= 128);
    printf("=== SPES Phase H2: Heterogeneous Metal GPU + ARM64 NEON Sparse MoE ===\n");
    printf("Device: %s | Mode: %s (gpu_pct=%d%%)\n",
           g_device_name, use_gpu_train ? "Metal+CPU Mini-Batch" : "8-Thread ARM64 NEON", g_gpu_pct);
    if (ver == 2) {
        printf("Model v2: in_dim=%u, z_dim=%u, experts=%u (Top-2), risk=%u, tag=%u, emb=%u\n",
               in_dim, Z_DIM, N_EXPERTS, n_cls, n_tag, emb_dim);
        printf("epoch | train_loss | risk_tr%% | risk_te%% |  tag_te%% | emb_cos\n");
        printf("------+------------+----------+----------+----------+--------\n");
    } else {
        printf("Model: in_dim=%u, z_dim=%u, experts=%u (Top-2), classes=%u\n",
               in_dim, Z_DIM, N_EXPERTS, n_cls);
        printf("epoch | train_loss | train_acc | test_loss | test_acc\n");
        printf("------+------------+-----------+-----------+----------\n");
    }

    float cur_lr = LR_INIT;
    float cur_bal_lr = BAL_LR_INIT;

    // Buffers for batched test evaluation
    float *te_probs  = (float *)malloc((size_t)n_test * n_cls * sizeof(float));
    int   *te_preds  = (int *)malloc((size_t)n_test * sizeof(int));
    int   *te_tpreds = (ver == 2) ? (int *)malloc((size_t)n_test * sizeof(int)) : NULL;
    float *te_emb    = (ver == 2) ? (float *)malloc((size_t)n_test * emb_dim * sizeof(float)) : NULL;

    uint32_t ep_hits[N_EXPERTS] = {0};

    for (int ep = 0; ep < epochs; ep++) {
        memset(ep_hits, 0, sizeof(ep_hits));
        float ep_loss = 0.0f;
        int ep_corr = 0;

        for (int sub = 0; sub < N_SUBSTEPS; sub++) {
            uint32_t s0 = (uint32_t)((sub * n_train) / N_SUBSTEPS);
            uint32_t s1 = (uint32_t)(((sub + 1) * n_train) / N_SUBSTEPS);
            uint32_t sub_cnt = s1 - s0;
            if (sub_cnt == 0) continue;

            uint32_t sub_hits[N_EXPERTS] = {0};

            if (use_gpu_train) {
                for (uint32_t pos = s0; pos < s1; pos += TRAIN_MINI_BATCH) {
                    uint32_t mb = (s1 - pos > TRAIN_MINI_BATCH) ? TRAIN_MINI_BATCH : (s1 - pos);
                    hetero_train_minibatch(
                        X + (size_t)pos * in_dim,
                        Y + pos,
                        Y_tag ? (Y_tag + pos) : NULL,
                        Y_emb ? (Y_emb + (size_t)pos * emb_dim) : NULL,
                        mb,
                        cur_lr,
                        sub_hits,
                        &ep_corr,
                        &ep_loss
                    );
                }
            } else {
                pthread_t th[N_THREADS];
                CpuTrainWorkerArg wargs[N_THREADS];
                float cur_decay = 1.0f - cur_lr * WD_VAL;
                for (int t = 0; t < N_THREADS; t++) {
                    int ts = (int)s0 + (int)((t * sub_cnt) / N_THREADS);
                    int te = (int)s0 + (int)(((t + 1) * sub_cnt) / N_THREADS);
                    wargs[t] = (CpuTrainWorkerArg){
                        ts, te, X, Y, Y_tag, Y_emb, cur_lr, cur_decay, 0, 0.0f, {0}
                    };
                    pthread_create(&th[t], NULL, cpu_train_worker, &wargs[t]);
                }
                for (int t = 0; t < N_THREADS; t++) {
                    pthread_join(th[t], NULL);
                    ep_corr += wargs[t].correct;
                    ep_loss += wargs[t].loss;
                    for (int e = 0; e < N_EXPERTS; e++) sub_hits[e] += wargs[t].hits[e];
                }
            }

            update_load_balance(sub_hits, ep_hits, (int)sub_cnt, cur_bal_lr);
        }

        cur_lr *= LR_DECAY;
        cur_bal_lr *= BAL_DECAY;

        // Batched Eval on test split (uses Metal GPU + CPU!)
        run_infer_batch_internal(
            X + (size_t)n_train * in_dim, (int)n_test,
            te_probs, NULL, te_emb, te_preds, te_tpreds, NULL, NULL
        );

        int te_corr = 0, te_tcorr = 0;
        float te_loss = 0.0f, te_cos = 0.0f;
        for (uint32_t i = 0; i < n_test; i++) {
            uint32_t yr = Y[n_train + i];
            if (te_preds[i] == (int)yr) te_corr++;
            te_loss -= logf(te_probs[(size_t)i * n_cls + yr] + EPS_VAL);
            if (ver == 2) {
                if (te_tpreds[i] == (int)Y_tag[n_train + i]) te_tcorr++;
                te_cos += dot_neon(te_emb + (size_t)i * emb_dim,
                                   Y_emb + (size_t)(n_train + i) * emb_dim, (int)emb_dim);
            }
        }

        float tr_loss = ep_loss / (float)n_train;
        float tr_acc  = (float)ep_corr * 100.0f / (float)n_train;
        float r_te    = (float)te_corr * 100.0f / (float)n_test;
        float score   = r_te;

        if (ver == 2) {
            float t_te = (float)te_tcorr * 100.0f / (float)n_test;
            float avg_cos = te_cos / (float)n_test;
            score = 0.5f * (r_te + t_te);
            printf("%5d | %10.4f | %7.2f%% | %7.2f%% | %7.2f%% |  %.4f\n",
                   ep, tr_loss, tr_acc, r_te, t_te, avg_cos);
        } else {
            printf("%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n",
                   ep, tr_loss, tr_acc, te_loss / (float)n_test, r_te);
        }

        if (score > g_best_acc) {
            g_best_acc = score;
            if (out_spmoe_path) spes_moe_save(out_spmoe_path);
        }
    }

    printf("\nExpert routing hits (last epoch, Top-2 across 16 experts):\n ");
    for (int e = 0; e < N_EXPERTS; e++) printf(" E%02d:%u", e, ep_hits[e]);
    printf("\n");

    if (out_spmoe_path) {
        spes_moe_load(out_spmoe_path);
        printf("Saved best checkpoint -> %s (best score = %.2f%%)\n", out_spmoe_path, g_best_acc);
    } else {
        printf("Done! Best score = %.2f%%\n", g_best_acc);
    }

    free(te_probs); free(te_preds); free(te_tpreds); free(te_emb);
    free(X); free(Y); free(Y_tag); free(Y_emb);

    if (out_best_acc) *out_best_acc = g_best_acc;
    return 0;
}
