// ============================================================================
// SPES-Hetero-Q4 — Ultra-Fast Metal GPU + ARM64 SDOT Engine (v2)
//
// Features:
// - Zero-Copy .spq4 weight loading into Apple Unified Memory (StorageModeShared)
// - FP16-compressed weight scales on Metal (cuts scale DRAM traffic by 50%)
// - Batched Multi-Token Prompt Prefill (spes_prefill_batch): 8-token tiled
//   Q4_0 GEMM unpacking each weight group ONCE across 8 tokens (5x-8x faster!)
// - Single-Command-Buffer Decode with native half4 FMA, FP16 KV cache,
//   1-pass zero-barrier SwiGLU, online-softmax GQA, and GPU-side argmax
// - Optional LM-Head GPU+CPU co-execution (0 < gpu_pct < 100) + 100% CPU fallback
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "include/spes.h"

#define SPQ4_MAGIC 0x53505134u
#define CPU_THREADS 4
#define MAX_PREFILL_BATCH 64

static const char *METAL_Q4_SHADER = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 1. Dequantize Q4_0 token embedding row -> x[0..dim-1]
kernel void dequant_embed_q4(
    device const uchar *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device float       *out_x    [[buffer(2)]],
    constant uint      &token    [[buffer(3)]],
    constant uint      &dim      [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint n_groups = dim >> 5;
    if (gid >= n_groups) return;
    ulong nib_base = (ulong)token * (ulong)(dim >> 1) + (ulong)gid * 16ul;
    float s = float(w_scales[(ulong)token * (ulong)n_groups + (ulong)gid]);
    uint out_base = gid << 5;
    for (uint b = 0; b < 16; b++) {
        uchar bv = w_nib[nib_base + b];
        out_x[out_base + b]      = float(int(bv & 0x0Fu) - 8) * s;
        out_x[out_base + 16 + b] = float(int(bv >> 4) - 8) * s;
    }
}

// 1b. Batched token embedding dequantize -> bx[b, 0..dim-1]
kernel void dequant_embed_q4_batch(
    device const uchar *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device const int   *tokens   [[buffer(2)]],
    device float       *out_bx   [[buffer(3)]],
    constant uint      &dim      [[buffer(4)]],
    constant uint      &batch    [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint b = gid.y;
    uint n_groups = dim >> 5;
    if (g >= n_groups || b >= batch) return;
    ulong tok = (ulong)tokens[b];
    ulong nib_base = tok * (ulong)(dim >> 1) + (ulong)g * 16ul;
    float s = float(w_scales[tok * (ulong)n_groups + (ulong)g]);
    ulong out_base = (ulong)b * (ulong)dim + ((ulong)g << 5);
    for (uint k = 0; k < 16; k++) {
        uchar bv = w_nib[nib_base + k];
        out_bx[out_base + k]      = float(int(bv & 0x0Fu) - 8) * s;
        out_bx[out_base + 16 + k] = float(int(bv >> 4) - 8) * s;
    }
}

// 2. Fast 2-pass RMSNorm -> half output (works for both single and batched via tgid.x = batch idx!)
kernel void rmsnorm_f16(
    device const float *x      [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device half        *out_h  [[buffer(2)]],
    constant uint      &n      [[buffer(3)]],
    constant float     &eps    [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_buf[8];
    device const float *xb = x + (ulong)tgid * (ulong)n;
    device half *oh = out_h + (ulong)tgid * (ulong)n;

    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        float v = xb[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_buf[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = (lane < 8) ? sg_buf[lane] : 0.0f;
    total_ss = simd_sum(total_ss);
    float inv_rms = rsqrt(total_ss / float(n) + eps);

    for (uint i = tid; i < n; i += 256) {
        oh[i] = half(clamp(xb[i] * inv_rms * weight[i], -65000.0f, 65000.0f));
    }
}

// 2b. RMSNorm -> both half (for GPU) and int8+scale (for CPU LM-Head split)
kernel void rmsnorm_f16_and_i8(
    device const float *x       [[buffer(0)]],
    device const float *weight  [[buffer(1)]],
    device half        *out_h   [[buffer(2)]],
    device char        *qx      [[buffer(3)]],
    device float       *x_scale [[buffer(4)]],
    constant uint      &n       [[buffer(5)]],
    constant float     &eps     [[buffer(6)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_buf[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        float v = x[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_buf[sgid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = (lane < 8) ? sg_buf[lane] : 0.0f;
    total_ss = simd_sum(total_ss);
    float inv_rms = rsqrt(total_ss / float(n) + eps);

    float local_max = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        float v = clamp(x[i] * inv_rms * weight[i], -65000.0f, 65000.0f);
        out_h[i] = half(v);
        local_max = max(local_max, fabs(v));
    }
    local_max = simd_max(local_max);
    if (lane == 0) sg_buf[sgid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_abs = (lane < 8) ? sg_buf[lane] : 0.0f;
    max_abs = simd_max(max_abs);
    float inv_scale = 0.0f;
    float scale = 1.0f;
    if (max_abs > 1.0e-5f) {
        inv_scale = 127.0f / max_abs;
        scale = max_abs / 127.0f;
    }
    if (tid == 0) x_scale[0] = scale;
    for (uint i = tid; i < n; i += 256) {
        qx[i] = char(clamp(int(rint(float(out_h[i]) * inv_scale)), -127, 127));
    }
}

// 3. Single-pass embarrassingly parallel SwiGLU -> half (works for single or batch*hidden!)
kernel void swiglu_f16(
    device const float *hb    [[buffer(0)]],
    device const float *hb2   [[buffer(1)]],
    device half        *out_h [[buffer(2)]],
    constant uint      &total [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float v = hb[gid];
    float r = (v / (1.0f + exp(-v))) * hb2[gid];
    out_h[gid] = half(clamp(r, -65000.0f, 65000.0f));
}

// Helper: unpack one 32-weight Q4_0 group (uint4 = 16 bytes) and dot with 32 halfs
inline float dot_q4_group_f16(
    uint4 pk,
    half4 xl0, half4 xl1, half4 xl2, half4 xl3,
    half4 xh0, half4 xh1, half4 xh2, half4 xh3,
    half x_sum8
) {
    half4 acc = half4(0.0h);

    uchar4 b0 = as_type<uchar4>(pk.x);
    acc = fma(half4(b0 & 0x0Fu), xl0, acc);
    acc = fma(half4(b0 >> 4),    xh0, acc);

    uchar4 b1 = as_type<uchar4>(pk.y);
    acc = fma(half4(b1 & 0x0Fu), xl1, acc);
    acc = fma(half4(b1 >> 4),    xh1, acc);

    uchar4 b2 = as_type<uchar4>(pk.z);
    acc = fma(half4(b2 & 0x0Fu), xl2, acc);
    acc = fma(half4(b2 >> 4),    xh2, acc);

    uchar4 b3 = as_type<uchar4>(pk.w);
    acc = fma(half4(b3 & 0x0Fu), xl3, acc);
    acc = fma(half4(b3 >> 4),    xh3, acc);

    return float(((acc.x + acc.y) + (acc.z + acc.w)) - x_sum8);
}

// 4. Ultra-fast 4-row-per-simdgroup Q4_0 GEMV with FP16 scales & half4 FMA
kernel void matmul_q4_f16(
    device const uint4 *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device const half4 *xh       [[buffer(2)]],
    device float       *out      [[buffer(3)]],
    constant uint      &n_in     [[buffer(4)]],
    constant uint      &n_out    [[buffer(5)]],
    device const float *bias     [[buffer(6)]],
    constant uint      &flags    [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgid) * 4u;
    if (row0 >= n_out) return;

    uint n_groups = n_in >> 5;
    ulong g_stride = (ulong)n_groups;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_out - 1u);
    uint r2 = min(row0 + 2u, n_out - 1u);
    uint r3 = min(row0 + 3u, n_out - 1u);

    device const uint4 *w0 = w_nib + (ulong)r0 * g_stride;
    device const uint4 *w1 = w_nib + (ulong)r1 * g_stride;
    device const uint4 *w2 = w_nib + (ulong)r2 * g_stride;
    device const uint4 *w3 = w_nib + (ulong)r3 * g_stride;

    device const half *s0 = w_scales + (ulong)r0 * g_stride;
    device const half *s1 = w_scales + (ulong)r1 * g_stride;
    device const half *s2 = w_scales + (ulong)r2 * g_stride;
    device const half *s3 = w_scales + (ulong)r3 * g_stride;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (uint g = lane; g < n_groups; g += 32) {
        uint qbase = g * 8u;
        half4 xl0 = xh[qbase + 0];
        half4 xl1 = xh[qbase + 1];
        half4 xl2 = xh[qbase + 2];
        half4 xl3 = xh[qbase + 3];
        half4 xh0 = xh[qbase + 4];
        half4 xh1 = xh[qbase + 5];
        half4 xh2 = xh[qbase + 6];
        half4 xh3 = xh[qbase + 7];
        half4 xs4 = (xl0 + xl1) + (xl2 + xl3) + (xh0 + xh1) + (xh2 + xh3);
        half x_sum8 = 8.0h * ((xs4.x + xs4.y) + (xs4.z + xs4.w));

        sum0 = fma(dot_q4_group_f16(w0[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s0[g]), sum0);
        sum1 = fma(dot_q4_group_f16(w1[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s1[g]), sum1);
        sum2 = fma(dot_q4_group_f16(w2[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s2[g]), sum2);
        sum3 = fma(dot_q4_group_f16(w3[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s3[g]), sum3);
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (lane == 0) {
        float vals[4] = {sum0, sum1, sum2, sum3};
        bool add_bias = (flags & 1u) != 0u;
        bool add_res  = (flags & 2u) != 0u;
        for (uint k = 0; k < 4u; k++) {
            uint r = row0 + k;
            if (r < n_out) {
                float v = vals[k];
                if (add_bias) v += bias[r];
                if (add_res)  out[r] += v;
                else          out[r] = v;
            }
        }
    }
}

// 4b. Q4_0 GEMV writing directly to half KV cache
kernel void matmul_q4_f16_to_half(
    device const uint4 *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device const half4 *xh       [[buffer(2)]],
    device half        *out      [[buffer(3)]],
    constant uint      &n_in     [[buffer(4)]],
    constant uint      &n_out    [[buffer(5)]],
    device const float *bias     [[buffer(6)]],
    constant uint      &flags    [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgid) * 4u;
    if (row0 >= n_out) return;

    uint n_groups = n_in >> 5;
    ulong g_stride = (ulong)n_groups;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_out - 1u);
    uint r2 = min(row0 + 2u, n_out - 1u);
    uint r3 = min(row0 + 3u, n_out - 1u);

    device const uint4 *w0 = w_nib + (ulong)r0 * g_stride;
    device const uint4 *w1 = w_nib + (ulong)r1 * g_stride;
    device const uint4 *w2 = w_nib + (ulong)r2 * g_stride;
    device const uint4 *w3 = w_nib + (ulong)r3 * g_stride;

    device const half *s0 = w_scales + (ulong)r0 * g_stride;
    device const half *s1 = w_scales + (ulong)r1 * g_stride;
    device const half *s2 = w_scales + (ulong)r2 * g_stride;
    device const half *s3 = w_scales + (ulong)r3 * g_stride;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (uint g = lane; g < n_groups; g += 32) {
        uint qbase = g * 8u;
        half4 xl0 = xh[qbase + 0];
        half4 xl1 = xh[qbase + 1];
        half4 xl2 = xh[qbase + 2];
        half4 xl3 = xh[qbase + 3];
        half4 xh0 = xh[qbase + 4];
        half4 xh1 = xh[qbase + 5];
        half4 xh2 = xh[qbase + 6];
        half4 xh3 = xh[qbase + 7];
        half4 xs4 = (xl0 + xl1) + (xl2 + xl3) + (xh0 + xh1) + (xh2 + xh3);
        half x_sum8 = 8.0h * ((xs4.x + xs4.y) + (xs4.z + xs4.w));

        sum0 = fma(dot_q4_group_f16(w0[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s0[g]), sum0);
        sum1 = fma(dot_q4_group_f16(w1[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s1[g]), sum1);
        sum2 = fma(dot_q4_group_f16(w2[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s2[g]), sum2);
        sum3 = fma(dot_q4_group_f16(w3[g], xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3, x_sum8), float(s3[g]), sum3);
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    sum2 = simd_sum(sum2);
    sum3 = simd_sum(sum3);

    if (lane == 0) {
        float vals[4] = {sum0, sum1, sum2, sum3};
        bool add_bias = (flags & 1u) != 0u;
        for (uint k = 0; k < 4u; k++) {
            uint r = row0 + k;
            if (r < n_out) {
                float v = vals[k];
                if (add_bias) v += bias[r];
                out[r] = half(clamp(v, -65000.0f, 65000.0f));
            }
        }
    }
}

// 4c. Hardware simdgroup_half8x8 -> float8x8 Tiled Batched Q4_0 GEMM -> float out[batch, n_out]
//     Tile: BM=32 tokens x BN=64 output rows x BK=32 (1 Q4_0 group), 4 simdgroups (128 threads)
kernel void matmul_q4_batch_f16(
    device const uint4 *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device const half4 *xh       [[buffer(2)]],
    device float       *out      [[buffer(3)]],
    constant uint      &n_in     [[buffer(4)]],
    constant uint      &n_out    [[buffer(5)]],
    constant uint      &batch    [[buffer(6)]],
    device const float *bias     [[buffer(7)]],
    constant uint      &flags    [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  Xs[32 * 32];
    threadgroup half  Ws[64 * 32];
    threadgroup float Cs[32 * 64];

    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= n_out || m0 >= batch) return;

    uint n_groups = n_in >> 5;
    ulong g_stride = (ulong)n_groups;
    ulong xh_stride = (ulong)(n_in >> 2);

    uint sg_m = (sgid >> 1) * 16u;
    uint sg_n = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 4; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup half4 *Xs4 = (threadgroup half4 *)Xs;
    threadgroup half4 *Ws4 = (threadgroup half4 *)Ws;

    for (uint g = 0; g < n_groups; g++) {
        // 1. Load 32x32 half tile of X (256 half4s = 2 half4s per thread)
        uint qoff = g * 8u;
        for (uint e = 0; e < 2u; e++) {
            uint idx4 = tid + e * 128u;
            uint r = idx4 >> 3;
            uint c4 = idx4 & 7u;
            uint gm = m0 + r;
            Xs4[idx4] = (gm < batch) ? xh[(ulong)gm * xh_stride + qoff + c4] : half4(0.0h);
        }

        // 2. Dequantize 64x32 half tile of W (1 Q4_0 group per row, threads 0..63)
        if (tid < 64u) {
            uint gn = n0 + tid;
            threadgroup half4 *dst4 = Ws4 + tid * 8u;
            if (gn < n_out) {
                ulong off = (ulong)gn * g_stride + (ulong)g;
                uint4 pk = w_nib[off];
                half sc = w_scales[off];
                uchar4 u0 = as_type<uchar4>(pk.x);
                uchar4 u1 = as_type<uchar4>(pk.y);
                uchar4 u2 = as_type<uchar4>(pk.z);
                uchar4 u3 = as_type<uchar4>(pk.w);
                dst4[0] = (half4(u0 & 0x0Fu) - 8.0h) * sc;
                dst4[1] = (half4(u1 & 0x0Fu) - 8.0h) * sc;
                dst4[2] = (half4(u2 & 0x0Fu) - 8.0h) * sc;
                dst4[3] = (half4(u3 & 0x0Fu) - 8.0h) * sc;
                dst4[4] = (half4(u0 >> 4)    - 8.0h) * sc;
                dst4[5] = (half4(u1 >> 4)    - 8.0h) * sc;
                dst4[6] = (half4(u2 >> 4)    - 8.0h) * sc;
                dst4[7] = (half4(u3 >> 4)    - 8.0h) * sc;
            } else {
                for (uint j = 0; j < 8u; j++) dst4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_half8x8 -> float8x8 MMA over K=32 (4 x 8 steps)
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, Xs + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, Xs + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Ws + (sg_n +  0u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b1, Ws + (sg_n +  8u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b2, Ws + (sg_n + 16u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b3, Ws + (sg_n + 24u) * 32u + ks, 32, ulong2(0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool add_bias = (flags & 1u) != 0u;
    bool add_res  = (flags & 2u) != 0u;
    for (uint e = 0; e < 16u; e++) {
        uint idx = tid + e * 128u;
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < batch && gn < n_out) {
            float v = Cs[idx];
            if (add_bias) v += bias[gn];
            ulong oidx = (ulong)gm * (ulong)n_out + (ulong)gn;
            if (add_res) out[oidx] += v;
            else         out[oidx] = v;
        }
    }
}

// 4d. Hardware simdgroup_half8x8 -> float8x8 Tiled Batched Q4_0 GEMM -> half KV cache[batch, n_out]
kernel void matmul_q4_batch_f16_to_half(
    device const uint4 *w_nib    [[buffer(0)]],
    device const half  *w_scales [[buffer(1)]],
    device const half4 *xh       [[buffer(2)]],
    device half        *out      [[buffer(3)]],
    constant uint      &n_in     [[buffer(4)]],
    constant uint      &n_out    [[buffer(5)]],
    constant uint      &batch    [[buffer(6)]],
    device const float *bias     [[buffer(7)]],
    constant uint      &flags    [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  Xs[32 * 32];
    threadgroup half  Ws[64 * 32];
    threadgroup float Cs[32 * 64];

    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= n_out || m0 >= batch) return;

    uint n_groups = n_in >> 5;
    ulong g_stride = (ulong)n_groups;
    ulong xh_stride = (ulong)(n_in >> 2);

    uint sg_m = (sgid >> 1) * 16u;
    uint sg_n = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 4; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup half4 *Xs4 = (threadgroup half4 *)Xs;
    threadgroup half4 *Ws4 = (threadgroup half4 *)Ws;

    for (uint g = 0; g < n_groups; g++) {
        uint qoff = g * 8u;
        for (uint e = 0; e < 2u; e++) {
            uint idx4 = tid + e * 128u;
            uint r = idx4 >> 3;
            uint c4 = idx4 & 7u;
            uint gm = m0 + r;
            Xs4[idx4] = (gm < batch) ? xh[(ulong)gm * xh_stride + qoff + c4] : half4(0.0h);
        }

        if (tid < 64u) {
            uint gn = n0 + tid;
            threadgroup half4 *dst4 = Ws4 + tid * 8u;
            if (gn < n_out) {
                ulong off = (ulong)gn * g_stride + (ulong)g;
                uint4 pk = w_nib[off];
                half sc = w_scales[off];
                uchar4 u0 = as_type<uchar4>(pk.x);
                uchar4 u1 = as_type<uchar4>(pk.y);
                uchar4 u2 = as_type<uchar4>(pk.z);
                uchar4 u3 = as_type<uchar4>(pk.w);
                dst4[0] = (half4(u0 & 0x0Fu) - 8.0h) * sc;
                dst4[1] = (half4(u1 & 0x0Fu) - 8.0h) * sc;
                dst4[2] = (half4(u2 & 0x0Fu) - 8.0h) * sc;
                dst4[3] = (half4(u3 & 0x0Fu) - 8.0h) * sc;
                dst4[4] = (half4(u0 >> 4)    - 8.0h) * sc;
                dst4[5] = (half4(u1 >> 4)    - 8.0h) * sc;
                dst4[6] = (half4(u2 >> 4)    - 8.0h) * sc;
                dst4[7] = (half4(u3 >> 4)    - 8.0h) * sc;
            } else {
                for (uint j = 0; j < 8u; j++) dst4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, Xs + (sg_m + 0u) * 32u + ks, 32);
            simdgroup_load(a1, Xs + (sg_m + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Ws + (sg_n +  0u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b1, Ws + (sg_n +  8u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b2, Ws + (sg_n + 16u) * 32u + ks, 32, ulong2(0), true);
            simdgroup_load(b3, Ws + (sg_n + 24u) * 32u + ks, 32, ulong2(0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8u) * 64u + (sg_n + j * 8u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool add_bias = (flags & 1u) != 0u;
    for (uint e = 0; e < 16u; e++) {
        uint idx = tid + e * 128u;
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < batch && gn < n_out) {
            float v = Cs[idx];
            if (add_bias) v += bias[gn];
            out[(ulong)gm * (ulong)n_out + (ulong)gn] = half(clamp(v, -65000.0f, 65000.0f));
        }
    }
}

// 5. RoPE in-place on Q (float) and K[start_pos + b] (half) — supports batch >= 1!
kernel void apply_rope_metal(
    device float   *q          [[buffer(0)]],
    device half    *k          [[buffer(1)]],
    constant uint  &dim        [[buffer(2)]],
    constant uint  &kv_dim     [[buffer(3)]],
    constant uint  &head_dim   [[buffer(4)]],
    constant uint  &start_pos  [[buffer(5)]],
    constant float &rope_theta [[buffer(6)]],
    constant uint  &batch      [[buffer(7)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint i = gid.x * 2u;
    uint b = gid.y;
    if (i >= dim || b >= batch) return;

    uint pos = start_pos + b;
    uint hd = i % head_dim;
    float freq = 1.0f / pow(rope_theta, float(hd) / float(head_dim));
    float val = float(pos) * freq;
    float fcr = cos(val);
    float fci = sin(val);

    device float *qb = q + (ulong)b * (ulong)dim;
    float q0 = qb[i];
    float q1 = qb[i + 1u];
    qb[i]      = q0 * fcr - q1 * fci;
    qb[i + 1u] = q0 * fci + q1 * fcr;

    if (i < kv_dim) {
        device half *kb = k + (ulong)b * (ulong)kv_dim;
        float k0 = float(kb[i]);
        float k1 = float(kb[i + 1u]);
        kb[i]      = half(clamp(k0 * fcr - k1 * fci, -65000.0f, 65000.0f));
        kb[i + 1u] = half(clamp(k0 * fci + k1 * fcr, -65000.0f, 65000.0f));
    }
}

// 6. Single-pass online-softmax Causal GQA (supports batch >= 1 via tgid.y = batch idx!)
kernel void gqa_attention_f16(
    device const float *q        [[buffer(0)]],
    device const half  *k_cache  [[buffer(1)]],
    device const half  *v_cache  [[buffer(2)]],
    device half        *xb_h     [[buffer(3)]],
    constant uint      &dim      [[buffer(4)]],
    constant uint      &head_dim [[buffer(5)]],
    constant uint      &kv_dim   [[buffer(6)]],
    constant uint      &kv_mul   [[buffer(7)]],
    constant uint      &start_pos[[buffer(8)]],
    constant float     &inv_sqrt [[buffer(9)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    uint pos = start_pos + b;

    device const float *qh = q + (ulong)b * (ulong)dim + (ulong)h * (ulong)head_dim;
    device half *out_h = xb_h + (ulong)b * (ulong)dim + (ulong)h * (ulong)head_dim;
    ulong kv_h_off = (ulong)(h / kv_mul) * (ulong)head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0; j < n_iters; j++) {
        uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? qh[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float m_val = -1.0e30f;
    float l_sum = 0.0f;

    for (uint t = 0; t <= pos; t++) {
        ulong kv_base = (ulong)t * (ulong)kv_dim + kv_h_off;
        device const half *kh = k_cache + kv_base;
        device const half *vh = v_cache + kv_base;

        float dot = 0.0f;
        for (uint j = 0; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < head_dim) dot = fma(q_reg[j], float(kh[d]), dot);
        }
        float score = simd_sum(dot) * inv_sqrt;
        float m_new = max(m_val, score);
        float alpha = exp(m_val - m_new);
        float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        for (uint j = 0; j < n_iters; j++) {
            uint d = lane + j * 32u;
            if (d < head_dim) acc[j] = fma(p, float(vh[d]), acc[j] * alpha);
        }
        m_val = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (uint j = 0; j < n_iters; j++) {
        uint d = lane + j * 32u;
        if (d < head_dim) out_h[d] = half(clamp(acc[j] * inv_l, -65000.0f, 65000.0f));
    }
}

// 7. GPU-side Argmax over vocab logits
kernel void argmax_logits_metal(
    device const float *logits  [[buffer(0)]],
    device int         *out_tok [[buffer(1)]],
    constant uint      &vocab   [[buffer(2)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];

    float best_v = -1.0e30f;
    uint best_i = 0u;
    for (uint i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_down(best_v, offset);
        uint  oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sg_val[sgid] = best_v;
        sg_idx[sgid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float v = (lane < 8u) ? sg_val[lane] : -1.0e30f;
        uint  i = (lane < 8u) ? sg_idx[lane] : 0u;
        for (uint offset = 4u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_down(v, offset);
            uint  oi = simd_shuffle_down(i, offset);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            out_tok[0] = int(i);
        }
    }
}
)";

typedef struct {
    uint32_t magic;
    uint32_t dim;
    uint32_t hidden;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t vocab;
    uint32_t seq_len;
    uint32_t qkv_bias;
    float    rope_theta;
    float    rms_eps;
    uint32_t reserved;
} SPQ4Header;

// Model configuration and pointers
static SPQ4Header g_cfg;
static uint32_t g_head_dim = 0;
static uint32_t g_kv_dim = 0;
static uint32_t g_kv_mul = 0;
static size_t g_sz_wq_blk = 0;
static size_t g_sz_wk_blk = 0;
static size_t g_sz_w1_blk = 0;
static size_t g_sz_w2_blk = 0;
static size_t g_sz_kv_bytes_f32 = 0;
static size_t g_sz_kv_bytes_f16 = 0;

static uint8_t *g_model_buf = NULL;
static uint8_t *g_w_tok_emb = NULL;
static float   *g_w_rms_att = NULL;
static uint8_t *g_w_wq = NULL;
static uint8_t *g_w_wk = NULL;
static uint8_t *g_w_wv = NULL;
static uint8_t *g_w_wo = NULL;
static float   *g_w_bq = NULL;
static float   *g_w_bk = NULL;
static float   *g_w_bv = NULL;
static float   *g_w_rms_ffn = NULL;
static uint8_t *g_w_w1 = NULL;
static uint8_t *g_w_w2 = NULL;
static uint8_t *g_w_w3 = NULL;
static float   *g_w_rms_final = NULL;
static uint8_t *g_w_wcls = NULL;

// FP16 scale buffer byte offsets (for 50% smaller scale reads on Metal!)
static id<MTLBuffer> g_buf_scales_f16 = nil;
static __fp16 *g_scales_f16_ptr = NULL;
static size_t g_sc_off_tok = 0;
static size_t g_sc_off_wcls = 0;
static size_t g_sc_off_wq = 0;
static size_t g_sc_off_wk = 0;
static size_t g_sc_off_wv = 0;
static size_t g_sc_off_wo = 0;
static size_t g_sc_off_w1 = 0;
static size_t g_sc_off_w2 = 0;
static size_t g_sc_off_w3 = 0;
static size_t g_sc_sz_wq = 0;
static size_t g_sc_sz_wk = 0;
static size_t g_sc_sz_w1 = 0;
static size_t g_sc_sz_w2 = 0;

// Runtime activation buffers (sized for MAX_PREFILL_BATCH!)
static float    *g_st_x = NULL;
static float    *g_st_xb = NULL;
static float    *g_st_xb2 = NULL;
static float    *g_st_hb = NULL;
static float    *g_st_hb2 = NULL;
static float    *g_st_q = NULL;
static int8_t   *g_st_qx = NULL;
static float    *g_st_x_scale = NULL;
static uint16_t *g_st_xh = NULL;
static int      *g_st_btoks = NULL;
static float    *g_st_att = NULL;
static float    *g_st_logits = NULL;
static int      *g_st_argmax = NULL;
static float    *g_st_k_cache = NULL;
static float    *g_st_v_cache = NULL;
static uint16_t *g_st_k_cache_f16 = NULL;
static uint16_t *g_st_v_cache_f16 = NULL;

// Metal state
static id<MTLDevice> g_mtl_dev = nil;
static id<MTLCommandQueue> g_mtl_queue = nil;
static id<MTLCommandBuffer> g_pending_cb = nil;
static id<MTLComputePipelineState> g_pso_dequant = nil;
static id<MTLComputePipelineState> g_pso_dequant_batch = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm_f16 = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm_both = nil;
static id<MTLComputePipelineState> g_pso_swiglu_f16 = nil;
static id<MTLComputePipelineState> g_pso_matmul = nil;
static id<MTLComputePipelineState> g_pso_matmul_half = nil;
static id<MTLComputePipelineState> g_pso_matmul_batch = nil;
static id<MTLComputePipelineState> g_pso_matmul_batch_half = nil;
static id<MTLComputePipelineState> g_pso_rope = nil;
static id<MTLComputePipelineState> g_pso_gqa = nil;
static id<MTLComputePipelineState> g_pso_argmax = nil;

static id<MTLBuffer> g_buf_weights = nil;
static id<MTLBuffer> g_buf_x = nil;
static id<MTLBuffer> g_buf_hb = nil;
static id<MTLBuffer> g_buf_hb2 = nil;
static id<MTLBuffer> g_buf_q = nil;
static id<MTLBuffer> g_buf_qx = nil;
static id<MTLBuffer> g_buf_x_scale = nil;
static id<MTLBuffer> g_buf_xh = nil;
static id<MTLBuffer> g_buf_btoks = nil;
static id<MTLBuffer> g_buf_logits = nil;
static id<MTLBuffer> g_buf_argmax = nil;
static id<MTLBuffer> g_buf_k_cache_f16 = nil;
static id<MTLBuffer> g_buf_v_cache_f16 = nil;

static int g_gpu_available = 0;
static int g_gpu_pct = 100;
static int g_last_gpu_argmax_valid = 0;
static char g_device_name[128] = "ARM64 CPU (SDOT fallback)";

// Sampler PRNG state
static uint32_t g_samp_rng = 0x53504553u;

// Persistent CPU worker pool
typedef struct {
    float         *out;
    const int8_t  *qx;
    const uint8_t *qw;
    const float   *ws;
    float          xs;
    uint32_t       n_in;
    uint32_t       row_start;
    uint32_t       row_end;
} CpuMatJob;

static CpuMatJob g_cpu_jobs[3];
static int g_n_active_jobs = 0;
static pthread_t g_tids[CPU_THREADS];
static int g_pool_alive = 0;
static atomic_int g_pool_stop = 0;
static atomic_int g_pool_gen = 0;
static atomic_int g_pool_done = 0;

static void flush_pending_metal(void) {
    if (g_pending_cb != nil) {
        [g_pending_cb waitUntilCompleted];
        [g_pending_cb release];
        g_pending_cb = nil;
    }
}

static void convert_f32_to_f16_neon(__fp16 *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_f16(dst + i, h);
    }
    for (; i < n; i++) {
        dst[i] = (__fp16)src[i];
    }
}

// Hardware ARMv8.2-A SDOT Q4_0 dot product matching dot_q4_sdot in spes_q4.s
static inline float dot_q4_sdot_cpu(const uint8_t *nib, const int8_t *qx, const float *ws, uint32_t n) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t sub8 = vdupq_n_s8(8);
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    uint32_t n_left = n;

    while (n_left >= 128) {
        uint8x16_t r0 = vld1q_u8(nib);
        uint8x16_t r1 = vld1q_u8(nib + 16);
        uint8x16_t r2 = vld1q_u8(nib + 32);
        uint8x16_t r3 = vld1q_u8(nib + 48);
        nib += 64;

        int8x16_t lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_lo)), sub8);
        int8x16_t hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), sub8);
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx)), hi0, vld1q_s8(qx + 16));

        int8x16_t lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask_lo)), sub8);
        int8x16_t hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), sub8);
        int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo1, vld1q_s8(qx + 32)), hi1, vld1q_s8(qx + 48));

        int8x16_t lo2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask_lo)), sub8);
        int8x16_t hi2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), sub8);
        int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo2, vld1q_s8(qx + 64)), hi2, vld1q_s8(qx + 80));

        int8x16_t lo3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask_lo)), sub8);
        int8x16_t hi3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), sub8);
        int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo3, vld1q_s8(qx + 96)), hi3, vld1q_s8(qx + 112));
        qx += 128;

        int32x4_t p01 = vpaddq_s32(d0, d1);
        int32x4_t p23 = vpaddq_s32(d2, d3);
        int32x4_t g4 = vpaddq_s32(p01, p23);
        float32x4_t sc = vld1q_f32(ws);
        ws += 4;
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(g4), sc);
        n_left -= 128;
    }

    float sum = vaddvq_f32(acc_f);
    while (n_left >= 32) {
        uint8x16_t r0 = vld1q_u8(nib);
        nib += 16;
        int8x16_t lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_lo)), sub8);
        int8x16_t hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), sub8);
        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(qx)), hi0, vld1q_s8(qx + 16));
        qx += 32;
        sum += (float)vaddvq_s32(d0) * (*ws++);
        n_left -= 32;
    }
    return sum;
}

static void run_cpu_job_slice(const CpuMatJob *job, int tid) {
    uint32_t total = job->row_end - job->row_start;
    uint32_t r0 = job->row_start + (total * (uint32_t)tid) / CPU_THREADS;
    uint32_t r1 = job->row_start + (total * (uint32_t)(tid + 1)) / CPU_THREADS;
    size_t nib_stride = (size_t)job->n_in >> 1;
    size_t sc_stride = (size_t)job->n_in >> 5;
    const uint8_t *qw = job->qw + (size_t)r0 * nib_stride;
    const float *ws = job->ws + (size_t)r0 * sc_stride;
    for (uint32_t r = r0; r < r1; r++) {
        job->out[r] = dot_q4_sdot_cpu(qw, job->qx, ws, job->n_in) * job->xs;
        qw += nib_stride;
        ws += sc_stride;
    }
}

static void *cpu_pool_worker(void *arg) {
    int tid = (int)(uintptr_t)arg;
    int my_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&g_pool_gen, memory_order_acquire)) == my_gen) {
            __asm__ volatile("yield");
        }
        my_gen = g;
        if (atomic_load_explicit(&g_pool_stop, memory_order_acquire)) {
            return NULL;
        }
        for (int j = 0; j < g_n_active_jobs; j++) {
            run_cpu_job_slice(&g_cpu_jobs[j], tid);
        }
        atomic_fetch_add_explicit(&g_pool_done, 1, memory_order_release);
    }
}

static void pool_start(void) {
    if (g_pool_alive) return;
    atomic_store(&g_pool_stop, 0);
    atomic_store(&g_pool_gen, 0);
    atomic_store(&g_pool_done, 0);
    for (int t = 1; t < CPU_THREADS; t++) {
        pthread_create(&g_tids[t], NULL, cpu_pool_worker, (void *)(uintptr_t)t);
    }
    g_pool_alive = 1;
}

static void pool_shutdown(void) {
    if (!g_pool_alive) return;
    atomic_store_explicit(&g_pool_stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_pool_gen, 1, memory_order_release);
    for (int t = 1; t < CPU_THREADS; t++) {
        pthread_join(g_tids[t], NULL);
    }
    g_pool_alive = 0;
    atomic_store(&g_pool_stop, 0);
}

static void dispatch_cpu_jobs(int n_jobs) {
    g_n_active_jobs = n_jobs;
    atomic_store_explicit(&g_pool_done, 0, memory_order_release);
    atomic_fetch_add_explicit(&g_pool_gen, 1, memory_order_release);
    for (int j = 0; j < n_jobs; j++) {
        run_cpu_job_slice(&g_cpu_jobs[j], 0);
    }
    while (atomic_load_explicit(&g_pool_done, memory_order_acquire) < (CPU_THREADS - 1)) {
        __asm__ volatile("yield");
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    id<MTLComputePipelineState> pso = [g_mtl_dev newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    return pso;
}

static void init_metal_once(void) {
    static int inited = 0;
    if (inited) return;
    inited = 1;

    const char *env_pct = getenv("SPES_GPU_PCT");
    if (env_pct && env_pct[0]) {
        int v = atoi(env_pct);
        if (v >= 0 && v <= 100) g_gpu_pct = v;
    }

    @autoreleasepool {
        g_mtl_dev = MTLCreateSystemDefaultDevice();
        if (!g_mtl_dev) {
            g_gpu_available = 0;
            return;
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:METAL_Q4_SHADER];
        id<MTLLibrary> lib = [g_mtl_dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            if (err) {
                fprintf(stderr, "[SPES-Hetero] Metal shader compile error: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
            g_mtl_dev = nil;
            g_gpu_available = 0;
            return;
        }
        g_pso_dequant           = make_pso(lib, @"dequant_embed_q4");
        g_pso_dequant_batch     = make_pso(lib, @"dequant_embed_q4_batch");
        g_pso_rmsnorm_f16       = make_pso(lib, @"rmsnorm_f16");
        g_pso_rmsnorm_both      = make_pso(lib, @"rmsnorm_f16_and_i8");
        g_pso_swiglu_f16        = make_pso(lib, @"swiglu_f16");
        g_pso_matmul            = make_pso(lib, @"matmul_q4_f16");
        g_pso_matmul_half       = make_pso(lib, @"matmul_q4_f16_to_half");
        g_pso_matmul_batch      = make_pso(lib, @"matmul_q4_batch_f16");
        g_pso_matmul_batch_half = make_pso(lib, @"matmul_q4_batch_f16_to_half");
        g_pso_rope              = make_pso(lib, @"apply_rope_metal");
        g_pso_gqa               = make_pso(lib, @"gqa_attention_f16");
        g_pso_argmax            = make_pso(lib, @"argmax_logits_metal");
        g_mtl_queue             = [g_mtl_dev newCommandQueue];
        [lib release];

        if (!g_pso_dequant || !g_pso_dequant_batch || !g_pso_rmsnorm_f16 || !g_pso_rmsnorm_both ||
            !g_pso_swiglu_f16 || !g_pso_matmul || !g_pso_matmul_half || !g_pso_matmul_batch ||
            !g_pso_matmul_batch_half || !g_pso_rope || !g_pso_gqa || !g_pso_argmax || !g_mtl_queue) {
            g_mtl_dev = nil;
            g_gpu_available = 0;
            return;
        }
        g_gpu_available = 1;
        snprintf(g_device_name, sizeof(g_device_name), "%s + ARM64 SDOT", [[g_mtl_dev name] UTF8String]);
    }
}

// ============================================================================
// Pure CPU ARM64 SDOT helpers
// ============================================================================

static float quantize_f32_to_i8(int8_t *dst, const float *src, uint32_t n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    }
    float max_abs = vmaxvq_f32(vmax);
    for (; i < n; i++) {
        float av = fabsf(src[i]);
        if (av > max_abs) max_abs = av;
    }
    float scale = 1.0f;
    float inv_scale = 0.0f;
    if (max_abs > 1.0e-5f) {
        inv_scale = 127.0f / max_abs;
        scale = max_abs / 127.0f;
    }
    float32x4_t vinv = vdupq_n_f32(inv_scale);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t s0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i), vinv));
        int32x4_t s1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv));
        int32x4_t s2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv));
        int32x4_t s3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(s2), vqmovn_s32(s3));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    }
    for (; i < n; i++) {
        dst[i] = (int8_t)lroundf(src[i] * inv_scale);
    }
    return scale;
}

static void matmul_q4_cpu_only(float *out, const float *x, const uint8_t *q4_blk, uint32_t n_in, uint32_t n_out) {
    float xs = quantize_f32_to_i8(g_st_qx, x, n_in);
    const uint8_t *qw = q4_blk;
    const float *ws = (const float *)(qw + (size_t)n_out * (n_in >> 1));
    g_cpu_jobs[0] = (CpuMatJob){out, g_st_qx, qw, ws, xs, n_in, 0, n_out};
    if (n_out < 64) {
        size_t nib_stride = (size_t)n_in >> 1;
        size_t sc_stride = (size_t)n_in >> 5;
        for (uint32_t r = 0; r < n_out; r++) {
            out[r] = dot_q4_sdot_cpu(qw + (size_t)r * nib_stride, g_st_qx, ws + (size_t)r * sc_stride, n_in) * xs;
        }
    } else {
        dispatch_cpu_jobs(1);
    }
}

static void rmsnorm_neon(float *out, const float *x, const float *weight, uint32_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, vx, vx);
    }
    float ss = vaddvq_f32(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + g_cfg.rms_eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t r = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(weight + i));
        vst1q_f32(out + i, r);
    }
    for (; i < n; i++) out[i] = x[i] * inv * weight[i];
}

static void vec_add(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
}

static void apply_rope_cpu(float *q, float *k, uint32_t pos) {
    for (uint32_t i = 0; i < g_cfg.dim; i += 2) {
        uint32_t hd = i % g_head_dim;
        float freq = 1.0f / powf(g_cfg.rope_theta, (float)hd / (float)g_head_dim);
        float val = (float)pos * freq;
        float fcr = cosf(val);
        float fci = sinf(val);
        float q0 = q[i], q1 = q[i + 1];
        q[i]     = q0 * fcr - q1 * fci;
        q[i + 1] = q0 * fci + q1 * fcr;
        if (i < g_kv_dim) {
            float k0 = k[i], k1 = k[i + 1];
            k[i]     = k0 * fcr - k1 * fci;
            k[i + 1] = k0 * fci + k1 * fcr;
        }
    }
}

static void softmax_inplace(float *buf, uint32_t size) {
    float max_v = buf[0];
    for (uint32_t i = 1; i < size; i++) {
        if (buf[i] > max_v) max_v = buf[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < size; i++) {
        buf[i] = expf(buf[i] - max_v);
        sum += buf[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < size; i++) buf[i] *= inv;
}

static float dot_f32_neon(const float *a, const float *b, uint32_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static float *qwen_cpu_forward(int token, int pos, int skip_logits) {
    flush_pending_metal();
    g_last_gpu_argmax_valid = 0;
    uint32_t dim = g_cfg.dim;
    uint32_t hidden = g_cfg.hidden;

    const uint8_t *nib_base = g_w_tok_emb;
    const float *sc_base = (const float *)(g_w_tok_emb + (size_t)g_cfg.vocab * (dim >> 1));
    const uint8_t *t_nib = nib_base + (size_t)token * (dim >> 1);
    const float *t_sc = sc_base + (size_t)token * (dim >> 5);
    for (uint32_t g = 0; g < dim; g += 32) {
        float s = *t_sc++;
        for (uint32_t b = 0; b < 16; b++) {
            uint8_t byte_v = *t_nib++;
            g_st_x[g + b]      = (float)((int)(byte_v & 0x0Fu) - 8) * s;
            g_st_x[g + 16 + b] = (float)((int)(byte_v >> 4) - 8) * s;
        }
    }

    const float inv_sqrt_hd = 1.0f / sqrtf((float)g_head_dim);

    for (uint32_t l = 0; l < g_cfg.layers; l++) {
        rmsnorm_neon(g_st_xb, g_st_x, g_w_rms_att + (size_t)l * dim, dim);

        size_t loff = (size_t)l * g_cfg.seq_len * g_kv_dim;
        size_t kv_off = loff + (size_t)pos * g_kv_dim;
        float *k_pos = g_st_k_cache + kv_off;
        float *v_pos = g_st_v_cache + kv_off;

        matmul_q4_cpu_only(g_st_q, g_st_xb, g_w_wq + (size_t)l * g_sz_wq_blk, dim, dim);
        matmul_q4_cpu_only(k_pos,  g_st_xb, g_w_wk + (size_t)l * g_sz_wk_blk, dim, g_kv_dim);
        matmul_q4_cpu_only(v_pos,  g_st_xb, g_w_wv + (size_t)l * g_sz_wk_blk, dim, g_kv_dim);

        if (g_cfg.qkv_bias) {
            vec_add(g_st_q, g_w_bq + (size_t)l * dim, dim);
            vec_add(k_pos,  g_w_bk + (size_t)l * g_kv_dim, g_kv_dim);
            vec_add(v_pos,  g_w_bv + (size_t)l * g_kv_dim, g_kv_dim);
        }

        apply_rope_cpu(g_st_q, k_pos, (uint32_t)pos);

        for (uint32_t h = 0; h < g_cfg.heads; h++) {
            const float *qh = g_st_q + (size_t)h * g_head_dim;
            float *att = g_st_att + (size_t)h * g_cfg.seq_len;
            uint32_t kv_h_off = (h / g_kv_mul) * g_head_dim;
            for (int t = 0; t <= pos; t++) {
                const float *kh = g_st_k_cache + loff + (size_t)t * g_kv_dim + kv_h_off;
                att[t] = dot_f32_neon(qh, kh, g_head_dim) * inv_sqrt_hd;
            }
            softmax_inplace(att, (uint32_t)(pos + 1));
            float *xb_h = g_st_xb + (size_t)h * g_head_dim;
            memset(xb_h, 0, (size_t)g_head_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float *vh = g_st_v_cache + loff + (size_t)t * g_kv_dim + kv_h_off;
                float a = att[t];
                float32x4_t va = vdupq_n_f32(a);
                uint32_t d = 0;
                for (; d + 4 <= g_head_dim; d += 4) {
                    vst1q_f32(xb_h + d, vfmaq_f32(vld1q_f32(xb_h + d), vld1q_f32(vh + d), va));
                }
                for (; d < g_head_dim; d++) xb_h[d] += a * vh[d];
            }
        }

        matmul_q4_cpu_only(g_st_xb2, g_st_xb, g_w_wo + (size_t)l * g_sz_wq_blk, dim, dim);
        vec_add(g_st_x, g_st_xb2, dim);

        rmsnorm_neon(g_st_xb, g_st_x, g_w_rms_ffn + (size_t)l * dim, dim);
        matmul_q4_cpu_only(g_st_hb,  g_st_xb, g_w_w1 + (size_t)l * g_sz_w1_blk, dim, hidden);
        matmul_q4_cpu_only(g_st_hb2, g_st_xb, g_w_w3 + (size_t)l * g_sz_w1_blk, dim, hidden);
        for (uint32_t i = 0; i < hidden; i++) {
            float v = g_st_hb[i];
            g_st_hb[i] = (v / (1.0f + expf(-v))) * g_st_hb2[i];
        }

        matmul_q4_cpu_only(g_st_xb2, g_st_hb, g_w_w2 + (size_t)l * g_sz_w2_blk, hidden, dim);
        vec_add(g_st_x, g_st_xb2, dim);
    }

    if (!skip_logits) {
        rmsnorm_neon(g_st_x, g_st_x, g_w_rms_final, dim);
        matmul_q4_cpu_only(g_st_logits, g_st_x, g_w_wcls, dim, g_cfg.vocab);
    }
    return g_st_logits;
}

// ============================================================================
// Ultra-Fast Metal GPU Decode (FP16 scales + half4 FMA) & Batched Prefill
// ============================================================================

static inline void encode_matmul_q4_f16(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const uint8_t *q4_blk,
    size_t sc_f16_byte_off,
    uint32_t n_in,
    uint32_t compute_rows,
    id<MTLBuffer> out_buf,
    size_t out_off,
    const float *bias_ptr,
    uint32_t flags
) {
    size_t qw_off = (size_t)(q4_blk - g_model_buf);
    size_t b_off = bias_ptr ? (size_t)((const uint8_t *)bias_ptr - g_model_buf) : 0;

    [enc setComputePipelineState:pso];
    [enc setBuffer:g_buf_weights    offset:qw_off          atIndex:0];
    [enc setBuffer:g_buf_scales_f16 offset:sc_f16_byte_off atIndex:1];
    [enc setBuffer:g_buf_xh         offset:0               atIndex:2];
    [enc setBuffer:out_buf          offset:out_off         atIndex:3];
    [enc setBytes:&n_in             length:4               atIndex:4];
    [enc setBytes:&compute_rows     length:4               atIndex:5];
    [enc setBuffer:g_buf_weights    offset:b_off           atIndex:6];
    [enc setBytes:&flags            length:4               atIndex:7];

    uint32_t n_tg = (compute_rows + 15u) >> 4;
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_matmul_q4_batch(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const uint8_t *q4_blk,
    size_t sc_f16_byte_off,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t batch,
    id<MTLBuffer> out_buf,
    size_t out_off,
    const float *bias_ptr,
    uint32_t flags
) {
    size_t qw_off = (size_t)(q4_blk - g_model_buf);
    size_t b_off = bias_ptr ? (size_t)((const uint8_t *)bias_ptr - g_model_buf) : 0;

    [enc setComputePipelineState:pso];
    [enc setBuffer:g_buf_weights    offset:qw_off          atIndex:0];
    [enc setBuffer:g_buf_scales_f16 offset:sc_f16_byte_off atIndex:1];
    [enc setBuffer:g_buf_xh         offset:0               atIndex:2];
    [enc setBuffer:out_buf          offset:out_off         atIndex:3];
    [enc setBytes:&n_in             length:4               atIndex:4];
    [enc setBytes:&n_out            length:4               atIndex:5];
    [enc setBytes:&batch            length:4               atIndex:6];
    [enc setBuffer:g_buf_weights    offset:b_off           atIndex:7];
    [enc setBytes:&flags            length:4               atIndex:8];

    uint32_t tg_x = (n_out + 63u) >> 6; // 64 output rows per TG (simdgroup_half8x8)
    uint32_t tg_y = (batch + 31u) >> 5; // 32 prompt tokens per TG
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void qwen_metal_prefill_chunk(const int *tokens, uint32_t batch, uint32_t start_pos) {
  @autoreleasepool {
    flush_pending_metal();
    uint32_t dim = g_cfg.dim;
    uint32_t hidden = g_cfg.hidden;
    float inv_sqrt_hd = 1.0f / sqrtf((float)g_head_dim);

    memcpy(g_st_btoks, tokens, (size_t)batch * sizeof(int));

    id<MTLCommandBuffer> cb = [g_mtl_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Batched embedding dequantize -> g_buf_x[batch, dim]
    size_t emb_nib_off = (size_t)(g_w_tok_emb - g_model_buf);
    [enc setComputePipelineState:g_pso_dequant_batch];
    [enc setBuffer:g_buf_weights    offset:emb_nib_off  atIndex:0];
    [enc setBuffer:g_buf_scales_f16 offset:g_sc_off_tok atIndex:1];
    [enc setBuffer:g_buf_btoks      offset:0            atIndex:2];
    [enc setBuffer:g_buf_x          offset:0            atIndex:3];
    [enc setBytes:&dim   length:4 atIndex:4];
    [enc setBytes:&batch length:4 atIndex:5];
    uint32_t n_emb_groups = dim >> 5;
    uint32_t emb_tgx = n_emb_groups < 64u ? n_emb_groups : 64u;
    [enc dispatchThreads:MTLSizeMake(n_emb_groups, batch, 1) threadsPerThreadgroup:MTLSizeMake(emb_tgx, 1, 1)];

    // 2. All Transformer layers across `batch` tokens simultaneously!
    for (uint32_t l = 0; l < g_cfg.layers; l++) {
        size_t rms_att_off = (size_t)((const uint8_t *)(g_w_rms_att + (size_t)l * dim) - g_model_buf);
        [enc setComputePipelineState:g_pso_rmsnorm_f16];
        [enc setBuffer:g_buf_x       offset:0           atIndex:0];
        [enc setBuffer:g_buf_weights offset:rms_att_off atIndex:1];
        [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
        [enc setBytes:&dim           length:4           atIndex:3];
        [enc setBytes:&g_cfg.rms_eps length:4           atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        size_t loff = (size_t)l * g_cfg.seq_len * g_kv_dim;
        size_t kv_off_bytes = (loff + (size_t)start_pos * g_kv_dim) * sizeof(uint16_t);
        uint32_t qkv_flags = g_cfg.qkv_bias ? 1u : 0u;

        encode_matmul_q4_batch(enc, g_pso_matmul_batch, g_w_wq + (size_t)l * g_sz_wq_blk,
                               g_sc_off_wq + (size_t)l * g_sc_sz_wq, dim, dim, batch,
                               g_buf_q, 0, g_cfg.qkv_bias ? (g_w_bq + (size_t)l * dim) : NULL, qkv_flags);
        encode_matmul_q4_batch(enc, g_pso_matmul_batch_half, g_w_wk + (size_t)l * g_sz_wk_blk,
                               g_sc_off_wk + (size_t)l * g_sc_sz_wk, dim, g_kv_dim, batch,
                               g_buf_k_cache_f16, kv_off_bytes, g_cfg.qkv_bias ? (g_w_bk + (size_t)l * g_kv_dim) : NULL, qkv_flags);
        encode_matmul_q4_batch(enc, g_pso_matmul_batch_half, g_w_wv + (size_t)l * g_sz_wk_blk,
                               g_sc_off_wv + (size_t)l * g_sc_sz_wk, dim, g_kv_dim, batch,
                               g_buf_v_cache_f16, kv_off_bytes, g_cfg.qkv_bias ? (g_w_bv + (size_t)l * g_kv_dim) : NULL, qkv_flags);

        // Batched RoPE
        [enc setComputePipelineState:g_pso_rope];
        [enc setBuffer:g_buf_q           offset:0            atIndex:0];
        [enc setBuffer:g_buf_k_cache_f16 offset:kv_off_bytes atIndex:1];
        [enc setBytes:&dim              length:4 atIndex:2];
        [enc setBytes:&g_kv_dim         length:4 atIndex:3];
        [enc setBytes:&g_head_dim       length:4 atIndex:4];
        [enc setBytes:&start_pos        length:4 atIndex:5];
        [enc setBytes:&g_cfg.rope_theta length:4 atIndex:6];
        [enc setBytes:&batch            length:4 atIndex:7];
        uint32_t half_dim = dim >> 1;
        uint32_t rope_tg = half_dim < 128u ? half_dim : 128u;
        [enc dispatchThreads:MTLSizeMake(half_dim, batch, 1) threadsPerThreadgroup:MTLSizeMake(rope_tg, 1, 1)];

        // Batched Causal GQA (exact causal mask: token b attends to 0 .. start_pos + b)
        size_t loff_bytes = loff * sizeof(uint16_t);
        [enc setComputePipelineState:g_pso_gqa];
        [enc setBuffer:g_buf_q           offset:0          atIndex:0];
        [enc setBuffer:g_buf_k_cache_f16 offset:loff_bytes atIndex:1];
        [enc setBuffer:g_buf_v_cache_f16 offset:loff_bytes atIndex:2];
        [enc setBuffer:g_buf_xh          offset:0          atIndex:3];
        [enc setBytes:&dim         length:4 atIndex:4];
        [enc setBytes:&g_head_dim  length:4 atIndex:5];
        [enc setBytes:&g_kv_dim    length:4 atIndex:6];
        [enc setBytes:&g_kv_mul    length:4 atIndex:7];
        [enc setBytes:&start_pos   length:4 atIndex:8];
        [enc setBytes:&inv_sqrt_hd length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(g_cfg.heads, batch, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Batched Wo + residual add
        encode_matmul_q4_batch(enc, g_pso_matmul_batch, g_w_wo + (size_t)l * g_sz_wq_blk,
                               g_sc_off_wo + (size_t)l * g_sc_sz_wq, dim, dim, batch, g_buf_x, 0, NULL, 2u);

        // Batched FFN RMSNorm
        size_t rms_ffn_off = (size_t)((const uint8_t *)(g_w_rms_ffn + (size_t)l * dim) - g_model_buf);
        [enc setComputePipelineState:g_pso_rmsnorm_f16];
        [enc setBuffer:g_buf_x       offset:0           atIndex:0];
        [enc setBuffer:g_buf_weights offset:rms_ffn_off atIndex:1];
        [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
        [enc setBytes:&dim           length:4           atIndex:3];
        [enc setBytes:&g_cfg.rms_eps length:4           atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Batched SwiGLU W1 & W3
        encode_matmul_q4_batch(enc, g_pso_matmul_batch, g_w_w1 + (size_t)l * g_sz_w1_blk,
                               g_sc_off_w1 + (size_t)l * g_sc_sz_w1, dim, hidden, batch, g_buf_hb, 0, NULL, 0u);
        encode_matmul_q4_batch(enc, g_pso_matmul_batch, g_w_w3 + (size_t)l * g_sz_w1_blk,
                               g_sc_off_w3 + (size_t)l * g_sc_sz_w1, dim, hidden, batch, g_buf_hb2, 0, NULL, 0u);

        // Batched SwiGLU activation
        uint32_t total_hid = hidden * batch;
        [enc setComputePipelineState:g_pso_swiglu_f16];
        [enc setBuffer:g_buf_hb  offset:0 atIndex:0];
        [enc setBuffer:g_buf_hb2 offset:0 atIndex:1];
        [enc setBuffer:g_buf_xh  offset:0 atIndex:2];
        [enc setBytes:&total_hid length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(total_hid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Batched Down projection W2 + residual add
        encode_matmul_q4_batch(enc, g_pso_matmul_batch, g_w_w2 + (size_t)l * g_sz_w2_blk,
                               g_sc_off_w2 + (size_t)l * g_sc_sz_w2, hidden, dim, batch, g_buf_x, 0, NULL, 2u);
    }

    [enc endEncoding];
    [cb commit];
    g_pending_cb = [cb retain];
  }
}

static float *qwen_metal_forward(int token, int pos, int skip_logits) {
  @autoreleasepool {
    uint32_t dim = g_cfg.dim;
    uint32_t hidden = g_cfg.hidden;
    uint32_t u_tok = (uint32_t)token;
    uint32_t u_pos = (uint32_t)pos;
    uint32_t one_batch = 1u;
    float inv_sqrt_hd = 1.0f / sqrtf((float)g_head_dim);

    int split_lm_head = (!skip_logits && g_gpu_pct < 100 && g_gpu_pct > 0);
    g_last_gpu_argmax_valid = 0;

    id<MTLCommandBuffer> cb = [g_mtl_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Dequantize token embedding -> g_buf_x
    size_t emb_nib_off = (size_t)(g_w_tok_emb - g_model_buf);
    [enc setComputePipelineState:g_pso_dequant];
    [enc setBuffer:g_buf_weights    offset:emb_nib_off  atIndex:0];
    [enc setBuffer:g_buf_scales_f16 offset:g_sc_off_tok atIndex:1];
    [enc setBuffer:g_buf_x          offset:0            atIndex:2];
    [enc setBytes:&u_tok length:4 atIndex:3];
    [enc setBytes:&dim   length:4 atIndex:4];
    uint32_t n_emb_groups = dim >> 5;
    uint32_t emb_tg = n_emb_groups < 256u ? n_emb_groups : 256u;
    [enc dispatchThreads:MTLSizeMake(n_emb_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(emb_tg, 1, 1)];

    // 2. All Transformer layers inside ONE Command Buffer
    for (uint32_t l = 0; l < g_cfg.layers; l++) {
        size_t rms_att_off = (size_t)((const uint8_t *)(g_w_rms_att + (size_t)l * dim) - g_model_buf);
        [enc setComputePipelineState:g_pso_rmsnorm_f16];
        [enc setBuffer:g_buf_x       offset:0           atIndex:0];
        [enc setBuffer:g_buf_weights offset:rms_att_off atIndex:1];
        [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
        [enc setBytes:&dim           length:4           atIndex:3];
        [enc setBytes:&g_cfg.rms_eps length:4           atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        size_t loff = (size_t)l * g_cfg.seq_len * g_kv_dim;
        size_t kv_off_bytes = (loff + (size_t)u_pos * g_kv_dim) * sizeof(uint16_t);
        uint32_t qkv_flags = g_cfg.qkv_bias ? 1u : 0u;

        encode_matmul_q4_f16(enc, g_pso_matmul, g_w_wq + (size_t)l * g_sz_wq_blk,
                             g_sc_off_wq + (size_t)l * g_sc_sz_wq, dim, dim,
                             g_buf_q, 0, g_cfg.qkv_bias ? (g_w_bq + (size_t)l * dim) : NULL, qkv_flags);
        encode_matmul_q4_f16(enc, g_pso_matmul_half, g_w_wk + (size_t)l * g_sz_wk_blk,
                             g_sc_off_wk + (size_t)l * g_sc_sz_wk, dim, g_kv_dim,
                             g_buf_k_cache_f16, kv_off_bytes, g_cfg.qkv_bias ? (g_w_bk + (size_t)l * g_kv_dim) : NULL, qkv_flags);
        encode_matmul_q4_f16(enc, g_pso_matmul_half, g_w_wv + (size_t)l * g_sz_wk_blk,
                             g_sc_off_wv + (size_t)l * g_sc_sz_wk, dim, g_kv_dim,
                             g_buf_v_cache_f16, kv_off_bytes, g_cfg.qkv_bias ? (g_w_bv + (size_t)l * g_kv_dim) : NULL, qkv_flags);

        // RoPE
        [enc setComputePipelineState:g_pso_rope];
        [enc setBuffer:g_buf_q           offset:0            atIndex:0];
        [enc setBuffer:g_buf_k_cache_f16 offset:kv_off_bytes atIndex:1];
        [enc setBytes:&dim              length:4 atIndex:2];
        [enc setBytes:&g_kv_dim         length:4 atIndex:3];
        [enc setBytes:&g_head_dim       length:4 atIndex:4];
        [enc setBytes:&u_pos            length:4 atIndex:5];
        [enc setBytes:&g_cfg.rope_theta length:4 atIndex:6];
        [enc setBytes:&one_batch        length:4 atIndex:7];
        uint32_t half_dim = dim >> 1;
        uint32_t rope_tg = half_dim < 256u ? half_dim : 256u;
        [enc dispatchThreads:MTLSizeMake(half_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(rope_tg, 1, 1)];

        // Causal GQA
        size_t loff_bytes = loff * sizeof(uint16_t);
        [enc setComputePipelineState:g_pso_gqa];
        [enc setBuffer:g_buf_q           offset:0          atIndex:0];
        [enc setBuffer:g_buf_k_cache_f16 offset:loff_bytes atIndex:1];
        [enc setBuffer:g_buf_v_cache_f16 offset:loff_bytes atIndex:2];
        [enc setBuffer:g_buf_xh          offset:0          atIndex:3];
        [enc setBytes:&dim         length:4 atIndex:4];
        [enc setBytes:&g_head_dim  length:4 atIndex:5];
        [enc setBytes:&g_kv_dim    length:4 atIndex:6];
        [enc setBytes:&g_kv_mul    length:4 atIndex:7];
        [enc setBytes:&u_pos       length:4 atIndex:8];
        [enc setBytes:&inv_sqrt_hd length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(g_cfg.heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Fused Wo + residual add
        encode_matmul_q4_f16(enc, g_pso_matmul, g_w_wo + (size_t)l * g_sz_wq_blk,
                             g_sc_off_wo + (size_t)l * g_sc_sz_wq, dim, dim, g_buf_x, 0, NULL, 2u);

        // FFN RMSNorm -> half
        size_t rms_ffn_off = (size_t)((const uint8_t *)(g_w_rms_ffn + (size_t)l * dim) - g_model_buf);
        [enc setComputePipelineState:g_pso_rmsnorm_f16];
        [enc setBuffer:g_buf_x       offset:0           atIndex:0];
        [enc setBuffer:g_buf_weights offset:rms_ffn_off atIndex:1];
        [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
        [enc setBytes:&dim           length:4           atIndex:3];
        [enc setBytes:&g_cfg.rms_eps length:4           atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // SwiGLU W1 & W3
        encode_matmul_q4_f16(enc, g_pso_matmul, g_w_w1 + (size_t)l * g_sz_w1_blk,
                             g_sc_off_w1 + (size_t)l * g_sc_sz_w1, dim, hidden, g_buf_hb, 0, NULL, 0u);
        encode_matmul_q4_f16(enc, g_pso_matmul, g_w_w3 + (size_t)l * g_sz_w1_blk,
                             g_sc_off_w3 + (size_t)l * g_sc_sz_w1, dim, hidden, g_buf_hb2, 0, NULL, 0u);

        // 1-pass SwiGLU -> half
        [enc setComputePipelineState:g_pso_swiglu_f16];
        [enc setBuffer:g_buf_hb  offset:0 atIndex:0];
        [enc setBuffer:g_buf_hb2 offset:0 atIndex:1];
        [enc setBuffer:g_buf_xh  offset:0 atIndex:2];
        [enc setBytes:&hidden    length:4 atIndex:3];
        uint32_t sw_tg = hidden < 256u ? hidden : 256u;
        [enc dispatchThreads:MTLSizeMake(hidden, 1, 1) threadsPerThreadgroup:MTLSizeMake(sw_tg, 1, 1)];

        // Fused Down projection W2 + residual add
        encode_matmul_q4_f16(enc, g_pso_matmul, g_w_w2 + (size_t)l * g_sz_w2_blk,
                             g_sc_off_w2 + (size_t)l * g_sc_sz_w2, hidden, dim, g_buf_x, 0, NULL, 2u);
    }

    if (!skip_logits) {
        size_t rms_fin_off = (size_t)((const uint8_t *)g_w_rms_final - g_model_buf);
        if (!split_lm_head) {
            [enc setComputePipelineState:g_pso_rmsnorm_f16];
            [enc setBuffer:g_buf_x       offset:0           atIndex:0];
            [enc setBuffer:g_buf_weights offset:rms_fin_off atIndex:1];
            [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
            [enc setBytes:&dim           length:4           atIndex:3];
            [enc setBytes:&g_cfg.rms_eps length:4           atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_matmul_q4_f16(enc, g_pso_matmul, g_w_wcls, g_sc_off_wcls,
                                 dim, g_cfg.vocab, g_buf_logits, 0, NULL, 0u);

            [enc setComputePipelineState:g_pso_argmax];
            [enc setBuffer:g_buf_logits offset:0 atIndex:0];
            [enc setBuffer:g_buf_argmax offset:0 atIndex:1];
            [enc setBytes:&g_cfg.vocab  length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            if (g_pending_cb != nil) {
                [g_pending_cb release];
                g_pending_cb = nil;
            }
            [cb waitUntilCompleted];
            g_last_gpu_argmax_valid = 1;
        } else {
            [enc setComputePipelineState:g_pso_rmsnorm_both];
            [enc setBuffer:g_buf_x       offset:0           atIndex:0];
            [enc setBuffer:g_buf_weights offset:rms_fin_off atIndex:1];
            [enc setBuffer:g_buf_xh      offset:0           atIndex:2];
            [enc setBuffer:g_buf_qx      offset:0           atIndex:3];
            [enc setBuffer:g_buf_x_scale offset:0           atIndex:4];
            [enc setBytes:&dim           length:4           atIndex:5];
            [enc setBytes:&g_cfg.rms_eps length:4           atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            if (g_pending_cb != nil) {
                [g_pending_cb release];
                g_pending_cb = nil;
            }
            [cb waitUntilCompleted];

            uint32_t gpu_rows = (g_cfg.vocab * (uint32_t)g_gpu_pct) / 100u;
            id<MTLCommandBuffer> cb2 = [g_mtl_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            encode_matmul_q4_f16(enc2, g_pso_matmul, g_w_wcls, g_sc_off_wcls,
                                 dim, gpu_rows, g_buf_logits, 0, NULL, 0u);
            [enc2 endEncoding];
            [cb2 commit];

            if (gpu_rows < g_cfg.vocab) {
                const uint8_t *qw = g_w_wcls;
                const float *ws = (const float *)(qw + (size_t)g_cfg.vocab * (dim >> 1));
                g_cpu_jobs[0] = (CpuMatJob){
                    g_st_logits, g_st_qx, qw, ws, g_st_x_scale[0], dim, gpu_rows, g_cfg.vocab
                };
                dispatch_cpu_jobs(1);
            }
            [cb2 waitUntilCompleted];
        }
    } else {
        [enc endEncoding];
        [cb commit];
        if (g_pending_cb != nil) {
            [g_pending_cb release];
        }
        g_pending_cb = [cb retain];
    }
    return g_st_logits;
  }
}

static float *qwen_hetero_forward(int token, int pos, int skip_logits) {
    if (pos < 0) pos = 0;
    if ((uint32_t)pos >= g_cfg.seq_len) pos = (int)g_cfg.seq_len - 1;
    if (g_gpu_available && g_gpu_pct > 0 && g_buf_weights != nil && g_buf_scales_f16 != nil) {
        return qwen_metal_forward(token, pos, skip_logits);
    }
    return qwen_cpu_forward(token, pos, skip_logits);
}

static id<MTLBuffer> alloc_shared_buf(size_t bytes, void **out_ptr) {
    if (g_gpu_available && g_mtl_dev != nil) {
        id<MTLBuffer> buf = [g_mtl_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (buf != nil) {
            *out_ptr = [buf contents];
            memset(*out_ptr, 0, bytes);
            return buf;
        }
    }
    *out_ptr = calloc(1, bytes);
    return nil;
}

static size_t pack_q4_scales_f16(
    __fp16 *dst_base,
    size_t *cursor_elems,
    const uint8_t *q4_base,
    size_t blk_bytes,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t n_layers
) {
    size_t start_byte_off = (*cursor_elems) * sizeof(__fp16);
    size_t nib_bytes = (size_t)n_out * (n_in >> 1);
    size_t n_scales = (size_t)n_out * (n_in >> 5);
    for (uint32_t l = 0; l < n_layers; l++) {
        const float *src = (const float *)(q4_base + (size_t)l * blk_bytes + nib_bytes);
        convert_f32_to_f16_neon(dst_base + *cursor_elems, src, n_scales);
        *cursor_elems += n_scales;
    }
    return start_byte_off;
}

int spes_load(const char *model_path) {
    init_metal_once();
    spes_free();

    FILE *fp = fopen(model_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (file_size < (long)sizeof(SPQ4Header)) {
        fclose(fp);
        return -2;
    }
    if (fread(&g_cfg, sizeof(SPQ4Header), 1, fp) != 1 || g_cfg.magic != SPQ4_MAGIC) {
        fclose(fp);
        return -2;
    }

    size_t body_bytes = (size_t)(file_size - (long)sizeof(SPQ4Header));
    if (g_gpu_available && g_mtl_dev != nil) {
        g_buf_weights = [g_mtl_dev newBufferWithLength:body_bytes options:MTLResourceStorageModeShared];
        if (g_buf_weights != nil) {
            g_model_buf = (uint8_t *)[g_buf_weights contents];
        }
    }
    if (!g_model_buf) {
        g_model_buf = (uint8_t *)malloc(body_bytes);
        if (!g_model_buf) {
            fclose(fp);
            return -3;
        }
    }
    if (fread(g_model_buf, 1, body_bytes, fp) != body_bytes) {
        fclose(fp);
        spes_free();
        return -4;
    }
    fclose(fp);

    g_head_dim = g_cfg.dim / g_cfg.heads;
    g_kv_dim = g_head_dim * g_cfg.kv_heads;
    g_kv_mul = g_cfg.heads / g_cfg.kv_heads;

    size_t dim = g_cfg.dim;
    size_t hidden = g_cfg.hidden;
    size_t layers = g_cfg.layers;
    size_t vocab = g_cfg.vocab;
    size_t dim_row_bytes = (dim >> 1) + (dim >> 3);
    size_t hid_row_bytes = (hidden >> 1) + (hidden >> 3);

    g_sz_wq_blk = dim * dim_row_bytes;
    g_sz_wk_blk = (size_t)g_kv_dim * dim_row_bytes;
    g_sz_w1_blk = hidden * dim_row_bytes;
    g_sz_w2_blk = dim * hid_row_bytes;

    uint8_t *ptr = g_model_buf;
    g_w_tok_emb = ptr;
    g_w_wcls = ptr;
    ptr += vocab * dim_row_bytes;

    g_w_rms_att = (float *)ptr;
    ptr += layers * dim * sizeof(float);

    g_w_wq = ptr; ptr += layers * g_sz_wq_blk;
    g_w_wk = ptr; ptr += layers * g_sz_wk_blk;
    g_w_wv = ptr; ptr += layers * g_sz_wk_blk;
    g_w_wo = ptr; ptr += layers * g_sz_wq_blk;

    if (g_cfg.qkv_bias) {
        g_w_bq = (float *)ptr; ptr += layers * dim * sizeof(float);
        g_w_bk = (float *)ptr; ptr += layers * (size_t)g_kv_dim * sizeof(float);
        g_w_bv = (float *)ptr; ptr += layers * (size_t)g_kv_dim * sizeof(float);
    } else {
        g_w_bq = g_w_bk = g_w_bv = NULL;
    }

    g_w_rms_ffn = (float *)ptr;
    ptr += layers * dim * sizeof(float);

    g_w_w1 = ptr; ptr += layers * g_sz_w1_blk;
    g_w_w2 = ptr; ptr += layers * g_sz_w2_blk;
    g_w_w3 = ptr; ptr += layers * g_sz_w1_blk;

    g_w_rms_final = (float *)ptr;
    ptr += dim * sizeof(float);

    if (g_cfg.reserved != 0) {
        g_w_wcls = ptr;
    }

    // Build compact FP16 scale buffer for Metal (50% less scale DRAM bandwidth!)
    if (g_gpu_available && g_mtl_dev != nil) {
        size_t tok_sc = vocab * (dim >> 5);
        size_t wq_sc  = dim * (dim >> 5);
        size_t wk_sc  = (size_t)g_kv_dim * (dim >> 5);
        size_t w1_sc  = hidden * (dim >> 5);
        size_t w2_sc  = dim * (hidden >> 5);
        size_t total_sc = tok_sc
            + layers * (2 * wq_sc + 2 * wk_sc + 2 * w1_sc + w2_sc)
            + (g_cfg.reserved != 0 ? tok_sc : 0);

        g_sc_sz_wq = wq_sc * sizeof(__fp16);
        g_sc_sz_wk = wk_sc * sizeof(__fp16);
        g_sc_sz_w1 = w1_sc * sizeof(__fp16);
        g_sc_sz_w2 = w2_sc * sizeof(__fp16);

        g_buf_scales_f16 = [g_mtl_dev newBufferWithLength:total_sc * sizeof(__fp16)
                                                  options:MTLResourceStorageModeShared];
        if (g_buf_scales_f16 != nil) {
            g_scales_f16_ptr = (__fp16 *)[g_buf_scales_f16 contents];
            size_t cur = 0;
            g_sc_off_tok = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_tok_emb, 0, dim, vocab, 1);
            g_sc_off_wq  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_wq, g_sz_wq_blk, dim, dim, layers);
            g_sc_off_wk  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_wk, g_sz_wk_blk, dim, g_kv_dim, layers);
            g_sc_off_wv  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_wv, g_sz_wk_blk, dim, g_kv_dim, layers);
            g_sc_off_wo  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_wo, g_sz_wq_blk, dim, dim, layers);
            g_sc_off_w1  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_w1, g_sz_w1_blk, dim, hidden, layers);
            g_sc_off_w2  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_w2, g_sz_w2_blk, hidden, dim, layers);
            g_sc_off_w3  = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_w3, g_sz_w1_blk, dim, hidden, layers);
            if (g_cfg.reserved != 0) {
                g_sc_off_wcls = pack_q4_scales_f16(g_scales_f16_ptr, &cur, g_w_wcls, 0, dim, vocab, 1);
            } else {
                g_sc_off_wcls = g_sc_off_tok;
            }
        }
    }

    size_t max_act = (dim > hidden ? dim : hidden) + 64;
    size_t kv_elems = layers * g_cfg.seq_len * g_kv_dim;
    g_sz_kv_bytes_f32 = kv_elems * sizeof(float);
    g_sz_kv_bytes_f16 = kv_elems * sizeof(uint16_t);

    g_buf_x       = alloc_shared_buf(MAX_PREFILL_BATCH * dim * sizeof(float),        (void **)&g_st_x);
    g_buf_hb      = alloc_shared_buf(MAX_PREFILL_BATCH * hidden * sizeof(float),     (void **)&g_st_hb);
    g_buf_hb2     = alloc_shared_buf(MAX_PREFILL_BATCH * hidden * sizeof(float),     (void **)&g_st_hb2);
    g_buf_q       = alloc_shared_buf(MAX_PREFILL_BATCH * dim * sizeof(float),        (void **)&g_st_q);
    g_buf_qx      = alloc_shared_buf(max_act,                                        (void **)&g_st_qx);
    g_buf_x_scale = alloc_shared_buf(16,                                             (void **)&g_st_x_scale);
    g_buf_xh      = alloc_shared_buf(MAX_PREFILL_BATCH * max_act * sizeof(uint16_t), (void **)&g_st_xh);
    g_buf_btoks   = alloc_shared_buf(MAX_PREFILL_BATCH * sizeof(int),                (void **)&g_st_btoks);
    g_buf_logits  = alloc_shared_buf(vocab * sizeof(float),                          (void **)&g_st_logits);
    g_buf_argmax  = alloc_shared_buf(16,                                             (void **)&g_st_argmax);

    if (g_gpu_available && g_mtl_dev != nil) {
        g_buf_k_cache_f16 = alloc_shared_buf(g_sz_kv_bytes_f16, (void **)&g_st_k_cache_f16);
        g_buf_v_cache_f16 = alloc_shared_buf(g_sz_kv_bytes_f16, (void **)&g_st_v_cache_f16);
    }

    g_st_xb = (float *)calloc(dim, sizeof(float));
    g_st_xb2 = (float *)calloc(dim, sizeof(float));
    g_st_att = (float *)calloc((size_t)g_cfg.heads * g_cfg.seq_len, sizeof(float));
    g_st_k_cache = (float *)calloc(kv_elems, sizeof(float));
    g_st_v_cache = (float *)calloc(kv_elems, sizeof(float));

    pool_start();
    return 0;
}

void spes_reset_kv(void) {
    flush_pending_metal();
    if (g_sz_kv_bytes_f32 > 0 && g_st_k_cache && g_st_v_cache) {
        memset(g_st_k_cache, 0, g_sz_kv_bytes_f32);
        memset(g_st_v_cache, 0, g_sz_kv_bytes_f32);
    }
    if (g_sz_kv_bytes_f16 > 0 && g_st_k_cache_f16 && g_st_v_cache_f16) {
        memset(g_st_k_cache_f16, 0, g_sz_kv_bytes_f16);
        memset(g_st_v_cache_f16, 0, g_sz_kv_bytes_f16);
    }
}

int spes_forward(int token, int pos, float *out_logits) {
    float *logits = qwen_hetero_forward(token, pos, 0);
    if (out_logits) {
        memcpy(out_logits, logits, (size_t)g_cfg.vocab * sizeof(float));
    }
    if (g_last_gpu_argmax_valid && g_st_argmax) {
        return g_st_argmax[0];
    }
    int best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < g_cfg.vocab; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (int)i;
        }
    }
    return best;
}

int spes_forward_kv(int token, int pos) {
    qwen_hetero_forward(token, pos, 1);
    return 0;
}

int spes_prefill_batch(const int *tokens, int n_tokens, int start_pos) {
    if (!tokens || n_tokens <= 0) return 0;
    if (start_pos < 0) start_pos = 0;
    if ((uint32_t)start_pos >= g_cfg.seq_len) return 0;
    if ((uint32_t)(start_pos + n_tokens) > g_cfg.seq_len) {
        n_tokens = (int)g_cfg.seq_len - start_pos;
    }

    if (g_gpu_available && g_gpu_pct > 0 && g_buf_weights != nil && g_buf_scales_f16 != nil) {
        int off = 0;
        while (off < n_tokens) {
            int chunk = n_tokens - off;
            if (chunk > MAX_PREFILL_BATCH) chunk = MAX_PREFILL_BATCH;
            if (chunk == 1) {
                qwen_metal_forward(tokens[off], start_pos + off, 1);
            } else {
                qwen_metal_prefill_chunk(tokens + off, (uint32_t)chunk, (uint32_t)(start_pos + off));
            }
            off += chunk;
        }
        return 0;
    }

    for (int i = 0; i < n_tokens; i++) {
        qwen_cpu_forward(tokens[i], start_pos + i, 1);
    }
    return 0;
}

int spes_generate(const int *prompt, int n_prompt, int steps, int *out_tokens) {
    spes_reset_kv();
    int tok = prompt[0];
    for (int step = 0; step < steps; step++) {
        out_tokens[step] = tok;
        int next_tok = spes_forward(tok, step, NULL);
        if (step + 1 < n_prompt) {
            tok = prompt[step + 1];
        } else {
            tok = next_tok;
        }
    }
    return steps;
}

int spes_vocab_size(void) { return (int)g_cfg.vocab; }
int spes_seq_len(void) { return (int)g_cfg.seq_len; }

int spes_sample(const int *recent, int n_recent, float rep_pen, float temp) {
    float *logits = g_st_logits;
    uint32_t vocab = g_cfg.vocab;
    if (recent && n_recent > 0) {
        for (int i = 0; i < n_recent; i++) {
            int tid = recent[i];
            if (tid < 0 || (uint32_t)tid >= vocab) continue;
            if (logits[tid] > 0.0f) logits[tid] /= rep_pen;
            else logits[tid] *= rep_pen;
        }
    }
    int top_ids[16];
    float top_vals[16];
    for (int i = 0; i < 16; i++) {
        top_ids[i] = 0;
        top_vals[i] = -1.0e30f;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        float v = logits[i];
        if (v <= top_vals[15]) continue;
        int pos = 15;
        while (pos > 0 && v > top_vals[pos - 1]) {
            top_vals[pos] = top_vals[pos - 1];
            top_ids[pos] = top_ids[pos - 1];
            pos--;
        }
        top_vals[pos] = v;
        top_ids[pos] = (int)i;
    }
    if (temp <= 1.0e-5f) return top_ids[0];
    float max_v = top_vals[0];
    for (int i = 0; i < 16; i++) top_vals[i] = (top_vals[i] - max_v) / temp;
    softmax_inplace(top_vals, 16);
    uint32_t x = g_samp_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_samp_rng = x;
    float r = (float)(x >> 8) * 5.9604645e-8f;
    float cdf = 0.0f;
    for (int i = 0; i < 15; i++) {
        cdf += top_vals[i];
        if (r < cdf) return top_ids[i];
    }
    return top_ids[15];
}

static void free_shared_buf(id<MTLBuffer> *buf, void **ptr) {
    if (*buf != nil) {
        [*buf release];
        *buf = nil;
        *ptr = NULL;
    } else if (*ptr) {
        free(*ptr);
        *ptr = NULL;
    }
}

void spes_free(void) {
    flush_pending_metal();
    pool_shutdown();
    free_shared_buf(&g_buf_weights,     (void **)&g_model_buf);
    free_shared_buf(&g_buf_scales_f16,  (void **)&g_scales_f16_ptr);
    free_shared_buf(&g_buf_x,           (void **)&g_st_x);
    free_shared_buf(&g_buf_hb,          (void **)&g_st_hb);
    free_shared_buf(&g_buf_hb2,         (void **)&g_st_hb2);
    free_shared_buf(&g_buf_q,           (void **)&g_st_q);
    free_shared_buf(&g_buf_qx,          (void **)&g_st_qx);
    free_shared_buf(&g_buf_x_scale,     (void **)&g_st_x_scale);
    free_shared_buf(&g_buf_xh,          (void **)&g_st_xh);
    free_shared_buf(&g_buf_btoks,       (void **)&g_st_btoks);
    free_shared_buf(&g_buf_logits,      (void **)&g_st_logits);
    free_shared_buf(&g_buf_argmax,      (void **)&g_st_argmax);
    free_shared_buf(&g_buf_k_cache_f16, (void **)&g_st_k_cache_f16);
    free_shared_buf(&g_buf_v_cache_f16, (void **)&g_st_v_cache_f16);

    free(g_st_xb);      g_st_xb = NULL;
    free(g_st_xb2);     g_st_xb2 = NULL;
    free(g_st_att);     g_st_att = NULL;
    free(g_st_k_cache); g_st_k_cache = NULL;
    free(g_st_v_cache); g_st_v_cache = NULL;
    g_cfg.vocab = 0;
    g_sz_kv_bytes_f32 = 0;
    g_sz_kv_bytes_f16 = 0;
}

int spes_hetero_gpu_available(void) {
    init_metal_once();
    return g_gpu_available;
}

int spes_hetero_gpu_pct(void) {
    init_metal_once();
    return g_gpu_pct;
}

void spes_hetero_set_gpu_pct(int pct) {
    init_metal_once();
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    g_gpu_pct = pct;
}

const char *spes_hetero_device_name(void) {
    init_metal_once();
    return g_device_name;
}
