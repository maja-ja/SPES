// ============================================================================
// SPES-Hetero-Q4 — Zero-Copy Metal GPU + ARM64 Hardware-SDOT Co-Execution
//
// Reads the exact .spq4 format (magic 0x53505134) into Apple Unified Memory
// (MTLResourceStorageModeShared) and executes every Transformer projection
// simultaneously across Metal GPU SIMD-groups and 4 ARM64 CPU SDOT cores.
// Automatically falls back to 100% CPU ARM64 SDOT when Metal is unavailable.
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
#define HETERO_MIN_GPU_ROWS 256

static const char *METAL_Q4_SHADER = R"(
#include <metal_stdlib>
using namespace metal;

kernel void matmul_q4_range(
    device const uint  *w_nib    [[buffer(0)]],
    device const float *w_scales [[buffer(1)]],
    device const char4 *qx       [[buffer(2)]],
    device float       *out      [[buffer(3)]],
    constant uint      &n_in     [[buffer(4)]],
    constant float     &x_scale  [[buffer(5)]],
    constant uint      &row_off  [[buffer(6)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row = row_off + gid;
    uint n_groups = n_in >> 5;
    uint nib_uint_stride = n_in >> 3;
    device const uint *wrow = w_nib + (ulong)row * (ulong)nib_uint_stride;
    device const float *srow = w_scales + (ulong)row * (ulong)n_groups;

    float fsum = 0.0f;
    for (uint g = lane; g < n_groups; g += 32) {
        int grp_acc = 0;
        for (uint k = 0; k < 4; k++) {
            uint pk = wrow[g * 4 + k];
            char4 xl = qx[g * 8 + k];
            char4 xh = qx[g * 8 + 4 + k];

            int l0 = (int)(pk & 0x0Fu) - 8;
            int h0 = (int)((pk >> 4) & 0x0Fu) - 8;
            int l1 = (int)((pk >> 8) & 0x0Fu) - 8;
            int h1 = (int)((pk >> 12) & 0x0Fu) - 8;
            int l2 = (int)((pk >> 16) & 0x0Fu) - 8;
            int h2 = (int)((pk >> 20) & 0x0Fu) - 8;
            int l3 = (int)((pk >> 24) & 0x0Fu) - 8;
            int h3 = (int)((pk >> 28) & 0x0Fu) - 8;

            grp_acc += l0 * (int)xl.x + l1 * (int)xl.y + l2 * (int)xl.z + l3 * (int)xl.w;
            grp_acc += h0 * (int)xh.x + h1 * (int)xh.y + h2 * (int)xh.z + h3 * (int)xh.w;
        }
        fsum += float(grp_acc) * srow[g];
    }

    float total = simd_sum(fsum);
    if (lane == 0) {
        out[row] = total * x_scale;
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
static size_t g_sz_kv_bytes = 0;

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

// Runtime activation buffers
static float  *g_st_x = NULL;
static float  *g_st_xb = NULL;
static float  *g_st_xb2 = NULL;
static float  *g_st_hb = NULL;
static float  *g_st_hb2 = NULL;
static float  *g_st_q = NULL;
static int8_t *g_st_qx = NULL;
static float  *g_st_out = NULL;
static float  *g_st_att = NULL;
static float  *g_st_logits = NULL;
static float  *g_st_k_cache = NULL;
static float  *g_st_v_cache = NULL;

// Metal state (nil if unavailable or disabled)
static id<MTLDevice> g_mtl_dev = nil;
static id<MTLCommandQueue> g_mtl_queue = nil;
static id<MTLComputePipelineState> g_pso_q4 = nil;
static id<MTLBuffer> g_buf_weights = nil;
static id<MTLBuffer> g_buf_qx = nil;
static id<MTLBuffer> g_buf_out = nil;
static int g_gpu_available = 0;
static int g_gpu_pct = 55;
static char g_device_name[128] = "ARM64 CPU (SDOT fallback)";

// Sampler PRNG state
static uint32_t g_samp_rng = 0x53504553u;

// Persistent CPU worker pool for concurrent CPU+GPU slice execution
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
            g_mtl_dev = nil;
            g_gpu_available = 0;
            return;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"matmul_q4_range"];
        g_pso_q4 = [g_mtl_dev newComputePipelineStateWithFunction:fn error:&err];
        g_mtl_queue = [g_mtl_dev newCommandQueue];
        if (!g_pso_q4 || !g_mtl_queue) {
            g_mtl_dev = nil;
            g_gpu_available = 0;
            return;
        }
        g_gpu_available = 1;
        snprintf(g_device_name, sizeof(g_device_name), "%s + ARM64 SDOT", [[g_mtl_dev name] UTF8String]);
    }
}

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

typedef struct {
    float         *out;
    size_t         out_buf_offset;
    const uint8_t *q4_blk;
    uint32_t       n_in;
    uint32_t       n_out;
} MatTask;

// Execute 1..3 matrix projections sharing the same input vector `x` simultaneously on GPU + CPU!
static void matmul_q4_hetero_batch(const MatTask *tasks, int n_tasks, const float *x, uint32_t n_in) {
    float xs = quantize_f32_to_i8(g_st_qx, x, n_in);
    int use_gpu = (g_gpu_available && g_gpu_pct > 0 && g_buf_weights != nil);
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    int cpu_job_idx = 0;

    for (int t = 0; t < n_tasks; t++) {
        const MatTask *tk = &tasks[t];
        const uint8_t *qw = tk->q4_blk;
        const float *ws = (const float *)(qw + (size_t)tk->n_out * (tk->n_in >> 1));
        uint32_t gpu_rows = 0;
        if (use_gpu && tk->n_out >= HETERO_MIN_GPU_ROWS) {
            gpu_rows = (tk->n_out * (uint32_t)g_gpu_pct) / 100u;
        }
        if (gpu_rows > 0) {
            if (!cb) {
                cb = [g_mtl_queue commandBuffer];
                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_pso_q4];
                [enc setBuffer:g_buf_qx offset:0 atIndex:2];
                [enc setBytes:&n_in length:4 atIndex:4];
                [enc setBytes:&xs length:4 atIndex:5];
            }
            size_t qw_off = (size_t)(qw - g_model_buf);
            size_t ws_off = (size_t)((const uint8_t *)ws - g_model_buf);
            uint32_t row_off = 0;
            [enc setBuffer:g_buf_weights offset:qw_off atIndex:0];
            [enc setBuffer:g_buf_weights offset:ws_off atIndex:1];
            [enc setBuffer:g_buf_out offset:tk->out_buf_offset atIndex:3];
            [enc setBytes:&row_off length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(gpu_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (gpu_rows < tk->n_out) {
            g_cpu_jobs[cpu_job_idx++] = (CpuMatJob){
                tk->out, g_st_qx, qw, ws, xs, tk->n_in, gpu_rows, tk->n_out
            };
        }
    }

    if (enc) {
        [enc endEncoding];
        [cb commit];
    }
    if (cpu_job_idx > 0) {
        if (n_tasks == 1 && tasks[0].n_out < 64) {
            CpuMatJob tail = g_cpu_jobs[0];
            size_t nib_stride = (size_t)tail.n_in >> 1;
            size_t sc_stride = (size_t)tail.n_in >> 5;
            for (uint32_t r = tail.row_start; r < tail.row_end; r++) {
                tail.out[r] = dot_q4_sdot_cpu(tail.qw + (size_t)r * nib_stride, tail.qx, tail.ws + (size_t)r * sc_stride, tail.n_in) * tail.xs;
            }
        } else {
            dispatch_cpu_jobs(cpu_job_idx);
        }
    }
    if (cb) {
        [cb waitUntilCompleted];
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

static void apply_rope(float *q, float *k, uint32_t pos) {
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
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static float *qwen_hetero_forward(int token, int pos, int skip_logits) {
  @autoreleasepool {
    uint32_t dim = g_cfg.dim;
    uint32_t hidden = g_cfg.hidden;
    if (pos < 0) pos = 0;
    if ((uint32_t)pos >= g_cfg.seq_len) pos = (int)g_cfg.seq_len - 1;

    // 1. Dequantize token embedding row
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

    // 2. Transformer layers
    for (uint32_t l = 0; l < g_cfg.layers; l++) {
        rmsnorm_neon(g_st_xb, g_st_x, g_w_rms_att + (size_t)l * dim, dim);

        size_t loff = (size_t)l * g_cfg.seq_len * g_kv_dim;
        size_t kv_off = loff + (size_t)pos * g_kv_dim;

        // Batch Q, K, V projections into a single GPU CB + parallel CPU P-core dispatch
        float *out_q = g_st_out;
        float *out_k = g_st_out + dim;
        float *out_v = g_st_out + dim + g_kv_dim;
        MatTask qkv_tasks[3] = {
            {out_q, 0,                             g_w_wq + (size_t)l * g_sz_wq_blk, dim, dim},
            {out_k, (size_t)dim * 4,               g_w_wk + (size_t)l * g_sz_wk_blk, dim, g_kv_dim},
            {out_v, (size_t)(dim + g_kv_dim) * 4,  g_w_wv + (size_t)l * g_sz_wk_blk, dim, g_kv_dim},
        };
        matmul_q4_hetero_batch(qkv_tasks, 3, g_st_xb, dim);

        memcpy(g_st_q, out_q, (size_t)dim * sizeof(float));
        float *k_pos = g_st_k_cache + kv_off;
        float *v_pos = g_st_v_cache + kv_off;
        memcpy(k_pos, out_k, (size_t)g_kv_dim * sizeof(float));
        memcpy(v_pos, out_v, (size_t)g_kv_dim * sizeof(float));

        if (g_cfg.qkv_bias) {
            vec_add(g_st_q, g_w_bq + (size_t)l * dim, dim);
            vec_add(k_pos, g_w_bk + (size_t)l * g_kv_dim, g_kv_dim);
            vec_add(v_pos, g_w_bv + (size_t)l * g_kv_dim, g_kv_dim);
        }

        apply_rope(g_st_q, k_pos, (uint32_t)pos);

        // Causal GQA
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

        // Output projection
        MatTask wo_task = {g_st_out, 0, g_w_wo + (size_t)l * g_sz_wq_blk, dim, dim};
        matmul_q4_hetero_batch(&wo_task, 1, g_st_xb, dim);
        vec_add(g_st_x, g_st_out, dim);

        // FFN RMSNorm + SwiGLU batched W1/W3
        rmsnorm_neon(g_st_xb, g_st_x, g_w_rms_ffn + (size_t)l * dim, dim);
        MatTask ffn_in[2] = {
            {g_st_out,          0,                   g_w_w1 + (size_t)l * g_sz_w1_blk, dim, hidden},
            {g_st_out + hidden, (size_t)hidden * 4,  g_w_w3 + (size_t)l * g_sz_w1_blk, dim, hidden},
        };
        matmul_q4_hetero_batch(ffn_in, 2, g_st_xb, dim);
        const float *hb_src = g_st_out;
        const float *hb2_src = g_st_out + hidden;
        for (uint32_t i = 0; i < hidden; i++) {
            float v = hb_src[i];
            g_st_hb[i] = (v / (1.0f + expf(-v))) * hb2_src[i];
        }

        // Down projection W2
        MatTask w2_task = {g_st_out, 0, g_w_w2 + (size_t)l * g_sz_w2_blk, hidden, dim};
        matmul_q4_hetero_batch(&w2_task, 1, g_st_hb, hidden);
        vec_add(g_st_x, g_st_out, dim);
    }

    if (!skip_logits) {
        rmsnorm_neon(g_st_x, g_st_x, g_w_rms_final, dim);
        MatTask cls_task = {g_st_out, 0, g_w_wcls, dim, g_cfg.vocab};
        matmul_q4_hetero_batch(&cls_task, 1, g_st_x, dim);
        memcpy(g_st_logits, g_st_out, (size_t)g_cfg.vocab * sizeof(float));
    }
    return g_st_logits;
  }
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

    size_t max_qx = (dim > hidden ? dim : hidden) + 64;
    size_t max_out = vocab;
    if (2 * hidden > max_out) max_out = 2 * hidden;
    if (dim + 2 * (size_t)g_kv_dim > max_out) max_out = dim + 2 * (size_t)g_kv_dim;

    if (g_gpu_available && g_mtl_dev != nil) {
        g_buf_qx = [g_mtl_dev newBufferWithLength:max_qx options:MTLResourceStorageModeShared];
        g_buf_out = [g_mtl_dev newBufferWithLength:max_out * sizeof(float) options:MTLResourceStorageModeShared];
        g_st_qx = (int8_t *)[g_buf_qx contents];
        g_st_out = (float *)[g_buf_out contents];
    } else {
        g_st_qx = (int8_t *)calloc(max_qx, 1);
        g_st_out = (float *)calloc(max_out, sizeof(float));
    }

    g_st_x = (float *)calloc(dim, sizeof(float));
    g_st_xb = (float *)calloc(dim, sizeof(float));
    g_st_xb2 = (float *)calloc(dim, sizeof(float));
    g_st_hb = (float *)calloc(hidden, sizeof(float));
    g_st_hb2 = (float *)calloc(hidden, sizeof(float));
    g_st_q = (float *)calloc(dim, sizeof(float));
    g_st_att = (float *)calloc((size_t)g_cfg.heads * g_cfg.seq_len, sizeof(float));
    g_st_logits = (float *)calloc(vocab, sizeof(float));

    size_t kv_elems = layers * g_cfg.seq_len * g_kv_dim;
    g_sz_kv_bytes = kv_elems * sizeof(float);
    g_st_k_cache = (float *)calloc(kv_elems, sizeof(float));
    g_st_v_cache = (float *)calloc(kv_elems, sizeof(float));

    pool_start();
    return 0;
}

void spes_reset_kv(void) {
    if (g_sz_kv_bytes == 0 || !g_st_k_cache || !g_st_v_cache) return;
    memset(g_st_k_cache, 0, g_sz_kv_bytes);
    memset(g_st_v_cache, 0, g_sz_kv_bytes);
}

int spes_forward(int token, int pos, float *out_logits) {
    float *logits = qwen_hetero_forward(token, pos, 0);
    if (out_logits) {
        memcpy(out_logits, logits, (size_t)g_cfg.vocab * sizeof(float));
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

void spes_free(void) {
    pool_shutdown();
    if (g_buf_weights != nil) {
        [g_buf_weights release];
        g_buf_weights = nil;
        g_model_buf = NULL;
    } else if (g_model_buf) {
        free(g_model_buf);
        g_model_buf = NULL;
    }
    if (g_buf_qx != nil) {
        [g_buf_qx release];
        g_buf_qx = nil;
        g_st_qx = NULL;
    } else {
        free(g_st_qx);
        g_st_qx = NULL;
    }
    if (g_buf_out != nil) {
        [g_buf_out release];
        g_buf_out = nil;
        g_st_out = NULL;
    } else {
        free(g_st_out);
        g_st_out = NULL;
    }
    free(g_st_x); g_st_x = NULL;
    free(g_st_xb); g_st_xb = NULL;
    free(g_st_xb2); g_st_xb2 = NULL;
    free(g_st_hb); g_st_hb = NULL;
    free(g_st_hb2); g_st_hb2 = NULL;
    free(g_st_q); g_st_q = NULL;
    free(g_st_att); g_st_att = NULL;
    free(g_st_logits); g_st_logits = NULL;
    free(g_st_k_cache); g_st_k_cache = NULL;
    free(g_st_v_cache); g_st_v_cache = NULL;
    g_cfg.vocab = 0;
    g_sz_kv_bytes = 0;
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
