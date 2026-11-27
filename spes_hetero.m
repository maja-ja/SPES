// ============================================================================
// SPES-Hetero — Apple M4 CPU (ARM64 Hardware SDOT) + Metal GPU Co-Execution
//
// Proves Zero-Copy Heterogeneous Unified Memory Bandwidth Saturation:
//   1. CPU-only (4 Apple M4 P-cores, 64-wide unrolled ARMv8.2-A SDOT)
//   2. GPU-only (Apple M4 Metal GPU, coalesced char4 + simd_sum)
//   3. CPU + GPU Simultaneous Co-Execution on the EXACT SAME MTLBuffer!
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const char *METAL_SRC = R"(
#include <metal_stdlib>
using namespace metal;

kernel void matmul_q8_range(
    device const char4  *qw       [[buffer(0)]],
    device const float  *w_scales [[buffer(1)]],
    device const char4  *qx       [[buffer(2)]],
    device float        *out      [[buffer(3)]],
    constant uint       &n_in4    [[buffer(4)]],
    constant float      &x_scale  [[buffer(5)]],
    constant uint       &row_off  [[buffer(6)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = row_off + gid;
    device const char4 *wrow = qw + (ulong)row * (ulong)n_in4;
    int acc = 0;
    for (uint i = lane; i < n_in4; i += 32) {
        char4 w = wrow[i];
        char4 x = qx[i];
        acc += int(w.x) * int(x.x) + int(w.y) * int(x.y)
             + int(w.z) * int(x.z) + int(w.w) * int(x.w);
    }
    int sum = simd_sum(acc);
    if (lane == 0) {
        out[row] = float(sum) * w_scales[row] * x_scale;
    }
}
)";

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// 64-wide unrolled ARMv8.2-A hardware SDOT kernel (matches spes_qwen.s)
static inline int32_t dot_i8_sdot64(const int8_t *a, const int8_t *b, uint32_t n) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    for (uint32_t i = 0; i < n; i += 64) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i),      vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
        acc2 = vdotq_s32(acc2, vld1q_s8(a + i + 32), vld1q_s8(b + i + 32));
        acc3 = vdotq_s32(acc3, vld1q_s8(a + i + 48), vld1q_s8(b + i + 48));
    }
    int32x4_t sum = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
    return vaddvq_s32(sum);
}

typedef struct {
    const int8_t *qw;
    const float  *ws;
    const int8_t *qx;
    float        *out;
    uint32_t      cols;
    uint32_t      r0;
    uint32_t      r1;
    float         xs;
    int           passes;
} CpuJob;

static void *cpu_worker(void *arg) {
    CpuJob *j = (CpuJob *)arg;
    for (int p = 0; p < j->passes; p++) {
        for (uint32_t r = j->r0; r < j->r1; r++) {
            int32_t d = dot_i8_sdot64(j->qw + (size_t)r * j->cols, j->qx, j->cols);
            j->out[r] = (float)d * j->ws[r] * j->xs;
        }
    }
    return NULL;
}

static void run_cpu_range(const int8_t *qw, const float *ws, const int8_t *qx, float *out,
                          uint32_t cols, uint32_t row_start, uint32_t row_end, float xs, int passes) {
    const int n_thr = 4;
    pthread_t tids[4];
    CpuJob jobs[4];
    uint32_t total = row_end - row_start;
    for (int t = 0; t < n_thr; t++) {
        jobs[t] = (CpuJob){
            qw, ws, qx, out, cols,
            row_start + (total * t) / n_thr,
            row_start + (total * (t + 1)) / n_thr,
            xs, passes
        };
        if (t > 0) pthread_create(&tids[t], NULL, cpu_worker, &jobs[t]);
    }
    cpu_worker(&jobs[0]);
    for (int t = 1; t < n_thr; t++) pthread_join(tids[t], NULL);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:METAL_SRC] options:nil error:&err];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matmul_q8_range"] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        const uint32_t rows = 16384, cols = 16384, n_in4 = cols / 4;
        const float xs = 0.01f;
        const int passes = 16; // 4.00 GB total INT8 weight traffic
        const double total_gb = ((double)rows * cols * passes) / (1024.0 * 1024.0 * 1024.0);

        id<MTLBuffer> buf_qw  = [dev newBufferWithLength:(size_t)rows * cols options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ws  = [dev newBufferWithLength:(size_t)rows * 4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_qx  = [dev newBufferWithLength:(size_t)cols        options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [dev newBufferWithLength:(size_t)rows * 4    options:MTLResourceStorageModeShared];

        int8_t *qw  = (int8_t *)[buf_qw contents];
        float  *ws  = (float  *)[buf_ws contents];
        int8_t *qx  = (int8_t *)[buf_qx contents];
        float  *out = (float  *)[buf_out contents];
        memset(qw, 1, (size_t)rows * cols);
        memset(qx, 1, (size_t)cols);
        for (uint32_t r = 0; r < rows; r++) ws[r] = 0.01f;

        printf("================================================================\n");
        printf(" SPES-Hetero: Apple M4 CPU (ARM64 SDOT) + Metal GPU Showdown\n");
        printf(" Workload: 4.00 GB INT8 GEMV (Zero-Copy Unified Memory)\n");
        printf("================================================================\n");

        // 1. CPU-Only (4 P-cores, ARM64 SDOT)
        double t0 = now_sec();
        run_cpu_range(qw, ws, qx, out, cols, 0, rows, xs, passes);
        double dt_cpu = now_sec() - t0;
        printf("  [1] CPU-Only (4 P-cores SDOT) : %.4f s -> %6.2f GB/s\n", dt_cpu, total_gb / dt_cpu);

        // 2. GPU-Only (Apple M4 Metal)
        uint32_t r_off0 = 0;
        t0 = now_sec();
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_qw  offset:0 atIndex:0];
            [enc setBuffer:buf_ws  offset:0 atIndex:1];
            [enc setBuffer:buf_qx  offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:0 atIndex:3];
            [enc setBytes:&n_in4   length:4 atIndex:4];
            [enc setBytes:&xs      length:4 atIndex:5];
            [enc setBytes:&r_off0  length:4 atIndex:6];
            for (int p = 0; p < passes; p++)
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double dt_gpu = now_sec() - t0;
        printf("  [2] GPU-Only (Apple M4 Metal) : %.4f s -> %6.2f GB/s\n", dt_gpu, total_gb / dt_gpu);

        // 3. CPU + GPU Simultaneous Co-Execution (55% CPU + 45% GPU on same buffer!)
        uint32_t gpu_rows = (rows * 45) / 100;
        uint32_t cpu_start = gpu_rows;
        memset(out, 0, (size_t)rows * 4);
        t0 = now_sec();
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_qw  offset:0 atIndex:0];
            [enc setBuffer:buf_ws  offset:0 atIndex:1];
            [enc setBuffer:buf_qx  offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:0 atIndex:3];
            [enc setBytes:&n_in4   length:4 atIndex:4];
            [enc setBytes:&xs      length:4 atIndex:5];
            [enc setBytes:&r_off0  length:4 atIndex:6];
            for (int p = 0; p < passes; p++)
                [enc dispatchThreadgroups:MTLSizeMake(gpu_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit]; // Launch GPU asynchronously!

            // Simultaneously run 4 P-cores on rows [gpu_rows .. rows)!
            run_cpu_range(qw, ws, qx, out, cols, cpu_start, rows, xs, passes);

            [cb waitUntilCompleted];
        }
        double dt_het = now_sec() - t0;
        double bw_het = total_gb / dt_het;
        printf("  [3] CPU + GPU Co-Execution    : %.4f s -> %6.2f GB/s (%.2fx vs CPU, %.2fx vs GPU!)\n",
               dt_het, bw_het, dt_cpu / dt_het, dt_gpu / dt_het);
        printf("  Verify out[0]=%.2f (GPU), out[%u]=%.2f (CPU)\n", out[0], rows - 1, out[rows - 1]);
    }
    return 0;
}
