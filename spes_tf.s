// ============================================================================
// SPES-TF — Pure Native ARM64 + 16-Wide NEON + 8-Thread Transformer Engine
//
// 100% Pure Apple Silicon ARM64 Assembly (Llama/Qwen Architecture):
//   - Token Embedding lookup
//   - RMSNorm (NEON vectorized)
//   - Rotary Positional Embeddings (RoPE, exact cosf/sinf)
//   - Causal Grouped-Query Attention (GQA) with KV Cache
//   - SwiGLU Feed-Forward Network (w2 @ (SiLU(w1 @ x) * (w3 @ x)))
//   - 16-wide unrolled NEON GEMV + 8-thread POSIX parallel dispatch
//   - Autoregressive generation with exact logit dump for SPES-TS verification
//
// Usage:
//   ./build/spes_tf <model.bin> <steps> <tok0> [tok1 ...]
// ============================================================================

.global _main
.p2align 2

.equ N_THREADS, 8
.equ MT_THRESH, 512                     // Use 8 threads when n_out >= 512 && n_in >= 512
.equ MAX_PROMPT, 256

// MatMul worker job struct (48 bytes per thread)
.equ JOB_OUT,   0                       // float* out
.equ JOB_X,     8                       // float* x
.equ JOB_W,     16                      // float* W
.equ JOB_NIN,   24                      // uint32 n_in
.equ JOB_START, 28                      // uint32 row_start
.equ JOB_END,   32                      // uint32 row_end
.equ JOB_SIZE,  48

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_eps:      .float 1.0e-5
const_one:      .float 1.0
const_rope_base:.float 10000.0
const_neg_inf:  .float -1.0e30
const_1e6:      .double 1.0e6

.section __TEXT,__cstring
str_usage:   .asciz "Usage: spes_tf <model.bin> <steps> <tok0> [tok1 ...]\n"
str_mode:    .asciz "rb"
str_err_f:   .asciz "ERROR: cannot open model file: %s\n"
str_banner:  .asciz "=== SPES-TF: Pure Native ARM64 + NEON Transformer Engine ===\n"
str_cfg:     .asciz "Config: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d (%.2f MB)\n"
str_tok_hd:  .asciz "TOKENS:"
str_tok_it:  .asciz " %d"
str_log_hd:  .asciz "\nLOGITS:"
str_log_it:  .asciz " %.6f"
str_perf:    .asciz "\nPERF: %d tokens in %.4f s (%.2f tok/s)\n"

// ----------------------------------------------------------------------------
// Model Config, Weight Pointers, Runtime State
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
// Header (7 int32s = 28 bytes)
cfg_dim:        .word 0
cfg_hidden:     .word 0
cfg_layers:     .word 0
cfg_heads:      .word 0
cfg_kv_heads:   .word 0
cfg_vocab:      .word 0                 // always positive after load
cfg_seq_len:    .word 0
cfg_shared_cls: .word 1
cfg_head_dim:   .word 0
cfg_kv_dim:     .word 0
cfg_kv_mul:     .word 0                 // n_heads / n_kv_heads
cfg_n_prompt:   .word 0
cfg_steps:      .word 0

.p2align 3
// Weight pointers (all point inside loaded model buffer)
p_model_buf:    .quad 0
w_tok_emb:      .quad 0
w_rms_att:      .quad 0
w_wq:           .quad 0
w_wk:           .quad 0
w_wv:           .quad 0
w_wo:           .quad 0
w_rms_ffn:      .quad 0
w_w1:           .quad 0
w_w2:           .quad 0
w_w3:           .quad 0
w_rms_final:    .quad 0
w_wcls:         .quad 0

// Runtime activation & KV cache pointers (heap-allocated)
st_x:           .quad 0                 // [dim]
st_xb:          .quad 0                 // [dim]
st_xb2:         .quad 0                 // [dim]
st_hb:          .quad 0                 // [hidden_dim]
st_hb2:         .quad 0                 // [hidden_dim]
st_q:           .quad 0                 // [dim]
st_k:           .quad 0                 // [kv_dim]
st_v:           .quad 0                 // [kv_dim]
st_att:         .quad 0                 // [n_heads * seq_len]
st_logits:      .quad 0                 // [vocab_size]
st_k_cache:     .quad 0                 // [n_layers * seq_len * kv_dim]
st_v_cache:     .quad 0                 // [n_layers * seq_len * kv_dim]

// Multi-thread job descriptors & pthread handles
mt_jobs:        .space (N_THREADS * JOB_SIZE)
mt_tids:        .space (N_THREADS * 8)

// Prompt & output token arrays
prompt_toks:    .space (MAX_PROMPT * 4)
out_toks:       .space (MAX_PROMPT * 4)

// Timing structs (struct timeval = 16 bytes on macOS arm64: int64 tv_sec, int32 tv_usec, pad)
tv_start:       .space 16
tv_end:         .space 16

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// dot_neon(x0 = a, x1 = b, w2 = n) -> s0
// Handles any n >= 1: 16-wide NEON main loop + 4-wide + scalar tail!
// ----------------------------------------------------------------------------
dot_neon:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0

    cmp  w2, #16
    b.lt 2f
1:
    ldp  q4,  q5,  [x0], #32
    ldp  q16, q17, [x1], #32
    fmla v0.4s, v4.4s, v16.4s
    fmla v1.4s, v5.4s, v17.4s

    ldp  q6,  q7,  [x0], #32
    ldp  q18, q19, [x1], #32
    fmla v2.4s, v6.4s, v18.4s
    fmla v3.4s, v7.4s, v19.4s

    sub  w2, w2, #16
    cmp  w2, #16
    b.ge 1b

2:
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s

    cmp  w2, #4
    b.lt 4f
3:
    ld1  {v4.4s}, [x0], #16
    ld1  {v5.4s}, [x1], #16
    fmla v0.4s, v4.4s, v5.4s
    sub  w2, w2, #4
    cmp  w2, #4
    b.ge 3b

4:
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s

    cbz  w2, 6f
5:
    ldr  s4, [x0], #4
    ldr  s5, [x1], #4
    fmadd s0, s4, s5, s0
    subs w2, w2, #1
    b.ne 5b
6:
    ret

// ----------------------------------------------------------------------------
// rmsnorm_neon(x0 = out, x1 = x, x2 = weight, w3 = n)
// out[i] = weight[i] * (x[i] / sqrt(sum(x^2)/n + 1e-5))
// ----------------------------------------------------------------------------
rmsnorm_neon:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x29, sp

    mov  x19, x0                        // out
    mov  x20, x1                        // x
    mov  x21, x2                        // weight
    mov  w22, w3                        // n

    // ss = dot_neon(x, x, n)
    mov  x0, x20
    mov  x1, x20
    mov  w2, w22
    bl   dot_neon                       // s0 = sum(x^2)

    ucvtf s1, w22
    fdiv  s0, s0, s1                    // mean(x^2)
    adrp  x9, const_eps@PAGE
    ldr   s2, [x9, const_eps@PAGEOFF]
    fadd  s0, s0, s2
    fsqrt s0, s0
    adrp  x9, const_one@PAGE
    ldr   s3, [x9, const_one@PAGEOFF]
    fdiv  s0, s3, s0                    // inv_rms = 1 / sqrt(mean + eps)

    dup  v4.4s, v0.s[0]
    mov  w9, w22
    cmp  w9, #4
    b.lt 2f
1:
    ld1  {v1.4s}, [x20], #16
    ld1  {v2.4s}, [x21], #16
    fmul v1.4s, v1.4s, v4.4s
    fmul v1.4s, v1.4s, v2.4s
    st1  {v1.4s}, [x19], #16
    sub  w9, w9, #4
    cmp  w9, #4
    b.ge 1b
2:
    cbz  w9, 4f
3:
    ldr  s1, [x20], #4
    ldr  s2, [x21], #4
    fmul s1, s1, s0
    fmul s1, s1, s2
    str  s1, [x19], #4
    subs w9, w9, #1
    b.ne 3b
4:
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// matmul_worker(x0 = job_ptr) -> x0 = NULL
// Computes out[r] = dot_neon(W[r], x, n_in) for r in [row_start, row_end)
// ----------------------------------------------------------------------------
matmul_worker:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    mov  x29, sp

    ldr  x19, [x0, #JOB_OUT]
    ldr  x20, [x0, #JOB_X]
    ldr  x21, [x0, #JOB_W]
    ldr  w22, [x0, #JOB_NIN]
    ldr  w23, [x0, #JOB_START]
    ldr  w24, [x0, #JOB_END]

    // row_stride = n_in * 4
    uxtw x9, w22
    lsl  x9, x9, #2                     // stride bytes
    uxtw x10, w23
    mul  x11, x10, x9
    add  x21, x21, x11                  // W + row_start * stride

1:
    cmp  w23, w24
    b.ge 2f
    mov  x0, x21
    mov  x1, x20
    mov  w2, w22
    bl   dot_neon
    str  s0, [x19, w23, uxtw #2]

    uxtw x9, w22
    add  x21, x21, x9, lsl #2
    add  w23, w23, #1
    b    1b

2:
    mov  x0, #0
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// matmul(x0 = out, x1 = x, x2 = W, w3 = n_in, w4 = n_out)
// Auto-dispatches to 8-thread parallel NEON when n_out >= MT_THRESH && n_in >= MT_THRESH
// ----------------------------------------------------------------------------
matmul:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // out
    mov  x20, x1                        // x
    mov  x21, x2                        // W
    mov  w22, w3                        // n_in
    mov  w23, w4                        // n_out

    cmp  w23, #MT_THRESH
    b.lt mm_single
    cmp  w22, #MT_THRESH
    b.lt mm_single

    // --- 8-thread parallel matmul ---
    adrp x24, mt_jobs@PAGE
    add  x24, x24, mt_jobs@PAGEOFF
    adrp x25, mt_tids@PAGE
    add  x25, x25, mt_tids@PAGEOFF

    mov  w26, #0                        // t = 0..7
mm_spawn:
    mul  w9,  w26, w23
    lsr  w9,  w9,  #3                   // start
    add  w10, w26, #1
    mul  w10, w10, w23
    lsr  w10, w10, #3                   // end

    mov  x11, #JOB_SIZE
    mul  x11, x11, x26
    add  x3,  x24, x11                  // job ptr
    str  x19, [x3, #JOB_OUT]
    str  x20, [x3, #JOB_X]
    str  x21, [x3, #JOB_W]
    str  w22, [x3, #JOB_NIN]
    str  w9,  [x3, #JOB_START]
    str  w10, [x3, #JOB_END]

    add  x0,  x25, x26, lsl #3
    mov  x1,  #0
    adrp x2,  matmul_worker@PAGE
    add  x2,  x2,  matmul_worker@PAGEOFF
    bl   _pthread_create

    add  w26, w26, #1
    cmp  w26, #N_THREADS
    b.lt mm_spawn

    mov  w26, #0
mm_join:
    ldr  x0, [x25, x26, lsl #3]
    mov  x1, #0
    bl   _pthread_join
    add  w26, w26, #1
    cmp  w26, #N_THREADS
    b.lt mm_join
    b    mm_done

mm_single:
    mov  w24, #0
mm_s_loop:
    cmp  w24, w23
    b.ge mm_done
    mov  x0, x21
    mov  x1, x20
    mov  w2, w22
    bl   dot_neon
    str  s0, [x19, w24, uxtw #2]
    uxtw x9, w22
    add  x21, x21, x9, lsl #2
    add  w24, w24, #1
    b    mm_s_loop

mm_done:
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// softmax(x0 = buf, w1 = size) — in-place numerically stable softmax
// ----------------------------------------------------------------------------
softmax:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  d8,  d9,  [sp, #32]
    mov  x29, sp

    mov  x19, x0                        // buf
    mov  w20, w1                        // size

    ldr  s8, [x19, #0]                  // max_val
    mov  w9, #1
1:
    cmp  w9, w20
    b.ge 2f
    ldr  s0, [x19, w9, uxtw #2]
    fcmp s0, s8
    b.le 11f
    fmov s8, s0
11:
    add  w9, w9, #1
    b    1b

2:
    fmov s9, wzr                        // sum
    mov  w9, #0
    // use stack slot for loop counter across _expf
    sub  sp, sp, #16
    str  wzr, [sp, #0]
3:
    ldr  w9, [sp, #0]
    cmp  w9, w20
    b.ge 4f
    ldr  s0, [x19, w9, uxtw #2]
    fsub s0, s0, s8
    bl   _expf
    ldr  w9, [sp, #0]
    str  s0, [x19, w9, uxtw #2]
    fadd s9, s9, s0
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    3b

4:
    add  sp, sp, #16
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s9, s1, s9                     // inv_sum
    mov  w9, #0
5:
    cmp  w9, w20
    b.ge 6f
    ldr  s0, [x19, w9, uxtw #2]
    fmul s0, s0, s9
    str  s0, [x19, w9, uxtw #2]
    add  w9, w9, #1
    b    5b
6:
    ldp  d8,  d9,  [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// apply_rope(x0 = q_ptr, x1 = k_ptr, w2 = pos)
// Applies standard Llama RoPE across dim (q) and kv_dim (k)
// ----------------------------------------------------------------------------
apply_rope:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    stp  d10, d11, [sp, #80]
    mov  x29, sp

    mov  x19, x0                        // q
    mov  x20, x1                        // k
    ucvtf s8, w2                        // (float)pos

    adrp x9, cfg_dim@PAGE
    ldr  w21, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_kv_dim@PAGE
    ldr  w22, [x9, cfg_kv_dim@PAGEOFF]  // kv_dim
    adrp x9, cfg_head_dim@PAGE
    ldr  w23, [x9, cfg_head_dim@PAGEOFF]// head_dim

    mov  w24, #0                        // i = 0, 2, 4, ... < dim
rope_loop:
    cmp  w24, w21
    b.ge rope_done

    // head_idx = i % head_dim
    udiv w9, w24, w23
    msub w9, w9, w23, w24               // i % head_dim
    ucvtf s0, w9
    ucvtf s1, w23
    fdiv  s1, s0, s1                    // (i % head_dim) / head_dim
    adrp  x10, const_rope_base@PAGE
    ldr   s0, [x10, const_rope_base@PAGEOFF] // 10000.0
    bl    _powf                         // 10000^(head_idx/head_dim)
    adrp  x10, const_one@PAGE
    ldr   s1, [x10, const_one@PAGEOFF]
    fdiv  s0, s1, s0                    // freq = 1 / pow
    fmul  s9, s8, s0                    // val = pos * freq

    fmov s0, s9
    bl   _cosf
    fmov s10, s0                        // fcr = cos(val)
    fmov s0, s9
    bl   _sinf
    fmov s11, s0                        // fci = sin(val)

    // Rotate q[i], q[i+1]
    uxtw x9, w24
    ldr  s0, [x19, x9, lsl #2]          // v0
    add  x10, x9, #1
    ldr  s1, [x19, x10, lsl #2]         // v1
    fmul s2, s0, s10
    fmsub s2, s1, s11, s2               // v0*fcr - v1*fci
    fmul s3, s0, s11
    fmadd s3, s1, s10, s3               // v0*fci + v1*fcr
    str  s2, [x19, x9, lsl #2]
    str  s3, [x19, x10, lsl #2]

    // Rotate k[i], k[i+1] if i < kv_dim
    cmp  w24, w22
    b.ge rope_next
    ldr  s0, [x20, x9, lsl #2]
    ldr  s1, [x20, x10, lsl #2]
    fmul s2, s0, s10
    fmsub s2, s1, s11, s2
    fmul s3, s0, s11
    fmadd s3, s1, s10, s3
    str  s2, [x20, x9, lsl #2]
    str  s3, [x20, x10, lsl #2]

rope_next:
    add  w24, w24, #2
    b    rope_loop

rope_done:
    ldp  d10, d11, [sp, #80]
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// transformer_forward(w0 = token, w1 = pos) -> x0 = ptr to st_logits
// Full Llama/Qwen forward pass for 1 token at position pos with KV Cache!
// ----------------------------------------------------------------------------
transformer_forward:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  w19, w0                        // token
    mov  w20, w1                        // pos

    adrp x9, cfg_dim@PAGE
    ldr  w21, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_hidden@PAGE
    ldr  w22, [x9, cfg_hidden@PAGEOFF]  // hidden_dim

    // 1. Token embedding lookup: memcpy(st_x, w_tok_emb + token * dim * 4, dim * 4)
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, w_tok_emb@PAGE
    ldr  x1, [x9, w_tok_emb@PAGEOFF]
    uxtw x10, w19
    uxtw x11, w21
    mul  x12, x10, x11
    add  x1, x1, x12, lsl #2
    lsl  x2, x11, #2
    bl   _memcpy

    // 2. Loop over all layers l = 0 .. n_layers - 1
    mov  w23, #0                        // layer l
layer_loop:
    adrp x9, cfg_layers@PAGE
    ldr  w10, [x9, cfg_layers@PAGEOFF]
    cmp  w23, w10
    b.ge final_norm

    // --- 2a. Attention RMSNorm: xb = rmsnorm(x, rms_att[l], dim) ---
    adrp x9, st_xb@PAGE
    ldr  x0, [x9, st_xb@PAGEOFF]
    adrp x9, st_x@PAGE
    ldr  x1, [x9, st_x@PAGEOFF]
    adrp x9, w_rms_att@PAGE
    ldr  x2, [x9, w_rms_att@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    mul  x12, x10, x11
    add  x2, x2, x12, lsl #2
    mov  w3, w21
    bl   rmsnorm_neon

    // --- 2b. QKV Projections (write K, V directly into KV Cache!) ---
    // loff = l * seq_len * kv_dim
    adrp x9, cfg_seq_len@PAGE
    ldr  w10, [x9, cfg_seq_len@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    ldr  w24, [x9, cfg_kv_dim@PAGEOFF]  // kv_dim
    mul  x11, x23, x10                  // l * seq_len
    uxtw x12, w24
    mul  x25, x11, x12                  // loff (in floats)
    uxtw x13, w20                       // pos
    mul  x14, x13, x12                  // pos * kv_dim
    add  x26, x25, x14                  // loff + pos * kv_dim (in floats)

    // q = wq[l] @ xb
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wq@PAGE
    ldr  x2, [x9, w_wq@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    mul  x12, x11, x11                  // dim * dim
    mul  x12, x12, x10                  // l * dim * dim
    add  x2, x2, x12, lsl #2
    mov  w3, w21
    mov  w4, w21
    bl   matmul

    // k_cache[loff + pos*kv_dim] = wk[l] @ xb
    adrp x9, st_k_cache@PAGE
    ldr  x0, [x9, st_k_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wk@PAGE
    ldr  x2, [x9, w_wk@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    uxtw x12, w24
    mul  x13, x11, x12                  // dim * kv_dim
    mul  x13, x13, x10
    add  x2, x2, x13, lsl #2
    mov  w3, w21
    mov  w4, w24
    bl   matmul

    // v_cache[loff + pos*kv_dim] = wv[l] @ xb
    adrp x9, st_v_cache@PAGE
    ldr  x0, [x9, st_v_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wv@PAGE
    ldr  x2, [x9, w_wv@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    uxtw x12, w24
    mul  x13, x11, x12
    mul  x13, x13, x10
    add  x2, x2, x13, lsl #2
    mov  w3, w21
    mov  w4, w24
    bl   matmul

    // --- 2c. RoPE on q and k_cache[pos] ---
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    adrp x9, st_k_cache@PAGE
    ldr  x1, [x9, st_k_cache@PAGEOFF]
    add  x1, x1, x26, lsl #2
    mov  w2, w20
    bl   apply_rope

    // --- 2d. Causal Grouped-Query Multi-Head Attention ---
    // inv_sqrt_hd = 1.0 / sqrt(head_dim)
    adrp x9, cfg_head_dim@PAGE
    ldr  w10, [x9, cfg_head_dim@PAGEOFF]
    ucvtf s0, w10
    fsqrt s0, s0
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s8, s1, s0                     // s8 = 1 / sqrt(head_dim)

    // Save layer loop locals on stack (sp -= 32)
    // [sp+0]=h, [sp+4]=t, [sp+8]=head_dim, [sp+12]=seq_len, [sp+16]=loff(x25)
    sub  sp, sp, #32
    str  wzr, [sp, #0]                  // h = 0
    str  w10, [sp, #8]                  // head_dim
    adrp x9, cfg_seq_len@PAGE
    ldr  w11, [x9, cfg_seq_len@PAGEOFF]
    str  w11, [sp, #12]                 // seq_len
    str  x25, [sp, #16]                 // loff

att_head_loop:
    ldr  w10, [sp, #0]                  // h
    adrp x9, cfg_heads@PAGE
    ldr  w11, [x9, cfg_heads@PAGEOFF]
    cmp  w10, w11
    b.ge att_heads_done

    // Compute attention scores for t = 0 .. pos
    str  wzr, [sp, #4]                  // t = 0
att_score_loop:
    ldr  w11, [sp, #4]                  // t
    cmp  w11, w20
    b.gt att_score_done

    // q_h = st_q + h * head_dim * 4
    ldr  w10, [sp, #0]                  // h
    ldr  w12, [sp, #8]                  // head_dim
    mul  w13, w10, w12
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    add  x0, x0, w13, uxtw #2

    // k_t = st_k_cache + (loff + t * kv_dim + (h / kv_mul) * head_dim) * 4
    adrp x9, cfg_kv_mul@PAGE
    ldr  w14, [x9, cfg_kv_mul@PAGEOFF]
    udiv w15, w10, w14                  // kv_h = h / kv_mul
    mul  w15, w15, w12                  // kv_h * head_dim
    uxtw x16, w11                       // t
    uxtw x17, w24                       // kv_dim
    mul  x16, x16, x17                  // t * kv_dim
    ldr  x14, [sp, #16]                 // loff
    add  x16, x16, x14
    add  x16, x16, w15, uxtw
    adrp x9, st_k_cache@PAGE
    ldr  x1, [x9, st_k_cache@PAGEOFF]
    add  x1, x1, x16, lsl #2

    mov  w2, w12                        // head_dim
    bl   dot_neon                       // s0 = dot(q_h, k_t)
    fmul s0, s0, s8                     // / sqrt(head_dim)

    // att[h * seq_len + t] = score
    ldr  w10, [sp, #0]                  // h
    ldr  w11, [sp, #4]                  // t
    ldr  w13, [sp, #12]                 // seq_len
    mul  w14, w10, w13
    add  w14, w14, w11
    adrp x9, st_att@PAGE
    ldr  x15, [x9, st_att@PAGEOFF]
    str  s0, [x15, w14, uxtw #2]

    add  w11, w11, #1
    str  w11, [sp, #4]
    b    att_score_loop

att_score_done:
    // Softmax over att[h * seq_len .. h * seq_len + pos] (length = pos + 1)
    ldr  w10, [sp, #0]                  // h
    ldr  w13, [sp, #12]                 // seq_len
    mul  w14, w10, w13
    adrp x9, st_att@PAGE
    ldr  x0, [x9, st_att@PAGEOFF]
    add  x0, x0, w14, uxtw #2
    add  w1, w20, #1                    // pos + 1
    bl   softmax

    // Weighted sum of V into xb[h * head_dim ..]
    ldr  w10, [sp, #0]                  // h
    ldr  w12, [sp, #8]                  // head_dim
    mul  w13, w10, w12
    adrp x9, st_xb@PAGE
    ldr  x14, [x9, st_xb@PAGEOFF]
    add  x14, x14, w13, uxtw #2         // xb_h

    // Zero xb_h[0..head_dim-1]
    mov  x0, x14
    mov  w1, w12
1:
    str  wzr, [x0], #4
    subs w1, w1, #1
    b.ne 1b

    // Accumulate over t = 0 .. pos
    adrp x9, cfg_kv_mul@PAGE
    ldr  w15, [x9, cfg_kv_mul@PAGEOFF]
    udiv w15, w10, w15                  // kv_h
    mul  w15, w15, w12                  // kv_h * head_dim
    ldr  w13, [sp, #12]                 // seq_len
    mul  w16, w10, w13                  // h * seq_len
    adrp x9, st_att@PAGE
    ldr  x17, [x9, st_att@PAGEOFF]
    add  x17, x17, w16, uxtw #2         // att_h ptr
    adrp x9, st_v_cache@PAGE
    ldr  x26, [x9, st_v_cache@PAGEOFF]  // v_cache base
    ldr  x25, [sp, #16]                 // loff

    mov  w11, #0                        // t = 0
att_v_loop:
    cmp  w11, w20
    b.gt att_v_done
    ldr  s0, [x17, w11, uxtw #2]        // a = att_h[t]

    uxtw x0, w11
    uxtw x1, w24                        // kv_dim
    mul  x0, x0, x1
    add  x0, x0, x25                    // loff + t * kv_dim
    add  x0, x0, w15, uxtw              // + kv_h * head_dim
    add  x1, x26, x0, lsl #2            // v_t ptr

    // xb_h[i] += a * v_t[i] for i = 0..head_dim-1
    mov  x0, x14
    mov  w2, w12
    dup  v2.4s, v0.s[0]
    cmp  w2, #4
    b.lt 3f
2:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fmla v0.4s, v1.4s, v2.4s
    st1  {v0.4s}, [x0], #16
    sub  w2, w2, #4
    cmp  w2, #4
    b.ge 2b
3:
    cbz  w2, 5f
4:
    ldr  s3, [x0]
    ldr  s4, [x1], #4
    fmadd s3, s4, s0, s3
    str  s3, [x0], #4
    subs w2, w2, #1
    b.ne 4b
5:
    add  w11, w11, #1
    b    att_v_loop

att_v_done:
    ldr  w10, [sp, #0]
    add  w10, w10, #1
    str  w10, [sp, #0]
    b    att_head_loop

att_heads_done:
    add  sp, sp, #32

    // --- 2e. Output projection: xb2 = wo[l] @ xb, then x += xb2 ---
    adrp x9, st_xb2@PAGE
    ldr  x0, [x9, st_xb2@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wo@PAGE
    ldr  x2, [x9, w_wo@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    mul  x12, x11, x11
    mul  x12, x12, x10
    add  x2, x2, x12, lsl #2
    mov  w3, w21
    mov  w4, w21
    bl   matmul

    // Residual add: x += xb2 (NEON)
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, st_xb2@PAGE
    ldr  x1, [x9, st_xb2@PAGEOFF]
    mov  w2, w21
res1_loop:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fadd v0.4s, v0.4s, v1.4s
    st1  {v0.4s}, [x0], #16
    subs w2, w2, #4
    b.gt res1_loop

    // --- 2f. FFN RMSNorm: xb = rmsnorm(x, rms_ffn[l], dim) ---
    adrp x9, st_xb@PAGE
    ldr  x0, [x9, st_xb@PAGEOFF]
    adrp x9, st_x@PAGE
    ldr  x1, [x9, st_x@PAGEOFF]
    adrp x9, w_rms_ffn@PAGE
    ldr  x2, [x9, w_rms_ffn@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    mul  x12, x10, x11
    add  x2, x2, x12, lsl #2
    mov  w3, w21
    bl   rmsnorm_neon

    // --- 2g. SwiGLU FFN: hb = w1[l] @ xb, hb2 = w3[l] @ xb ---
    adrp x9, st_hb@PAGE
    ldr  x0, [x9, st_hb@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w1@PAGE
    ldr  x2, [x9, w_w1@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    uxtw x12, w22
    mul  x13, x11, x12
    mul  x13, x13, x10
    add  x2, x2, x13, lsl #2
    mov  w3, w21
    mov  w4, w22
    bl   matmul

    adrp x9, st_hb2@PAGE
    ldr  x0, [x9, st_hb2@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w3@PAGE
    ldr  x2, [x9, w_w3@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    uxtw x12, w22
    mul  x13, x11, x12
    mul  x13, x13, x10
    add  x2, x2, x13, lsl #2
    mov  w3, w21
    mov  w4, w22
    bl   matmul

    // SiLU(hb) * hb2 -> hb
    adrp x9, st_hb@PAGE
    ldr  x25, [x9, st_hb@PAGEOFF]
    adrp x9, st_hb2@PAGE
    ldr  x26, [x9, st_hb2@PAGEOFF]
    mov  w24, #0
silu_loop:
    cmp  w24, w22
    b.ge silu_done
    ldr  s8, [x25, w24, uxtw #2]        // v = hb[i]
    fneg s0, s8
    bl   _expf                          // exp(-v)
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s0, s1, s0                     // 1 + exp(-v)
    fdiv s0, s8, s0                     // SiLU(v)
    ldr  s2, [x26, w24, uxtw #2]        // hb2[i]
    fmul s0, s0, s2
    str  s0, [x25, w24, uxtw #2]
    add  w24, w24, #1
    b    silu_loop
silu_done:

    // xb = w2[l] @ hb
    adrp x9, st_xb@PAGE
    ldr  x0, [x9, st_xb@PAGEOFF]
    adrp x9, st_hb@PAGE
    ldr  x1, [x9, st_hb@PAGEOFF]
    adrp x9, w_w2@PAGE
    ldr  x2, [x9, w_w2@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    uxtw x12, w22
    mul  x13, x11, x12
    mul  x13, x13, x10
    add  x2, x2, x13, lsl #2
    mov  w3, w22
    mov  w4, w21
    bl   matmul

    // Residual add: x += xb (NEON)
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    mov  w2, w21
res2_loop:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fadd v0.4s, v0.4s, v1.4s
    st1  {v0.4s}, [x0], #16
    subs w2, w2, #4
    b.gt res2_loop

    add  w23, w23, #1
    b    layer_loop

final_norm:
    // 3. Final RMSNorm: x = rmsnorm(x, rms_final, dim)
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    mov  x1, x0
    adrp x9, w_rms_final@PAGE
    ldr  x2, [x9, w_rms_final@PAGEOFF]
    mov  w3, w21
    bl   rmsnorm_neon

    // 4. Classifier LM Head: logits = wcls @ x
    adrp x9, st_logits@PAGE
    ldr  x0, [x9, st_logits@PAGEOFF]
    adrp x9, st_x@PAGE
    ldr  x1, [x9, st_x@PAGEOFF]
    adrp x9, w_wcls@PAGE
    ldr  x2, [x9, w_wcls@PAGEOFF]
    mov  w3, w21
    adrp x9, cfg_vocab@PAGE
    ldr  w4, [x9, cfg_vocab@PAGEOFF]
    bl   matmul

    adrp x9, st_logits@PAGE
    ldr  x0, [x9, st_logits@PAGEOFF]

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// _main(argc = w0, argv = x1)
// ----------------------------------------------------------------------------
_main:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  w19, w0                        // argc
    mov  x20, x1                        // argv

    cmp  w19, #4
    b.ge args_ok
    adrp x0, str_usage@PAGE
    add  x0, x0, str_usage@PAGEOFF
    bl   _printf
    mov  w0, #1
    b    exit_main

args_ok:
    adrp x0, str_banner@PAGE
    add  x0, x0, str_banner@PAGEOFF
    bl   _printf

    // Parse steps = atoi(argv[2])
    ldr  x0, [x20, #16]
    bl   _atoi
    adrp x9, cfg_steps@PAGE
    str  w0, [x9, cfg_steps@PAGEOFF]

    // Parse prompt tokens argv[3 .. argc-1]
    sub  w21, w19, #3
    cmp  w21, #MAX_PROMPT
    b.le 1f
    mov  w21, #MAX_PROMPT
1:
    adrp x9, cfg_n_prompt@PAGE
    str  w21, [x9, cfg_n_prompt@PAGEOFF]

    adrp x22, prompt_toks@PAGE
    add  x22, x22, prompt_toks@PAGEOFF
    mov  w23, #0
2:
    cmp  w23, w21
    b.ge 3f
    add  w9, w23, #3
    ldr  x0, [x20, w9, uxtw #3]
    bl   _atoi
    str  w0, [x22, w23, uxtw #2]
    add  w23, w23, #1
    b    2b
3:
    // Open model file argv[1]
    ldr  x0, [x20, #8]
    adrp x1, str_mode@PAGE
    add  x1, x1, str_mode@PAGEOFF
    bl   _fopen
    cbnz x0, file_opened

    sub  sp, sp, #16
    ldr  x9, [x20, #8]
    str  x9, [sp, #0]
    adrp x0, str_err_f@PAGE
    add  x0, x0, str_err_f@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    mov  w0, #1
    b    exit_main

file_opened:
    mov  x21, x0                        // FILE*

    // Get file size via fseek/ftell
    mov  x0, x21
    mov  x1, #0
    mov  x2, #2                         // SEEK_END
    bl   _fseek
    mov  x0, x21
    bl   _ftell
    mov  x22, x0                        // file_size bytes
    mov  x0, x21
    mov  x1, #0
    mov  x2, #0                         // SEEK_SET
    bl   _fseek

    // Read 28-byte header into cfg_dim..cfg_seq_len
    adrp x0, cfg_dim@PAGE
    add  x0, x0, cfg_dim@PAGEOFF
    mov  x1, #4
    mov  x2, #7
    mov  x3, x21
    bl   _fread

    // Allocate weights buffer (file_size - 28 bytes) and read entire model
    sub  x23, x22, #28                  // weight_bytes
    mov  x0, x23
    bl   _malloc
    adrp x9, p_model_buf@PAGE
    str  x0, [x9, p_model_buf@PAGEOFF]
    mov  x24, x0                        // cursor p

    mov  x1, #1
    mov  x2, x23
    mov  x3, x21
    bl   _fread

    mov  x0, x21
    bl   _fclose

    // Decode derived config fields
    adrp x9, cfg_vocab@PAGE
    add  x9, x9, cfg_vocab@PAGEOFF
    ldr  w10, [x9]
    cmp  w10, #0
    b.ge vocab_shared
    neg  w10, w10
    str  w10, [x9]
    adrp x11, cfg_shared_cls@PAGE
    str  wzr, [x11, cfg_shared_cls@PAGEOFF]
vocab_shared:
    adrp x9, cfg_dim@PAGE
    ldr  w11, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_heads@PAGE
    ldr  w12, [x9, cfg_heads@PAGEOFF]   // n_heads
    adrp x9, cfg_kv_heads@PAGE
    ldr  w13, [x9, cfg_kv_heads@PAGEOFF]// n_kv_heads
    udiv w14, w11, w12                  // head_dim = dim / n_heads
    mul  w15, w14, w13                  // kv_dim = head_dim * n_kv_heads
    udiv w16, w12, w13                  // kv_mul = n_heads / n_kv_heads
    adrp x9, cfg_head_dim@PAGE
    str  w14, [x9, cfg_head_dim@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    str  w15, [x9, cfg_kv_dim@PAGEOFF]
    adrp x9, cfg_kv_mul@PAGE
    str  w16, [x9, cfg_kv_mul@PAGEOFF]

    // Print config banner
    ucvtf d0, x23
    mov  x9, #1048576
    ucvtf d1, x9
    fdiv d0, d0, d1                     // MB

    adrp x9, cfg_dim@PAGE
    add  x9, x9, cfg_dim@PAGEOFF
    sub  sp, sp, #64
    ldr  w10, [x9, #0]
    str  x10, [sp, #0]
    ldr  w10, [x9, #4]
    str  x10, [sp, #8]
    ldr  w10, [x9, #8]
    str  x10, [sp, #16]
    ldr  w10, [x9, #12]
    str  x10, [sp, #24]
    ldr  w10, [x9, #16]
    str  x10, [sp, #32]
    ldr  w10, [x9, #20]
    str  x10, [sp, #40]
    ldr  w10, [x9, #24]
    str  x10, [sp, #48]
    str  d0,  [sp, #56]
    adrp x0, str_cfg@PAGE
    add  x0, x0, str_cfg@PAGEOFF
    bl   _printf
    add  sp, sp, #64

    // Map weight pointers inside p_model_buf (x24 = cursor)
    adrp x9, cfg_dim@PAGE
    ldr  w10, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_hidden@PAGE
    ldr  w11, [x9, cfg_hidden@PAGEOFF]  // hidden
    adrp x9, cfg_layers@PAGE
    ldr  w12, [x9, cfg_layers@PAGEOFF]  // layers
    adrp x9, cfg_vocab@PAGE
    ldr  w13, [x9, cfg_vocab@PAGEOFF]   // vocab
    adrp x9, cfg_kv_dim@PAGE
    ldr  w14, [x9, cfg_kv_dim@PAGEOFF]  // kv_dim

    // token_embedding: vocab * dim
    adrp x9, w_tok_emb@PAGE
    str  x24, [x9, w_tok_emb@PAGEOFF]
    mul  x15, x13, x10
    add  x24, x24, x15, lsl #2

    // rms_att: layers * dim
    adrp x9, w_rms_att@PAGE
    str  x24, [x9, w_rms_att@PAGEOFF]
    mul  x15, x12, x10
    add  x24, x24, x15, lsl #2

    // wq: layers * dim * dim
    adrp x9, w_wq@PAGE
    str  x24, [x9, w_wq@PAGEOFF]
    mul  x15, x10, x10
    mul  x15, x15, x12
    add  x24, x24, x15, lsl #2

    // wk: layers * kv_dim * dim
    adrp x9, w_wk@PAGE
    str  x24, [x9, w_wk@PAGEOFF]
    mul  x15, x14, x10
    mul  x15, x15, x12
    add  x24, x24, x15, lsl #2

    // wv: layers * kv_dim * dim
    adrp x9, w_wv@PAGE
    str  x24, [x9, w_wv@PAGEOFF]
    add  x24, x24, x15, lsl #2

    // wo: layers * dim * dim
    adrp x9, w_wo@PAGE
    str  x24, [x9, w_wo@PAGEOFF]
    mul  x15, x10, x10
    mul  x15, x15, x12
    add  x24, x24, x15, lsl #2

    // rms_ffn: layers * dim
    adrp x9, w_rms_ffn@PAGE
    str  x24, [x9, w_rms_ffn@PAGEOFF]
    mul  x15, x12, x10
    add  x24, x24, x15, lsl #2

    // w1: layers * hidden * dim
    adrp x9, w_w1@PAGE
    str  x24, [x9, w_w1@PAGEOFF]
    mul  x15, x11, x10
    mul  x15, x15, x12
    add  x24, x24, x15, lsl #2

    // w2: layers * dim * hidden
    adrp x9, w_w2@PAGE
    str  x24, [x9, w_w2@PAGEOFF]
    add  x24, x24, x15, lsl #2

    // w3: layers * hidden * dim
    adrp x9, w_w3@PAGE
    str  x24, [x9, w_w3@PAGEOFF]
    add  x24, x24, x15, lsl #2

    // rms_final: dim
    adrp x9, w_rms_final@PAGE
    str  x24, [x9, w_rms_final@PAGEOFF]
    add  x24, x24, x10, lsl #2

    // wcls: either shared (w_tok_emb) or right here at x24
    adrp x9, cfg_shared_cls@PAGE
    ldr  w15, [x9, cfg_shared_cls@PAGEOFF]
    cbz  w15, cls_unshared
    adrp x9, w_tok_emb@PAGE
    ldr  x24, [x9, w_tok_emb@PAGEOFF]
cls_unshared:
    adrp x9, w_wcls@PAGE
    str  x24, [x9, w_wcls@PAGEOFF]

    // Allocate runtime activation & KV cache buffers
    adrp x9, cfg_dim@PAGE
    ldr  w21, [x9, cfg_dim@PAGEOFF]
    adrp x9, cfg_hidden@PAGE
    ldr  w22, [x9, cfg_hidden@PAGEOFF]

    uxtw x0, w21
    mov  x1, #4
    bl   _calloc
    adrp x9, st_x@PAGE
    str  x0, [x9, st_x@PAGEOFF]

    uxtw x0, w21
    mov  x1, #4
    bl   _calloc
    adrp x9, st_xb@PAGE
    str  x0, [x9, st_xb@PAGEOFF]

    uxtw x0, w21
    mov  x1, #4
    bl   _calloc
    adrp x9, st_xb2@PAGE
    str  x0, [x9, st_xb2@PAGEOFF]

    uxtw x0, w22
    mov  x1, #4
    bl   _calloc
    adrp x9, st_hb@PAGE
    str  x0, [x9, st_hb@PAGEOFF]

    uxtw x0, w22
    mov  x1, #4
    bl   _calloc
    adrp x9, st_hb2@PAGE
    str  x0, [x9, st_hb2@PAGEOFF]

    uxtw x0, w21
    mov  x1, #4
    bl   _calloc
    adrp x9, st_q@PAGE
    str  x0, [x9, st_q@PAGEOFF]

    adrp x9, cfg_heads@PAGE
    ldr  w10, [x9, cfg_heads@PAGEOFF]
    adrp x9, cfg_seq_len@PAGE
    ldr  w11, [x9, cfg_seq_len@PAGEOFF]
    mul  x0, x10, x11
    mov  x1, #4
    bl   _calloc
    adrp x9, st_att@PAGE
    str  x0, [x9, st_att@PAGEOFF]

    adrp x9, cfg_vocab@PAGE
    ldr  w0, [x9, cfg_vocab@PAGEOFF]
    mov  x1, #4
    bl   _calloc
    adrp x9, st_logits@PAGE
    str  x0, [x9, st_logits@PAGEOFF]

    adrp x9, cfg_layers@PAGE
    ldr  w10, [x9, cfg_layers@PAGEOFF]
    adrp x9, cfg_seq_len@PAGE
    ldr  w11, [x9, cfg_seq_len@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    ldr  w12, [x9, cfg_kv_dim@PAGEOFF]
    mul  x0, x10, x11
    mul  x23, x0, x12                   // kv_cache floats

    mov  x0, x23
    mov  x1, #4
    bl   _calloc
    adrp x9, st_k_cache@PAGE
    str  x0, [x9, st_k_cache@PAGEOFF]

    mov  x0, x23
    mov  x1, #4
    bl   _calloc
    adrp x9, st_v_cache@PAGE
    str  x0, [x9, st_v_cache@PAGEOFF]

    // Start wall-clock timer
    adrp x0, tv_start@PAGE
    add  x0, x0, tv_start@PAGEOFF
    mov  x1, #0
    bl   _gettimeofday

    // Autoregressive generation loop: pos = 0 .. steps-1
    adrp x9, cfg_steps@PAGE
    ldr  w21, [x9, cfg_steps@PAGEOFF]   // steps
    adrp x9, cfg_n_prompt@PAGE
    ldr  w22, [x9, cfg_n_prompt@PAGEOFF]// n_prompt
    adrp x23, prompt_toks@PAGE
    add  x23, x23, prompt_toks@PAGEOFF
    adrp x24, out_toks@PAGE
    add  x24, x24, out_toks@PAGEOFF

    ldr  w25, [x23, #0]                 // token = prompt_toks[0]
    mov  w26, #0                        // pos = 0
gen_loop:
    cmp  w26, w21
    b.ge gen_done

    str  w25, [x24, w26, uxtw #2]       // record token

    mov  w0, w25
    mov  w1, w26
    bl   transformer_forward            // x0 = st_logits

    // Next token: if (pos + 1 < n_prompt) prompt_toks[pos + 1], else argmax(logits)
    add  w9, w26, #1
    cmp  w9, w22
    b.ge do_argmax
    ldr  w25, [x23, w9, uxtw #2]
    b    gen_next

do_argmax:
    adrp x9, cfg_vocab@PAGE
    ldr  w10, [x9, cfg_vocab@PAGEOFF]
    ldr  s0, [x0, #0]                   // best_val
    mov  w25, #0                        // best_idx
    mov  w11, #1
am_loop:
    cmp  w11, w10
    b.ge gen_next
    ldr  s1, [x0, w11, uxtw #2]
    fcmp s1, s0
    b.le 1f
    fmov s0, s1
    mov  w25, w11
1:
    add  w11, w11, #1
    b    am_loop

gen_next:
    add  w26, w26, #1
    b    gen_loop

gen_done:
    // Stop timer
    adrp x0, tv_end@PAGE
    add  x0, x0, tv_end@PAGEOFF
    mov  x1, #0
    bl   _gettimeofday

    // Print generated tokens
    adrp x0, str_tok_hd@PAGE
    add  x0, x0, str_tok_hd@PAGEOFF
    bl   _printf

    mov  w26, #0
pt_loop:
    cmp  w26, w21
    b.ge pt_done
    sub  sp, sp, #16
    ldr  w9, [x24, w26, uxtw #2]
    sxtw x9, w9
    str  x9, [sp, #0]
    adrp x0, str_tok_it@PAGE
    add  x0, x0, str_tok_it@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    add  w26, w26, #1
    b    pt_loop
pt_done:

    // Print first 8 logits of final step (for SPES-TS numerical verification!)
    adrp x0, str_log_hd@PAGE
    add  x0, x0, str_log_hd@PAGEOFF
    bl   _printf

    adrp x9, st_logits@PAGE
    ldr  x24, [x9, st_logits@PAGEOFF]
    adrp x9, cfg_vocab@PAGE
    ldr  w22, [x9, cfg_vocab@PAGEOFF]
    cmp  w22, #8
    b.le 1f
    mov  w22, #8
1:
    mov  w26, #0
pl_loop:
    cmp  w26, w22
    b.ge pl_done
    sub  sp, sp, #16
    ldr  s0, [x24, w26, uxtw #2]
    fcvt d0, s0
    str  d0, [sp, #0]
    adrp x0, str_log_it@PAGE
    add  x0, x0, str_log_it@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    add  w26, w26, #1
    b    pl_loop
pl_done:

    // Compute elapsed seconds & tok/s
    adrp x9,  tv_start@PAGE
    add  x9,  x9, tv_start@PAGEOFF
    adrp x10, tv_end@PAGE
    add  x10, x10, tv_end@PAGEOFF
    ldr  x11, [x9,  #0]                 // start sec
    ldr  w12, [x9,  #8]                 // start usec
    ldr  x13, [x10, #0]                 // end sec
    ldr  w14, [x10, #8]                 // end usec

    sub  x13, x13, x11
    sxtw x12, w12
    sxtw x14, w14
    sub  x14, x14, x12                  // du_sec
    scvtf d0, x13
    scvtf d1, x14
    adrp x9, const_1e6@PAGE
    ldr  d2, [x9, const_1e6@PAGEOFF]
    fdiv d1, d1, d2
    fadd d0, d0, d1                     // elapsed_s

    ucvtf d3, w21
    fdiv  d3, d3, d0                    // tok/s

    sub  sp, sp, #32
    uxtw x9, w21
    str  x9, [sp, #0]
    str  d0, [sp, #8]
    str  d3, [sp, #16]
    adrp x0, str_perf@PAGE
    add  x0, x0, str_perf@PAGEOFF
    bl   _printf
    add  sp, sp, #32

    mov  w0, #0
exit_main:
    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret
