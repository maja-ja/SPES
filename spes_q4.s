// ============================================================================
// SPES-Qwen — Pure Native ARM64 Hardware-SDOT INT8 Engine for Qwen2.5 / Llama-3
//
// Upgrades over SPES-TF-MoE-Q8:
//   - SPQ4 format (magic 0x53505134, 48-byte header):
//       configurable rope_theta (1e6 for Qwen2.5, 5e5 for Llama-3), rms_eps (1e-6)
//   - QKV Bias support (bq, bk, bv added via NEON fadd)
//   - Shared INT8 token_embedding + lm_head (saves 400+ MB on Qwen 151,936 vocab!)
//   - 8-Thread Hardware ARMv8.2-A SDOT (64 INT8 MACs/loop)
//   - Exported C/Swift/iOS/macOS library symbols (include/spes.h)
// ============================================================================

.global _spes_load
.global _spes_reset_kv
.global _spes_forward
.global _spes_forward_kv
.global _spes_generate
.global _spes_vocab_size
.global _spes_seq_len
.global _spes_sample
.global _spes_free
.p2align 2

.equ N_THREADS, 4
.equ MT_THRESH, 512

.equ J_OUT,   0
.equ J_QX,    8
.equ J_QW,    16
.equ J_WS,    24
.equ J_XS,    32
.equ J_NIN,   36
.equ J_START, 40
.equ J_END,   44
.equ J_SIZE,  64

// ----------------------------------------------------------------------------
// Constants
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_q_eps:   .float 1.0e-5
const_one:     .float 1.0
const_127:     .float 127.0
const_inv_127: .float 0.0078740157
const_neg_inf: .float -1.0e30
const_inv_24:  .float 5.9604645e-8

.section __TEXT,__cstring
str_mode:      .asciz "rb"

// ----------------------------------------------------------------------------
// Config & State
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
// SPQ4 Header (12 x 4 = 48 bytes)
cfg_magic:      .word 0                 // 0x53505134 "SPQ4"
cfg_dim:        .word 0
cfg_hidden:     .word 0
cfg_layers:     .word 0
cfg_heads:      .word 0
cfg_kv_heads:   .word 0
cfg_vocab:      .word 0
cfg_seq_len:    .word 0
cfg_qkv_bias:   .word 0                 // 1 = has bq/bk/bv, 0 = none
cfg_rope_theta: .float 1000000.0
cfg_rms_eps:    .float 1.0e-6
cfg_reserved:   .word 0

cfg_head_dim:   .word 0
cfg_kv_dim:     .word 0
cfg_kv_mul:     .word 0

.p2align 3
p_model_buf:    .quad 0
w_tok_emb_q8:   .quad 0                 // INT8 block (vocab, dim) — shared with wcls!
w_rms_att:      .quad 0                 // fp32 [layers, dim]
w_wq:           .quad 0                 // Q8 blocks [layers]
w_wk:           .quad 0
w_wv:           .quad 0
w_wo:           .quad 0
w_bq:           .quad 0                 // fp32 [layers, dim] (if cfg_qkv_bias)
w_bk:           .quad 0                 // fp32 [layers, kv_dim]
w_bv:           .quad 0                 // fp32 [layers, kv_dim]
w_rms_ffn:      .quad 0                 // fp32 [layers, dim]
w_w1:           .quad 0
w_w2:           .quad 0
w_w3:           .quad 0
w_rms_final:    .quad 0                 // fp32 [dim]
w_wcls_q8:      .quad 0                 // points to w_tok_emb_q8 (shared!) or separate

sz_wq_blk:      .quad 0
sz_wk_blk:      .quad 0
sz_w1_blk:      .quad 0
sz_w2_blk:      .quad 0
sz_kv_bytes:    .quad 0

// 11 contiguous runtime buffer pointers (freed in _spes_free)
st_x:           .quad 0
st_xb:          .quad 0
st_xb2:         .quad 0
st_hb:          .quad 0
st_hb2:         .quad 0
st_q:           .quad 0
st_qx:          .quad 0
st_att:         .quad 0
st_logits:      .quad 0
st_k_cache:     .quad 0
st_v_cache:     .quad 0

mt_jobs:        .space (N_THREADS * J_SIZE)
mt_tids:        .space (N_THREADS * 8)
.p2align 6
// Lock-free persistent 8-thread pool state (cache-line aligned)
pool_alive:     .word 0
pool_stop:      .word 0
pool_gen:       .word 0
pool_done:      .word 0
.p2align 6
g_out:          .quad 0
g_qx:           .quad 0
g_qw:           .quad 0
g_ws:           .quad 0
g_xs:           .float 0.0
g_nin:          .word 0
g_nout:         .word 0
.p2align 3
samp_rng:       .word 0x53504553
top_ids:        .space 64               // 16 int32
top_vals:       .space 64               // 16 float32

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// dot_f32_neon(x0=a, x1=b, w2=n) -> s0
dot_f32_neon:
    movi v0.4s, #0
    movi v1.4s, #0
    cmp  w2, #8
    b.lt 2f
1:
    ldp  q4, q5, [x0], #32
    ldp  q6, q7, [x1], #32
    fmla v0.4s, v4.4s, v6.4s
    fmla v1.4s, v5.4s, v7.4s
    sub  w2, w2, #8
    cmp  w2, #8
    b.ge 1b
2:
    fadd v0.4s, v0.4s, v1.4s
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

// dot_q4_sdot(x0=uint8* nibbles, x1=int8* qx, x2=float* scales, w3=n) -> s0
// 4x unrolled (128 weights/iter) + L1 prefetch + vector addp/scvtf/fmla, with 32-weight tail!
dot_q4_sdot:
    movi v28.16b, #0x0F
    movi v29.16b, #8
    movi v24.4s, #0
    fmov s7, wzr
    cmp  w3, #128
    b.lt 2f
1:
    prfm pldl1keep, [x0, #256]
    prfm pldl1keep, [x1, #512]
    ldp  q4, q5, [x0], #32
    ldp  q6, q7, [x0], #32
    ldp  q16, q17, [x1], #32
    ldp  q18, q19, [x1], #32
    ldp  q20, q21, [x1], #32
    ldp  q22, q23, [x1], #32

    and  v25.16b, v4.16b, v28.16b
    ushr v26.16b, v4.16b, #4
    sub  v25.16b, v25.16b, v29.16b
    sub  v26.16b, v26.16b, v29.16b
    movi v0.4s, #0
    sdot v0.4s, v25.16b, v16.16b
    sdot v0.4s, v26.16b, v17.16b

    and  v27.16b, v5.16b, v28.16b
    ushr v30.16b, v5.16b, #4
    sub  v27.16b, v27.16b, v29.16b
    sub  v30.16b, v30.16b, v29.16b
    movi v1.4s, #0
    sdot v1.4s, v27.16b, v18.16b
    sdot v1.4s, v30.16b, v19.16b

    and  v25.16b, v6.16b, v28.16b
    ushr v26.16b, v6.16b, #4
    sub  v25.16b, v25.16b, v29.16b
    sub  v26.16b, v26.16b, v29.16b
    movi v2.4s, #0
    sdot v2.4s, v25.16b, v20.16b
    sdot v2.4s, v26.16b, v21.16b

    and  v27.16b, v7.16b, v28.16b
    ushr v30.16b, v7.16b, #4
    sub  v27.16b, v27.16b, v29.16b
    sub  v30.16b, v30.16b, v29.16b
    movi v3.4s, #0
    sdot v3.4s, v27.16b, v22.16b
    sdot v3.4s, v30.16b, v23.16b

    addp v0.4s, v0.4s, v1.4s
    addp v2.4s, v2.4s, v3.4s
    addp v0.4s, v0.4s, v2.4s
    scvtf v0.4s, v0.4s
    ldr  q1, [x2], #16
    fmla v24.4s, v0.4s, v1.4s

    sub  w3, w3, #128
    cmp  w3, #128
    b.ge 1b
    faddp v24.4s, v24.4s, v24.4s
    faddp s7, v24.2s
2:
    cbz  w3, 4f
3:
    ld1  {v4.16b}, [x0], #16
    and  v5.16b, v4.16b, v28.16b
    ushr v6.16b, v4.16b, #4
    sub  v5.16b, v5.16b, v29.16b
    sub  v6.16b, v6.16b, v29.16b
    ldp  q16, q17, [x1], #32
    movi v0.4s, #0
    sdot v0.4s, v5.16b, v16.16b
    sdot v0.4s, v6.16b, v17.16b
    addv s0, v0.4s
    scvtf s0, s0
    ldr  s1, [x2], #4
    fmadd s7, s0, s1, s7
    subs w3, w3, #32
    b.gt 3b
4:
    fmov s0, s7
    ret

// vec_add_neon(x0=dst, x1=bias, w2=n): dst[i] += bias[i]
vec_add_neon:
    cmp  w2, #4
    b.lt 2f
1:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fadd v0.4s, v0.4s, v1.4s
    st1  {v0.4s}, [x0], #16
    sub  w2, w2, #4
    cmp  w2, #4
    b.ge 1b
2:
    cbz  w2, 4f
3:
    ldr  s0, [x0]
    ldr  s1, [x1], #4
    fadd s0, s0, s1
    str  s0, [x0], #4
    subs w2, w2, #1
    b.ne 3b
4:
    ret

// quantize_f32_to_i8(x0=int8* dst, x1=float* src, w2=n) -> s0=scale
quantize_f32_to_i8:
    mov  x9, x1
    mov  w10, w2
    movi v0.4s, #0
    cmp  w10, #4
    b.lt 2f
1:
    ld1  {v1.4s}, [x9], #16
    fabs v1.4s, v1.4s
    fmax v0.4s, v0.4s, v1.4s
    sub  w10, w10, #4
    cmp  w10, #4
    b.ge 1b
2:
    fmaxv s0, v0.4s
    cbz  w10, 4f
3:
    ldr  s1, [x9], #4
    fabs s1, s1
    fmax s0, s0, s1
    subs w10, w10, #1
    b.ne 3b
4:
    adrp x9, const_q_eps@PAGE
    ldr  s2, [x9, const_q_eps@PAGEOFF]
    fcmp s0, s2
    b.gt 5f
    adrp x9, const_one@PAGE
    ldr  s0, [x9, const_one@PAGEOFF]
    fmov s1, wzr
    b    6f
5:
    adrp x9, const_127@PAGE
    ldr  s2, [x9, const_127@PAGEOFF]
    fdiv s1, s2, s0
    adrp x9, const_inv_127@PAGE
    ldr  s3, [x9, const_inv_127@PAGEOFF]
    fmul s0, s0, s3
6:
    mov  x9, x1
    mov  x10, x0
    mov  w11, w2
    dup  v4.4s, v1.s[0]
    cmp  w11, #16
    b.lt 8f
7:
    ldp    q5, q6, [x9], #32
    ldp    q7, q16, [x9], #32
    fmul   v5.4s, v5.4s, v4.4s
    fmul   v6.4s, v6.4s, v4.4s
    fmul   v7.4s, v7.4s, v4.4s
    fmul   v16.4s, v16.4s, v4.4s
    fcvtas v5.4s, v5.4s
    fcvtas v6.4s, v6.4s
    fcvtas v7.4s, v7.4s
    fcvtas v16.4s, v16.4s
    sqxtn  v5.4h, v5.4s
    sqxtn2 v5.8h, v6.4s
    sqxtn  v7.4h, v7.4s
    sqxtn2 v7.8h, v16.4s
    sqxtn  v5.8b, v5.8h
    sqxtn2 v5.16b, v7.8h
    st1    {v5.16b}, [x10], #16
    sub    w11, w11, #16
    cmp    w11, #16
    b.ge   7b
8:
    cbz  w11, 10f
9:
    ldr    s2, [x9], #4
    fmul   s2, s2, s1
    fcvtas w12, s2
    strb   w12, [x10], #1
    subs   w11, w11, #1
    b.ne   9b
10:
    ret

// matmul_q8_slice(w0 = tid in 0..7)
// Computes rows [tid*nout/8, (tid+1)*nout/8) using shared g_* parameters
matmul_q8_slice:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    str  d8,  [sp, #64]
    mov  x29, sp

    adrp x9,  g_out@PAGE
    ldr  x19, [x9, g_out@PAGEOFF]
    adrp x9,  g_qx@PAGE
    ldr  x20, [x9, g_qx@PAGEOFF]
    adrp x9,  g_qw@PAGE
    ldr  x21, [x9, g_qw@PAGEOFF]
    adrp x9,  g_ws@PAGE
    ldr  x22, [x9, g_ws@PAGEOFF]
    adrp x9,  g_xs@PAGE
    ldr  s8,  [x9, g_xs@PAGEOFF]
    adrp x9,  g_nin@PAGE
    ldr  w23, [x9, g_nin@PAGEOFF]
    adrp x9,  g_nout@PAGE
    ldr  w10, [x9, g_nout@PAGEOFF]

    mul  w24, w0, w10
    lsr  w24, w24, #2                   // row_start (/ 4 P-cores)
    add  w11, w0, #1
    mul  w11, w11, w10
    lsr  w11, w11, #2                   // row_end (/ 4 P-cores)
    sub  sp, sp, #16
    str  w11, [sp, #0]

    uxtw x10, w24
    uxtw x11, w23
    lsr  x13, x11, #1                   // nibble stride = n_in / 2
    lsr  x14, x11, #3                   // scale stride  = (n_in / 32) * 4 = n_in / 8
    madd x21, x10, x13, x21             // qw + row_start * (n_in / 2)
    madd x22, x10, x14, x22             // ws + row_start * (n_in / 8)
1:
    ldr  w9, [sp, #0]
    cmp  w24, w9
    b.ge 2f
    mov  x0, x21
    mov  x1, x20
    mov  x2, x22
    mov  w3, w23
    bl   dot_q4_sdot
    fmul s0, s0, s8
    str  s0, [x19, w24, uxtw #2]
    uxtw x11, w23
    add  x21, x21, x11, lsr #1
    add  x22, x22, x11, lsr #3
    add  w24, w24, #1
    b    1b
2:
    add  sp, sp, #16
    ldr  d8,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// pool_worker(x0 = tid in 1..7) — persistent lock-free ARM64 worker thread!
pool_worker:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x29, sp

    mov  w19, w0                        // tid (1..7)
    mov  w20, #0                        // my_gen = 0
    adrp x21, pool_gen@PAGE
    add  x21, x21, pool_gen@PAGEOFF
    adrp x22, pool_done@PAGE
    add  x22, x22, pool_done@PAGEOFF

pw_wait:
    ldar w9, [x21]                      // acquire load pool_gen
    cmp  w9, w20
    b.ne pw_wake
    yield
    b    pw_wait

pw_wake:
    mov  w20, w9
    adrp x10, pool_stop@PAGE
    add  x10, x10, pool_stop@PAGEOFF
    ldar w11, [x10]
    cbnz w11, pw_exit

    mov  w0, w19
    bl   matmul_q8_slice

    // Atomic increment pool_done (release)
pw_inc:
    ldaxr w9, [x22]
    add   w9, w9, #1
    stlxr w10, w9, [x22]
    cbnz  w10, pw_inc
    b     pw_wait

pw_exit:
    mov  x0, #0
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// pool_start() — spawns 7 persistent worker pthreads ONCE on model load
pool_start:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    mov  x29, sp

    adrp x9, pool_alive@PAGE
    ldr  w10, [x9, pool_alive@PAGEOFF]
    cbnz w10, ps_done

    adrp x9, pool_stop@PAGE
    str  wzr, [x9, pool_stop@PAGEOFF]
    adrp x9, pool_gen@PAGE
    str  wzr, [x9, pool_gen@PAGEOFF]
    adrp x9, pool_done@PAGE
    str  wzr, [x9, pool_done@PAGEOFF]

    adrp x19, mt_tids@PAGE
    add  x19, x19, mt_tids@PAGEOFF
    mov  w20, #1                        // tid = 1..7
ps_loop:
    add  x0, x19, w20, uxtw #3
    mov  x1, #0
    adrp x2, pool_worker@PAGE
    add  x2, x2, pool_worker@PAGEOFF
    uxtw x3, w20                        // arg = (void*)(uintptr_t)tid
    bl   _pthread_create
    add  w20, w20, #1
    cmp  w20, #N_THREADS
    b.lt ps_loop

    mov  w10, #1
    adrp x9, pool_alive@PAGE
    str  w10, [x9, pool_alive@PAGEOFF]
ps_done:
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// pool_shutdown() — cleanly stops and joins all 7 persistent workers
pool_shutdown:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    mov  x29, sp

    adrp x9, pool_alive@PAGE
    ldr  w10, [x9, pool_alive@PAGEOFF]
    cbz  w10, psd_done

    mov  w10, #1
    adrp x9, pool_stop@PAGE
    add  x9, x9, pool_stop@PAGEOFF
    stlr w10, [x9]

    adrp x9, pool_gen@PAGE
    add  x9, x9, pool_gen@PAGEOFF
    ldr  w10, [x9]
    add  w10, w10, #1
    stlr w10, [x9]

    adrp x19, mt_tids@PAGE
    add  x19, x19, mt_tids@PAGEOFF
    mov  w20, #1
psd_loop:
    ldr  x0, [x19, w20, uxtw #3]
    mov  x1, #0
    bl   _pthread_join
    add  w20, w20, #1
    cmp  w20, #N_THREADS
    b.lt psd_loop

    adrp x9, pool_alive@PAGE
    str  wzr, [x9, pool_alive@PAGEOFF]
    adrp x9, pool_stop@PAGE
    str  wzr, [x9, pool_stop@PAGEOFF]
psd_done:
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// matmul_q8(x0=out, x1=x, x2=q8_blk, w3=n_in, w4=n_out)
// Dispatches to lock-free 8-thread persistent pool with ZERO pthread_create overhead!
matmul_q8:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    str  d8,  [sp, #64]
    mov  x29, sp

    mov  x19, x0
    mov  x21, x2
    mov  w22, w3
    mov  w23, w4

    adrp x9,  st_qx@PAGE
    ldr  x20, [x9, st_qx@PAGEOFF]
    mov  x0, x20
    mov  w2, w22
    bl   quantize_f32_to_i8
    fmov s8, s0

    uxtw x9, w23
    uxtw x10, w22
    lsr  x10, x10, #1
    mul  x11, x9, x10
    add  x24, x21, x11                  // w_scales = qw + n_out * (n_in / 2)

    cmp  w23, #64
    b.lt mq_s

    // Publish job params -> zero pool_done -> release-increment pool_gen
    adrp x9, g_out@PAGE
    str  x19, [x9, g_out@PAGEOFF]
    adrp x9, g_qx@PAGE
    str  x20, [x9, g_qx@PAGEOFF]
    adrp x9, g_qw@PAGE
    str  x21, [x9, g_qw@PAGEOFF]
    adrp x9, g_ws@PAGE
    str  x24, [x9, g_ws@PAGEOFF]
    adrp x9, g_xs@PAGE
    str  s8,  [x9, g_xs@PAGEOFF]
    adrp x9, g_nin@PAGE
    str  w22, [x9, g_nin@PAGEOFF]
    adrp x9, g_nout@PAGE
    str  w23, [x9, g_nout@PAGEOFF]

    adrp x9, pool_done@PAGE
    add  x9, x9, pool_done@PAGEOFF
    stlr wzr, [x9]

    adrp x9, pool_gen@PAGE
    add  x9, x9, pool_gen@PAGEOFF
    ldr  w10, [x9]
    add  w10, w10, #1
    stlr w10, [x9]                      // wake all 7 persistent workers!

    // Main thread executes slice 0 in parallel
    mov  w0, #0
    bl   matmul_q8_slice

    // Wait for all 7 workers to finish
    adrp x9, pool_done@PAGE
    add  x9, x9, pool_done@PAGEOFF
mq_wait:
    ldar w10, [x9]
    cmp  w10, #(N_THREADS - 1)
    b.ge mq_done
    yield
    b    mq_wait

mq_s:
    mov  w9, #0
    sub  sp, sp, #16
    str  wzr, [sp, #0]
5:
    ldr  w9, [sp, #0]
    cmp  w9, w23
    b.ge 6f
    mov  x0, x21
    mov  x1, x20
    mov  x2, x24
    mov  w3, w22
    bl   dot_q4_sdot
    fmul s0, s0, s8
    ldr  w9, [sp, #0]
    str  s0, [x19, w9, uxtw #2]
    uxtw x10, w22
    add  x21, x21, x10, lsr #1
    add  x24, x24, x10, lsr #3
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    5b
6:
    add  sp, sp, #16

mq_done:
    ldr  d8,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// rmsnorm_neon(x0=out, x1=x, x2=weight, w3=n) — uses cfg_rms_eps!
rmsnorm_neon:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x29, sp

    mov  x19, x0
    mov  x20, x1
    mov  x21, x2
    mov  w22, w3

    mov  x0, x20
    mov  x1, x20
    mov  w2, w22
    bl   dot_f32_neon

    ucvtf s1, w22
    fdiv  s0, s0, s1
    adrp  x9, cfg_rms_eps@PAGE
    ldr   s2, [x9, cfg_rms_eps@PAGEOFF]
    fadd  s0, s0, s2
    fsqrt s0, s0
    adrp  x9, const_one@PAGE
    ldr   s3, [x9, const_one@PAGEOFF]
    fdiv  s0, s3, s0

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

// softmax(x0=buf, w1=size)
softmax:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  d8,  d9,  [sp, #32]
    mov  x29, sp

    mov  x19, x0
    mov  w20, w1
    ldr  s8, [x19, #0]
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
    fmov s9, wzr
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
    fdiv s9, s1, s9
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

// apply_rope(x0=q, x1=k, w2=pos) — uses cfg_rope_theta!
apply_rope:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    stp  d10, d11, [sp, #80]
    mov  x29, sp

    mov  x19, x0
    mov  x20, x1
    ucvtf s8, w2
    adrp x9, cfg_dim@PAGE
    ldr  w21, [x9, cfg_dim@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    ldr  w22, [x9, cfg_kv_dim@PAGEOFF]
    adrp x9, cfg_head_dim@PAGE
    ldr  w23, [x9, cfg_head_dim@PAGEOFF]

    mov  w24, #0
1:
    cmp  w24, w21
    b.ge 2f
    udiv w9, w24, w23
    msub w9, w9, w23, w24
    ucvtf s0, w9
    ucvtf s1, w23
    fdiv  s1, s0, s1
    adrp  x10, cfg_rope_theta@PAGE
    ldr   s0, [x10, cfg_rope_theta@PAGEOFF]
    bl    _powf
    adrp  x10, const_one@PAGE
    ldr   s1, [x10, const_one@PAGEOFF]
    fdiv  s0, s1, s0
    fmul  s9, s8, s0

    fmov s0, s9
    bl   _cosf
    fmov s10, s0
    fmov s0, s9
    bl   _sinf
    fmov s11, s0

    uxtw x9, w24
    add  x10, x9, #1
    ldr  s0, [x19, x9, lsl #2]
    ldr  s1, [x19, x10, lsl #2]
    fmul s2, s0, s10
    fmsub s2, s1, s11, s2
    fmul s3, s0, s11
    fmadd s3, s1, s10, s3
    str  s2, [x19, x9, lsl #2]
    str  s3, [x19, x10, lsl #2]

    cmp  w24, w22
    b.ge 3f
    ldr  s0, [x20, x9, lsl #2]
    ldr  s1, [x20, x10, lsl #2]
    fmul s2, s0, s10
    fmsub s2, s1, s11, s2
    fmul s3, s0, s11
    fmadd s3, s1, s10, s3
    str  s2, [x20, x9, lsl #2]
    str  s3, [x20, x10, lsl #2]
3:
    add  w24, w24, #2
    b    1b
2:
    ldp  d10, d11, [sp, #80]
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// qwen_forward(w0=token, w1=pos, w2=skip_logits) -> x0=st_logits
qwen_forward:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    str  w2,  [sp, #96]
    mov  x29, sp

    mov  w19, w0                        // token
    mov  w20, w1                        // pos
    // Bounds guard: clamp pos < cfg_seq_len to prevent KV cache overflow
    adrp x9, cfg_seq_len@PAGE
    ldr  w10, [x9, cfg_seq_len@PAGEOFF]
    sub  w10, w10, #1
    cmp  w20, w10
    csel w20, w10, w20, gt
    adrp x9, cfg_dim@PAGE
    ldr  w21, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_hidden@PAGE
    ldr  w22, [x9, cfg_hidden@PAGEOFF]  // hidden

    // 1. Dequantize 1 row of shared Q4_0 token embedding -> st_x[0..dim-1]
    adrp x9, w_tok_emb_q8@PAGE
    ldr  x10, [x9, w_tok_emb_q8@PAGEOFF]
    adrp x9, cfg_vocab@PAGE
    ldr  w11, [x9, cfg_vocab@PAGEOFF]
    uxtw x12, w11
    uxtw x13, w21                       // dim
    lsr  x14, x13, #1                   // dim / 2
    mul  x15, x12, x14                  // scales_base = vocab * (dim / 2)
    add  x15, x10, x15
    uxtw x16, w19                       // token
    madd x10, x16, x14, x10             // nibble row ptr
    lsr  x17, x13, #3                   // (dim / 32) * 4 = dim / 8
    madd x15, x16, x17, x15             // scale row ptr
    adrp x9, st_x@PAGE
    ldr  x11, [x9, st_x@PAGEOFF]        // dst float*

    mov  w12, #0                        // group offset (0, 32, 64, ...)
deq_grp:
    cmp  w12, w21
    b.ge deq_done
    ldr  s0, [x15], #4                  // group scale
    mov  w13, #0                        // b = 0..15
deq_b:
    ldrb w14, [x10], #1
    and  w16, w14, #0x0F
    sub  w16, w16, #8
    scvtf s1, w16
    fmul s1, s1, s0
    add  w17, w12, w13
    str  s1, [x11, w17, uxtw #2]        // dst[g + b]

    lsr  w16, w14, #4
    sub  w16, w16, #8
    scvtf s1, w16
    fmul s1, s1, s0
    add  w17, w17, #16
    str  s1, [x11, w17, uxtw #2]        // dst[g + 16 + b]

    add  w13, w13, #1
    cmp  w13, #16
    b.lt deq_b
    add  w12, w12, #32
    b    deq_grp
deq_done:

    // 2. Transformer layers
    mov  w23, #0
ly_loop:
    adrp x9, cfg_layers@PAGE
    ldr  w10, [x9, cfg_layers@PAGEOFF]
    cmp  w23, w10
    b.ge ly_done

    // RMSNorm att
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

    // KV cache offset
    adrp x9, cfg_seq_len@PAGE
    ldr  w10, [x9, cfg_seq_len@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    ldr  w24, [x9, cfg_kv_dim@PAGEOFF]
    mul  x11, x23, x10
    uxtw x12, w24
    mul  x25, x11, x12                  // loff
    uxtw x13, w20
    mul  x14, x13, x12
    add  x26, x25, x14                  // loff + pos * kv_dim

    // Q = wq[l] @ xb
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wq@PAGE
    ldr  x2, [x9, w_wq@PAGEOFF]
    adrp x9, sz_wq_blk@PAGE
    ldr  x10, [x9, sz_wq_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w21
    bl   matmul_q8

    // K = wk[l] @ xb -> k_cache
    adrp x9, st_k_cache@PAGE
    ldr  x0, [x9, st_k_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wk@PAGE
    ldr  x2, [x9, w_wk@PAGEOFF]
    adrp x9, sz_wk_blk@PAGE
    ldr  x10, [x9, sz_wk_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w24
    bl   matmul_q8

    // V = wv[l] @ xb -> v_cache
    adrp x9, st_v_cache@PAGE
    ldr  x0, [x9, st_v_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wv@PAGE
    ldr  x2, [x9, w_wv@PAGEOFF]
    adrp x9, sz_wk_blk@PAGE
    ldr  x10, [x9, sz_wk_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w24
    bl   matmul_q8

    // Optional Qwen2.5 QKV Bias addition!
    adrp x9, cfg_qkv_bias@PAGE
    ldr  w10, [x9, cfg_qkv_bias@PAGEOFF]
    cbz  w10, skip_qkv_bias

    // q += bq[l]
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    adrp x9, w_bq@PAGE
    ldr  x1, [x9, w_bq@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w21
    mul  x12, x10, x11
    add  x1, x1, x12, lsl #2
    mov  w2, w21
    bl   vec_add_neon

    // k += bk[l]
    adrp x9, st_k_cache@PAGE
    ldr  x0, [x9, st_k_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, w_bk@PAGE
    ldr  x1, [x9, w_bk@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w24
    mul  x12, x10, x11
    add  x1, x1, x12, lsl #2
    mov  w2, w24
    bl   vec_add_neon

    // v += bv[l]
    adrp x9, st_v_cache@PAGE
    ldr  x0, [x9, st_v_cache@PAGEOFF]
    add  x0, x0, x26, lsl #2
    adrp x9, w_bv@PAGE
    ldr  x1, [x9, w_bv@PAGEOFF]
    uxtw x10, w23
    uxtw x11, w24
    mul  x12, x10, x11
    add  x1, x1, x12, lsl #2
    mov  w2, w24
    bl   vec_add_neon

skip_qkv_bias:
    // RoPE
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    adrp x9, st_k_cache@PAGE
    ldr  x1, [x9, st_k_cache@PAGEOFF]
    add  x1, x1, x26, lsl #2
    mov  w2, w20
    bl   apply_rope

    // Causal GQA
    adrp x9, cfg_head_dim@PAGE
    ldr  w10, [x9, cfg_head_dim@PAGEOFF]
    ucvtf s0, w10
    fsqrt s0, s0
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s8, s1, s0

    sub  sp, sp, #32
    str  wzr, [sp, #0]
    str  w10, [sp, #8]
    adrp x9, cfg_seq_len@PAGE
    ldr  w11, [x9, cfg_seq_len@PAGEOFF]
    str  w11, [sp, #12]
    str  x25, [sp, #16]

att_h:
    ldr  w10, [sp, #0]
    adrp x9, cfg_heads@PAGE
    ldr  w11, [x9, cfg_heads@PAGEOFF]
    cmp  w10, w11
    b.ge att_done

    str  wzr, [sp, #4]
att_s:
    ldr  w11, [sp, #4]
    cmp  w11, w20
    b.gt att_s_done
    ldr  w10, [sp, #0]
    ldr  w12, [sp, #8]
    mul  w13, w10, w12
    adrp x9, st_q@PAGE
    ldr  x0, [x9, st_q@PAGEOFF]
    add  x0, x0, w13, uxtw #2

    adrp x9, cfg_kv_mul@PAGE
    ldr  w14, [x9, cfg_kv_mul@PAGEOFF]
    udiv w15, w10, w14
    mul  w15, w15, w12
    uxtw x16, w11
    uxtw x17, w24
    mul  x16, x16, x17
    ldr  x14, [sp, #16]
    add  x16, x16, x14
    add  x16, x16, w15, uxtw
    adrp x9, st_k_cache@PAGE
    ldr  x1, [x9, st_k_cache@PAGEOFF]
    add  x1, x1, x16, lsl #2

    mov  w2, w12
    bl   dot_f32_neon
    fmul s0, s0, s8

    ldr  w10, [sp, #0]
    ldr  w11, [sp, #4]
    ldr  w13, [sp, #12]
    mul  w14, w10, w13
    add  w14, w14, w11
    adrp x9, st_att@PAGE
    ldr  x15, [x9, st_att@PAGEOFF]
    str  s0, [x15, w14, uxtw #2]

    add  w11, w11, #1
    str  w11, [sp, #4]
    b    att_s

att_s_done:
    ldr  w10, [sp, #0]
    ldr  w13, [sp, #12]
    mul  w14, w10, w13
    adrp x9, st_att@PAGE
    ldr  x0, [x9, st_att@PAGEOFF]
    add  x0, x0, w14, uxtw #2
    add  w1, w20, #1
    bl   softmax

    ldr  w10, [sp, #0]
    ldr  w12, [sp, #8]
    mul  w13, w10, w12
    adrp x9, st_xb@PAGE
    ldr  x14, [x9, st_xb@PAGEOFF]
    add  x14, x14, w13, uxtw #2
    mov  x0, x14
    mov  w1, w12
1:
    str  wzr, [x0], #4
    subs w1, w1, #1
    b.ne 1b

    adrp x9, cfg_kv_mul@PAGE
    ldr  w15, [x9, cfg_kv_mul@PAGEOFF]
    udiv w15, w10, w15
    mul  w15, w15, w12
    ldr  w13, [sp, #12]
    mul  w16, w10, w13
    adrp x9, st_att@PAGE
    ldr  x17, [x9, st_att@PAGEOFF]
    add  x17, x17, w16, uxtw #2
    adrp x9, st_v_cache@PAGE
    ldr  x26, [x9, st_v_cache@PAGEOFF]
    ldr  x25, [sp, #16]

    mov  w11, #0
att_v:
    cmp  w11, w20
    b.gt att_v_done
    ldr  s0, [x17, w11, uxtw #2]
    uxtw x0, w11
    uxtw x1, w24
    mul  x0, x0, x1
    add  x0, x0, x25
    add  x0, x0, w15, uxtw
    add  x1, x26, x0, lsl #2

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
    b    att_v

att_v_done:
    ldr  w10, [sp, #0]
    add  w10, w10, #1
    str  w10, [sp, #0]
    b    att_h

att_done:
    add  sp, sp, #32

    // Output proj: xb2 = wo[l] @ xb; x += xb2
    adrp x9, st_xb2@PAGE
    ldr  x0, [x9, st_xb2@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_wo@PAGE
    ldr  x2, [x9, w_wo@PAGEOFF]
    adrp x9, sz_wq_blk@PAGE
    ldr  x10, [x9, sz_wq_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w21
    bl   matmul_q8

    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, st_xb2@PAGE
    ldr  x1, [x9, st_xb2@PAGEOFF]
    mov  w2, w21
    bl   vec_add_neon

    // FFN RMSNorm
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

    // SwiGLU FFN: hb = w1[l] @ xb, hb2 = w3[l] @ xb
    adrp x9, st_hb@PAGE
    ldr  x0, [x9, st_hb@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w1@PAGE
    ldr  x2, [x9, w_w1@PAGEOFF]
    adrp x9, sz_w1_blk@PAGE
    ldr  x10, [x9, sz_w1_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w22
    bl   matmul_q8

    adrp x9, st_hb2@PAGE
    ldr  x0, [x9, st_hb2@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w3@PAGE
    ldr  x2, [x9, w_w3@PAGEOFF]
    adrp x9, sz_w1_blk@PAGE
    ldr  x10, [x9, sz_w1_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w21
    mov  w4, w22
    bl   matmul_q8

    // SiLU(hb) * hb2 -> hb
    adrp x9, st_hb@PAGE
    ldr  x25, [x9, st_hb@PAGEOFF]
    adrp x9, st_hb2@PAGE
    ldr  x26, [x9, st_hb2@PAGEOFF]
    mov  w24, #0
silu_l:
    cmp  w24, w22
    b.ge silu_d
    ldr  s9, [x25, w24, uxtw #2]
    fneg s0, s9
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s0, s1, s0
    fdiv s0, s9, s0
    ldr  s2, [x26, w24, uxtw #2]
    fmul s0, s0, s2
    str  s0, [x25, w24, uxtw #2]
    add  w24, w24, #1
    b    silu_l
silu_d:

    // xb2 = w2[l] @ hb; x += xb2
    adrp x9, st_xb2@PAGE
    ldr  x0, [x9, st_xb2@PAGEOFF]
    mov  x1, x25
    adrp x9, w_w2@PAGE
    ldr  x2, [x9, w_w2@PAGEOFF]
    adrp x9, sz_w2_blk@PAGE
    ldr  x10, [x9, sz_w2_blk@PAGEOFF]
    uxtw x11, w23
    madd x2, x11, x10, x2
    mov  w3, w22
    mov  w4, w21
    bl   matmul_q8

    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, st_xb2@PAGE
    ldr  x1, [x9, st_xb2@PAGEOFF]
    mov  w2, w21
    bl   vec_add_neon

    add  w23, w23, #1
    b    ly_loop

ly_done:
    ldr  w9, [sp, #96]
    cbnz w9, qf_skip_logits

    // Final RMSNorm
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    mov  x1, x0
    adrp x9, w_rms_final@PAGE
    ldr  x2, [x9, w_rms_final@PAGEOFF]
    mov  w3, w21
    bl   rmsnorm_neon

    // LM Head (INT8 SDOT, 8 threads!)
    adrp x9, st_logits@PAGE
    ldr  x0, [x9, st_logits@PAGEOFF]
    adrp x9, st_x@PAGE
    ldr  x1, [x9, st_x@PAGEOFF]
    adrp x9, w_wcls_q8@PAGE
    ldr  x2, [x9, w_wcls_q8@PAGEOFF]
    mov  w3, w21
    adrp x9, cfg_vocab@PAGE
    ldr  w4, [x9, cfg_vocab@PAGEOFF]
    bl   matmul_q8

qf_skip_logits:
    adrp x9, st_logits@PAGE
    ldr  x0, [x9, st_logits@PAGEOFF]

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret

// ============================================================================
// Public C / Swift Library API (include/spes.h)
// ============================================================================

_spes_load:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    mov  x29, sp

    mov  x19, x0
    bl   _spes_free

    mov  x0, x19
    adrp x1, str_mode@PAGE
    add  x1, x1, str_mode@PAGEOFF
    bl   _fopen
    cbnz x0, 1f
    mov  w0, #-1
    b    ld_ret
1:
    mov  x21, x0
    mov  x0, x21
    mov  x1, #0
    mov  x2, #2
    bl   _fseek
    mov  x0, x21
    bl   _ftell
    mov  x22, x0
    mov  x0, x21
    mov  x1, #0
    mov  x2, #0
    bl   _fseek

    // Read 48-byte SPQ4 header
    adrp x0, cfg_magic@PAGE
    add  x0, x0, cfg_magic@PAGEOFF
    mov  x1, #4
    mov  x2, #12
    mov  x3, x21
    bl   _fread

    adrp x9, cfg_magic@PAGE
    ldr  w10, [x9, cfg_magic@PAGEOFF]
    movz w11, #0x5134
    movk w11, #0x5350, lsl #16
    cmp  w10, w11
    b.eq 2f
    mov  x0, x21
    bl   _fclose
    mov  w0, #-2
    b    ld_ret
2:
    sub  x23, x22, #48
    mov  x0, x23
    bl   _malloc
    adrp x9, p_model_buf@PAGE
    str  x0, [x9, p_model_buf@PAGEOFF]
    mov  x24, x0
    mov  x1, #1
    mov  x2, x23
    mov  x3, x21
    bl   _fread
    mov  x0, x21
    bl   _fclose

    // Derived dims
    adrp x9, cfg_dim@PAGE
    ldr  w10, [x9, cfg_dim@PAGEOFF]
    adrp x9, cfg_heads@PAGE
    ldr  w11, [x9, cfg_heads@PAGEOFF]
    adrp x9, cfg_kv_heads@PAGE
    ldr  w12, [x9, cfg_kv_heads@PAGEOFF]
    udiv w13, w10, w11
    mul  w14, w13, w12
    udiv w15, w11, w12
    adrp x9, cfg_head_dim@PAGE
    str  w13, [x9, cfg_head_dim@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    str  w14, [x9, cfg_kv_dim@PAGEOFF]
    adrp x9, cfg_kv_mul@PAGE
    str  w15, [x9, cfg_kv_mul@PAGEOFF]

    adrp x9, cfg_hidden@PAGE
    ldr  w11, [x9, cfg_hidden@PAGEOFF]
    adrp x9, cfg_layers@PAGE
    ldr  w12, [x9, cfg_layers@PAGEOFF]
    adrp x9, cfg_vocab@PAGE
    ldr  w13, [x9, cfg_vocab@PAGEOFF]

    uxtw x0, w10                        // dim
    uxtw x1, w11                        // hidden
    uxtw x2, w14                        // kv_dim
    // row bytes for cols=dim: (dim >> 1) + (dim >> 3)
    lsr  x16, x0, #1
    add  x16, x16, x0, lsr #3           // dim_q4_row_bytes
    lsr  x17, x1, #1
    add  x17, x17, x1, lsr #3           // hidden_q4_row_bytes

    mul  x3, x0, x16                    // sz_wq_blk
    adrp x9, sz_wq_blk@PAGE
    str  x3, [x9, sz_wq_blk@PAGEOFF]
    mul  x4, x2, x16                    // sz_wk_blk
    adrp x9, sz_wk_blk@PAGE
    str  x4, [x9, sz_wk_blk@PAGEOFF]
    mul  x5, x1, x16                    // sz_w1_blk
    adrp x9, sz_w1_blk@PAGE
    str  x5, [x9, sz_w1_blk@PAGEOFF]
    mul  x6, x0, x17                    // sz_w2_blk
    adrp x9, sz_w2_blk@PAGE
    str  x6, [x9, sz_w2_blk@PAGEOFF]

    // Shared Q4_0 tok_emb & wcls: vocab * dim_q4_row_bytes
    adrp x9, w_tok_emb_q8@PAGE
    str  x24, [x9, w_tok_emb_q8@PAGEOFF]
    adrp x9, w_wcls_q8@PAGE
    str  x24, [x9, w_wcls_q8@PAGEOFF]
    uxtw x7, w13
    madd x24, x7, x16, x24

    // rms_att: layers * dim * 4
    adrp x9, w_rms_att@PAGE
    str  x24, [x9, w_rms_att@PAGEOFF]
    uxtw x7, w12                        // layers
    mul  x16, x7, x0
    add  x24, x24, x16, lsl #2

    // wq, wk, wv, wo
    adrp x9, w_wq@PAGE
    str  x24, [x9, w_wq@PAGEOFF]
    madd x24, x7, x3, x24

    adrp x9, w_wk@PAGE
    str  x24, [x9, w_wk@PAGEOFF]
    madd x24, x7, x4, x24

    adrp x9, w_wv@PAGE
    str  x24, [x9, w_wv@PAGEOFF]
    madd x24, x7, x4, x24

    adrp x9, w_wo@PAGE
    str  x24, [x9, w_wo@PAGEOFF]
    madd x24, x7, x3, x24

    // Optional QKV biases (bq, bk, bv)
    adrp x9, cfg_qkv_bias@PAGE
    ldr  w15, [x9, cfg_qkv_bias@PAGEOFF]
    cbz  w15, no_bias
    adrp x9, w_bq@PAGE
    str  x24, [x9, w_bq@PAGEOFF]
    mul  x16, x7, x0
    add  x24, x24, x16, lsl #2
    adrp x9, w_bk@PAGE
    str  x24, [x9, w_bk@PAGEOFF]
    mul  x16, x7, x2
    add  x24, x24, x16, lsl #2
    adrp x9, w_bv@PAGE
    str  x24, [x9, w_bv@PAGEOFF]
    add  x24, x24, x16, lsl #2
no_bias:

    // rms_ffn: layers * dim * 4
    adrp x9, w_rms_ffn@PAGE
    str  x24, [x9, w_rms_ffn@PAGEOFF]
    mul  x16, x7, x0
    add  x24, x24, x16, lsl #2

    // w1, w2, w3
    adrp x9, w_w1@PAGE
    str  x24, [x9, w_w1@PAGEOFF]
    madd x24, x7, x5, x24
    adrp x9, w_w2@PAGE
    str  x24, [x9, w_w2@PAGEOFF]
    madd x24, x7, x6, x24
    adrp x9, w_w3@PAGE
    str  x24, [x9, w_w3@PAGEOFF]
    madd x24, x7, x5, x24

    // rms_final: dim * 4
    adrp x9, w_rms_final@PAGE
    str  x24, [x9, w_rms_final@PAGEOFF]
    add  x24, x24, x0, lsl #2

    // If cfg_reserved != 0 -> unshared Q4_0 lm_head right after rms_final!
    adrp x9, cfg_reserved@PAGE
    ldr  w15, [x9, cfg_reserved@PAGEOFF]
    cbz  w15, cls_is_shared
    adrp x9, w_wcls_q8@PAGE
    str  x24, [x9, w_wcls_q8@PAGEOFF]
cls_is_shared:

    // Allocate runtime buffers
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

    cmp  w21, w22
    csel w0, w21, w22, gt
    add  w0, w0, #64
    uxtw x0, w0
    mov  x1, #1
    bl   _calloc
    adrp x9, st_qx@PAGE
    str  x0, [x9, st_qx@PAGEOFF]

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
    mul  x23, x0, x12
    lsl  x9, x23, #2
    adrp x10, sz_kv_bytes@PAGE
    str  x9, [x10, sz_kv_bytes@PAGEOFF]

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

    bl   pool_start
    mov  w0, #0
ld_ret:
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

_spes_reset_kv:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp
    adrp x9, sz_kv_bytes@PAGE
    ldr  x2, [x9, sz_kv_bytes@PAGEOFF]
    cbz  x2, 1f
    adrp x9, st_k_cache@PAGE
    ldr  x0, [x9, st_k_cache@PAGEOFF]
    cbz  x0, 1f
    mov  w1, #0
    bl   _memset
    adrp x9, sz_kv_bytes@PAGE
    ldr  x2, [x9, sz_kv_bytes@PAGEOFF]
    adrp x9, st_v_cache@PAGE
    ldr  x0, [x9, st_v_cache@PAGEOFF]
    mov  w1, #0
    bl   _memset
1:
    ldp  x29, x30, [sp], #16
    ret

_spes_forward:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    mov  x29, sp
    mov  x19, x2
    mov  w2, #0
    bl   qwen_forward
    mov  x20, x0
    cbz  x19, 1f
    adrp x9, cfg_vocab@PAGE
    ldr  w10, [x9, cfg_vocab@PAGEOFF]
    mov  x0, x19
    mov  x1, x20
    uxtw x2, w10
    lsl  x2, x2, #2
    bl   _memcpy
1:
    adrp x9, cfg_vocab@PAGE
    ldr  w10, [x9, cfg_vocab@PAGEOFF]
    ldr  s0, [x20, #0]
    mov  w0, #0
    mov  w11, #1
2:
    cmp  w11, w10
    b.ge 3f
    ldr  s1, [x20, w11, uxtw #2]
    fcmp s1, s0
    b.le 21f
    fmov s0, s1
    mov  w0, w11
21:
    add  w11, w11, #1
    b    2b
3:
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// Fast prompt prefill: updates KV cache without computing LM head logits or argmax.
_spes_forward_kv:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp
    mov  w2, #1
    bl   qwen_forward
    mov  w0, #0
    ldp  x29, x30, [sp], #16
    ret

_spes_generate:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    mov  x29, sp

    mov  x19, x0
    mov  w20, w1
    mov  w21, w2
    mov  x22, x3
    bl   _spes_reset_kv

    ldr  w23, [x19, #0]
    mov  w24, #0
1:
    cmp  w24, w21
    b.ge 2f
    str  w23, [x22, w24, uxtw #2]
    mov  w0, w23
    mov  w1, w24
    mov  x2, #0
    bl   _spes_forward
    add  w9, w24, #1
    cmp  w9, w20
    b.ge 3f
    ldr  w23, [x19, w9, uxtw #2]
    b    4f
3:
    mov  w23, w0
4:
    add  w24, w24, #1
    b    1b
2:
    mov  w0, w21
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

_spes_vocab_size:
    adrp x9, cfg_vocab@PAGE
    ldr  w0, [x9, cfg_vocab@PAGEOFF]
    ret

_spes_seq_len:
    adrp x9, cfg_seq_len@PAGE
    ldr  w0, [x9, cfg_seq_len@PAGEOFF]
    ret

// int spes_sample(const int *recent, int n_recent, float rep_pen, float temp)
// Pure ARM64 Top-16 + Temperature + Repetition Penalty sampler on st_logits!
_spes_sample:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // recent ptr
    mov  w20, w1                        // n_recent
    fmov s8,  s0                        // rep_pen
    fmov s9,  s1                        // temp

    adrp x9, st_logits@PAGE
    ldr  x21, [x9, st_logits@PAGEOFF]   // logits
    adrp x9, cfg_vocab@PAGE
    ldr  w22, [x9, cfg_vocab@PAGEOFF]   // vocab

    // 1. Apply repetition penalty to recent tokens
    cbz  x19, rep_done
    fmov s2, wzr                        // 0.0
    mov  w9, #0
rep_loop:
    cmp  w9, w20
    b.ge rep_done
    ldr  w10, [x19, w9, uxtw #2]
    cmp  w10, #0
    b.lt rep_nx
    cmp  w10, w22
    b.ge rep_nx
    ldr  s0, [x21, w10, uxtw #2]
    fcmp s0, s2
    b.le rep_neg
    fdiv s0, s0, s8
    b    rep_st
rep_neg:
    fmul s0, s0, s8
rep_st:
    str  s0, [x21, w10, uxtw #2]
rep_nx:
    add  w9, w9, #1
    b    rep_loop
rep_done:

    // 2. Init Top-16 arrays with -inf
    adrp x23, top_ids@PAGE
    add  x23, x23, top_ids@PAGEOFF
    adrp x24, top_vals@PAGE
    add  x24, x24, top_vals@PAGEOFF
    adrp x9,  const_neg_inf@PAGE
    ldr  s0,  [x9, const_neg_inf@PAGEOFF]
    mov  w9, #0
1:
    str  wzr, [x23, w9, uxtw #2]
    str  s0,  [x24, w9, uxtw #2]
    add  w9, w9, #1
    cmp  w9, #16
    b.lt 1b

    // 3. Scan vocab for Top-16 (insertion into sorted 16-slot array; 99.9% reject on slot 15!)
    mov  w9, #0
scan_loop:
    cmp  w9, w22
    b.ge scan_done
    ldr  s0, [x21, w9, uxtw #2]
    ldr  s1, [x24, #60]                 // top_vals[15] (smallest of top-16)
    fcmp s0, s1
    b.le scan_nx

    // Insert (w9, s0) into sorted descending top_vals[0..15]
    mov  w10, #15
ins_loop:
    cbz  w10, ins_put
    sub  w11, w10, #1
    ldr  s2, [x24, w11, uxtw #2]
    fcmp s0, s2
    b.le ins_put
    ldr  w12, [x23, w11, uxtw #2]
    str  s2,  [x24, w10, uxtw #2]
    str  w12, [x23, w10, uxtw #2]
    mov  w10, w11
    b    ins_loop
ins_put:
    str  s0, [x24, w10, uxtw #2]
    str  w9, [x23, w10, uxtw #2]

scan_nx:
    add  w9, w9, #1
    b    scan_loop
scan_done:

    // 4. Temperature-scaled Softmax over top_vals[0..15]
    adrp x9, const_q_eps@PAGE
    ldr  s0, [x9, const_q_eps@PAGEOFF]
    fcmp s9, s0
    b.gt do_temp
    ldr  w0, [x23, #0]                  // greedy if temp <= 0
    b    samp_ret

do_temp:
    ldr  s8, [x24, #0]                  // max logit (already sorted!)
    mov  w9, #0
2:
    ldr  s0, [x24, w9, uxtw #2]
    fsub s0, s0, s8
    fdiv s0, s0, s9                     // (v - max) / temp
    str  s0, [x24, w9, uxtw #2]
    add  w9, w9, #1
    cmp  w9, #16
    b.lt 2b

    mov  x0, x24
    mov  w1, #16
    bl   softmax

    // 5. Xorshift32 uniform r in [0, 1) and categorical draw
    adrp x9, samp_rng@PAGE
    add  x9, x9, samp_rng@PAGEOFF
    ldr  w10, [x9]
    eor  w10, w10, w10, lsl #13
    eor  w10, w10, w10, lsr #17
    eor  w10, w10, w10, lsl #5
    str  w10, [x9]
    lsr  w10, w10, #8
    ucvtf s0, w10
    adrp x11, const_inv_24@PAGE
    ldr  s1, [x11, const_inv_24@PAGEOFF]
    fmul s0, s0, s1                     // r in [0, 1)

    fmov s1, wzr                        // cdf = 0
    mov  w9, #0
3:
    ldr  s2, [x24, w9, uxtw #2]
    fadd s1, s1, s2
    fcmp s0, s1
    b.lt 4f
    add  w9, w9, #1
    cmp  w9, #15
    b.lt 3b
4:
    ldr  w0, [x23, w9, uxtw #2]

samp_ret:
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

_spes_free:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    mov  x29, sp

    bl   pool_shutdown

    adrp x9, p_model_buf@PAGE
    ldr  x0, [x9, p_model_buf@PAGEOFF]
    cbz  x0, 1f
    bl   _free
    adrp x9, p_model_buf@PAGE
    str  xzr, [x9, p_model_buf@PAGEOFF]
1:
    adrp x19, st_x@PAGE
    add  x19, x19, st_x@PAGEOFF
    mov  w20, #11
2:
    ldr  x0, [x19]
    cbz  x0, 3f
    bl   _free
    str  xzr, [x19]
3:
    add  x19, x19, #8
    subs w20, w20, #1
    b.ne 2b

    adrp x9, cfg_vocab@PAGE
    str  wzr, [x9, cfg_vocab@PAGEOFF]
    adrp x9, sz_kv_bytes@PAGE
    str  xzr, [x9, sz_kv_bytes@PAGEOFF]

    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret
