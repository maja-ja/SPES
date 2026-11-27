// ============================================================================
// SPES-TF-MoE-Q8 — Pure Native ARM64 + Hardware SDOT INT8 + 8-Thread MoE-Transformer
//
// 100% Pure Apple Silicon ARM64 Assembly (Mixtral / DeepSeek-style MoE-Transformer):
//   - Hardware ARMv8.2-A SDOT (64 INT8 MACs per unrolled loop iteration!)
//   - Dynamic per-vector INT8 activation quantization + per-row INT8 weight scales
//   - RMSNorm (NEON) + RoPE + Causal GQA + KV Cache
//   - Sparse Top-2 MoE SwiGLU FFN per layer (or Dense when n_experts == 1)
//   - 8-Thread POSIX parallel INT8 GEMV across Apple Silicon cores
//
// Usage:
//   ./build/spes_tf_moe <model.spq8> <steps> <tok0> [tok1 ...]
// ============================================================================

.global _main
.p2align 2

.equ N_THREADS,  8
.equ MT_THRESH,  512
.equ MAX_PROMPT, 256
.equ SPQ8_MAGIC, 0x53505138             // "SPQ8"

// Q8 MatMul job struct (64 bytes)
.equ J_OUT,    0                        // float* out
.equ J_QX,     8                        // int8* qx
.equ J_QW,     16                       // int8* qw
.equ J_WS,     24                       // float* w_scales
.equ J_XS,     32                       // float x_scale
.equ J_NIN,    36                       // uint32 n_in
.equ J_START,  40                       // uint32 row_start
.equ J_END,    44                       // uint32 row_end
.equ J_SIZE,   64

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_eps:       .float 1.0e-5
const_one:       .float 1.0
const_127:       .float 127.0
const_inv_127:   .float 0.0078740157    // 1.0 / 127.0
const_rope_base: .float 10000.0
const_neg_inf:   .float -1.0e30
const_1e6:       .double 1.0e6

.section __TEXT,__cstring
str_usage:  .asciz "Usage: spes_tf_moe <model.spq8> <steps> <tok0> [tok1 ...]\n"
str_mode:   .asciz "rb"
str_err_f:  .asciz "ERROR: cannot open model file: %s\n"
str_err_m:  .asciz "ERROR: invalid SPQ8 magic\n"
str_banner: .asciz "=== SPES-TF-MoE-Q8: Pure ARM64 Hardware-SDOT INT8 MoE-Transformer ===\n"
str_cfg:    .asciz "Config: dim=%d hidden=%d layers=%d heads=%d kv=%d vocab=%d experts=%d (%.2f MB INT8)\n"
str_tok_hd: .asciz "TOKENS:"
str_tok_it: .asciz " %d"
str_log_hd: .asciz "\nLOGITS:"
str_log_it: .asciz " %.6f"
str_perf:   .asciz "\nPERF: %d tokens in %.4f s (%.2f tok/s)\n"

// ----------------------------------------------------------------------------
// Config, Weight Pointers, Runtime State
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
// Header (9 int32s = 36 bytes)
cfg_magic:      .word 0
cfg_dim:        .word 0
cfg_hidden:     .word 0
cfg_layers:     .word 0
cfg_heads:      .word 0
cfg_kv_heads:   .word 0
cfg_vocab:      .word 0
cfg_seq_len:    .word 0
cfg_experts:    .word 0

cfg_head_dim:   .word 0
cfg_kv_dim:     .word 0
cfg_kv_mul:     .word 0
cfg_n_prompt:   .word 0
cfg_steps:      .word 0
cur_x_scale:    .float 0.0

.p2align 3
p_model_buf:    .quad 0
w_tok_emb:      .quad 0                 // fp32 [vocab, dim]
w_rms_att:      .quad 0                 // fp32 [layers, dim]
// Q8 matrix base pointers (each block = int8[rows*cols] + fp32[rows])
w_wq:           .quad 0
w_wk:           .quad 0
w_wv:           .quad 0
w_wo:           .quad 0
w_rms_ffn:      .quad 0                 // fp32 [layers, dim]
w_router:       .quad 0                 // fp32 [layers, experts, dim] (if experts > 1)
w_w1:           .quad 0                 // layers * experts blocks
w_w2:           .quad 0
w_w3:           .quad 0
w_rms_final:    .quad 0                 // fp32 [dim]
w_wcls:         .quad 0                 // 1 block (vocab, dim)

// Byte strides per Q8 block
sz_wq_blk:      .quad 0
sz_wk_blk:      .quad 0
sz_w1_blk:      .quad 0
sz_w2_blk:      .quad 0

// Runtime activation buffers
st_x:           .quad 0
st_xb:          .quad 0
st_xb2:         .quad 0
st_hb:          .quad 0
st_hb2:         .quad 0
st_q:           .quad 0
st_qx:          .quad 0                 // int8[max(dim, hidden)]
st_att:         .quad 0
st_logits:      .quad 0
st_k_cache:     .quad 0
st_v_cache:     .quad 0
st_rtr_log:     .quad 0                 // fp32[experts]

mt_jobs:        .space (N_THREADS * J_SIZE)
mt_tids:        .space (N_THREADS * 8)
prompt_toks:    .space (MAX_PROMPT * 4)
out_toks:       .space (MAX_PROMPT * 4)
tv_start:       .space 16
tv_end:         .space 16

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// dot_f32_neon(x0 = a, x1 = b, w2 = n) -> s0
// ----------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------
// dot_i8_sdot(x0 = int8* a, x1 = int8* b, w2 = n) -> w0 (int32 dot product)
// 64 INT8 MACs per loop iteration via ARMv8.2-A hardware SDOT!
// ----------------------------------------------------------------------------
dot_i8_sdot:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0

    cmp  w2, #64
    b.lt 2f
1:
    ldp  q4,  q5,  [x0], #32
    ldp  q16, q17, [x1], #32
    sdot v0.4s, v4.16b, v16.16b
    sdot v1.4s, v5.16b, v17.16b

    ldp  q6,  q7,  [x0], #32
    ldp  q18, q19, [x1], #32
    sdot v2.4s, v6.16b, v18.16b
    sdot v3.4s, v7.16b, v19.16b

    sub  w2, w2, #64
    cmp  w2, #64
    b.ge 1b

2:
    add  v0.4s, v0.4s, v1.4s
    add  v2.4s, v2.4s, v3.4s
    add  v0.4s, v0.4s, v2.4s

    cmp  w2, #16
    b.lt 4f
3:
    ld1  {v4.16b}, [x0], #16
    ld1  {v5.16b}, [x1], #16
    sdot v0.4s, v4.16b, v5.16b
    sub  w2, w2, #16
    cmp  w2, #16
    b.ge 3b

4:
    addv s0, v0.4s
    fmov w0, s0
    cbz  w2, 6f
5:
    ldrsb w3, [x0], #1
    ldrsb w4, [x1], #1
    madd  w0, w3, w4, w0
    subs  w2, w2, #1
    b.ne  5b
6:
    ret

// ----------------------------------------------------------------------------
// quantize_f32_to_i8(x0 = int8* dst, x1 = float* src, w2 = n) -> s0 = scale
// Dynamic symmetric INT8 quantization: scale = max(|src|) / 127.0
// ----------------------------------------------------------------------------
quantize_f32_to_i8:
    mov  x9, x1
    mov  w10, w2
    movi v0.4s, #0                      // max_abs vec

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
    // scale = max_abs / 127.0; if max_abs == 0 -> scale = 1.0, inv = 0.0
    adrp x9, const_eps@PAGE
    ldr  s2, [x9, const_eps@PAGEOFF]
    fcmp s0, s2
    b.gt 5f
    adrp x9, const_one@PAGE
    ldr  s0, [x9, const_one@PAGEOFF]
    fmov s1, wzr                        // inv_scale = 0
    b    6f
5:
    adrp x9, const_127@PAGE
    ldr  s2, [x9, const_127@PAGEOFF]
    fdiv s1, s2, s0                     // inv_scale = 127.0 / max_abs
    adrp x9, const_inv_127@PAGE
    ldr  s3, [x9, const_inv_127@PAGEOFF]
    fmul s0, s0, s3                     // scale = max_abs / 127.0

6:
    // Quantize src[i] -> round(src[i] * inv_scale) as int8
    mov  x9, x1
    mov  x10, x0
    mov  w11, w2
    dup  v4.4s, v1.s[0]
    cmp  w11, #16
    b.lt 8f
7:
    ldp   q5, q6, [x9], #32
    ldp   q7, q16, [x9], #32
    fmul  v5.4s, v5.4s, v4.4s
    fmul  v6.4s, v6.4s, v4.4s
    fmul  v7.4s, v7.4s, v4.4s
    fmul  v16.4s, v16.4s, v4.4s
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
    st1   {v5.16b}, [x10], #16
    sub   w11, w11, #16
    cmp   w11, #16
    b.ge  7b
8:
    cbz  w11, 10f
9:
    ldr   s2, [x9], #4
    fmul  s2, s2, s1
    fcvtas w12, s2
    strb  w12, [x10], #1
    subs  w11, w11, #1
    b.ne  9b
10:
    ret

// ----------------------------------------------------------------------------
// matmul_q8_worker(x0 = job_ptr)
// ----------------------------------------------------------------------------
matmul_q8_worker:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    str  d8,  [sp, #64]
    mov  x29, sp

    ldr  x19, [x0, #J_OUT]
    ldr  x20, [x0, #J_QX]
    ldr  x21, [x0, #J_QW]
    ldr  x22, [x0, #J_WS]
    ldr  s8,  [x0, #J_XS]
    ldr  w23, [x0, #J_NIN]
    ldr  w24, [x0, #J_START]
    ldr  w9,  [x0, #J_END]
    // save end in stack
    sub  sp, sp, #16
    str  w9, [sp, #0]

    uxtw x10, w24
    uxtw x11, w23
    mul  x12, x10, x11
    add  x21, x21, x12                  // qw + row_start * n_in

1:
    ldr  w9, [sp, #0]
    cmp  w24, w9
    b.ge 2f
    mov  x0, x21
    mov  x1, x20
    mov  w2, w23
    bl   dot_i8_sdot                    // w0 = int32 dot
    scvtf s0, w0
    ldr  s1, [x22, w24, uxtw #2]        // w_scale[r]
    fmul s0, s0, s1
    fmul s0, s0, s8                     // * x_scale
    str  s0, [x19, w24, uxtw #2]

    uxtw x10, w23
    add  x21, x21, x10
    add  w24, w24, #1
    b    1b

2:
    add  sp, sp, #16
    mov  x0, #0
    ldr  d8,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// matmul_q8(x0 = out, x1 = float* x, x2 = q8_block_ptr, w3 = n_in, w4 = n_out)
// Quantizes x -> st_qx, runs 8-thread hardware SDOT GEMV!
// ----------------------------------------------------------------------------
matmul_q8:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    str  d8,  [sp, #80]
    mov  x29, sp

    mov  x19, x0                        // out
    mov  x21, x2                        // qw base
    mov  w22, w3                        // n_in
    mov  w23, w4                        // n_out

    // Quantize x -> st_qx
    adrp x9,  st_qx@PAGE
    ldr  x20, [x9, st_qx@PAGEOFF]       // qx
    mov  x0, x20
    // x1 already holds float* x
    mov  w2, w22
    bl   quantize_f32_to_i8
    fmov s8, s0                         // x_scale

    // w_scales pointer = qw + n_out * n_in
    uxtw x9, w23
    uxtw x10, w22
    mul  x11, x9, x10
    add  x24, x21, x11                  // w_scales

    cmp  w23, #MT_THRESH
    b.lt mq_single
    cmp  w22, #MT_THRESH
    b.lt mq_single

    // --- 8-thread parallel SDOT ---
    adrp x25, mt_jobs@PAGE
    add  x25, x25, mt_jobs@PAGEOFF
    adrp x26, mt_tids@PAGE
    add  x26, x26, mt_tids@PAGEOFF

    mov  w9, #0
    sub  sp, sp, #16
    str  wzr, [sp, #0]
mq_spawn:
    ldr  w9, [sp, #0]
    cmp  w9, #N_THREADS
    b.ge mq_join_start

    mul  w10, w9, w23
    lsr  w10, w10, #3
    add  w11, w9, #1
    mul  w11, w11, w23
    lsr  w11, w11, #3

    mov  x12, #J_SIZE
    mul  x12, x12, x9
    add  x3,  x25, x12
    str  x19, [x3, #J_OUT]
    str  x20, [x3, #J_QX]
    str  x21, [x3, #J_QW]
    str  x24, [x3, #J_WS]
    str  s8,  [x3, #J_XS]
    str  w22, [x3, #J_NIN]
    str  w10, [x3, #J_START]
    str  w11, [x3, #J_END]

    add  x0,  x26, w9, uxtw #3
    mov  x1,  #0
    adrp x2,  matmul_q8_worker@PAGE
    add  x2,  x2,  matmul_q8_worker@PAGEOFF
    bl   _pthread_create

    ldr  w9, [sp, #0]
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    mq_spawn

mq_join_start:
    str  wzr, [sp, #0]
mq_join:
    ldr  w9, [sp, #0]
    cmp  w9, #N_THREADS
    b.ge mq_mt_done
    ldr  x0, [x26, w9, uxtw #3]
    mov  x1, #0
    bl   _pthread_join
    ldr  w9, [sp, #0]
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    mq_join
mq_mt_done:
    add  sp, sp, #16
    b    mq_done

mq_single:
    mov  w25, #0
mq_s_loop:
    cmp  w25, w23
    b.ge mq_done
    mov  x0, x21
    mov  x1, x20
    mov  w2, w22
    bl   dot_i8_sdot
    scvtf s0, w0
    ldr  s1, [x24, w25, uxtw #2]
    fmul s0, s0, s1
    fmul s0, s0, s8
    str  s0, [x19, w25, uxtw #2]
    uxtw x9, w22
    add  x21, x21, x9
    add  w25, w25, #1
    b    mq_s_loop

mq_done:
    ldr  d8,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// rmsnorm_neon(x0 = out, x1 = x, x2 = weight, w3 = n)
// ----------------------------------------------------------------------------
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
    adrp  x9, const_eps@PAGE
    ldr   s2, [x9, const_eps@PAGEOFF]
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

// ----------------------------------------------------------------------------
// softmax(x0 = buf, w1 = size)
// ----------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------
// apply_rope(x0 = q, x1 = k, w2 = pos)
// ----------------------------------------------------------------------------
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
    adrp  x10, const_rope_base@PAGE
    ldr   s0, [x10, const_rope_base@PAGEOFF]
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

// ----------------------------------------------------------------------------
// run_swiglu_expert(w0 = expert_global_idx, s0 = gate_weight)
// Computes x += gate_weight * (w2[e] @ (SiLU(w1[e] @ xb) * (w3[e] @ xb)))
// ----------------------------------------------------------------------------
run_swiglu_expert:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  d8,  d9,  [sp, #48]
    mov  x29, sp

    uxtw x19, w0                        // global expert index = l * n_experts + e
    fmov s8,  s0                        // gate_weight
    adrp x9,  cfg_dim@PAGE
    ldr  w20, [x9, cfg_dim@PAGEOFF]
    adrp x9,  cfg_hidden@PAGE
    ldr  w21, [x9, cfg_hidden@PAGEOFF]

    // hb = w1[idx] @ xb
    adrp x9, st_hb@PAGE
    ldr  x0, [x9, st_hb@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w1@PAGE
    ldr  x2, [x9, w_w1@PAGEOFF]
    adrp x9, sz_w1_blk@PAGE
    ldr  x10, [x9, sz_w1_blk@PAGEOFF]
    madd x2, x19, x10, x2
    mov  w3, w20
    mov  w4, w21
    bl   matmul_q8

    // hb2 = w3[idx] @ xb
    adrp x9, st_hb2@PAGE
    ldr  x0, [x9, st_hb2@PAGEOFF]
    adrp x9, st_xb@PAGE
    ldr  x1, [x9, st_xb@PAGEOFF]
    adrp x9, w_w3@PAGE
    ldr  x2, [x9, w_w3@PAGEOFF]
    adrp x9, sz_w1_blk@PAGE
    ldr  x10, [x9, sz_w1_blk@PAGEOFF]
    madd x2, x19, x10, x2
    mov  w3, w20
    mov  w4, w21
    bl   matmul_q8

    // SiLU(hb) * hb2 -> hb
    adrp x9, st_hb@PAGE
    ldr  x22, [x9, st_hb@PAGEOFF]
    adrp x9, st_hb2@PAGE
    ldr  x10, [x9, st_hb2@PAGEOFF]
    sub  sp, sp, #16
    str  x10, [sp, #0]
    str  wzr, [sp, #8]
1:
    ldr  w9, [sp, #8]
    cmp  w9, w21
    b.ge 2f
    ldr  s9, [x22, w9, uxtw #2]
    fneg s0, s9
    bl   _expf
    adrp x11, const_one@PAGE
    ldr  s1, [x11, const_one@PAGEOFF]
    fadd s0, s1, s0
    fdiv s0, s9, s0
    ldr  x10, [sp, #0]
    ldr  w9, [sp, #8]
    ldr  s2, [x10, w9, uxtw #2]
    fmul s0, s0, s2
    str  s0, [x22, w9, uxtw #2]
    add  w9, w9, #1
    str  w9, [sp, #8]
    b    1b
2:
    add  sp, sp, #16

    // xb2 = w2[idx] @ hb
    adrp x9, st_xb2@PAGE
    ldr  x0, [x9, st_xb2@PAGEOFF]
    mov  x1, x22
    adrp x9, w_w2@PAGE
    ldr  x2, [x9, w_w2@PAGEOFF]
    adrp x9, sz_w2_blk@PAGE
    ldr  x10, [x9, sz_w2_blk@PAGEOFF]
    madd x2, x19, x10, x2
    mov  w3, w21
    mov  w4, w20
    bl   matmul_q8

    // Residual accumulate: x += gate_weight * xb2 (NEON)
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    adrp x9, st_xb2@PAGE
    ldr  x1, [x9, st_xb2@PAGEOFF]
    dup  v2.4s, v8.s[0]
    mov  w2, w20
3:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fmla v0.4s, v1.4s, v2.4s
    st1  {v0.4s}, [x0], #16
    subs w2, w2, #4
    b.gt 3b

    ldp  d8,  d9,  [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// moe_tf_forward(w0 = token, w1 = pos) -> x0 = st_logits
// ----------------------------------------------------------------------------
moe_tf_forward:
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
    ldr  w21, [x9, cfg_dim@PAGEOFF]

    // 1. Token embedding lookup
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

    // 2. Layers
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

    // KV Cache offset: loff = l * seq_len * kv_dim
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

    // Q = wq[l] @ xb (INT8 SDOT)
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

    // Output proj: xb2 = wo[l] @ xb, x += xb2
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
6:
    ld1  {v0.4s}, [x0]
    ld1  {v1.4s}, [x1], #16
    fadd v0.4s, v0.4s, v1.4s
    st1  {v0.4s}, [x0], #16
    subs w2, w2, #4
    b.gt 6b

    // RMSNorm FFN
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

    // --- FFN: Dense (n_experts == 1) or Sparse Top-2 MoE (n_experts >= 2) ---
    adrp x9, cfg_experts@PAGE
    ldr  w22, [x9, cfg_experts@PAGEOFF]
    cmp  w22, #1
    b.gt do_moe_ffn

    // Dense single SwiGLU expert with weight 1.0
    mov  w0, w23
    adrp x9, const_one@PAGE
    ldr  s0, [x9, const_one@PAGEOFF]
    bl   run_swiglu_expert
    b    ly_next

do_moe_ffn:
    // Compute router logits: rtr_log[e] = dot(w_router[l, e], xb) for e = 0..n_experts-1
    adrp x9,  w_router@PAGE
    ldr  x24, [x9, w_router@PAGEOFF]
    mul  w10, w23, w22                  // l * n_experts
    uxtw x10, w10
    uxtw x11, w21                       // dim
    mul  x12, x10, x11
    add  x24, x24, x12, lsl #2          // w_router[l]

    adrp x9,  st_rtr_log@PAGE
    ldr  x25, [x9, st_rtr_log@PAGEOFF]
    adrp x9,  st_xb@PAGE
    ldr  x26, [x9, st_xb@PAGEOFF]

    sub  sp, sp, #16
    str  wzr, [sp, #0]
rtr_loop:
    ldr  w10, [sp, #0]
    cmp  w10, w22
    b.ge rtr_done
    mov  x0, x24
    mov  x1, x26
    mov  w2, w21
    bl   dot_f32_neon
    ldr  w10, [sp, #0]
    str  s0, [x25, w10, uxtw #2]
    uxtw x11, w21
    add  x24, x24, x11, lsl #2
    add  w10, w10, #1
    str  w10, [sp, #0]
    b    rtr_loop
rtr_done:
    add  sp, sp, #16

    // Top-2 scan across n_experts
    adrp x9, const_neg_inf@PAGE
    ldr  s8, [x9, const_neg_inf@PAGEOFF]// m1
    fmov s9, s8                         // m2
    mov  w24, #0                        // e1
    mov  w26, #1                        // e2
    mov  w10, #0
t2_loop:
    cmp  w10, w22
    b.ge t2_done
    ldr  s0, [x25, w10, uxtw #2]
    fcmp s0, s8
    b.le 7f
    fmov s9, s8
    mov  w26, w24
    fmov s8, s0
    mov  w24, w10
    b    8f
7:
    fcmp s0, s9
    b.le 8f
    fmov s9, s0
    mov  w26, w10
8:
    add  w10, w10, #1
    b    t2_loop
t2_done:
    // Top-2 Softmax: ex2 = expf(m2 - m1), g1 = 1/(1+ex2), g2 = ex2/(1+ex2)
    fsub s0, s9, s8
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0
    fdiv s8, s1, s2                     // g1
    fdiv s9, s0, s2                     // g2

    // Run Expert e1: global_idx = l * n_experts + e1
    mul  w0, w23, w22
    add  w0, w0, w24
    fmov s0, s8
    bl   run_swiglu_expert

    // Run Expert e2: global_idx = l * n_experts + e2
    mul  w0, w23, w22
    add  w0, w0, w26
    fmov s0, s9
    bl   run_swiglu_expert

ly_next:
    add  w23, w23, #1
    b    ly_loop

ly_done:
    // Final RMSNorm
    adrp x9, st_x@PAGE
    ldr  x0, [x9, st_x@PAGEOFF]
    mov  x1, x0
    adrp x9, w_rms_final@PAGE
    ldr  x2, [x9, w_rms_final@PAGEOFF]
    mov  w3, w21
    bl   rmsnorm_neon

    // LM Head (INT8 SDOT)
    adrp x9, st_logits@PAGE
    ldr  x0, [x9, st_logits@PAGEOFF]
    adrp x9, st_x@PAGE
    ldr  x1, [x9, st_x@PAGEOFF]
    adrp x9, w_wcls@PAGE
    ldr  x2, [x9, w_wcls@PAGEOFF]
    mov  w3, w21
    adrp x9, cfg_vocab@PAGE
    ldr  w4, [x9, cfg_vocab@PAGEOFF]
    bl   matmul_q8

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
// _main(argc, argv)
// ----------------------------------------------------------------------------
_main:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  w19, w0
    mov  x20, x1
    cmp  w19, #4
    b.ge 1f
    adrp x0, str_usage@PAGE
    add  x0, x0, str_usage@PAGEOFF
    bl   _printf
    mov  w0, #1
    b    exit_m

1:
    adrp x0, str_banner@PAGE
    add  x0, x0, str_banner@PAGEOFF
    bl   _printf

    ldr  x0, [x20, #16]
    bl   _atoi
    adrp x9, cfg_steps@PAGE
    str  w0, [x9, cfg_steps@PAGEOFF]

    sub  w21, w19, #3
    cmp  w21, #MAX_PROMPT
    b.le 2f
    mov  w21, #MAX_PROMPT
2:
    adrp x9, cfg_n_prompt@PAGE
    str  w21, [x9, cfg_n_prompt@PAGEOFF]
    adrp x22, prompt_toks@PAGE
    add  x22, x22, prompt_toks@PAGEOFF
    mov  w23, #0
3:
    cmp  w23, w21
    b.ge 4f
    add  w9, w23, #3
    ldr  x0, [x20, w9, uxtw #3]
    bl   _atoi
    str  w0, [x22, w23, uxtw #2]
    add  w23, w23, #1
    b    3b
4:
    ldr  x0, [x20, #8]
    adrp x1, str_mode@PAGE
    add  x1, x1, str_mode@PAGEOFF
    bl   _fopen
    cbnz x0, f_ok
    sub  sp, sp, #16
    ldr  x9, [x20, #8]
    str  x9, [sp, #0]
    adrp x0, str_err_f@PAGE
    add  x0, x0, str_err_f@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    mov  w0, #1
    b    exit_m

f_ok:
    mov  x21, x0
    mov  x0, x21
    mov  x1, #0
    mov  x2, #2
    bl   _fseek
    mov  x0, x21
    bl   _ftell
    mov  x22, x0                        // file_size
    mov  x0, x21
    mov  x1, #0
    mov  x2, #0
    bl   _fseek

    // Read 36-byte header (9 int32)
    adrp x0, cfg_magic@PAGE
    add  x0, x0, cfg_magic@PAGEOFF
    mov  x1, #4
    mov  x2, #9
    mov  x3, x21
    bl   _fread

    adrp x9, cfg_magic@PAGE
    ldr  w10, [x9, cfg_magic@PAGEOFF]
    movz w11, #0x5138
    movk w11, #0x5350, lsl #16
    cmp  w10, w11
    b.eq magic_ok
    adrp x0, str_err_m@PAGE
    add  x0, x0, str_err_m@PAGEOFF
    bl   _printf
    mov  w0, #1
    b    exit_m

magic_ok:
    sub  x23, x22, #36
    mov  x0, x23
    bl   _malloc
    adrp x9, p_model_buf@PAGE
    str  x0, [x9, p_model_buf@PAGEOFF]
    mov  x24, x0                        // cursor
    mov  x1, #1
    mov  x2, x23
    mov  x3, x21
    bl   _fread
    mov  x0, x21
    bl   _fclose

    // Derived dims
    adrp x9, cfg_dim@PAGE
    ldr  w10, [x9, cfg_dim@PAGEOFF]     // dim
    adrp x9, cfg_heads@PAGE
    ldr  w11, [x9, cfg_heads@PAGEOFF]
    adrp x9, cfg_kv_heads@PAGE
    ldr  w12, [x9, cfg_kv_heads@PAGEOFF]
    udiv w13, w10, w11                  // head_dim
    mul  w14, w13, w12                  // kv_dim
    udiv w15, w11, w12                  // kv_mul
    adrp x9, cfg_head_dim@PAGE
    str  w13, [x9, cfg_head_dim@PAGEOFF]
    adrp x9, cfg_kv_dim@PAGE
    str  w14, [x9, cfg_kv_dim@PAGEOFF]
    adrp x9, cfg_kv_mul@PAGE
    str  w15, [x9, cfg_kv_mul@PAGEOFF]

    // Print config
    ucvtf d0, x23
    mov  x9, #1048576
    ucvtf d1, x9
    fdiv d0, d0, d1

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
    ldr  w10, [x9, #28]                 // cfg_experts
    str  x10, [sp, #48]
    str  d0,  [sp, #56]
    adrp x0, str_cfg@PAGE
    add  x0, x0, str_cfg@PAGEOFF
    bl   _printf
    add  sp, sp, #64

    // Map pointers inside p_model_buf (x24 = cursor)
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
    adrp x9, cfg_experts@PAGE
    ldr  w15, [x9, cfg_experts@PAGEOFF] // experts

    // Block byte sizes: rows * cols + rows * 4
    uxtw x0, w10
    uxtw x1, w11
    uxtw x2, w14
    // sz_wq_blk = dim*dim + dim*4
    mul  x3, x0, x0
    add  x3, x3, x0, lsl #2
    adrp x9, sz_wq_blk@PAGE
    str  x3, [x9, sz_wq_blk@PAGEOFF]
    // sz_wk_blk = kv_dim*dim + kv_dim*4
    mul  x4, x2, x0
    add  x4, x4, x2, lsl #2
    adrp x9, sz_wk_blk@PAGE
    str  x4, [x9, sz_wk_blk@PAGEOFF]
    // sz_w1_blk = hidden*dim + hidden*4
    mul  x5, x1, x0
    add  x5, x5, x1, lsl #2
    adrp x9, sz_w1_blk@PAGE
    str  x5, [x9, sz_w1_blk@PAGEOFF]
    // sz_w2_blk = dim*hidden + dim*4
    mul  x6, x0, x1
    add  x6, x6, x0, lsl #2
    adrp x9, sz_w2_blk@PAGE
    str  x6, [x9, sz_w2_blk@PAGEOFF]

    // tok_emb: vocab * dim * 4
    adrp x9, w_tok_emb@PAGE
    str  x24, [x9, w_tok_emb@PAGEOFF]
    uxtw x7, w13
    mul  x7, x7, x0
    add  x24, x24, x7, lsl #2

    // rms_att: layers * dim * 4
    adrp x9, w_rms_att@PAGE
    str  x24, [x9, w_rms_att@PAGEOFF]
    uxtw x7, w12
    mul  x7, x7, x0
    add  x24, x24, x7, lsl #2

    // wq, wk, wv, wo
    adrp x9, w_wq@PAGE
    str  x24, [x9, w_wq@PAGEOFF]
    uxtw x7, w12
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

    // rms_ffn: layers * dim * 4
    adrp x9, w_rms_ffn@PAGE
    str  x24, [x9, w_rms_ffn@PAGEOFF]
    mul  x16, x7, x0
    add  x24, x24, x16, lsl #2

    // router (only if experts > 1): layers * experts * dim * 4
    cmp  w15, #1
    b.le no_router
    adrp x9, w_router@PAGE
    str  x24, [x9, w_router@PAGEOFF]
    uxtw x16, w15
    mul  x16, x16, x7
    mul  x16, x16, x0
    add  x24, x24, x16, lsl #2
no_router:
    // w1, w2, w3: layers * experts blocks
    uxtw x16, w15
    mul  x16, x16, x7                   // layers * experts

    adrp x9, w_w1@PAGE
    str  x24, [x9, w_w1@PAGEOFF]
    madd x24, x16, x5, x24

    adrp x9, w_w2@PAGE
    str  x24, [x9, w_w2@PAGEOFF]
    madd x24, x16, x6, x24

    adrp x9, w_w3@PAGE
    str  x24, [x9, w_w3@PAGEOFF]
    madd x24, x16, x5, x24

    // rms_final: dim * 4
    adrp x9, w_rms_final@PAGE
    str  x24, [x9, w_rms_final@PAGEOFF]
    add  x24, x24, x0, lsl #2

    // wcls: (vocab, dim) Q8 block
    adrp x9, w_wcls@PAGE
    str  x24, [x9, w_wcls@PAGEOFF]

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

    // st_qx: max(dim, hidden) + 64 bytes
    cmp  w21, w22
    csel w0, w21, w22, gt
    add  w0, w0, #64
    uxtw x0, w0
    mov  x1, #1
    bl   _calloc
    adrp x9, st_qx@PAGE
    str  x0, [x9, st_qx@PAGEOFF]

    adrp x9, cfg_experts@PAGE
    ldr  w0, [x9, cfg_experts@PAGEOFF]
    mov  x1, #4
    bl   _calloc
    adrp x9, st_rtr_log@PAGE
    str  x0, [x9, st_rtr_log@PAGEOFF]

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

    // Start timer
    adrp x0, tv_start@PAGE
    add  x0, x0, tv_start@PAGEOFF
    mov  x1, #0
    bl   _gettimeofday

    // Generation loop
    adrp x9, cfg_steps@PAGE
    ldr  w21, [x9, cfg_steps@PAGEOFF]
    adrp x9, cfg_n_prompt@PAGE
    ldr  w22, [x9, cfg_n_prompt@PAGEOFF]
    adrp x23, prompt_toks@PAGE
    add  x23, x23, prompt_toks@PAGEOFF
    adrp x24, out_toks@PAGE
    add  x24, x24, out_toks@PAGEOFF

    ldr  w25, [x23, #0]
    mov  w26, #0
gen_l:
    cmp  w26, w21
    b.ge gen_d
    str  w25, [x24, w26, uxtw #2]
    mov  w0, w25
    mov  w1, w26
    bl   moe_tf_forward

    add  w9, w26, #1
    cmp  w9, w22
    b.ge g_am
    ldr  w25, [x23, w9, uxtw #2]
    b    g_nx
g_am:
    adrp x9, cfg_vocab@PAGE
    ldr  w10, [x9, cfg_vocab@PAGEOFF]
    ldr  s0, [x0, #0]
    mov  w25, #0
    mov  w11, #1
g_aml:
    cmp  w11, w10
    b.ge g_nx
    ldr  s1, [x0, w11, uxtw #2]
    fcmp s1, s0
    b.le 1f
    fmov s0, s1
    mov  w25, w11
1:
    add  w11, w11, #1
    b    g_aml
g_nx:
    add  w26, w26, #1
    b    gen_l

gen_d:
    adrp x0, tv_end@PAGE
    add  x0, x0, tv_end@PAGEOFF
    mov  x1, #0
    bl   _gettimeofday

    adrp x0, str_tok_hd@PAGE
    add  x0, x0, str_tok_hd@PAGEOFF
    bl   _printf
    mov  w26, #0
5:
    cmp  w26, w21
    b.ge 6f
    sub  sp, sp, #16
    ldr  w9, [x24, w26, uxtw #2]
    sxtw x9, w9
    str  x9, [sp, #0]
    adrp x0, str_tok_it@PAGE
    add  x0, x0, str_tok_it@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    add  w26, w26, #1
    b    5b
6:
    adrp x0, str_log_hd@PAGE
    add  x0, x0, str_log_hd@PAGEOFF
    bl   _printf
    adrp x9, st_logits@PAGE
    ldr  x24, [x9, st_logits@PAGEOFF]
    adrp x9, cfg_vocab@PAGE
    ldr  w22, [x9, cfg_vocab@PAGEOFF]
    cmp  w22, #8
    b.le 7f
    mov  w22, #8
7:
    mov  w26, #0
8:
    cmp  w26, w22
    b.ge 9f
    sub  sp, sp, #16
    ldr  s0, [x24, w26, uxtw #2]
    fcvt d0, s0
    str  d0, [sp, #0]
    adrp x0, str_log_it@PAGE
    add  x0, x0, str_log_it@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    add  w26, w26, #1
    b    8b
9:
    adrp x9,  tv_start@PAGE
    add  x9,  x9, tv_start@PAGEOFF
    adrp x10, tv_end@PAGE
    add  x10, x10, tv_end@PAGEOFF
    ldr  x11, [x9,  #0]
    ldr  w12, [x9,  #8]
    ldr  x13, [x10, #0]
    ldr  w14, [x10, #8]
    sub  x13, x13, x11
    sxtw x12, w12
    sxtw x14, w14
    sub  x14, x14, x12
    scvtf d0, x13
    scvtf d1, x14
    adrp x9, const_1e6@PAGE
    ldr  d2, [x9, const_1e6@PAGEOFF]
    fdiv d1, d1, d2
    fadd d0, d0, d1
    ucvtf d3, w21
    fdiv d3, d3, d0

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
exit_m:
    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret
