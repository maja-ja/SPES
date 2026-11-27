// ============================================================================
// SPES Stage 2B — Multi-MB Pure Native ARM64 + 16-Wide Unrolled NEON AI
//
// Scale: 1,579,532 float32 parameters (6.03 MB weights, 38.2 MB dataset)
// Pipeline:
//   Input x[2048]
//     -> [Encoder: 2048 -> 512, LeakyReLU]   (4.00 MB)  解讀編碼
//     -> Latent Intention z0[512]
//     -> [ResCore1: 512 -> 512 + skip]       (1.00 MB)  純 ARM64 核心 1
//     -> Latent z1[512]
//     -> [ResCore2: 512 -> 512 + skip]       (1.00 MB)  純 ARM64 核心 2
//     -> Latent Result z2[512]
//     -> [Decoder: 512 -> 12, Softmax]       (0.02 MB)  解讀解碼
//
// Optimizations:
//   - 4x unrolled NEON (16 floats/iter) saturating Apple Silicon 4x FMA pipes
//   - Fused Weight-Decay + SGD update in single NEON memory pass
//   - Heap-allocated weight tensors (scales cleanly to 100+ MB / GB)
// ============================================================================

.global _main
.p2align 2

.equ IN_DIM,    2048
.equ Z_DIM,     512
.equ N_CLASSES, 12
.equ EPOCHS,    12

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_lr_decay: .float 0.90
const_wd:       .float 0.0004           // L2 weight decay coefficient
const_leaky:    .float 0.1
const_one:      .float 1.0
const_hundred:  .float 100.0
const_half:     .float 0.5
const_inv_24:   .float 5.9604645e-8
const_scale_e:  .float 0.06             // ~sqrt(2/2048)*2
const_scale_c:  .float 0.08             // ~sqrt(2/512)*1.3
const_scale_d:  .float 0.10
const_eps:      .float 1.0e-7

.section __TEXT,__cstring
str_path:    .asciz "data/method_2048.bin"
str_mode:    .asciz "rb"
str_err_f:   .asciz "ERROR: cannot open data/method_2048.bin\n"
str_banner:  .asciz "=== SPES Stage 2B: Multi-MB Native ARM64 + 16-Wide NEON AI ===\n"
str_meta:    .asciz "Weights: 6.03 MB (1,579,532 f32 params) | Pipeline: 2048 -> z(512) -> Core1(512) -> Core2(512) -> 12\n"
str_data:    .asciz "Dataset: train=%u, test=%u, in_dim=%u, classes=%u (38.2 MB)\n"
str_hdr:     .asciz "epoch | train_loss | train_acc | test_loss | test_acc\n"
str_sep:     .asciz "------+------------+-----------+-----------+----------\n"
str_row:     .asciz "%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n"
str_done:    .asciz "\nDone! Best test_acc = %.2f%% (Majority baseline = 28.94%%)\n"

// ----------------------------------------------------------------------------
// Mutable scalar & pointer state
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
rng_state:   .word 0x53504553
cur_lr:      .float 0.035
cur_decay:   .float 0.999986            // 1.0 - cur_lr * wd
best_acc:    .float 0.0
hdr_n_train: .word 0
hdr_n_test:  .word 0
hdr_in_dim:  .word 0
hdr_n_cls:   .word 0

.p2align 3
ptr_X:       .quad 0
ptr_Y:       .quad 0
// Heap-allocated weight pointers (scales cleanly to MB/GB)
p_enc_w:     .quad 0                    // 512 * 2048 * 4 = 4,194,304 B
p_enc_b:     .quad 0                    // 512 * 4        =     2,048 B
p_c1_w:      .quad 0                    // 512 * 512 * 4  = 1,048,576 B
p_c1_b:      .quad 0                    // 512 * 4        =     2,048 B
p_c2_w:      .quad 0                    // 512 * 512 * 4  = 1,048,576 B
p_c2_b:      .quad 0                    // 512 * 4        =     2,048 B
p_dec_w:     .quad 0                    // 12 * 512 * 4   =    24,576 B
p_dec_b:     .quad 0                    // 12 * 4         =        48 B

// ----------------------------------------------------------------------------
// Small activation & gradient buffers in BSS (16-byte aligned, fits in L1)
// ----------------------------------------------------------------------------
.section __DATA,__bss
.p2align 4
buf_z0_pre:  .space 2048                // 512 floats
buf_z0:      .space 2048
buf_c1_pre:  .space 2048
buf_z1:      .space 2048
buf_c2_pre:  .space 2048
buf_z2:      .space 2048
buf_logits:  .space 48                  // 12 floats
buf_probs:   .space 48

.p2align 4
buf_d_log:   .space 48
buf_d_z2:    .space 2048
buf_d_c2pre: .space 2048
buf_d_z1:    .space 2048
buf_d_c1pre: .space 2048
buf_d_z0:    .space 2048

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// 16-wide unrolled NEON dot product: dot_neon16(x0 = a, x1 = b, w2 = n) -> s0
// Uses 4 independent accumulators (v0..v3) to saturate Apple Silicon FMA pipes.
// n must be a positive multiple of 16.
// ----------------------------------------------------------------------------
dot_neon16:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
1:
    ldp  q4,  q5,  [x0], #32
    ldp  q16, q17, [x1], #32
    fmla v0.4s, v4.4s, v16.4s
    fmla v1.4s, v5.4s, v17.4s

    ldp  q6,  q7,  [x0], #32
    ldp  q18, q19, [x1], #32
    fmla v2.4s, v6.4s, v18.4s
    fmla v3.4s, v7.4s, v19.4s

    subs w2, w2, #16
    b.gt 1b

    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret

// ----------------------------------------------------------------------------
// 16-wide unrolled NEON AXPY: axpy_neon16(x0 = dst, x1 = src, s0 = alpha, w2 = n)
// dst[i] += alpha * src[i]  (n multiple of 16)
// ----------------------------------------------------------------------------
axpy_neon16:
    dup  v20.4s, v0.s[0]
1:
    ldp  q4,  q5,  [x0]
    ldp  q16, q17, [x1], #32
    fmla v4.4s, v16.4s, v20.4s
    fmla v5.4s, v17.4s, v20.4s
    stp  q4,  q5,  [x0], #32

    ldp  q6,  q7,  [x0]
    ldp  q18, q19, [x1], #32
    fmla v6.4s, v18.4s, v20.4s
    fmla v7.4s, v19.4s, v20.4s
    stp  q6,  q7,  [x0], #32

    subs w2, w2, #16
    b.gt 1b
    ret

// ----------------------------------------------------------------------------
// 16-wide Fused Weight-Decay + AXPY:
// axpy_wd_neon16(x0 = dst, x1 = src, s0 = alpha, s1 = decay, w2 = n)
// dst[i] = dst[i] * decay + alpha * src[i]  (single memory pass!)
// ----------------------------------------------------------------------------
axpy_wd_neon16:
    dup  v20.4s, v0.s[0]                // alpha
    dup  v21.4s, v1.s[0]                // decay
1:
    ldp  q4,  q5,  [x0]
    ldp  q16, q17, [x1], #32
    fmul v4.4s, v4.4s, v21.4s
    fmul v5.4s, v5.4s, v21.4s
    fmla v4.4s, v16.4s, v20.4s
    fmla v5.4s, v17.4s, v20.4s
    stp  q4,  q5,  [x0], #32

    ldp  q6,  q7,  [x0]
    ldp  q18, q19, [x1], #32
    fmul v6.4s, v6.4s, v21.4s
    fmul v7.4s, v7.4s, v21.4s
    fmla v6.4s, v18.4s, v20.4s
    fmla v7.4s, v19.4s, v20.4s
    stp  q6,  q7,  [x0], #32

    subs w2, w2, #16
    b.gt 1b
    ret

// ----------------------------------------------------------------------------
// alloc_init_rand(x0 = count_floats, s0 = scale) -> x0 = allocated ptr
// ----------------------------------------------------------------------------
alloc_init_rand:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  d8,  [sp, #32]
    mov  x29, sp

    mov  x19, x0                        // count
    fmov s8,  s0                        // scale

    mov  x1, #4
    bl   _calloc                        // calloc(count, 4)
    mov  x20, x0                        // base ptr

    adrp x9,  rng_state@PAGE
    add  x9,  x9,  rng_state@PAGEOFF
    ldr  w10, [x9]
    adrp x11, const_inv_24@PAGE
    ldr  s2,  [x11, const_inv_24@PAGEOFF]
    adrp x11, const_half@PAGE
    ldr  s3,  [x11, const_half@PAGEOFF]

    mov  x12, x20
    mov  x13, x19
1:
    eor  w10, w10, w10, lsl #13
    eor  w10, w10, w10, lsr #17
    eor  w10, w10, w10, lsl #5
    lsr  w14, w10, #8
    ucvtf s0, w14
    fmul s0, s0, s2
    fsub s0, s0, s3
    fmul s0, s0, s8
    str  s0, [x12], #4
    subs x13, x13, #1
    b.ne 1b

    str  w10, [x9]
    mov  x0, x20

    ldr  d8,  [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// init_network() — allocates 6.03 MB weights on heap and initializes
// ----------------------------------------------------------------------------
init_network:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp

    // Encoder W: 512 * 2048 = 1,048,576 floats (4.00 MB)
    mov  x0, #1048576
    adrp x9, const_scale_e@PAGE
    ldr  s0, [x9, const_scale_e@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_enc_w@PAGE
    str  x0, [x9, p_enc_w@PAGEOFF]

    mov  x0, #Z_DIM
    mov  x1, #4
    bl   _calloc
    adrp x9, p_enc_b@PAGE
    str  x0, [x9, p_enc_b@PAGEOFF]

    // ResCore1 W: 512 * 512 = 262,144 floats (1.00 MB)
    mov  x0, #262144
    adrp x9, const_scale_c@PAGE
    ldr  s0, [x9, const_scale_c@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_c1_w@PAGE
    str  x0, [x9, p_c1_w@PAGEOFF]

    mov  x0, #Z_DIM
    mov  x1, #4
    bl   _calloc
    adrp x9, p_c1_b@PAGE
    str  x0, [x9, p_c1_b@PAGEOFF]

    // ResCore2 W: 512 * 512 = 262,144 floats (1.00 MB)
    mov  x0, #262144
    adrp x9, const_scale_c@PAGE
    ldr  s0, [x9, const_scale_c@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_c2_w@PAGE
    str  x0, [x9, p_c2_w@PAGEOFF]

    mov  x0, #Z_DIM
    mov  x1, #4
    bl   _calloc
    adrp x9, p_c2_b@PAGE
    str  x0, [x9, p_c2_b@PAGEOFF]

    // Decoder W: 12 * 512 = 6,144 floats (24 KB)
    mov  x0, #6144
    adrp x9, const_scale_d@PAGE
    ldr  s0, [x9, const_scale_d@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_dec_w@PAGE
    str  x0, [x9, p_dec_w@PAGEOFF]

    mov  x0, #N_CLASSES
    mov  x1, #4
    bl   _calloc
    adrp x9, p_dec_b@PAGE
    str  x0, [x9, p_dec_b@PAGEOFF]

    ldp  x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// rescore_forward(x0=W, x1=b, x2=in_z, x3=pre_out, x4=out_z)
// Computes out_z[j] = in_z[j] + LeakyReLU(dot(W[j], in_z) + b[j]) for j=0..511
// ----------------------------------------------------------------------------
rescore_forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // W
    mov  x20, x1                        // b
    mov  x21, x2                        // in_z
    mov  x22, x3                        // pre_out
    mov  x23, x4                        // out_z
    adrp x9, const_leaky@PAGE
    ldr  s8, [x9, const_leaky@PAGEOFF]
    fmov s9, wzr

    mov  w24, #0
1:
    mov  x0, x19
    mov  x1, x21
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x20, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]         // pre_out[j]

    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt                // LeakyReLU
    ldr  s4, [x21, x24, lsl #2]         // residual skip in_z[j]
    fadd s3, s3, s4
    str  s3, [x23, x24, lsl #2]         // out_z[j]

    add  x19, x19, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 1b

    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// rescore_backward(x0=W, x1=b, x2=in_z, x3=pre, x4=d_out, x5=d_pre, x6=d_in)
// Computes d_in = d_out + W^T @ d_pre, updates W (with fused WD) & b
// ----------------------------------------------------------------------------
rescore_backward:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  x19, x0                        // W
    mov  x20, x1                        // b
    mov  x21, x2                        // in_z
    mov  x22, x3                        // pre
    mov  x23, x4                        // d_out
    mov  x25, x5                        // d_pre
    mov  x26, x6                        // d_in

    adrp x9,  const_leaky@PAGE
    ldr  s16, [x9, const_leaky@PAGEOFF]
    fmov s17, wzr

    // d_in = d_out (skip path); d_pre = d_out * LeakyReLU'(pre)
    mov  w24, #0
1:
    ldr  s0, [x23, x24, lsl #2]
    str  s0, [x26, x24, lsl #2]         // d_in[j] = d_out[j]
    ldr  s1, [x22, x24, lsl #2]         // pre[j]
    fmul s2, s0, s16
    fcmp s1, s17
    fcsel s0, s0, s2, gt
    str  s0, [x25, x24, lsl #2]         // d_pre[j]
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 1b

    adrp x9, cur_lr@PAGE
    ldr  s8, [x9, cur_lr@PAGEOFF]
    adrp x9, cur_decay@PAGE
    ldr  s9, [x9, cur_decay@PAGEOFF]

    mov  w24, #0
2:
    ldr  s0, [x25, x24, lsl #2]         // d_pre[j]
    mov  x0, x26                        // d_in += d_pre[j] * W[j]
    mov  x1, x19
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x25, x24, lsl #2]
    fmul s1, s8, s0                     // lr * d_pre[j]
    ldr  s2, [x20, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x20, x24, lsl #2]         // b[j] -= lr * d_pre[j]

    fneg s0, s1                         // alpha = -lr * d_pre[j]
    fmov s1, s9                         // decay
    mov  x0, x19                        // W[j] = W[j]*decay + alpha * in_z
    mov  x1, x21
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    add  x19, x19, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 2b

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// forward(x0 = ptr to x[2048]) -> w0 = argmax class id
// ----------------------------------------------------------------------------
forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // x ptr
    adrp x9, const_leaky@PAGE
    ldr  s8, [x9, const_leaky@PAGEOFF]
    fmov s9, wzr

    // 1. Encoder: 2048 -> 512
    adrp x9,  p_enc_w@PAGE
    ldr  x20, [x9, p_enc_w@PAGEOFF]
    adrp x9,  p_enc_b@PAGE
    ldr  x21, [x9, p_enc_b@PAGEOFF]
    adrp x22, buf_z0_pre@PAGE
    add  x22, x22, buf_z0_pre@PAGEOFF
    adrp x23, buf_z0@PAGE
    add  x23, x23, buf_z0@PAGEOFF

    mov  w24, #0
enc_f:
    mov  x0, x20
    mov  x1, x19
    mov  w2, #IN_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]
    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt
    str  s3, [x23, x24, lsl #2]
    add  x20, x20, #(IN_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt enc_f

    // 2. ResCore1: z0 -> z1
    adrp x9, p_c1_w@PAGE
    ldr  x0, [x9, p_c1_w@PAGEOFF]
    adrp x9, p_c1_b@PAGE
    ldr  x1, [x9, p_c1_b@PAGEOFF]
    mov  x2, x23                        // buf_z0
    adrp x3, buf_c1_pre@PAGE
    add  x3, x3, buf_c1_pre@PAGEOFF
    adrp x4, buf_z1@PAGE
    add  x4, x4, buf_z1@PAGEOFF
    bl   rescore_forward

    // 3. ResCore2: z1 -> z2
    adrp x9, p_c2_w@PAGE
    ldr  x0, [x9, p_c2_w@PAGEOFF]
    adrp x9, p_c2_b@PAGE
    ldr  x1, [x9, p_c2_b@PAGEOFF]
    adrp x2, buf_z1@PAGE
    add  x2, x2, buf_z1@PAGEOFF
    adrp x3, buf_c2_pre@PAGE
    add  x3, x3, buf_c2_pre@PAGEOFF
    adrp x4, buf_z2@PAGE
    add  x4, x4, buf_z2@PAGEOFF
    bl   rescore_forward

    // 4. Decoder: z2[512] -> logits[12]
    adrp x9,  p_dec_w@PAGE
    ldr  x20, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x21, [x9, p_dec_b@PAGEOFF]
    adrp x19, buf_z2@PAGE
    add  x19, x19, buf_z2@PAGEOFF
    adrp x22, buf_logits@PAGE
    add  x22, x22, buf_logits@PAGEOFF

    mov  w24, #0
dec_f:
    mov  x0, x20
    mov  x1, x19
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt dec_f

    // 5. Softmax + argmax
    ldr  s8, [x22, #0]
    mov  w23, #0
    mov  w24, #1
sm_max:
    ldr  s0, [x22, x24, lsl #2]
    fcmp s0, s8
    b.le 1f
    fmov s8, s0
    mov  w23, w24
1:
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_max

    adrp x21, buf_probs@PAGE
    add  x21, x21, buf_probs@PAGEOFF
    fmov s9, wzr
    mov  w24, #0
sm_exp:
    ldr  s0, [x22, x24, lsl #2]
    fsub s0, s0, s8
    bl   _expf
    str  s0, [x21, x24, lsl #2]
    fadd s9, s9, s0
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_exp

    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s9, s1, s9
    mov  w24, #0
sm_norm:
    ldr  s0, [x21, x24, lsl #2]
    fmul s0, s0, s9
    str  s0, [x21, x24, lsl #2]
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_norm

    mov  w0, w23

    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// train_sample(x0 = x ptr, w1 = target) -> s0 = CE loss, w0 = correct(0/1)
// ----------------------------------------------------------------------------
train_sample:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  x19, x0                        // x ptr
    mov  w20, w1                        // target

    bl   forward
    cmp  w0, w20
    cset w25, eq                        // is_correct

    // CE loss
    adrp x21, buf_probs@PAGE
    add  x21, x21, buf_probs@PAGEOFF
    ldr  s0, [x21, x20, lsl #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fneg s8, s0                         // s8 = loss

    // d_log[c] = probs[c] - (c == y)
    adrp x22, buf_d_log@PAGE
    add  x22, x22, buf_d_log@PAGEOFF
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    mov  w24, #0
1:
    ldr  s0, [x21, x24, lsl #2]
    cmp  w24, w20
    b.ne 2f
    fsub s0, s0, s1
2:
    str  s0, [x22, x24, lsl #2]
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 1b

    // Zero buf_d_z2[0..511]
    adrp x23, buf_d_z2@PAGE
    add  x23, x23, buf_d_z2@PAGEOFF
    mov  x0, x23
    mov  w1, #Z_DIM
    movi v0.4s, #0
3:
    stp  q0, q0, [x0], #32
    subs w1, w1, #8
    b.gt 3b

    // --- Backprop Decoder (512 -> 12) ---
    adrp x9,  p_dec_w@PAGE
    ldr  x21, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x26, [x9, p_dec_b@PAGEOFF]
    adrp x20, buf_z2@PAGE
    add  x20, x20, buf_z2@PAGEOFF
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
dec_b:
    ldr  s0, [x22, x24, lsl #2]         // d_log[c]
    mov  x0, x23                        // d_z2 += d_log[c] * dec_w[c]
    mov  x1, x21
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x22, x24, lsl #2]
    fmul s1, s9, s0
    ldr  s2, [x26, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x26, x24, lsl #2]

    fneg s0, s1
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  x0, x21
    mov  x1, x20                        // buf_z2
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    add  x21, x21, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt dec_b

    // --- Backprop ResCore2 (z1 -> z2) ---
    adrp x9, p_c2_w@PAGE
    ldr  x0, [x9, p_c2_w@PAGEOFF]
    adrp x9, p_c2_b@PAGE
    ldr  x1, [x9, p_c2_b@PAGEOFF]
    adrp x2, buf_z1@PAGE
    add  x2, x2, buf_z1@PAGEOFF
    adrp x3, buf_c2_pre@PAGE
    add  x3, x3, buf_c2_pre@PAGEOFF
    mov  x4, x23                        // buf_d_z2
    adrp x5, buf_d_c2pre@PAGE
    add  x5, x5, buf_d_c2pre@PAGEOFF
    adrp x6, buf_d_z1@PAGE
    add  x6, x6, buf_d_z1@PAGEOFF
    bl   rescore_backward

    // --- Backprop ResCore1 (z0 -> z1) ---
    adrp x9, p_c1_w@PAGE
    ldr  x0, [x9, p_c1_w@PAGEOFF]
    adrp x9, p_c1_b@PAGE
    ldr  x1, [x9, p_c1_b@PAGEOFF]
    adrp x2, buf_z0@PAGE
    add  x2, x2, buf_z0@PAGEOFF
    adrp x3, buf_c1_pre@PAGE
    add  x3, x3, buf_c1_pre@PAGEOFF
    adrp x4, buf_d_z1@PAGE
    add  x4, x4, buf_d_z1@PAGEOFF
    adrp x5, buf_d_c1pre@PAGE
    add  x5, x5, buf_d_c1pre@PAGEOFF
    adrp x6, buf_d_z0@PAGE
    add  x6, x6, buf_d_z0@PAGEOFF
    bl   rescore_backward

    // --- Backprop Encoder (2048 -> 512) ---
    adrp x9,  p_enc_w@PAGE
    ldr  x21, [x9, p_enc_w@PAGEOFF]
    adrp x9,  p_enc_b@PAGE
    ldr  x26, [x9, p_enc_b@PAGEOFF]
    adrp x20, buf_d_z0@PAGE
    add  x20, x20, buf_d_z0@PAGEOFF
    adrp x22, buf_z0_pre@PAGE
    add  x22, x22, buf_z0_pre@PAGEOFF
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
enc_b:
    ldr  s0, [x20, x24, lsl #2]         // d_z0[j]
    ldr  s1, [x22, x24, lsl #2]         // z0_pre[j]
    adrp x9, const_leaky@PAGE
    ldr  s2, [x9, const_leaky@PAGEOFF]
    fmul s3, s0, s2
    fmov s4, wzr
    fcmp s1, s4
    fcsel s0, s0, s3, gt                // d_z0pre[j]

    fmul s1, s9, s0
    ldr  s2, [x26, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x26, x24, lsl #2]

    fneg s0, s1
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  x0, x21
    mov  x1, x19                        // x[2048]
    mov  w2, #IN_DIM
    bl   axpy_wd_neon16

    add  x21, x21, #(IN_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt enc_b

    fmov s0, s8
    mov  w0, w25

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// eval_range(w0 = start_idx, w1 = count) -> s0 = avg_loss, s1 = acc_pct
// ----------------------------------------------------------------------------
eval_range:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  w19, w0
    add  w20, w0, w1
    mov  w24, w1
    mov  w23, #0
    fmov s8,  wzr

    adrp x9, ptr_X@PAGE
    ldr  x21, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x22, [x9, ptr_Y@PAGEOFF]

ev_loop:
    // IN_DIM * 4 = 2048 * 4 = 8192 = 1 << 13
    uxtw x9, w19
    add  x0, x21, x9, lsl #13
    bl   forward

    ldr  w1, [x22, w19, uxtw #2]
    cmp  w0, w1
    b.ne 1f
    add  w23, w23, #1
1:
    adrp x9, buf_probs@PAGE
    add  x9, x9, buf_probs@PAGEOFF
    ldr  s0, [x9, x1, lsl #2]
    adrp x10, const_eps@PAGE
    ldr  s1, [x10, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fsub s8, s8, s0

    add  w19, w19, #1
    cmp  w19, w20
    b.lt ev_loop

    ucvtf s2, w24
    fdiv  s0, s8, s2
    ucvtf s3, w23
    adrp  x9, const_hundred@PAGE
    ldr   s4, [x9, const_hundred@PAGEOFF]
    fmul  s3, s3, s4
    fdiv  s1, s3, s2

    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// _main()
// ----------------------------------------------------------------------------
_main:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    adrp x0, str_banner@PAGE
    add  x0, x0, str_banner@PAGEOFF
    bl   _printf
    adrp x0, str_meta@PAGE
    add  x0, x0, str_meta@PAGEOFF
    bl   _printf

    adrp x0, str_path@PAGE
    add  x0, x0, str_path@PAGEOFF
    adrp x1, str_mode@PAGE
    add  x1, x1, str_mode@PAGEOFF
    bl   _fopen
    cbnz x0, file_ok

    adrp x0, str_err_f@PAGE
    add  x0, x0, str_err_f@PAGEOFF
    bl   _printf
    mov  w0, #1
    b    exit_main

file_ok:
    mov  x19, x0

    adrp x0, hdr_n_train@PAGE
    add  x0, x0, hdr_n_train@PAGEOFF
    mov  x1, #4
    mov  x2, #4
    mov  x3, x19
    bl   _fread

    adrp x9, hdr_n_train@PAGE
    add  x9, x9, hdr_n_train@PAGEOFF
    ldr  w20, [x9, #0]                  // n_train
    ldr  w21, [x9, #4]                  // n_test
    ldr  w22, [x9, #8]                  // in_dim
    ldr  w23, [x9, #12]                 // n_cls
    add  w24, w20, w21                  // n_total

    sub  sp, sp, #32
    uxtw x9, w20
    uxtw x10, w21
    uxtw x11, w22
    uxtw x12, w23
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    str  x12, [sp, #24]
    adrp x0, str_data@PAGE
    add  x0, x0, str_data@PAGEOFF
    bl   _printf
    add  sp, sp, #32

    // Allocate & read X (n_total * 8192 bytes)
    uxtw x0, w24
    lsl  x0, x0, #13
    bl   _malloc
    adrp x9, ptr_X@PAGE
    str  x0, [x9, ptr_X@PAGEOFF]
    mov  x1, #8192
    uxtw x2, w24
    mov  x3, x19
    bl   _fread

    // Allocate & read Y (n_total * 4 bytes)
    uxtw x0, w24
    lsl  x0, x0, #2
    bl   _malloc
    adrp x9, ptr_Y@PAGE
    str  x0, [x9, ptr_Y@PAGEOFF]
    mov  x1, #4
    uxtw x2, w24
    mov  x3, x19
    bl   _fread

    mov  x0, x19
    bl   _fclose

    bl   init_network

    adrp x0, str_hdr@PAGE
    add  x0, x0, str_hdr@PAGEOFF
    bl   _printf
    adrp x0, str_sep@PAGE
    add  x0, x0, str_sep@PAGEOFF
    bl   _printf

    mov  w19, #0                        // epoch
ep_loop:
    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]

    fmov s8, wzr
    mov  w24, #0
    sub  sp, sp, #16
    str  wzr, [sp, #0]

tr_loop:
    ldr  w9, [sp, #0]
    cmp  w9, w20
    b.ge tr_done

    uxtw x10, w9
    add  x0, x22, x10, lsl #13
    ldr  w1, [x23, x10, lsl #2]
    bl   train_sample
    fadd s8, s8, s0
    add  w24, w24, w0

    ldr  w9, [sp, #0]
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    tr_loop

tr_done:
    add  sp, sp, #16

    // Update lr & fused weight-decay factor: decay = 1.0 - lr * wd
    adrp x9,  cur_lr@PAGE
    add  x9,  x9, cur_lr@PAGEOFF
    ldr  s0,  [x9]
    adrp x10, const_lr_decay@PAGE
    ldr  s1,  [x10, const_lr_decay@PAGEOFF]
    fmul s0,  s0, s1
    str  s0,  [x9]
    adrp x10, const_wd@PAGE
    ldr  s2,  [x10, const_wd@PAGEOFF]
    adrp x10, const_one@PAGE
    ldr  s3,  [x10, const_one@PAGEOFF]
    fmsub s3, s0, s2, s3                // 1.0 - lr * wd
    adrp x10, cur_decay@PAGE
    str  s3,  [x10, cur_decay@PAGEOFF]

    // Evaluate every 2 epochs and last epoch
    tst  w19, #1
    b.eq do_print
    mov  w9, #(EPOCHS - 1)
    cmp  w19, w9
    b.ne next_ep

do_print:
    ucvtf s1, w20
    fdiv  s8, s8, s1                    // train_loss
    ucvtf s2, w24
    adrp  x9, const_hundred@PAGE
    ldr   s3, [x9, const_hundred@PAGEOFF]
    fmul  s2, s2, s3
    fdiv  s9, s2, s1                    // train_acc

    mov  w0, w20
    mov  w1, w21
    bl   eval_range                     // s0 = test_loss, s1 = test_acc

    // Track best_acc
    adrp x9, best_acc@PAGE
    add  x9, x9, best_acc@PAGEOFF
    ldr  s2, [x9]
    fcmp s1, s2
    b.le 1f
    str  s1, [x9]
1:
    sub  sp, sp, #48
    uxtw x9, w19
    fcvt d2, s0
    fcvt d3, s1
    fcvt d0, s8
    fcvt d1, s9
    str  x9, [sp, #0]
    str  d0, [sp, #8]
    str  d1, [sp, #16]
    str  d2, [sp, #24]
    str  d3, [sp, #32]
    adrp x0, str_row@PAGE
    add  x0, x0, str_row@PAGEOFF
    bl   _printf
    add  sp, sp, #48

next_ep:
    add  w19, w19, #1
    cmp  w19, #EPOCHS
    b.lt ep_loop

    adrp x9, best_acc@PAGE
    ldr  s0, [x9, best_acc@PAGEOFF]
    fcvt d0, s0
    sub  sp, sp, #16
    str  d0, [sp, #0]
    adrp x0, str_done@PAGE
    add  x0, x0, str_done@PAGEOFF
    bl   _printf
    add  sp, sp, #16

    mov  w0, #0
exit_main:
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret
