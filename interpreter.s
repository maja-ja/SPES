// ============================================================================
// SPES Stage 2 — Pure Native ARM64 + NEON Assembly Interpreter AI
//
// Pipeline:
//   Input x[512] (UTF-8 1-gram/2-gram byte hash features)
//     -> [Encoder: 512 -> 64, LeakyReLU]   (解讀 AI：編碼)
//     -> Latent Intention z[64]            (無語言意象空間)
//     -> [Residual Core: 64 -> 64]         (純 ARM64 執行核心)
//     -> Latent Result z_out[64]           (無語言執行結果)
//     -> [Decoder: 64 -> 12, Softmax]      (解讀 AI：解碼)
//     -> 12 Method Classes (Cross-Entropy Backprop + NEON SGD)
//
// 100% Pure Apple Silicon ARM64 Assembly with NEON 4-wide SIMD (fmla.4s).
// ============================================================================

.global _main
.p2align 2

.equ IN_DIM,    512
.equ Z_DIM,     64
.equ N_CLASSES, 12
.equ EPOCHS,    25

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_lr_init:  .float 0.05
const_lr_decay: .float 0.94
const_leaky:    .float 0.1
const_one:      .float 1.0
const_hundred:  .float 100.0
const_half:     .float 0.5
const_inv_24:   .float 5.9604645e-8
const_scale_e:  .float 0.12             // Encoder init scale (~sqrt(2/512)*2)
const_scale_c:  .float 0.20             // Core / Decoder init scale
const_eps:      .float 1.0e-7

.section __TEXT,__cstring
str_path:    .asciz "data/method.bin"
str_mode:    .asciz "rb"
str_err_f:   .asciz "ERROR: cannot open data/method.bin\n"
str_banner:  .asciz "=== SPES Stage 2: Native ARM64 + NEON Interpreter AI ===\n"
str_meta:    .asciz "Dataset: train=%u, test=%u, in_dim=%u, classes=%u | Pipeline: 512 -> z(64) -> Core(64) -> 12\n"
str_hdr:     .asciz "epoch | train_loss | train_acc | test_loss | test_acc\n"
str_sep:     .asciz "------+------------+-----------+-----------+----------\n"
str_row:     .asciz "%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n"
str_done:    .asciz "\nDone! Majority-class baseline = 28.94%%\n"

// ----------------------------------------------------------------------------
// Mutable scalar state
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
rng_state:   .word 0x53504553
cur_lr:      .float 0.05
hdr_n_train: .word 0
hdr_n_test:  .word 0
hdr_in_dim:  .word 0
hdr_n_cls:   .word 0
.p2align 3
ptr_X:       .quad 0
ptr_Y:       .quad 0

// ----------------------------------------------------------------------------
// Uninitialized network weights & activation buffers (16-byte aligned for NEON)
// ----------------------------------------------------------------------------
.section __DATA,__bss
.p2align 4
// Encoder: 512 -> 64
enc_w:      .space 131072               // 64 * 512 * 4 bytes
enc_b:      .space 256                  // 64 * 4 bytes
// Residual Core: 64 -> 64
core_w:     .space 16384                // 64 * 64 * 4 bytes
core_b:     .space 256                  // 64 * 4 bytes
// Decoder: 64 -> 12
dec_w:      .space 3072                 // 12 * 64 * 4 bytes
dec_b:      .space 48                   // 12 * 4 bytes

.p2align 4
// Forward activation buffers
buf_z_pre:  .space 256                  // 64 floats
buf_z:      .space 256                  // 64 floats (Latent Intention z)
buf_c_pre:  .space 256                  // 64 floats
buf_zout:   .space 256                  // 64 floats (Latent Result z')
buf_logits: .space 48                   // 12 floats
buf_probs:  .space 48                   // 12 floats

.p2align 4
// Backward gradient buffers
buf_d_log:  .space 48                   // 12 floats
buf_d_zout: .space 256                  // 64 floats
buf_d_cpre: .space 256                  // 64 floats
buf_d_z:    .space 256                  // 64 floats

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// NEON 4-wide dot product: dot_neon(x0 = a, x1 = b, w2 = n) -> s0
// n must be a positive multiple of 4.
// ----------------------------------------------------------------------------
dot_neon:
    movi v0.4s, #0
1:
    ld1  {v1.4s}, [x0], #16
    ld1  {v2.4s}, [x1], #16
    fmla v0.4s, v1.4s, v2.4s
    subs w2, w2, #4
    b.gt 1b
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret

// ----------------------------------------------------------------------------
// NEON 4-wide AXPY: axpy_neon(x0 = dst, x1 = src, s0 = alpha, w2 = n)
// Computes dst[i] += alpha * src[i] for i in 0..n-1 (n multiple of 4).
// ----------------------------------------------------------------------------
axpy_neon:
    dup  v3.4s, v0.s[0]
1:
    ld1  {v1.4s}, [x0]
    ld1  {v2.4s}, [x1], #16
    fmla v1.4s, v2.4s, v3.4s
    st1  {v1.4s}, [x0], #16
    subs w2, w2, #4
    b.gt 1b
    ret

// ----------------------------------------------------------------------------
// rand_scaled(s0 = scale) -> s0 in [-0.5*scale, +0.5*scale)
// ----------------------------------------------------------------------------
rand_scaled:
    adrp x9, rng_state@PAGE
    add  x9, x9, rng_state@PAGEOFF
    ldr  w10, [x9]
    eor  w10, w10, w10, lsl #13
    eor  w10, w10, w10, lsr #17
    eor  w10, w10, w10, lsl #5
    str  w10, [x9]

    lsr  w10, w10, #8
    ucvtf s1, w10
    adrp x11, const_inv_24@PAGE
    ldr  s2, [x11, const_inv_24@PAGEOFF]
    fmul s1, s1, s2
    adrp x11, const_half@PAGE
    ldr  s2, [x11, const_half@PAGEOFF]
    fsub s1, s1, s2
    fmul s0, s1, s0
    ret

// ----------------------------------------------------------------------------
// init_buf_rand(x0 = ptr, w1 = count, s0 = scale)
// ----------------------------------------------------------------------------
init_buf_rand:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  d8,  [sp, #32]
    mov  x29, sp

    mov  x19, x0
    mov  w20, w1
    fmov s8,  s0
1:
    fmov s0, s8
    bl   rand_scaled
    str  s0, [x19], #4
    subs w20, w20, #1
    b.ne 1b

    ldr  d8,  [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// init_network()
// ----------------------------------------------------------------------------
init_network:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp

    // Encoder weights: 64 * 512 = 32768
    adrp x0, enc_w@PAGE
    add  x0, x0, enc_w@PAGEOFF
    mov  w1, #32768
    adrp x9, const_scale_e@PAGE
    ldr  s0, [x9, const_scale_e@PAGEOFF]
    bl   init_buf_rand

    // Core weights: 64 * 64 = 4096
    adrp x0, core_w@PAGE
    add  x0, x0, core_w@PAGEOFF
    mov  w1, #4096
    adrp x9, const_scale_c@PAGE
    ldr  s0, [x9, const_scale_c@PAGEOFF]
    bl   init_buf_rand

    // Decoder weights: 12 * 64 = 768
    adrp x0, dec_w@PAGE
    add  x0, x0, dec_w@PAGEOFF
    mov  w1, #768
    adrp x9, const_scale_c@PAGE
    ldr  s0, [x9, const_scale_c@PAGEOFF]
    bl   init_buf_rand

    ldp  x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// forward(x0 = ptr to x[512]) -> w0 = argmax class id
// Populates buf_z_pre, buf_z, buf_c_pre, buf_zout, buf_logits, buf_probs
// ----------------------------------------------------------------------------
forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // save x ptr
    adrp x9,  const_leaky@PAGE
    ldr  s8,  [x9, const_leaky@PAGEOFF] // leaky = 0.1
    fmov s9,  wzr                       // 0.0

    // --- 1. Encoder: z_pre[j] = dot(enc_w[j], x) + enc_b[j]; z[j] = LeakyReLU ---
    adrp x20, enc_w@PAGE
    add  x20, x20, enc_w@PAGEOFF
    adrp x21, enc_b@PAGE
    add  x21, x21, enc_b@PAGEOFF
    adrp x22, buf_z_pre@PAGE
    add  x22, x22, buf_z_pre@PAGEOFF
    adrp x23, buf_z@PAGE
    add  x23, x23, buf_z@PAGEOFF

    mov  w24, #0
enc_fwd_loop:
    mov  x0, x20
    mov  x1, x19
    mov  w2, #IN_DIM
    bl   dot_neon                       // s0 = dot(enc_w[j], x)
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]         // z_pre[j]

    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt
    str  s3, [x23, x24, lsl #2]         // z[j]

    add  x20, x20, #(IN_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt enc_fwd_loop

    // --- 2. Residual Core: c_pre[j] = dot(core_w[j], z) + core_b[j] ---
    //        z_out[j] = z[j] + LeakyReLU(c_pre[j])
    adrp x20, core_w@PAGE
    add  x20, x20, core_w@PAGEOFF
    adrp x21, core_b@PAGE
    add  x21, x21, core_b@PAGEOFF
    adrp x22, buf_c_pre@PAGE
    add  x22, x22, buf_c_pre@PAGEOFF
    adrp x19, buf_zout@PAGE             // reuse x19 for buf_zout
    add  x19, x19, buf_zout@PAGEOFF

    mov  w24, #0
core_fwd_loop:
    mov  x0, x20
    mov  x1, x23                        // buf_z
    mov  w2, #Z_DIM
    bl   dot_neon
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]         // c_pre[j]

    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt                // act = LeakyReLU(c_pre[j])
    ldr  s4, [x23, x24, lsl #2]         // residual z[j]
    fadd s3, s3, s4                     // z_out[j] = z[j] + act
    str  s3, [x19, x24, lsl #2]

    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt core_fwd_loop

    // --- 3. Decoder: logits[c] = dot(dec_w[c], z_out) + dec_b[c] ---
    adrp x20, dec_w@PAGE
    add  x20, x20, dec_w@PAGEOFF
    adrp x21, dec_b@PAGE
    add  x21, x21, dec_b@PAGEOFF
    adrp x22, buf_logits@PAGE
    add  x22, x22, buf_logits@PAGEOFF

    mov  w24, #0
dec_fwd_loop:
    mov  x0, x20
    mov  x1, x19                        // buf_zout
    mov  w2, #Z_DIM
    bl   dot_neon
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]

    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt dec_fwd_loop

    // --- 4. Softmax over buf_logits[0..11] -> buf_probs[0..11], track argmax ---
    ldr  s8, [x22, #0]                  // max_logit
    mov  w23, #0                        // argmax = 0
    mov  w24, #1
sm_max_loop:
    ldr  s0, [x22, x24, lsl #2]
    fcmp s0, s8
    b.le 1f
    fmov s8, s0
    mov  w23, w24
1:
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_max_loop

    adrp x21, buf_probs@PAGE
    add  x21, x21, buf_probs@PAGEOFF
    fmov s9, wzr                        // sum_exp = 0.0
    mov  w24, #0
sm_exp_loop:
    ldr  s0, [x22, x24, lsl #2]
    fsub s0, s0, s8
    bl   _expf
    str  s0, [x21, x24, lsl #2]
    fadd s9, s9, s0
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_exp_loop

    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s9, s1, s9                     // inv_sum = 1.0 / sum_exp
    mov  w24, #0
sm_norm_loop:
    ldr  s0, [x21, x24, lsl #2]
    fmul s0, s0, s9
    str  s0, [x21, x24, lsl #2]
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt sm_norm_loop

    mov  w0, w23                        // return argmax

    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// train_sample(x0 = x ptr, w1 = target_class) -> s0 = CE loss, w0 = correct(0/1)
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
    mov  w20, w1                        // target class

    bl   forward                        // w0 = pred
    cmp  w0, w20
    cset w25, eq                        // w25 = is_correct

    // Compute CE loss = -log(probs[y] + eps)
    adrp x21, buf_probs@PAGE
    add  x21, x21, buf_probs@PAGEOFF
    ldr  s0, [x21, x20, lsl #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fneg s8, s0                         // s8 = loss

    // Load lr into s9
    adrp x9, cur_lr@PAGE
    ldr  s9, [x9, cur_lr@PAGEOFF]

    // d_log[c] = probs[c] - (c == y ? 1.0 : 0.0)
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

    // Zero buf_d_zout[0..63]
    adrp x23, buf_d_zout@PAGE
    add  x23, x23, buf_d_zout@PAGEOFF
    mov  x0, x23
    mov  w1, #Z_DIM
    movi v0.4s, #0
3:
    st1  {v0.4s}, [x0], #16
    subs w1, w1, #4
    b.gt 3b

    // --- Backprop Decoder (64 -> 12) ---
    // For each class c:
    //   d_zout += d_log[c] * dec_w[c]     (using old dec_w[c])
    //   dec_w[c] += (-lr * d_log[c]) * zout
    //   dec_b[c] -= lr * d_log[c]
    adrp x21, dec_w@PAGE
    add  x21, x21, dec_w@PAGEOFF
    adrp x26, dec_b@PAGE
    add  x26, x26, dec_b@PAGEOFF
    adrp x20, buf_zout@PAGE             // reuse x20 for buf_zout
    add  x20, x20, buf_zout@PAGEOFF

    mov  w24, #0
dec_bwd_loop:
    ldr  s0, [x22, x24, lsl #2]         // d_log[c]
    // d_zout += d_log[c] * dec_w[c]
    mov  x0, x23                        // buf_d_zout
    mov  x1, x21                        // dec_w[c]
    mov  w2, #Z_DIM
    bl   axpy_neon

    // dec_b[c] -= lr * d_log[c]
    ldr  s0, [x22, x24, lsl #2]
    fmul s1, s9, s0                     // lr * d_log[c]
    ldr  s2, [x26, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x26, x24, lsl #2]

    // dec_w[c] += (-lr * d_log[c]) * zout
    fneg s0, s1
    mov  x0, x21
    mov  x1, x20
    mov  w2, #Z_DIM
    bl   axpy_neon

    add  x21, x21, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt dec_bwd_loop

    // --- Backprop Residual Core (64 -> 64) ---
    // z_out = z + LeakyReLU(c_pre)
    // So:
    //   d_z starts as a copy of d_zout (residual skip gradient!)
    //   d_cpre[j] = d_zout[j] * (c_pre[j] > 0 ? 1.0 : 0.1)
    adrp x20, buf_d_z@PAGE
    add  x20, x20, buf_d_z@PAGEOFF
    adrp x21, buf_c_pre@PAGE
    add  x21, x21, buf_c_pre@PAGEOFF
    adrp x22, buf_d_cpre@PAGE
    add  x22, x22, buf_d_cpre@PAGEOFF
    adrp x9,  const_leaky@PAGE
    ldr  s16, [x9, const_leaky@PAGEOFF]
    fmov s17, wzr

    mov  w24, #0
4:
    ldr  s0, [x23, x24, lsl #2]         // d_zout[j]
    str  s0, [x20, x24, lsl #2]         // d_z[j] = d_zout[j] (skip path)
    ldr  s1, [x21, x24, lsl #2]         // c_pre[j]
    fmul s2, s0, s16
    fcmp s1, s17
    fcsel s0, s0, s2, gt
    str  s0, [x22, x24, lsl #2]         // d_cpre[j]
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 4b

    // Core weights backprop + update:
    //   d_z += d_cpre[j] * core_w[j]
    //   core_w[j] += (-lr * d_cpre[j]) * z
    //   core_b[j] -= lr * d_cpre[j]
    adrp x21, core_w@PAGE
    add  x21, x21, core_w@PAGEOFF
    adrp x26, core_b@PAGE
    add  x26, x26, core_b@PAGEOFF
    adrp x23, buf_z@PAGE                // reuse x23 for buf_z
    add  x23, x23, buf_z@PAGEOFF

    mov  w24, #0
core_bwd_loop:
    ldr  s0, [x22, x24, lsl #2]         // d_cpre[j]
    mov  x0, x20                        // buf_d_z
    mov  x1, x21                        // core_w[j]
    mov  w2, #Z_DIM
    bl   axpy_neon

    ldr  s0, [x22, x24, lsl #2]
    fmul s1, s9, s0                     // lr * d_cpre[j]
    ldr  s2, [x26, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x26, x24, lsl #2]

    fneg s0, s1
    mov  x0, x21
    mov  x1, x23                        // buf_z
    mov  w2, #Z_DIM
    bl   axpy_neon

    add  x21, x21, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt core_bwd_loop

    // --- Backprop Encoder (512 -> 64) ---
    // d_zpre[j] = d_z[j] * (z_pre[j] > 0 ? 1.0 : 0.1)
    // enc_b[j] -= lr * d_zpre[j]
    // enc_w[j] += (-lr * d_zpre[j]) * x
    adrp x21, enc_w@PAGE
    add  x21, x21, enc_w@PAGEOFF
    adrp x26, enc_b@PAGE
    add  x26, x26, enc_b@PAGEOFF
    adrp x22, buf_z_pre@PAGE
    add  x22, x22, buf_z_pre@PAGEOFF
    adrp x9,  const_leaky@PAGE
    ldr  s16, [x9, const_leaky@PAGEOFF]
    fmov s17, wzr

    mov  w24, #0
enc_bwd_loop:
    ldr  s0, [x20, x24, lsl #2]         // d_z[j]
    ldr  s1, [x22, x24, lsl #2]         // z_pre[j]
    fmul s2, s0, s16
    fcmp s1, s17
    fcsel s0, s0, s2, gt                // d_zpre[j]

    fmul s1, s9, s0                     // lr * d_zpre[j]
    ldr  s2, [x26, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x26, x24, lsl #2]

    fneg s0, s1
    mov  x0, x21                        // enc_w[j]
    mov  x1, x19                        // x[512]
    mov  w2, #IN_DIM
    bl   axpy_neon

    add  x21, x21, #(IN_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt enc_bwd_loop

    // Return s0 = loss, w0 = is_correct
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

    mov  w19, w0                        // idx
    add  w20, w0, w1                    // end
    mov  w24, w1                        // count
    mov  w23, #0                        // correct
    fmov s8,  wzr                       // total_loss

    adrp x9, ptr_X@PAGE
    ldr  x21, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x22, [x9, ptr_Y@PAGEOFF]

eval_loop:
    // x_ptr = ptr_X + idx * 2048 (IN_DIM * 4 = 512 * 4 = 2048 = 1 << 11)
    uxtw x9, w19
    add  x0, x21, x9, lsl #11
    bl   forward                        // w0 = pred

    ldr  w1, [x22, w19, uxtw #2]        // target y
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
    fsub s8, s8, s0                     // total_loss += -log(p)

    add  w19, w19, #1
    cmp  w19, w20
    b.lt eval_loop

    ucvtf s2, w24                       // (float)count
    fdiv  s0, s8, s2                    // avg_loss
    ucvtf s3, w23                       // (float)correct
    adrp  x9, const_hundred@PAGE
    ldr   s4, [x9, const_hundred@PAGEOFF]
    fmul  s3, s3, s4
    fdiv  s1, s3, s2                    // acc_pct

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

    // Open data/method.bin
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
    mov  x19, x0                        // FILE*

    // Read 16-byte header into hdr_n_train..hdr_n_cls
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

    // Print dataset meta
    sub  sp, sp, #32
    uxtw x9, w20
    uxtw x10, w21
    uxtw x11, w22
    uxtw x12, w23
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    str  x12, [sp, #24]
    adrp x0, str_meta@PAGE
    add  x0, x0, str_meta@PAGEOFF
    bl   _printf
    add  sp, sp, #32

    // Allocate & read X (n_total * 2048 bytes)
    uxtw x0, w24
    lsl  x0, x0, #11                    // * 2048
    bl   _malloc
    adrp x9, ptr_X@PAGE
    str  x0, [x9, ptr_X@PAGEOFF]

    mov  x1, #2048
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

    // Initialize network weights
    bl   init_network

    // Print table header
    adrp x0, str_hdr@PAGE
    add  x0, x0, str_hdr@PAGEOFF
    bl   _printf
    adrp x0, str_sep@PAGE
    add  x0, x0, str_sep@PAGEOFF
    bl   _printf

    // Training loop: epoch = 0 .. EPOCHS-1
    // w19 = epoch, w20 = n_train, w21 = n_test
    mov  w19, #0
epoch_loop:
    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]

    fmov s8, wzr                        // train_loss sum
    mov  w24, #0                        // train_correct
    // Use stack slot for sample index i to keep callee-saved clean
    sub  sp, sp, #16
    str  wzr, [sp, #0]                  // i = 0

train_loop:
    ldr  w9, [sp, #0]
    cmp  w9, w20
    b.ge train_done

    uxtw x10, w9
    add  x0, x22, x10, lsl #11          // &X[i * 512]
    ldr  w1, [x23, x10, lsl #2]         // Y[i]
    bl   train_sample                   // s0 = loss, w0 = correct
    fadd s8, s8, s0
    add  w24, w24, w0

    ldr  w9, [sp, #0]
    add  w9, w9, #1
    str  w9, [sp, #0]
    b    train_loop

train_done:
    add  sp, sp, #16

    // Decay learning rate: cur_lr *= 0.94
    adrp x9, cur_lr@PAGE
    add  x9, x9, cur_lr@PAGEOFF
    ldr  s0, [x9]
    adrp x10, const_lr_decay@PAGE
    ldr  s1, [x10, const_lr_decay@PAGEOFF]
    fmul s0, s0, s1
    str  s0, [x9]

    // Print on epoch 0, every 5 epochs, and last epoch
    mov  w9, #5
    udiv w10, w19, w9
    msub w10, w10, w9, w19
    cbz  w10, do_eval_print
    mov  w9, #(EPOCHS - 1)
    cmp  w19, w9
    b.ne next_epoch

do_eval_print:
    // Compute train avg loss (s8) & train acc (s9)
    ucvtf s1, w20
    fdiv  s8, s8, s1                    // train_loss
    ucvtf s2, w24
    adrp  x9, const_hundred@PAGE
    ldr   s3, [x9, const_hundred@PAGEOFF]
    fmul  s2, s2, s3
    fdiv  s9, s2, s1                    // train_acc

    // Evaluate test set: eval_range(n_train, n_test) -> s0 = test_loss, s1 = test_acc
    mov  w0, w20
    mov  w1, w21
    bl   eval_range

    // Print row: epoch, train_loss, train_acc, test_loss, test_acc
    // NOTE: Convert s0/s1 -> d2/d3 FIRST because d0/d1 alias s0/s1 on ARM64!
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

next_epoch:
    add  w19, w19, #1
    cmp  w19, #EPOCHS
    b.lt epoch_loop

    adrp x0, str_done@PAGE
    add  x0, x0, str_done@PAGEOFF
    bl   _printf

    mov  w0, #0
exit_main:
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret
