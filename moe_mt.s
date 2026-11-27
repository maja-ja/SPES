// ============================================================================
// SPES Stage 3A — Multi-Core (8 Threads) Pure ARM64 + 16-Wide NEON Sparse MoE
//
// Scale: 5,259,292 float32 parameters (20.06 MB total weights, 6.06 MB active/step)
// Pipeline:
//   Input x[2048]
//     -> [Shared Encoder: 2048 -> 512, LeakyReLU]      (4.00 MB)  解讀編碼
//     -> Latent Intention z0[512]
//     -> [Router: 512 -> 16, Top-2 Softmax Gating]     (0.03 MB)  意象路由
//     -> [16 Sparse Experts: 16 x (512 -> 512)]        (16.0 MB)  大容量專家庫
//        z_out = z0 + g1 * E[e1](z0) + g2 * E[e2](z0)  (only 2 MB active!)
//     -> [Shared Decoder: 512 -> 12, Softmax]          (0.02 MB)  解讀解碼
//
// Parallelism:
//   8 native POSIX threads (_pthread_create / _pthread_join) in pure ARM64 ASM
//   Lock-free Hogwild! SGD across Apple Silicon P-cores + E-cores
//   Private 20 KB L1-resident scratchpad per thread (zero false sharing)
// ============================================================================

.global _main
.p2align 2

.equ IN_DIM,      2048
.equ Z_DIM,       512
.equ N_EXPERTS,   16
.equ N_CLASSES,   12
.equ N_THREADS,   8
.equ EPOCHS,      16

// Per-thread ThreadCtx byte offsets (all 16-byte aligned)
.equ CTX_TID,       0
.equ CTX_START,     4
.equ CTX_END,       8
.equ CTX_CORRECT,   12
.equ CTX_LOSS,      16
.equ CTX_HITS,      24                  // 16 * 4 = 64 bytes (24..87)
.equ CTX_E1,        88
.equ CTX_E2,        92
.equ CTX_Z0_PRE,    96                  // 2048 B
.equ CTX_Z0,        2144                // 2048 B
.equ CTX_GLOG,      4192                // 64 B
.equ CTX_E1_PRE,    4256                // 2048 B
.equ CTX_E1_ACT,    6304                // 2048 B
.equ CTX_E2_PRE,    8352                // 2048 B
.equ CTX_E2_ACT,    10400               // 2048 B
.equ CTX_ZOUT,      12448               // 2048 B
.equ CTX_LOGITS,    14496               // 48 B
.equ CTX_PROBS,     14544               // 48 B
.equ CTX_DLOG,      14592               // 48 B
.equ CTX_DZOUT,     14640               // 2048 B
.equ CTX_DEPRE,     16688               // 2048 B
.equ CTX_DZ0,       18736               // 2048 B
.equ CTX_G1,        20784               // 4 B
.equ CTX_G2,        20788               // 4 B
.equ CTX_SIZE,      20800               // ~20.3 KB per thread

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_lr_decay: .float 0.90
const_wd:       .float 0.0004
const_leaky:    .float 0.1
const_one:      .float 1.0
const_hundred:  .float 100.0
const_half:     .float 0.5
const_inv_24:   .float 5.9604645e-8
const_scale_e:  .float 0.06
const_scale_r:  .float 0.10
const_scale_x:  .float 0.08
const_scale_d:  .float 0.10
const_eps:      .float 1.0e-7
const_neg_inf:  .float -1.0e30
const_bal_step: .float 0.0025           // Per-step DeepSeek-V3 aux-loss-free load balance

.section __TEXT,__cstring
str_path:    .asciz "data/method_2048.bin"
str_mode:    .asciz "rb"
str_err_f:   .asciz "ERROR: cannot open data/method_2048.bin\n"
str_banner:  .asciz "=== SPES Stage 3A: 8-Thread Pure ARM64 + NEON Sparse MoE (20.06 MB) ===\n"
str_meta:    .asciz "Capacity: 20.06 MB total (5.26M params) | Active/step: 6.06 MB (Top-2 of 16 Experts) | Threads: %d\n"
str_data:    .asciz "Dataset: train=%u, test=%u, in_dim=%u, classes=%u\n"
str_hdr:     .asciz "epoch | train_loss | train_acc | test_loss | test_acc\n"
str_sep:     .asciz "------+------------+-----------+-----------+----------\n"
str_row:     .asciz "%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n"
str_exp_hd:  .asciz "\nExpert routing hits (last epoch, Top-2 across 16 experts):\n "
str_exp_it:  .asciz " E%02d:%u"
str_done:    .asciz "\n\nDone! Best test_acc = %.2f%% (Majority baseline = 28.94%%)\n"

// ----------------------------------------------------------------------------
// Shared global state & weight pointers
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
rng_state:   .word 0x53504553
cur_lr:      .float 0.04
cur_decay:   .float 0.999984
best_acc:    .float 0.0
hdr_n_train: .word 0
hdr_n_test:  .word 0
hdr_in_dim:  .word 0
hdr_n_cls:   .word 0

.p2align 3
ptr_X:       .quad 0
ptr_Y:       .quad 0
p_enc_w:     .quad 0                    // 512 * 2048 * 4 =  4,194,304 B
p_enc_b:     .quad 0                    // 512 * 4        =      2,048 B
p_rtr_w:     .quad 0                    // 16 * 512 * 4   =     32,768 B
p_rtr_b:     .quad 0                    // 16 * 4         =         64 B
p_exp_w:     .quad 0                    // 16 * 512*512*4 = 16,777,216 B (16 MB!)
p_exp_b:     .quad 0                    // 16 * 512 * 4   =     32,768 B
p_dec_w:     .quad 0                    // 12 * 512 * 4   =     24,576 B
p_dec_b:     .quad 0                    // 12 * 4         =         48 B
p_ctxs:      .quad 0                    // N_THREADS * CTX_SIZE
tids:        .space 64                  // 8 pthread_t handles (8 bytes each)

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// 16-wide unrolled NEON kernels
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

axpy_wd_neon16:
    dup  v20.4s, v0.s[0]
    dup  v21.4s, v1.s[0]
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
// alloc_init_rand(x0 = count_floats, s0 = scale) -> x0 = ptr
// ----------------------------------------------------------------------------
alloc_init_rand:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  d8,  [sp, #32]
    mov  x29, sp

    mov  x19, x0
    fmov s8,  s0
    mov  x1, #4
    bl   _calloc
    mov  x20, x0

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
// init_network() — allocates 20.06 MB weights + 8 thread contexts
// ----------------------------------------------------------------------------
init_network:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp

    // Encoder: 512 * 2048 = 1,048,576 floats (4 MB)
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

    // Router: 16 * 512 = 8,192 floats (32 KB)
    mov  x0, #8192
    adrp x9, const_scale_r@PAGE
    ldr  s0, [x9, const_scale_r@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_rtr_w@PAGE
    str  x0, [x9, p_rtr_w@PAGEOFF]

    mov  x0, #N_EXPERTS
    mov  x1, #4
    bl   _calloc
    adrp x9, p_rtr_b@PAGE
    str  x0, [x9, p_rtr_b@PAGEOFF]

    // 16 Experts: 16 * 512 * 512 = 4,194,304 floats (16 MB!)
    mov  x0, #4194304
    adrp x9, const_scale_x@PAGE
    ldr  s0, [x9, const_scale_x@PAGEOFF]
    bl   alloc_init_rand
    adrp x9, p_exp_w@PAGE
    str  x0, [x9, p_exp_w@PAGEOFF]

    mov  x0, #(N_EXPERTS * Z_DIM)
    mov  x1, #4
    bl   _calloc
    adrp x9, p_exp_b@PAGE
    str  x0, [x9, p_exp_b@PAGEOFF]

    // Decoder: 12 * 512 = 6,144 floats (24 KB)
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

    // Allocate 8 thread contexts (8 * CTX_SIZE)
    mov  x0, #N_THREADS
    mov  x1, #CTX_SIZE
    bl   _calloc
    adrp x9, p_ctxs@PAGE
    str  x0, [x9, p_ctxs@PAGEOFF]

    ldp  x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// expert_forward(x0=exp_id, x1=z0_ptr, x2=pre_out, x3=act_out)
// Runs Expert[exp_id]: pre = W[e] @ z0 + b[e]; act = LeakyReLU(pre)
// ----------------------------------------------------------------------------
expert_forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    // W_e = p_exp_w + exp_id * (512 * 512 * 4) = exp_id << 20 (1 MB per expert!)
    uxtw x9, w0
    adrp x10, p_exp_w@PAGE
    ldr  x19, [x10, p_exp_w@PAGEOFF]
    add  x19, x19, x9, lsl #20

    // b_e = p_exp_b + exp_id * (512 * 4) = exp_id << 11 (2 KB per expert)
    adrp x10, p_exp_b@PAGE
    ldr  x20, [x10, p_exp_b@PAGEOFF]
    add  x20, x20, x9, lsl #11

    mov  x21, x1                        // z0
    mov  x22, x2                        // pre_out
    mov  x23, x3                        // act_out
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
    str  s0, [x22, x24, lsl #2]

    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt
    str  s3, [x23, x24, lsl #2]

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
// expert_backward(w0=exp_id, x1=z0, x2=pre, x3=d_zout, x4=d_epre, x5=d_z0, s0=gate_g)
// Backprops through Expert[exp_id], accumulates into d_z0, updates W_e & b_e
// ----------------------------------------------------------------------------
expert_backward:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    uxtw x9, w0
    adrp x10, p_exp_w@PAGE
    ldr  x19, [x10, p_exp_w@PAGEOFF]
    add  x19, x19, x9, lsl #20          // W_e
    adrp x10, p_exp_b@PAGE
    ldr  x20, [x10, p_exp_b@PAGEOFF]
    add  x20, x20, x9, lsl #11          // b_e

    mov  x21, x1                        // z0
    mov  x22, x2                        // pre
    mov  x23, x3                        // d_zout
    mov  x25, x4                        // d_epre
    mov  x26, x5                        // d_z0
    fmov s18, s0                        // gate_g

    adrp x9, const_leaky@PAGE
    ldr  s16, [x9, const_leaky@PAGEOFF]
    fmov s17, wzr

    // d_epre[j] = (gate_g * d_zout[j]) * LeakyReLU'(pre[j])
    mov  w24, #0
1:
    ldr  s0, [x23, x24, lsl #2]
    fmul s0, s0, s18
    ldr  s1, [x22, x24, lsl #2]
    fmul s2, s0, s16
    fcmp s1, s17
    fcsel s0, s0, s2, gt
    str  s0, [x25, x24, lsl #2]
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 1b

    adrp x9, cur_lr@PAGE
    ldr  s8, [x9, cur_lr@PAGEOFF]
    adrp x9, cur_decay@PAGE
    ldr  s9, [x9, cur_decay@PAGEOFF]

    mov  w24, #0
2:
    ldr  s0, [x25, x24, lsl #2]         // d_epre[j]
    mov  x0, x26                        // d_z0 += d_epre[j] * W_e[j]
    mov  x1, x19
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x25, x24, lsl #2]
    fmul s1, s8, s0                     // lr * d_epre[j]
    ldr  s2, [x20, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x20, x24, lsl #2]

    fneg s0, s1
    fmov s1, s9
    mov  x0, x19                        // W_e[j] = W_e[j]*decay + (-lr*d)*z0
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
// moe_forward(x0 = ctx_ptr, x1 = x[2048]) -> w0 = argmax class
// Thread-safe: writes only into ctx_ptr scratchpad!
// ----------------------------------------------------------------------------
moe_forward:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  x25, x0                        // ctx_ptr
    mov  x19, x1                        // x_ptr
    adrp x9, const_leaky@PAGE
    ldr  s8, [x9, const_leaky@PAGEOFF]
    fmov s9, wzr

    // 1. Shared Encoder: 2048 -> 512
    adrp x9,  p_enc_w@PAGE
    ldr  x20, [x9, p_enc_w@PAGEOFF]
    adrp x9,  p_enc_b@PAGE
    ldr  x21, [x9, p_enc_b@PAGEOFF]
    add  x22, x25, #CTX_Z0_PRE
    add  x23, x25, #CTX_Z0

    mov  w24, #0
1:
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
    b.lt 1b

    // 2. Router: 512 -> 16 logits, find Top-2 (e1, e2)
    adrp x9,  p_rtr_w@PAGE
    ldr  x20, [x9, p_rtr_w@PAGEOFF]
    adrp x9,  p_rtr_b@PAGE
    ldr  x21, [x9, p_rtr_b@PAGEOFF]
    mov  x9, #CTX_GLOG
    add  x22, x25, x9

    mov  w24, #0
2:
    mov  x0, x20
    mov  x1, x23                        // z0
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_EXPERTS
    b.lt 2b

    // Top-2 scan
    adrp x9, const_neg_inf@PAGE
    ldr  s8, [x9, const_neg_inf@PAGEOFF] // m1
    fmov s9, s8                          // m2
    mov  w19, #0                         // e1
    mov  w26, #1                         // e2
    mov  w24, #0
3:
    ldr  s0, [x22, x24, lsl #2]
    fcmp s0, s8
    b.le 4f
    fmov s9, s8
    mov  w26, w19
    fmov s8, s0
    mov  w19, w24
    b    5f
4:
    fcmp s0, s9
    b.le 5f
    fmov s9, s0
    mov  w26, w24
5:
    add  w24, w24, #1
    cmp  w24, #N_EXPERTS
    b.lt 3b

    str  w19, [x25, #CTX_E1]
    str  w26, [x25, #CTX_E2]

    // Record expert routing hits in ctx
    add  x9, x25, #CTX_HITS
    ldr  w10, [x9, w19, uxtw #2]
    add  w10, w10, #1
    str  w10, [x9, w19, uxtw #2]
    ldr  w10, [x9, w26, uxtw #2]
    add  w10, w10, #1
    str  w10, [x9, w26, uxtw #2]

    // Top-2 Softmax: ex2 = expf(m2 - m1), g1 = 1/(1+ex2), g2 = ex2/(1+ex2)
    fsub s0, s9, s8
    bl   _expf                          // s0 = ex2
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0                     // 1 + ex2
    fdiv s8, s1, s2                     // g1
    fdiv s9, s0, s2                     // g2
    mov  x9, #CTX_G1
    str  s8, [x25, x9]
    mov  x9, #CTX_G2
    str  s9, [x25, x9]

    // 3. Run only Top-2 Experts (e1 and e2)
    mov  w0, w19
    mov  x1, x23                        // z0
    mov  x9, #CTX_E1_PRE
    add  x2, x25, x9
    mov  x9, #CTX_E1_ACT
    add  x3, x25, x9
    bl   expert_forward

    mov  w0, w26
    mov  x1, x23                        // z0
    mov  x9, #CTX_E2_PRE
    add  x2, x25, x9
    mov  x9, #CTX_E2_ACT
    add  x3, x25, x9
    bl   expert_forward

    // Combine: z_out = z0 + g1 * e1_act + g2 * e2_act (16-wide NEON!)
    mov  x9, #CTX_E1_ACT
    add  x20, x25, x9
    mov  x9, #CTX_E2_ACT
    add  x21, x25, x9
    mov  x9, #CTX_ZOUT
    add  x22, x25, x9
    dup  v20.4s, v8.s[0]                // g1
    dup  v21.4s, v9.s[0]                // g2

    mov  x0, x23                        // z0
    mov  x1, x20                        // e1_act
    mov  x2, x21                        // e2_act
    mov  x3, x22                        // z_out
    mov  w24, #Z_DIM
6:
    ld1  {v0.4s}, [x0], #16
    ld1  {v1.4s}, [x1], #16
    ld1  {v2.4s}, [x2], #16
    fmla v0.4s, v1.4s, v20.4s
    fmla v0.4s, v2.4s, v21.4s
    st1  {v0.4s}, [x3], #16
    subs w24, w24, #4
    b.gt 6b

    // 4. Shared Decoder: z_out[512] -> logits[12]
    adrp x9,  p_dec_w@PAGE
    ldr  x20, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x21, [x9, p_dec_b@PAGEOFF]
    mov  x9, #CTX_LOGITS
    add  x23, x25, x9                   // logits

    mov  w24, #0
7:
    mov  x0, x20
    mov  x1, x22                        // z_out
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x23, x24, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 7b

    // 5. Softmax + argmax
    ldr  s8, [x23, #0]
    mov  w19, #0                        // argmax
    mov  w24, #1
8:
    ldr  s0, [x23, x24, lsl #2]
    fcmp s0, s8
    b.le 9f
    fmov s8, s0
    mov  w19, w24
9:
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 8b

    mov  x9, #CTX_PROBS
    add  x21, x25, x9
    fmov s9, wzr
    mov  w24, #0
10:
    ldr  s0, [x23, x24, lsl #2]
    fsub s0, s0, s8
    bl   _expf
    str  s0, [x21, x24, lsl #2]
    fadd s9, s9, s0
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 10b

    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s9, s1, s9
    mov  w24, #0
11:
    ldr  s0, [x21, x24, lsl #2]
    fmul s0, s0, s9
    str  s0, [x21, x24, lsl #2]
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 11b

    mov  w0, w19

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// moe_train_sample(x0 = ctx_ptr, x1 = x[2048], w2 = target) -> s0 = loss, w0 = correct
// ----------------------------------------------------------------------------
moe_train_sample:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  x25, x0                        // ctx_ptr
    mov  x19, x1                        // x_ptr
    mov  w20, w2                        // target

    bl   moe_forward
    cmp  w0, w20
    cset w26, eq                        // is_correct

    // CE loss
    mov  x9, #CTX_PROBS
    add  x21, x25, x9
    ldr  s0, [x21, x20, lsl #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fneg s8, s0                         // s8 = loss

    // d_log[c] = probs[c] - (c == y)
    mov  x9, #CTX_DLOG
    add  x22, x25, x9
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

    // Zero d_zout[512]
    mov  x9, #CTX_DZOUT
    add  x23, x25, x9
    mov  x0, x23
    mov  w1, #Z_DIM
    movi v0.4s, #0
3:
    stp  q0, q0, [x0], #32
    subs w1, w1, #8
    b.gt 3b

    // --- Backprop Shared Decoder (512 -> 12) ---
    adrp x9,  p_dec_w@PAGE
    ldr  x21, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x20, [x9, p_dec_b@PAGEOFF]
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
4:
    ldr  s0, [x22, x24, lsl #2]
    mov  x0, x23                        // d_zout
    mov  x1, x21                        // dec_w[c]
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x22, x24, lsl #2]
    fmul s1, s9, s0
    ldr  s2, [x20, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x20, x24, lsl #2]

    fneg s0, s1
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  x0, x21
    mov  x9, #CTX_ZOUT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    add  x21, x21, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_CLASSES
    b.lt 4b

    // --- Copy d_zout -> d_z0 (residual skip path) ---
    mov  x9, #CTX_DZ0
    add  x20, x25, x9                   // d_z0
    mov  x0, x23
    mov  x1, x20
    mov  w2, #Z_DIM
5:
    ldp  q0, q1, [x0], #32
    stp  q0, q1, [x1], #32
    subs w2, w2, #8
    b.gt 5b

    // --- Router Top-2 Gradient: d_g1 = dot(d_zout, e1_act), d_g2 = dot(d_zout, e2_act) ---
    mov  x0, x23
    mov  x9, #CTX_E1_ACT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   dot_neon16
    fmov s16, s0                        // d_g1

    mov  x0, x23
    mov  x9, #CTX_E2_ACT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   dot_neon16                     // s0 = d_g2

    mov  x9, #CTX_G1
    ldr  s17, [x25, x9]                 // g1
    mov  x9, #CTX_G2
    ldr  s18, [x25, x9]                 // g2

    // d_m1 = g1 * g2 * (d_g1 - d_g2); d_m2 = -d_m1
    fsub s1, s16, s0
    fmul s2, s17, s18
    fmul s16, s1, s2                    // s16 = d_m1

    // Update Router[e1] and Router[e2]
    ldr  w21, [x25, #CTX_E1]
    ldr  w22, [x25, #CTX_E2]

    // Router e1: b -= lr * d_m1 + bal_step (per-step load balancing penalty!)
    adrp x9,  p_rtr_b@PAGE
    ldr  x10, [x9, p_rtr_b@PAGEOFF]
    adrp x9,  const_bal_step@PAGE
    ldr  s3,  [x9, const_bal_step@PAGEOFF]
    fmul s1, s9, s16
    ldr  s2, [x10, w21, uxtw #2]
    fsub s2, s2, s1
    fsub s2, s2, s3
    str  s2, [x10, w21, uxtw #2]
    // Router e2: b += lr * d_m1 - bal_step
    ldr  s2, [x10, w22, uxtw #2]
    fadd s2, s2, s1
    fsub s2, s2, s3
    str  s2, [x10, w22, uxtw #2]

    // Router W[e1] & W[e2]
    adrp x9,  p_rtr_w@PAGE
    ldr  x10, [x9, p_rtr_w@PAGEOFF]
    uxtw x11, w21
    add  x0, x10, x11, lsl #11          // rtr_w[e1] (512*4 = 2048 = 1<<11)
    add  x1, x25, #CTX_Z0
    fneg s0, s1                         // -lr * d_m1
    mov  w2, #Z_DIM
    bl   axpy_neon16

    adrp x9,  p_rtr_w@PAGE
    ldr  x10, [x9, p_rtr_w@PAGEOFF]
    uxtw x11, w22
    add  x0, x10, x11, lsl #11          // rtr_w[e2]
    add  x1, x25, #CTX_Z0
    fmul s0, s9, s16                    // +lr * d_m1 = -lr * d_m2
    mov  w2, #Z_DIM
    bl   axpy_neon16

    // --- Backprop only Top-2 Experts (e1 and e2) ---
    ldr  w0, [x25, #CTX_E1]
    add  x1, x25, #CTX_Z0
    mov  x9, #CTX_E1_PRE
    add  x2, x25, x9
    mov  x3, x23                        // d_zout
    mov  x9, #CTX_DEPRE
    add  x4, x25, x9
    mov  x5, x20                        // d_z0
    mov  x9, #CTX_G1
    ldr  s0, [x25, x9]
    bl   expert_backward

    ldr  w0, [x25, #CTX_E2]
    add  x1, x25, #CTX_Z0
    mov  x9, #CTX_E2_PRE
    add  x2, x25, x9
    mov  x3, x23                        // d_zout
    mov  x9, #CTX_DEPRE
    add  x4, x25, x9
    mov  x5, x20                        // d_z0
    mov  x9, #CTX_G2
    ldr  s0, [x25, x9]
    bl   expert_backward

    // --- Backprop Shared Encoder (2048 -> 512) ---
    adrp x9,  p_enc_w@PAGE
    ldr  x21, [x9, p_enc_w@PAGEOFF]
    adrp x9,  p_enc_b@PAGE
    ldr  x23, [x9, p_enc_b@PAGEOFF]
    add  x22, x25, #CTX_Z0_PRE
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
6:
    ldr  s0, [x20, x24, lsl #2]         // d_z0[j]
    ldr  s1, [x22, x24, lsl #2]         // z0_pre[j]
    adrp x9, const_leaky@PAGE
    ldr  s2, [x9, const_leaky@PAGEOFF]
    fmul s3, s0, s2
    fmov s4, wzr
    fcmp s1, s4
    fcsel s0, s0, s3, gt

    fmul s1, s9, s0
    ldr  s2, [x23, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x23, x24, lsl #2]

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
    b.lt 6b

    fmov s0, s8
    mov  w0, w26

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// worker_train(x0 = ctx_ptr) -> x0 = NULL   (pthread entry point!)
// ----------------------------------------------------------------------------
worker_train:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    str  d8,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // ctx_ptr
    ldr  w20, [x19, #CTX_START]         // i = start
    ldr  w21, [x19, #CTX_END]           // end

    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]

    // Reset expert hits & stats for this epoch
    add  x9, x19, #CTX_HITS
    movi v0.4s, #0
    stp  q0, q0, [x9, #0]
    stp  q0, q0, [x9, #32]

    fmov s8, wzr                        // loss_sum
    mov  w24, #0                        // correct
1:
    cmp  w20, w21
    b.ge 2f

    mov  x0, x19
    uxtw x9, w20
    add  x1, x22, x9, lsl #13           // &X[i * 2048]
    ldr  w2, [x23, x9, lsl #2]          // Y[i]
    bl   moe_train_sample
    fadd s8, s8, s0
    add  w24, w24, w0

    add  w20, w20, #1
    b    1b

2:
    str  w24, [x19, #CTX_CORRECT]
    str  s8,  [x19, #CTX_LOSS]

    mov  x0, #0
    ldr  d8,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// worker_eval(x0 = ctx_ptr) -> x0 = NULL   (parallel test evaluation!)
// ----------------------------------------------------------------------------
worker_eval:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    str  d8,  [sp, #64]
    mov  x29, sp

    mov  x19, x0
    ldr  w20, [x19, #CTX_START]
    ldr  w21, [x19, #CTX_END]
    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]

    fmov s8, wzr
    mov  w24, #0
1:
    cmp  w20, w21
    b.ge 2f

    mov  x0, x19
    uxtw x9, w20
    add  x1, x22, x9, lsl #13
    bl   moe_forward

    ldr  w1, [x23, w20, uxtw #2]
    cmp  w0, w1
    b.ne 3f
    add  w24, w24, #1
3:
    mov  x9, #CTX_PROBS
    add  x10, x19, x9
    ldr  s0, [x10, x1, lsl #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fsub s8, s8, s0

    add  w20, w20, #1
    b    1b

2:
    str  w24, [x19, #CTX_CORRECT]
    str  s8,  [x19, #CTX_LOSS]

    mov  x0, #0
    ldr  d8,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// run_parallel(x0 = fn_ptr, w1 = range_start, w2 = range_count)
//   -> s0 = avg_loss, s1 = acc_pct
// Spawns N_THREADS pthreads, joins all, reduces loss & correct count!
// ----------------------------------------------------------------------------
run_parallel:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0                        // fn_ptr
    mov  w20, w1                        // range_start
    mov  w21, w2                        // range_count

    adrp x9,  p_ctxs@PAGE
    ldr  x22, [x9, p_ctxs@PAGEOFF]
    adrp x23, tids@PAGE
    add  x23, x23, tids@PAGEOFF

    mov  w24, #0                        // t = 0..N_THREADS-1
1:
    // Slice: start = range_start + (t * count) / N_THREADS
    //        end   = range_start + ((t+1) * count) / N_THREADS
    mul  w9,  w24, w21
    lsr  w9,  w9,  #3                   // / 8 (N_THREADS = 8)
    add  w9,  w9,  w20
    add  w10, w24, #1
    mul  w10, w10, w21
    lsr  w10, w10, #3
    add  w10, w10, w20

    mov  x11, #CTX_SIZE
    mul  x11, x11, x24
    add  x3,  x22, x11                  // ctx = p_ctxs + t * CTX_SIZE
    str  w24, [x3, #CTX_TID]
    str  w9,  [x3, #CTX_START]
    str  w10, [x3, #CTX_END]

    add  x0,  x23, x24, lsl #3          // &tids[t]
    mov  x1,  #0                        // NULL attr
    mov  x2,  x19                       // start_routine
    bl   _pthread_create

    add  w24, w24, #1
    cmp  w24, #N_THREADS
    b.lt 1b

    // Join all threads and sum loss & correct
    fmov s8,  wzr                       // total_loss
    mov  w20, #0                        // total_correct
    mov  w24, #0
2:
    ldr  x0, [x23, x24, lsl #3]
    mov  x1, #0
    bl   _pthread_join

    mov  x11, #CTX_SIZE
    mul  x11, x11, x24
    add  x9,  x22, x11
    ldr  w10, [x9, #CTX_CORRECT]
    add  w20, w20, w10
    ldr  s0,  [x9, #CTX_LOSS]
    fadd s8,  s8, s0

    add  w24, w24, #1
    cmp  w24, #N_THREADS
    b.lt 2b

    ucvtf s2, w21                       // (float)range_count
    fdiv  s0, s8, s2                    // avg_loss
    ucvtf s3, w20                       // (float)total_correct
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

    sub  sp, sp, #16
    mov  x9, #N_THREADS
    str  x9, [sp, #0]
    adrp x0, str_meta@PAGE
    add  x0, x0, str_meta@PAGEOFF
    bl   _printf
    add  sp, sp, #16

    // Load data/method_2048.bin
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

    uxtw x0, w24
    lsl  x0, x0, #13
    bl   _malloc
    adrp x9, ptr_X@PAGE
    str  x0, [x9, ptr_X@PAGEOFF]
    mov  x1, #8192
    uxtw x2, w24
    mov  x3, x19
    bl   _fread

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
    // 8-thread parallel training over [0, n_train)
    adrp x0, worker_train@PAGE
    add  x0, x0, worker_train@PAGEOFF
    mov  w1, #0
    mov  w2, w20
    bl   run_parallel                   // s0 = train_loss, s1 = train_acc
    fmov s8, s0
    fmov s9, s1

    // Decay lr & update fused WD factor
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
    fmsub s3, s0, s2, s3
    adrp x10, cur_decay@PAGE
    str  s3,  [x10, cur_decay@PAGEOFF]

    // Print every 2 epochs & last epoch
    tst  w19, #1
    b.eq do_eval
    mov  w9, #(EPOCHS - 1)
    cmp  w19, w9
    b.ne next_ep

do_eval:
    // 8-thread parallel test evaluation over [n_train, n_train + n_test)
    adrp x0, worker_eval@PAGE
    add  x0, x0, worker_eval@PAGEOFF
    mov  w1, w20
    mov  w2, w21
    bl   run_parallel                   // s0 = test_loss, s1 = test_acc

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

    // Print expert routing load distribution across all 8 threads
    adrp x0, str_exp_hd@PAGE
    add  x0, x0, str_exp_hd@PAGEOFF
    bl   _printf

    adrp x9, p_ctxs@PAGE
    ldr  x22, [x9, p_ctxs@PAGEOFF]
    mov  w23, #0                        // expert e = 0..15
exp_print_loop:
    mov  w24, #0                        // sum_hits
    mov  w19, #0                        // t = 0..7
2:
    mov  x11, #CTX_SIZE
    mul  x11, x11, x19
    add  x9,  x22, x11
    add  x9,  x9,  #CTX_HITS
    ldr  w10, [x9, w23, uxtw #2]
    add  w24, w24, w10
    add  w19, w19, #1
    cmp  w19, #N_THREADS
    b.lt 2b

    sub  sp, sp, #16
    uxtw x9, w23
    uxtw x10, w24
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    adrp x0, str_exp_it@PAGE
    add  x0, x0, str_exp_it@PAGEOFF
    bl   _printf
    add  sp, sp, #16

    add  w23, w23, #1
    cmp  w23, #N_EXPERTS
    b.lt exp_print_loop

    // Final summary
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
