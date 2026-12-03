// ============================================================================
// SPES Stage A0 — Multi-Core (8 Threads) Pure ARM64 + 16-Wide NEON Sparse MoE
// Library + Training Core (Zero External Open-Source Dependencies)
//
// Features:
//   - Dynamic dataset dimensions from binary header (in_dim % 16 == 0, n_cls <= 64)
//   - DeepSeek-V3 Aux-Loss-Free Load Balancing via barrier-synchronized p_rtr_bal
//   - .spmoe binary weight persistence (magic "SPMO", v1) + C ABI for inference
//   - 8 POSIX threads with 21 KB private L1-resident scratchpad per thread
// ============================================================================

.global _spes_moe_load
.global _spes_moe_save
.global _spes_moe_infer
.global _spes_moe_in_dim
.global _spes_moe_n_classes
.global _spes_moe_n_experts
.global _spes_moe_free
.global _spes_moe_train_file
.p2align 2

.equ Z_DIM,        512
.equ N_EXPERTS,    16
.equ MAX_IN_DIM,   8192
.equ MAX_CLASSES,  64
.equ N_THREADS,    8
.equ N_SUBSTEPS,   8
.equ DEF_EPOCHS,   16
.equ SPMOE_MAGIC,  0x4F4D5053           // "SPMO" little-endian
.equ SPMOE_VER,    1

// Per-thread ThreadCtx byte offsets (all vector buffers 16-byte aligned)
.equ CTX_TID,       0
.equ CTX_START,     4
.equ CTX_END,       8
.equ CTX_CORRECT,   12
.equ CTX_LOSS,      16
.equ CTX_HITS,      24                  // 16 * 4 = 64 B (24..87)
.equ CTX_E1,        88
.equ CTX_E2,        92
.equ CTX_Z0_PRE,    96                  // 2048 B (96..2143)
.equ CTX_Z0,        2144                // 2048 B (2144..4191)
.equ CTX_GLOG,      4192                // 64 B   (4192..4255)
.equ CTX_E1_PRE,    4256                // 2048 B (4256..6303)
.equ CTX_E1_ACT,    6304                // 2048 B (6304..8351)
.equ CTX_E2_PRE,    8352                // 2048 B (8352..10399)
.equ CTX_E2_ACT,    10400               // 2048 B (10400..12447)
.equ CTX_ZOUT,      12448               // 2048 B (12448..14495)
.equ CTX_LOGITS,    14496               // 256 B  (14496..14751)
.equ CTX_PROBS,     14752               // 256 B  (14752..15007)
.equ CTX_DLOG,      15008               // 256 B  (15008..15263)
.equ CTX_DZOUT,     15264               // 2048 B (15264..17311)
.equ CTX_DEPRE,     17312               // 2048 B (17312..19359)
.equ CTX_DZ0,       19360               // 2048 B (19360..21407)
.equ CTX_G1,        21408               // 4 B
.equ CTX_G2,        21412               // 4 B
.equ CTX_SIZE,      21424               // 16-byte aligned (~20.9 KB)

// ----------------------------------------------------------------------------
// Read-only constants & strings
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
const_lr_init:  .float 0.04
const_lr_decay: .float 0.90
const_wd:       .float 0.0008
const_leaky:    .float 0.1
const_one:      .float 1.0
const_neg_one:  .float -1.0
const_hundred:  .float 100.0
const_half:     .float 0.5
const_eighth:   .float 0.125
const_sixt:     .float 0.0625
const_inv_24:   .float 5.9604645e-8
const_scale_e:  .float 0.06
const_scale_r:  .float 0.10
const_scale_x:  .float 0.08
const_scale_d:  .float 0.10
const_eps:      .float 1.0e-7
const_neg_inf:  .float -1.0e30
const_bal_lr:   .float 0.12
const_bal_decay:.float 0.90
const_bal_cap:  .float 4.0
const_bal_ncap: .float -4.0

.section __TEXT,__cstring
str_rb:      .asciz "rb"
str_wb:      .asciz "wb"
str_err_f:   .asciz "ERROR: cannot open dataset %s\n"
str_err_hdr: .asciz "ERROR: invalid dataset dims (in_dim=%u, classes=%u)\n"
str_banner:  .asciz "=== SPES Stage A0: 8-Thread Pure ARM64 + NEON Sparse MoE ===\n"
str_meta:    .asciz "Model: in_dim=%u, z_dim=%u, experts=%u (Top-2), classes=%u | Threads: %d\n"
str_data:    .asciz "Dataset: train=%u, test=%u | Aux-loss-free barrier balancing (%d substeps/epoch)\n"
str_hdr:     .asciz "epoch | train_loss | train_acc | test_loss | test_acc\n"
str_sep:     .asciz "------+------------+-----------+-----------+----------\n"
str_row:     .asciz "%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n"
str_exp_hd:  .asciz "\nExpert routing hits (last epoch, Top-2 across 16 experts):\n "
str_exp_it:  .asciz " E%02d:%u"
str_saved:   .asciz "\nSaved best checkpoint -> %s (best test_acc = %.2f%%)\n"
str_done:    .asciz "\nDone! Best test_acc = %.2f%%\n"

// ----------------------------------------------------------------------------
// Shared global state & weight pointers
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 4
rng_state:   .word 0x53504553
cur_lr:      .float 0.04
cur_decay:   .float 0.999984
cur_bal_lr:  .float 0.12
best_acc:    .float 0.0
model_ready: .word 0
last_corr:   .word 0
last_loss:   .float 0.0
.p2align 3
hdr_n_train: .word 0
hdr_n_test:  .word 0
hdr_in_dim:  .word 0
hdr_n_cls:   .word 0
.p2align 3
hdr_in_bytes:.quad 0

.p2align 4
spmoe_hdr:   .space 64                  // 16 x uint32 header buffer
ep_hits:     .space 64                  // 16 x uint32 epoch total hits
sub_hits:    .space 64                  // 16 x uint32 substep hits
tids:        .space 64                  // 8 pthread_t handles

ptr_X:       .quad 0
ptr_Y:       .quad 0
p_enc_w:     .quad 0                    // Z_DIM * hdr_in_dim floats
p_enc_b:     .quad 0                    // Z_DIM floats
p_rtr_w:     .quad 0                    // N_EXPERTS * Z_DIM floats
p_rtr_b:     .quad 0                    // N_EXPERTS floats
p_rtr_bal:   .quad 0                    // N_EXPERTS floats (aux-loss-free bias)
p_exp_w:     .quad 0                    // N_EXPERTS * Z_DIM * Z_DIM floats
p_exp_b:     .quad 0                    // N_EXPERTS * Z_DIM floats
p_dec_w:     .quad 0                    // hdr_n_cls * Z_DIM floats
p_dec_b:     .quad 0                    // hdr_n_cls floats
p_ctxs:      .quad 0                    // N_THREADS * CTX_SIZE
p_infer_ctx: .quad 0                    // Dedicated inference CTX_SIZE

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// 16-wide unrolled NEON kernels (w2 must be positive multiple of 16)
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
// free_ptr(&slot) helper: x0 = address of pointer global
// ----------------------------------------------------------------------------
free_slot:
    stp  x29, x30, [sp, #-32]!
    str  x19, [sp, #16]
    mov  x29, sp

    mov  x19, x0
    ldr  x0, [x19]
    cbz  x0, 1f
    bl   _free
    str  xzr, [x19]
1:
    ldr  x19, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void spes_moe_free(void)
// ----------------------------------------------------------------------------
_spes_moe_free:
    stp  x29, x30, [sp, #-16]!
    mov  x29, sp

    adrp x9, model_ready@PAGE
    str  wzr, [x9, model_ready@PAGEOFF]

    adrp x0, p_enc_w@PAGE
    add  x0, x0, p_enc_w@PAGEOFF
    bl   free_slot
    adrp x0, p_enc_b@PAGE
    add  x0, x0, p_enc_b@PAGEOFF
    bl   free_slot
    adrp x0, p_rtr_w@PAGE
    add  x0, x0, p_rtr_w@PAGEOFF
    bl   free_slot
    adrp x0, p_rtr_b@PAGE
    add  x0, x0, p_rtr_b@PAGEOFF
    bl   free_slot
    adrp x0, p_rtr_bal@PAGE
    add  x0, x0, p_rtr_bal@PAGEOFF
    bl   free_slot
    adrp x0, p_exp_w@PAGE
    add  x0, x0, p_exp_w@PAGEOFF
    bl   free_slot
    adrp x0, p_exp_b@PAGE
    add  x0, x0, p_exp_b@PAGEOFF
    bl   free_slot
    adrp x0, p_dec_w@PAGE
    add  x0, x0, p_dec_w@PAGEOFF
    bl   free_slot
    adrp x0, p_dec_b@PAGE
    add  x0, x0, p_dec_b@PAGEOFF
    bl   free_slot
    adrp x0, p_ctxs@PAGE
    add  x0, x0, p_ctxs@PAGEOFF
    bl   free_slot
    adrp x0, p_infer_ctx@PAGE
    add  x0, x0, p_infer_ctx@PAGEOFF
    bl   free_slot
    adrp x0, ptr_X@PAGE
    add  x0, x0, ptr_X@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y@PAGE
    add  x0, x0, ptr_Y@PAGEOFF
    bl   free_slot

    adrp x9, hdr_in_dim@PAGE
    str  wzr, [x9, hdr_in_dim@PAGEOFF]
    adrp x9, hdr_n_cls@PAGE
    str  wzr, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, hdr_in_bytes@PAGE
    str  xzr, [x9, hdr_in_bytes@PAGEOFF]

    ldp  x29, x30, [sp], #16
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
    cbz  x20, 2f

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
2:
    mov  x0, x20
    ldr  d8,  [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// alloc_model_buffers(w0 = init_random: 1=rand init, 0=zero calloc)
// Uses hdr_in_dim & hdr_n_cls already populated.
// ----------------------------------------------------------------------------
alloc_model_buffers:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  x21, [sp, #32]
    mov  x29, sp

    mov  w19, w0                        // init_random
    adrp x9,  hdr_in_dim@PAGE
    ldr  w20, [x9, hdr_in_dim@PAGEOFF]
    adrp x9,  hdr_n_cls@PAGE
    ldr  w21, [x9, hdr_n_cls@PAGEOFF]

    // Encoder: Z_DIM * hdr_in_dim floats
    mov  x0, #Z_DIM
    uxtw x9, w20
    mul  x0, x0, x9
    cbz  w19, 1f
    adrp x9, const_scale_e@PAGE
    ldr  s0, [x9, const_scale_e@PAGEOFF]
    bl   alloc_init_rand
    b    2f
1:
    mov  x1, #4
    bl   _calloc
2:
    adrp x9, p_enc_w@PAGE
    str  x0, [x9, p_enc_w@PAGEOFF]

    mov  x0, #Z_DIM
    mov  x1, #4
    bl   _calloc
    adrp x9, p_enc_b@PAGE
    str  x0, [x9, p_enc_b@PAGEOFF]

    // Router: N_EXPERTS * Z_DIM floats
    mov  x0, #(N_EXPERTS * Z_DIM)
    cbz  w19, 3f
    adrp x9, const_scale_r@PAGE
    ldr  s0, [x9, const_scale_r@PAGEOFF]
    bl   alloc_init_rand
    b    4f
3:
    mov  x1, #4
    bl   _calloc
4:
    adrp x9, p_rtr_w@PAGE
    str  x0, [x9, p_rtr_w@PAGEOFF]

    mov  x0, #N_EXPERTS
    mov  x1, #4
    bl   _calloc
    adrp x9, p_rtr_b@PAGE
    str  x0, [x9, p_rtr_b@PAGEOFF]

    mov  x0, #N_EXPERTS
    mov  x1, #4
    bl   _calloc
    adrp x9, p_rtr_bal@PAGE
    str  x0, [x9, p_rtr_bal@PAGEOFF]

    // 16 Experts: 16 * 512 * 512 = 4,194,304 floats
    mov  x0, #4194304
    cbz  w19, 5f
    adrp x9, const_scale_x@PAGE
    ldr  s0, [x9, const_scale_x@PAGEOFF]
    bl   alloc_init_rand
    b    6f
5:
    mov  x1, #4
    bl   _calloc
6:
    adrp x9, p_exp_w@PAGE
    str  x0, [x9, p_exp_w@PAGEOFF]

    mov  x0, #(N_EXPERTS * Z_DIM)
    mov  x1, #4
    bl   _calloc
    adrp x9, p_exp_b@PAGE
    str  x0, [x9, p_exp_b@PAGEOFF]

    // Decoder: hdr_n_cls * Z_DIM floats
    uxtw x0, w21
    mov  x9, #Z_DIM
    mul  x0, x0, x9
    cbz  w19, 7f
    adrp x9, const_scale_d@PAGE
    ldr  s0, [x9, const_scale_d@PAGEOFF]
    bl   alloc_init_rand
    b    8f
7:
    mov  x1, #4
    bl   _calloc
8:
    adrp x9, p_dec_w@PAGE
    str  x0, [x9, p_dec_w@PAGEOFF]

    uxtw x0, w21
    mov  x1, #4
    bl   _calloc
    adrp x9, p_dec_b@PAGE
    str  x0, [x9, p_dec_b@PAGEOFF]

    // Dedicated inference context
    mov  x0, #1
    mov  x1, #CTX_SIZE
    bl   _calloc
    adrp x9, p_infer_ctx@PAGE
    str  x0, [x9, p_infer_ctx@PAGEOFF]

    ldr  x21, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// expert_forward(w0=exp_id, x1=z0_ptr, x2=pre_out, x3=act_out)
// ----------------------------------------------------------------------------
expert_forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    uxtw x9, w0
    adrp x10, p_exp_w@PAGE
    ldr  x19, [x10, p_exp_w@PAGEOFF]
    add  x19, x19, x9, lsl #20          // 512*512*4 = 1 MB per expert

    adrp x10, p_exp_b@PAGE
    ldr  x20, [x10, p_exp_b@PAGEOFF]
    add  x20, x20, x9, lsl #11          // 512*4 = 2 KB per expert

    mov  x21, x1
    mov  x22, x2
    mov  x23, x3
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
    add  x19, x19, x9, lsl #20
    adrp x10, p_exp_b@PAGE
    ldr  x20, [x10, p_exp_b@PAGEOFF]
    add  x20, x20, x9, lsl #11

    mov  x21, x1
    mov  x22, x2
    mov  x23, x3
    mov  x25, x4
    mov  x26, x5
    fmov s18, s0

    adrp x9, const_leaky@PAGE
    ldr  s16, [x9, const_leaky@PAGEOFF]
    fmov s17, wzr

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
    ldr  s0, [x25, x24, lsl #2]
    mov  x0, x26
    mov  x1, x19
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x25, x24, lsl #2]
    fmul s1, s8, s0
    ldr  s2, [x20, x24, lsl #2]
    fsub s2, s2, s1
    str  s2, [x20, x24, lsl #2]

    fneg s0, s1
    fmov s1, s9
    mov  x0, x19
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
// moe_forward(x0 = ctx_ptr, x1 = x[hdr_in_dim]) -> w0 = argmax class
// ----------------------------------------------------------------------------
moe_forward:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    mov  x25, x0                        // ctx_ptr
    mov  x19, x1                        // x_ptr
    adrp x9,  hdr_in_dim@PAGE
    ldr  w27, [x9, hdr_in_dim@PAGEOFF]  // in_dim
    adrp x9,  hdr_in_bytes@PAGE
    ldr  x28, [x9, hdr_in_bytes@PAGEOFF] // in_dim * 4

    adrp x9, const_leaky@PAGE
    ldr  s8, [x9, const_leaky@PAGEOFF]
    fmov s9, wzr

    // 1. Shared Encoder: hdr_in_dim -> Z_DIM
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
    mov  w2, w27
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]
    fmul s2, s0, s8
    fcmp s0, s9
    fcsel s3, s0, s2, gt
    str  s3, [x23, x24, lsl #2]
    add  x20, x20, x28
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 1b

    // 2. Router: Z_DIM -> 16 raw logits in CTX_GLOG, Top-2 by (raw + rtr_bal)
    adrp x9,  p_rtr_w@PAGE
    ldr  x20, [x9, p_rtr_w@PAGEOFF]
    adrp x9,  p_rtr_b@PAGE
    ldr  x21, [x9, p_rtr_b@PAGEOFF]
    adrp x9,  p_rtr_bal@PAGE
    ldr  x27, [x9, p_rtr_bal@PAGEOFF]   // borrow x27 now encoder loop done
    mov  x9,  #CTX_GLOG
    add  x22, x25, x9

    mov  w24, #0
2:
    mov  x0, x20
    mov  x1, x23
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x22, x24, lsl #2]         // raw logit (no bal!)
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_EXPERTS
    b.lt 2b

    // Top-2 scan using selection score = raw[e] + rtr_bal[e]
    adrp x9, const_neg_inf@PAGE
    ldr  s8, [x9, const_neg_inf@PAGEOFF] // m1_sel
    fmov s9, s8                          // m2_sel
    mov  w19, #0                         // e1
    mov  w26, #1                         // e2
    mov  w24, #0
3:
    ldr  s0, [x22, x24, lsl #2]         // raw
    ldr  s1, [x27, x24, lsl #2]         // bal
    fadd s0, s0, s1                     // sel = raw + bal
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

    // Top-2 Softmax on PURE raw logits (NaN-proof single expf with arg <= 0)
    ldr  s8, [x22, w19, uxtw #2]        // raw[e1]
    ldr  s9, [x22, w26, uxtw #2]        // raw[e2]
    fcmp s8, s9
    b.lt 50f
    fsub s0, s9, s8                     // raw[e2] - raw[e1] <= 0
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0
    fdiv s8, s1, s2                     // g1
    fdiv s9, s0, s2                     // g2
    b    51f
50:
    fsub s0, s8, s9                     // raw[e1] - raw[e2] < 0
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0
    fdiv s8, s0, s2                     // g1
    fdiv s9, s1, s2                     // g2
51:
    mov  x9, #CTX_G1
    str  s8, [x25, x9]
    mov  x9, #CTX_G2
    str  s9, [x25, x9]

    // 3. Run only Top-2 Experts (e1 and e2)
    mov  w0, w19
    mov  x1, x23
    mov  x9, #CTX_E1_PRE
    add  x2, x25, x9
    mov  x9, #CTX_E1_ACT
    add  x3, x25, x9
    bl   expert_forward

    mov  w0, w26
    mov  x1, x23
    mov  x9, #CTX_E2_PRE
    add  x2, x25, x9
    mov  x9, #CTX_E2_ACT
    add  x3, x25, x9
    bl   expert_forward

    // Combine: z_out = z0 + g1 * e1_act + g2 * e2_act
    mov  x9, #CTX_E1_ACT
    add  x20, x25, x9
    mov  x9, #CTX_E2_ACT
    add  x21, x25, x9
    mov  x9, #CTX_ZOUT
    add  x22, x25, x9
    dup  v20.4s, v8.s[0]
    dup  v21.4s, v9.s[0]

    mov  x0, x23
    mov  x1, x20
    mov  x2, x21
    mov  x3, x22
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

    // 4. Shared Decoder: z_out[Z_DIM] -> logits[hdr_n_cls]
    adrp x9,  hdr_n_cls@PAGE
    ldr  w28, [x9, hdr_n_cls@PAGEOFF]   // n_cls
    adrp x9,  p_dec_w@PAGE
    ldr  x20, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x21, [x9, p_dec_b@PAGEOFF]
    mov  x9, #CTX_LOGITS
    add  x23, x25, x9

    mov  w24, #0
7:
    mov  x0, x20
    mov  x1, x22
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x24, lsl #2]
    fadd s0, s0, s1
    str  s0, [x23, x24, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, w28
    b.lt 7b

    // 5. Softmax + argmax
    ldr  s8, [x23, #0]
    mov  w19, #0
    mov  w24, #1
8:
    cmp  w24, w28
    b.ge 80f
    ldr  s0, [x23, x24, lsl #2]
    fcmp s0, s8
    b.le 9f
    fmov s8, s0
    mov  w19, w24
9:
    add  w24, w24, #1
    b    8b
80:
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
    cmp  w24, w28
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
    cmp  w24, w28
    b.lt 11b

    mov  w0, w19

    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret

// ----------------------------------------------------------------------------
// moe_train_sample(x0 = ctx_ptr, x1 = x[in_dim], w2 = target) -> s0=loss, w0=correct
// ----------------------------------------------------------------------------
moe_train_sample:
    stp  x29, x30, [sp, #-128]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    mov  x25, x0
    mov  x19, x1
    mov  w20, w2
    adrp x9,  hdr_n_cls@PAGE
    ldr  w27, [x9, hdr_n_cls@PAGEOFF]   // n_cls

    bl   moe_forward
    cmp  w0, w20
    cset w26, eq

    // CE loss
    mov  x9, #CTX_PROBS
    add  x21, x25, x9
    ldr  s0, [x21, x20, lsl #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fneg s8, s0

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
    cmp  w24, w27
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

    // --- Backprop Shared Decoder (512 -> hdr_n_cls) ---
    adrp x9,  p_dec_w@PAGE
    ldr  x21, [x9, p_dec_w@PAGEOFF]
    adrp x9,  p_dec_b@PAGE
    ldr  x20, [x9, p_dec_b@PAGEOFF]
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
4:
    ldr  s0, [x22, x24, lsl #2]
    mov  x0, x23
    mov  x1, x21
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
    cmp  w24, w27
    b.lt 4b

    // --- Copy d_zout -> d_z0 ---
    mov  x9, #CTX_DZ0
    add  x20, x25, x9
    mov  x0, x23
    mov  x1, x20
    mov  w2, #Z_DIM
5:
    ldp  q0, q1, [x0], #32
    stp  q0, q1, [x1], #32
    subs w2, w2, #8
    b.gt 5b

    // --- Router Top-2 Gradient (pure on W_r and b_r; rtr_bal is updated at barrier!) ---
    mov  x0, x23
    mov  x9, #CTX_E1_ACT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   dot_neon16
    str  s0, [sp, #112]                 // save d_g1 across dot_neon16!

    mov  x0, x23
    mov  x9, #CTX_E2_ACT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   dot_neon16

    ldr  s16, [sp, #112]                // restore d_g1
    mov  x9, #CTX_G1
    ldr  s17, [x25, x9]
    mov  x9, #CTX_G2
    ldr  s18, [x25, x9]

    fsub s1, s16, s0
    fmul s2, s17, s18
    fmul s16, s1, s2                    // d_m1

    ldr  w21, [x25, #CTX_E1]
    ldr  w22, [x25, #CTX_E2]

    adrp x9,  p_rtr_b@PAGE
    ldr  x10, [x9, p_rtr_b@PAGEOFF]
    fmul s1, s9, s16                    // s1 = lr * d_m1
    str  s1, [sp, #112]                 // save across axpy_wd_neon16!
    ldr  s2, [x10, w21, uxtw #2]
    fsub s2, s2, s1
    str  s2, [x10, w21, uxtw #2]
    ldr  s2, [x10, w22, uxtw #2]
    fadd s2, s2, s1
    str  s2, [x10, w22, uxtw #2]

    adrp x9,  p_rtr_w@PAGE
    ldr  x10, [x9, p_rtr_w@PAGEOFF]
    uxtw x11, w21
    add  x0, x10, x11, lsl #11
    add  x1, x25, #CTX_Z0
    ldr  s0, [sp, #112]
    fneg s0, s0
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    adrp x9,  p_rtr_w@PAGE
    ldr  x10, [x9, p_rtr_w@PAGEOFF]
    uxtw x11, w22
    add  x0, x10, x11, lsl #11
    add  x1, x25, #CTX_Z0
    ldr  s0, [sp, #112]
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    // --- Backprop Top-2 Experts ---
    ldr  w0, [x25, #CTX_E1]
    add  x1, x25, #CTX_Z0
    mov  x9, #CTX_E1_PRE
    add  x2, x25, x9
    mov  x3, x23
    mov  x9, #CTX_DEPRE
    add  x4, x25, x9
    mov  x5, x20
    mov  x9, #CTX_G1
    ldr  s0, [x25, x9]
    bl   expert_backward

    ldr  w0, [x25, #CTX_E2]
    add  x1, x25, #CTX_Z0
    mov  x9, #CTX_E2_PRE
    add  x2, x25, x9
    mov  x3, x23
    mov  x9, #CTX_DEPRE
    add  x4, x25, x9
    mov  x5, x20
    mov  x9, #CTX_G2
    ldr  s0, [x25, x9]
    bl   expert_backward

    // --- Backprop Shared Encoder (hdr_in_dim -> 512) ---
    adrp x9,  hdr_in_dim@PAGE
    ldr  w27, [x9, hdr_in_dim@PAGEOFF]
    adrp x9,  hdr_in_bytes@PAGE
    ldr  x28, [x9, hdr_in_bytes@PAGEOFF]
    adrp x9,  p_enc_w@PAGE
    ldr  x21, [x9, p_enc_w@PAGEOFF]
    adrp x9,  p_enc_b@PAGE
    ldr  x23, [x9, p_enc_b@PAGEOFF]
    add  x22, x25, #CTX_Z0_PRE
    adrp x9,  cur_lr@PAGE
    ldr  s9,  [x9, cur_lr@PAGEOFF]

    mov  w24, #0
6:
    ldr  s0, [x20, x24, lsl #2]
    ldr  s1, [x22, x24, lsl #2]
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
    mov  x1, x19
    mov  w2, w27
    bl   axpy_wd_neon16

    add  x21, x21, x28
    add  w24, w24, #1
    cmp  w24, #Z_DIM
    b.lt 6b

    fmov s0, s8
    mov  w0, w26

    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #128
    ret

// ----------------------------------------------------------------------------
// worker_train(x0 = ctx_ptr) -> x0 = NULL
// ----------------------------------------------------------------------------
worker_train:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    mov  x29, sp

    mov  x19, x0
    ldr  w20, [x19, #CTX_START]
    ldr  w21, [x19, #CTX_END]

    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]
    adrp x9, hdr_in_bytes@PAGE
    ldr  x25, [x9, hdr_in_bytes@PAGEOFF]

    add  x9, x19, #CTX_HITS
    movi v0.4s, #0
    stp  q0, q0, [x9, #0]
    stp  q0, q0, [x9, #32]

    sub  sp, sp, #16
    str  d8, [sp, #0]
    fmov s8, wzr
    mov  w24, #0
1:
    cmp  w20, w21
    b.ge 2f

    mov  x0, x19
    uxtw x9, w20
    mul  x9, x9, x25
    add  x1, x22, x9
    uxtw x10, w20
    ldr  w2, [x23, x10, lsl #2]
    bl   moe_train_sample
    fadd s8, s8, s0
    add  w24, w24, w0

    add  w20, w20, #1
    b    1b

2:
    str  w24, [x19, #CTX_CORRECT]
    str  s8,  [x19, #CTX_LOSS]
    ldr  d8, [sp, #0]
    add  sp, sp, #16

    mov  x0, #0
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// worker_eval(x0 = ctx_ptr) -> x0 = NULL
// ----------------------------------------------------------------------------
worker_eval:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    mov  x29, sp

    mov  x19, x0
    ldr  w20, [x19, #CTX_START]
    ldr  w21, [x19, #CTX_END]
    adrp x9, ptr_X@PAGE
    ldr  x22, [x9, ptr_X@PAGEOFF]
    adrp x9, ptr_Y@PAGE
    ldr  x23, [x9, ptr_Y@PAGEOFF]
    adrp x9, hdr_in_bytes@PAGE
    ldr  x25, [x9, hdr_in_bytes@PAGEOFF]

    sub  sp, sp, #16
    str  d8, [sp, #0]
    fmov s8, wzr
    mov  w24, #0
1:
    cmp  w20, w21
    b.ge 2f

    mov  x0, x19
    uxtw x9, w20
    mul  x9, x9, x25
    add  x1, x22, x9
    bl   moe_forward

    uxtw x10, w20
    ldr  w1, [x23, x10, lsl #2]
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
    ldr  d8, [sp, #0]
    add  sp, sp, #16

    mov  x0, #0
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// run_parallel(x0 = fn_ptr, w1 = range_start, w2 = range_count)
//   -> s0 = avg_loss, s1 = acc_pct (and populates last_corr, last_loss)
// ----------------------------------------------------------------------------
run_parallel:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  d8,  d9,  [sp, #64]
    mov  x29, sp

    mov  x19, x0
    mov  w20, w1
    mov  w21, w2

    adrp x9,  p_ctxs@PAGE
    ldr  x22, [x9, p_ctxs@PAGEOFF]
    adrp x23, tids@PAGE
    add  x23, x23, tids@PAGEOFF

    mov  w24, #0
1:
    mul  w9,  w24, w21
    lsr  w9,  w9,  #3
    add  w9,  w9,  w20
    add  w10, w24, #1
    mul  w10, w10, w21
    lsr  w10, w10, #3
    add  w10, w10, w20

    mov  x11, #CTX_SIZE
    mul  x11, x11, x24
    add  x3,  x22, x11
    str  w24, [x3, #CTX_TID]
    str  w9,  [x3, #CTX_START]
    str  w10, [x3, #CTX_END]

    add  x0,  x23, x24, lsl #3
    mov  x1,  #0
    mov  x2,  x19
    bl   _pthread_create

    add  w24, w24, #1
    cmp  w24, #N_THREADS
    b.lt 1b

    fmov s8, wzr
    mov  w20, #0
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

    adrp x9, last_corr@PAGE
    str  w20, [x9, last_corr@PAGEOFF]
    adrp x9, last_loss@PAGE
    str  s8,  [x9, last_loss@PAGEOFF]

    ucvtf s2, w21
    fdiv  s0, s8, s2
    ucvtf s3, w20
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
// update_load_balance(w0 = sub_cnt)
// Runs single-threaded at barrier between substeps:
//   - Reduces CTX_HITS across threads -> sub_hits[16], accumulates ep_hits[16]
//   - Updates p_rtr_bal[e] proportional to (avg_hits - hits[e]) / max(avg, 1)
//   - Re-centers p_rtr_bal to zero mean and clamps to [-2.5, +2.5]
// ----------------------------------------------------------------------------
update_load_balance:
    adrp x9,  p_ctxs@PAGE
    ldr  x10, [x9, p_ctxs@PAGEOFF]
    adrp x11, sub_hits@PAGE
    add  x11, x11, sub_hits@PAGEOFF
    adrp x12, ep_hits@PAGE
    add  x12, x12, ep_hits@PAGEOFF

    mov  w13, #0                        // e = 0..15
1:
    mov  w14, #0                        // sum_e
    mov  w15, #0                        // t = 0..7
2:
    mov  x16, #CTX_SIZE
    mul  x16, x16, x15
    add  x17, x10, x16
    add  x17, x17, #CTX_HITS
    ldr  w16, [x17, w13, uxtw #2]
    add  w14, w14, w16
    add  w15, w15, #1
    cmp  w15, #N_THREADS
    b.lt 2b

    str  w14, [x11, w13, uxtw #2]
    ldr  w16, [x12, w13, uxtw #2]
    add  w16, w16, w14
    str  w16, [x12, w13, uxtw #2]

    add  w13, w13, #1
    cmp  w13, #N_EXPERTS
    b.lt 1b

    // avg = (2 * sub_cnt) / 16 = sub_cnt * 0.125
    ucvtf s0, w0
    adrp x9, const_eighth@PAGE
    ldr  s1, [x9, const_eighth@PAGEOFF]
    fmul s0, s0, s1                     // s0 = avg
    adrp x9, const_one@PAGE
    ldr  s2, [x9, const_one@PAGEOFF]
    fmax s3, s0, s2                     // s3 = max(avg, 1.0)
    adrp x9, const_neg_one@PAGE
    ldr  s4, [x9, const_neg_one@PAGEOFF]
    adrp x9, cur_bal_lr@PAGE
    ldr  s5, [x9, cur_bal_lr@PAGEOFF]

    adrp x9, p_rtr_bal@PAGE
    ldr  x13, [x9, p_rtr_bal@PAGEOFF]
    fmov s6, wzr                        // sum_bal
    mov  w14, #0
3:
    ldr  w15, [x11, w14, uxtw #2]
    ucvtf s7, w15
    fsub s7, s0, s7                     // avg - hits[e]
    fdiv s7, s7, s3                     // normalized error
    fmin s7, s7, s2
    fmax s7, s7, s4                     // clamp [-1, +1]
    fmul s7, s7, s5
    ldr  s16, [x13, w14, uxtw #2]
    fadd s16, s16, s7
    str  s16, [x13, w14, uxtw #2]
    fadd s6, s6, s16
    add  w14, w14, #1
    cmp  w14, #N_EXPERTS
    b.lt 3b

    // Zero-mean center & clamp p_rtr_bal to [-2.5, +2.5]
    adrp x9, const_sixt@PAGE
    ldr  s1, [x9, const_sixt@PAGEOFF]
    fmul s6, s6, s1                     // mean_bal
    adrp x9, const_bal_cap@PAGE
    ldr  s2, [x9, const_bal_cap@PAGEOFF]
    adrp x9, const_bal_ncap@PAGE
    ldr  s3, [x9, const_bal_ncap@PAGEOFF]

    mov  w14, #0
4:
    ldr  s16, [x13, w14, uxtw #2]
    fsub s16, s16, s6
    fmin s16, s16, s2
    fmax s16, s16, s3
    str  s16, [x13, w14, uxtw #2]
    add  w14, w14, #1
    cmp  w14, #N_EXPERTS
    b.lt 4b
    ret

// ----------------------------------------------------------------------------
// int spes_moe_save(const char *model_path) -> 0 on success, -1 on error
// ----------------------------------------------------------------------------
_spes_moe_save:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  x21, [sp, #32]
    mov  x29, sp

    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, save_fail
    cbz  x0, save_fail

    adrp x1, str_wb@PAGE
    add  x1, x1, str_wb@PAGEOFF
    bl   _fopen
    cbz  x0, save_fail
    mov  x19, x0                        // FILE*

    // Populate 64-byte spmoe_hdr (zero first)
    adrp x20, spmoe_hdr@PAGE
    add  x20, x20, spmoe_hdr@PAGEOFF
    movi v0.4s, #0
    stp  q0, q0, [x20, #0]
    stp  q0, q0, [x20, #32]

    movz w9, #0x5053
    movk w9, #0x4F4D, lsl #16
    str  w9, [x20, #0]
    mov  w9, #SPMOE_VER
    str  w9, [x20, #4]
    adrp x10, hdr_in_dim@PAGE
    ldr  w21, [x10, hdr_in_dim@PAGEOFF]
    str  w21, [x20, #8]
    mov  w9, #Z_DIM
    str  w9, [x20, #12]
    mov  w9, #N_EXPERTS
    str  w9, [x20, #16]
    adrp x10, hdr_n_cls@PAGE
    ldr  w9, [x10, hdr_n_cls@PAGEOFF]
    str  w9, [x20, #20]
    adrp x10, best_acc@PAGE
    ldr  s0, [x10, best_acc@PAGEOFF]
    str  s0, [x20, #32]

    mov  x0, x20
    mov  x1, #1
    mov  x2, #64
    mov  x3, x19
    bl   _fwrite

    // 1. p_enc_w (Z_DIM * in_dim)
    adrp x9, p_enc_w@PAGE
    ldr  x0, [x9, p_enc_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    uxtw x9, w21
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fwrite

    // 2. p_enc_b (Z_DIM)
    adrp x9, p_enc_b@PAGE
    ldr  x0, [x9, p_enc_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    mov  x3, x19
    bl   _fwrite

    // 3. p_rtr_w (N_EXPERTS * Z_DIM)
    adrp x9, p_rtr_w@PAGE
    ldr  x0, [x9, p_rtr_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fwrite

    // 4. p_rtr_b (N_EXPERTS)
    adrp x9, p_rtr_b@PAGE
    ldr  x0, [x9, p_rtr_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fwrite

    // 5. p_rtr_bal (N_EXPERTS)
    adrp x9, p_rtr_bal@PAGE
    ldr  x0, [x9, p_rtr_bal@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fwrite

    // 6. p_exp_w (4,194,304)
    adrp x9, p_exp_w@PAGE
    ldr  x0, [x9, p_exp_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #4194304
    mov  x3, x19
    bl   _fwrite

    // 7. p_exp_b (N_EXPERTS * Z_DIM)
    adrp x9, p_exp_b@PAGE
    ldr  x0, [x9, p_exp_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fwrite

    // 8. p_dec_w (n_cls * Z_DIM)
    adrp x9, hdr_n_cls@PAGE
    ldr  w20, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, p_dec_w@PAGE
    ldr  x0, [x9, p_dec_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fwrite

    // 9. p_dec_b (n_cls)
    adrp x9, p_dec_b@PAGE
    ldr  x0, [x9, p_dec_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fwrite

    mov  x0, x19
    bl   _fclose
    mov  w0, #0
    b    save_ret

save_fail:
    mov  w0, #-1
save_ret:
    ldr  x21, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// int spes_moe_load(const char *model_path) -> 0 on success, -1 on error
// ----------------------------------------------------------------------------
_spes_moe_load:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  x21, [sp, #32]
    mov  x29, sp

    cbz  x0, load_fail
    mov  x21, x0
    bl   _spes_moe_free

    mov  x0, x21
    adrp x1, str_rb@PAGE
    add  x1, x1, str_rb@PAGEOFF
    bl   _fopen
    cbz  x0, load_fail
    mov  x19, x0

    adrp x20, spmoe_hdr@PAGE
    add  x20, x20, spmoe_hdr@PAGEOFF
    mov  x0, x20
    mov  x1, #1
    mov  x2, #64
    mov  x3, x19
    bl   _fread
    cmp  x0, #64
    b.ne load_close_fail

    // Validate magic, version, dims
    ldr  w9, [x20, #0]
    movz w10, #0x5053
    movk w10, #0x4F4D, lsl #16
    cmp  w9, w10
    b.ne load_close_fail
    ldr  w9, [x20, #4]
    cmp  w9, #SPMOE_VER
    b.ne load_close_fail

    ldr  w21, [x20, #8]                 // in_dim
    cmp  w21, #16
    b.lt load_close_fail
    cmp  w21, #MAX_IN_DIM
    b.gt load_close_fail
    tst  w21, #15
    b.ne load_close_fail

    ldr  w9, [x20, #12]
    cmp  w9, #Z_DIM
    b.ne load_close_fail
    ldr  w9, [x20, #16]
    cmp  w9, #N_EXPERTS
    b.ne load_close_fail

    ldr  w9, [x20, #20]                 // n_cls
    cmp  w9, #2
    b.lt load_close_fail
    cmp  w9, #MAX_CLASSES
    b.gt load_close_fail

    adrp x10, hdr_in_dim@PAGE
    str  w21, [x10, hdr_in_dim@PAGEOFF]
    adrp x10, hdr_n_cls@PAGE
    str  w9, [x10, hdr_n_cls@PAGEOFF]
    uxtw x11, w21
    lsl  x11, x11, #2
    adrp x10, hdr_in_bytes@PAGE
    str  x11, [x10, hdr_in_bytes@PAGEOFF]

    ldr  s0, [x20, #32]
    adrp x10, best_acc@PAGE
    str  s0, [x10, best_acc@PAGEOFF]

    mov  w0, #0                         // zero alloc buffers
    bl   alloc_model_buffers

    // Read 9 tensors
    adrp x9, p_enc_w@PAGE
    ldr  x0, [x9, p_enc_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    uxtw x9, w21
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fread

    adrp x9, p_enc_b@PAGE
    ldr  x0, [x9, p_enc_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    mov  x3, x19
    bl   _fread

    adrp x9, p_rtr_w@PAGE
    ldr  x0, [x9, p_rtr_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fread

    adrp x9, p_rtr_b@PAGE
    ldr  x0, [x9, p_rtr_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fread

    adrp x9, p_rtr_bal@PAGE
    ldr  x0, [x9, p_rtr_bal@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fread

    adrp x9, p_exp_w@PAGE
    ldr  x0, [x9, p_exp_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #4194304
    mov  x3, x19
    bl   _fread

    adrp x9, p_exp_b@PAGE
    ldr  x0, [x9, p_exp_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fread

    adrp x9, hdr_n_cls@PAGE
    ldr  w20, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, p_dec_w@PAGE
    ldr  x0, [x9, p_dec_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fread

    adrp x9, p_dec_b@PAGE
    ldr  x0, [x9, p_dec_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fread

    mov  x0, x19
    bl   _fclose

    adrp x9, model_ready@PAGE
    mov  w10, #1
    str  w10, [x9, model_ready@PAGEOFF]
    mov  w0, #0
    b    load_ret

load_close_fail:
    mov  x0, x19
    bl   _fclose
    bl   _spes_moe_free
load_fail:
    mov  w0, #-1
load_ret:
    ldr  x21, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// int spes_moe_infer(const float *x, float *out_probs, int *out_e1, int *out_e2)
// Returns predicted class index (>= 0) or -1 if invalid/not ready.
// ----------------------------------------------------------------------------
_spes_moe_infer:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x29, sp

    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, infer_fail
    cbz  x0, infer_fail

    mov  x19, x1                        // out_probs
    mov  x20, x2                        // out_e1
    mov  x21, x3                        // out_e2

    mov  x1, x0                         // x
    adrp x9, p_infer_ctx@PAGE
    ldr  x22, [x9, p_infer_ctx@PAGEOFF]
    mov  x0, x22
    bl   moe_forward                    // w0 = pred class

    cbz  x20, 1f
    ldr  w9, [x22, #CTX_E1]
    str  w9, [x20]
1:
    cbz  x21, 2f
    ldr  w9, [x22, #CTX_E2]
    str  w9, [x21]
2:
    cbz  x19, 3f
    adrp x9, hdr_n_cls@PAGE
    ldr  w10, [x9, hdr_n_cls@PAGEOFF]
    mov  x11, #CTX_PROBS
    add  x11, x22, x11
    mov  w12, #0
4:
    cmp  w12, w10
    b.ge 3f
    ldr  s0, [x11, w12, uxtw #2]
    str  s0, [x19, w12, uxtw #2]
    add  w12, w12, #1
    b    4b
3:
    b    infer_ret

infer_fail:
    mov  w0, #-1
infer_ret:
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// Metadata getters
// ----------------------------------------------------------------------------
_spes_moe_in_dim:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    adrp x9, hdr_in_dim@PAGE
    ldr  w0, [x9, hdr_in_dim@PAGEOFF]
    ret
1:
    mov  w0, #0
    ret

_spes_moe_n_classes:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    adrp x9, hdr_n_cls@PAGE
    ldr  w0, [x9, hdr_n_cls@PAGEOFF]
    ret
1:
    mov  w0, #0
    ret

_spes_moe_n_experts:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    mov  w0, #N_EXPERTS
    ret
1:
    mov  w0, #0
    ret

// ----------------------------------------------------------------------------
// int spes_moe_train_file(x0 = dataset_path, x1 = out_spmoe_path, w2 = epochs, x3 = out_best_acc)
// ----------------------------------------------------------------------------
_spes_moe_train_file:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    cbz  x0, train_fail
    mov  x25, x0                        // dataset_path
    mov  x26, x1                        // out_spmoe_path (nullable)
    cmp  w2, #1
    mov  w9, #DEF_EPOCHS
    csel w27, w2, w9, ge                // epochs
    mov  x28, x3                        // out_best_acc (nullable)

    bl   _spes_moe_free

    // Reset optimizer state & RNG cleanly across invocations
    adrp x9, rng_state@PAGE
    movz w10, #0x4553
    movk w10, #0x5350, lsl #16
    str  w10, [x9, rng_state@PAGEOFF]
    adrp x9, const_lr_init@PAGE
    ldr  s0, [x9, const_lr_init@PAGEOFF]
    adrp x9, cur_lr@PAGE
    str  s0, [x9, cur_lr@PAGEOFF]
    adrp x9, const_wd@PAGE
    ldr  s1, [x9, const_wd@PAGEOFF]
    adrp x9, const_one@PAGE
    ldr  s2, [x9, const_one@PAGEOFF]
    fmsub s2, s0, s1, s2
    adrp x9, cur_decay@PAGE
    str  s2, [x9, cur_decay@PAGEOFF]
    adrp x9, const_bal_lr@PAGE
    ldr  s0, [x9, const_bal_lr@PAGEOFF]
    adrp x9, cur_bal_lr@PAGE
    str  s0, [x9, cur_bal_lr@PAGEOFF]
    adrp x9, best_acc@PAGE
    str  wzr, [x9, best_acc@PAGEOFF]

    adrp x0, str_banner@PAGE
    add  x0, x0, str_banner@PAGEOFF
    bl   _printf

    mov  x0, x25
    adrp x1, str_rb@PAGE
    add  x1, x1, str_rb@PAGEOFF
    bl   _fopen
    cbnz x0, tf_file_ok

    sub  sp, sp, #16
    str  x25, [sp, #0]
    adrp x0, str_err_f@PAGE
    add  x0, x0, str_err_f@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    b    train_fail

tf_file_ok:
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

    cmp  w22, #16
    b.lt tf_bad_hdr
    cmp  w22, #MAX_IN_DIM
    b.gt tf_bad_hdr
    tst  w22, #15
    b.ne tf_bad_hdr
    cmp  w23, #2
    b.lt tf_bad_hdr
    cmp  w23, #MAX_CLASSES
    b.gt tf_bad_hdr

    uxtw x9, w22
    lsl  x9, x9, #2                     // in_dim * 4
    adrp x10, hdr_in_bytes@PAGE
    str  x9, [x10, hdr_in_bytes@PAGEOFF]

    // Print metadata
    sub  sp, sp, #48
    uxtw x9,  w22
    mov  x10, #Z_DIM
    mov  x11, #N_EXPERTS
    uxtw x12, w23
    mov  x13, #N_THREADS
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    str  x12, [sp, #24]
    str  x13, [sp, #32]
    adrp x0, str_meta@PAGE
    add  x0, x0, str_meta@PAGEOFF
    bl   _printf
    add  sp, sp, #48

    sub  sp, sp, #32
    uxtw x9,  w20
    uxtw x10, w21
    mov  x11, #N_SUBSTEPS
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    adrp x0, str_data@PAGE
    add  x0, x0, str_data@PAGEOFF
    bl   _printf
    add  sp, sp, #32

    // Read X & Y
    adrp x9, hdr_in_bytes@PAGE
    ldr  x25, [x9, hdr_in_bytes@PAGEOFF]
    uxtw x0, w24
    mul  x0, x0, x25
    bl   _malloc
    adrp x9, ptr_X@PAGE
    str  x0, [x9, ptr_X@PAGEOFF]
    mov  x1, x25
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

    // Allocate model weights (rand init) + worker contexts
    mov  w0, #1
    bl   alloc_model_buffers

    mov  x0, #N_THREADS
    mov  x1, #CTX_SIZE
    bl   _calloc
    adrp x9, p_ctxs@PAGE
    str  x0, [x9, p_ctxs@PAGEOFF]

    adrp x9, model_ready@PAGE
    mov  w10, #1
    str  w10, [x9, model_ready@PAGEOFF]

    adrp x0, str_hdr@PAGE
    add  x0, x0, str_hdr@PAGEOFF
    bl   _printf
    adrp x0, str_sep@PAGE
    add  x0, x0, str_sep@PAGEOFF
    bl   _printf

    mov  w19, #0                        // epoch = 0..epochs-1
ep_loop:
    // Zero ep_hits[16]
    adrp x9, ep_hits@PAGE
    add  x9, x9, ep_hits@PAGEOFF
    movi v0.4s, #0
    stp  q0, q0, [x9, #0]
    stp  q0, q0, [x9, #32]

    fmov s8, wzr                        // epoch loss sum
    mov  w23, #0                        // epoch correct sum
    mov  w25, #0                        // sub = 0..N_SUBSTEPS-1
sub_loop:
    mul  w9,  w25, w20
    lsr  w9,  w9,  #3                   // sub_start
    add  w10, w25, #1
    mul  w10, w10, w20
    lsr  w10, w10, #3                   // sub_end
    sub  w24, w10, w9                   // sub_cnt

    adrp x0, worker_train@PAGE
    add  x0, x0, worker_train@PAGEOFF
    mov  w1, w9
    mov  w2, w24
    bl   run_parallel

    adrp x9, last_corr@PAGE
    ldr  w10, [x9, last_corr@PAGEOFF]
    add  w23, w23, w10
    adrp x9, last_loss@PAGE
    ldr  s0, [x9, last_loss@PAGEOFF]
    fadd s8, s8, s0

    mov  w0, w24
    bl   update_load_balance

    add  w25, w25, #1
    cmp  w25, #N_SUBSTEPS
    b.lt sub_loop

    // Compute epoch train avg_loss (s8) & train_acc (s9)
    ucvtf s2, w20
    fdiv  s8, s8, s2
    ucvtf s3, w23
    adrp  x9, const_hundred@PAGE
    ldr   s4, [x9, const_hundred@PAGEOFF]
    fmul  s3, s3, s4
    fdiv  s9, s3, s2

    // Decay lr & update fused WD factor once per epoch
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

    // Decay aux-loss-free balance rate so late epochs specialize cleanly
    adrp x9,  cur_bal_lr@PAGE
    add  x9,  x9, cur_bal_lr@PAGEOFF
    ldr  s0,  [x9]
    adrp x10, const_bal_decay@PAGE
    ldr  s1,  [x10, const_bal_decay@PAGEOFF]
    fmul s0,  s0, s1
    str  s0,  [x9]

do_eval:
    adrp x0, worker_eval@PAGE
    add  x0, x0, worker_eval@PAGEOFF
    mov  w1, w20
    mov  w2, w21
    bl   run_parallel                   // s0 = test_loss, s1 = test_acc
    fmov w25, s1                        // preserve test_acc across _printf!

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

    fmov s1, w25
    adrp x9, best_acc@PAGE
    add  x9, x9, best_acc@PAGEOFF
    ldr  s2, [x9]
    fcmp s1, s2
    b.le next_ep
    str  s1, [x9]
    cbz  x26, next_ep
    mov  x0, x26
    bl   _spes_moe_save

next_ep:
    add  w19, w19, #1
    cmp  w19, w27
    b.lt ep_loop

    // Print last epoch total expert hits across all substeps & threads
    adrp x0, str_exp_hd@PAGE
    add  x0, x0, str_exp_hd@PAGEOFF
    bl   _printf

    adrp x22, ep_hits@PAGE
    add  x22, x22, ep_hits@PAGEOFF
    mov  w23, #0
exp_print_loop:
    ldr  w24, [x22, w23, uxtw #2]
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

    // Reload/keep best checkpoint if saved so memory matches best_acc
    cbz  x26, no_ckpt_msg
    mov  x0, x26
    bl   _spes_moe_load

    adrp x9, best_acc@PAGE
    ldr  s0, [x9, best_acc@PAGEOFF]
    fcvt d0, s0
    sub  sp, sp, #16
    str  x26, [sp, #0]
    str  d0,  [sp, #8]
    adrp x0, str_saved@PAGE
    add  x0, x0, str_saved@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    b    finish_train

no_ckpt_msg:
    adrp x9, best_acc@PAGE
    ldr  s0, [x9, best_acc@PAGEOFF]
    fcvt d0, s0
    sub  sp, sp, #16
    str  d0, [sp, #0]
    adrp x0, str_done@PAGE
    add  x0, x0, str_done@PAGEOFF
    bl   _printf
    add  sp, sp, #16

finish_train:
    // Free raw training dataset buffers (keep loaded model for immediate infer)
    adrp x0, ptr_X@PAGE
    add  x0, x0, ptr_X@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y@PAGE
    add  x0, x0, ptr_Y@PAGEOFF
    bl   free_slot

    cbz  x28, 1f
    adrp x9, best_acc@PAGE
    ldr  s0, [x9, best_acc@PAGEOFF]
    str  s0, [x28]
1:
    mov  w0, #0
    b    train_ret

tf_bad_hdr:
    sub  sp, sp, #16
    uxtw x9, w22
    uxtw x10, w23
    str  x9, [sp, #0]
    str  x10, [sp, #8]
    adrp x0, str_err_hdr@PAGE
    add  x0, x0, str_err_hdr@PAGEOFF
    bl   _printf
    add  sp, sp, #16
    mov  x0, x19
    bl   _fclose
train_fail:
    mov  w0, #-1
train_ret:
    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret
