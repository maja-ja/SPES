// ============================================================================
// SPES Stage A0 + A2 — Multi-Core (8 Threads) Pure ARM64 + NEON Sparse MoE
// Library + Training Core (Zero External Open-Source Dependencies)
//
// Supports:
//   - .bin v1 / .spmoe v1 (Single Classification Head, 100% Stage A0 compatible)
//   - .spbin2 v2 / .spmoe v2 (Multi-Head: Risk + Tag/Goal + 128-dim L2 Embed)
//   - DeepSeek-V3 Aux-Loss-Free Load Balancing via barrier-synchronized p_rtr_bal
// ============================================================================

.global _spes_moe_load
.global _spes_moe_save
.global _spes_moe_infer
.global _spes_moe_infer_v2
.global _spes_moe_in_dim
.global _spes_moe_n_classes
.global _spes_moe_n_experts
.global _spes_moe_n_tags
.global _spes_moe_embed_dim
.global _spes_moe_version
.global _spes_moe_free
.global _spes_moe_train_file
.p2align 2

.equ Z_DIM,        512
.equ N_EXPERTS,    16
.equ MAX_IN_DIM,   8192
.equ MAX_CLASSES,  64
.equ MAX_EMB_DIM,  128
.equ N_THREADS,    8
.equ N_SUBSTEPS,   8
.equ DEF_EPOCHS,   16
.equ SPMOE_MAGIC,  0x4F4D5053           // "SPMO" little-endian
.equ SPBIN2_MAGIC, 0x32425053           // "SPB2" little-endian

// Per-thread ThreadCtx byte offsets (all vector buffers 16-byte aligned)
.equ CTX_TID,        0
.equ CTX_START,      4
.equ CTX_END,        8
.equ CTX_CORRECT,    12
.equ CTX_LOSS,       16
.equ CTX_TAG_CORR,   20
.equ CTX_HITS,       24                 // 16 * 4 = 64 B (24..87)
.equ CTX_E1,         88
.equ CTX_E2,         92
.equ CTX_Z0_PRE,     96                 // 2048 B
.equ CTX_Z0,         2144               // 2048 B
.equ CTX_GLOG,       4192               // 64 B
.equ CTX_E1_PRE,     4256               // 2048 B
.equ CTX_E1_ACT,     6304               // 2048 B
.equ CTX_E2_PRE,     8352               // 2048 B
.equ CTX_E2_ACT,     10400              // 2048 B
.equ CTX_ZOUT,       12448              // 2048 B
.equ CTX_LOGITS,     14496              // 256 B (Head 1)
.equ CTX_PROBS,      14752              // 256 B
.equ CTX_DLOG,       15008              // 256 B
.equ CTX_DZOUT,      15264              // 2048 B
.equ CTX_DEPRE,      17312              // 2048 B
.equ CTX_DZ0,        19360              // 2048 B
.equ CTX_G1,         21408              // 4 B
.equ CTX_G2,         21412              // 4 B
.equ CTX_TAG_PRED,   21416              // 4 B
.equ CTX_INV_NORM,   21420              // 4 B
.equ CTX_EMB_SIM,    21424              // 4 B (accumulated in worker_eval / per sample)
.equ CTX_TAG_LOGITS, 21440              // 256 B (Head 2, 16-byte aligned)
.equ CTX_TAG_PROBS,  21696              // 256 B
.equ CTX_TAG_DLOG,   21952              // 256 B
.equ CTX_EMB_OUT,    22208              // 512 B (128 floats, Head 3 normalized u)
.equ CTX_EMB_DEMB,   22720              // 512 B (128 floats, cosine grad)
.equ CTX_SIZE,       23232              // 16-byte aligned (~22.7 KB)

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
const_emb_w:    .float 0.60

.section __TEXT,__cstring
str_rb:       .asciz "rb"
str_wb:       .asciz "wb"
str_err_f:    .asciz "ERROR: cannot open dataset %s\n"
str_err_hdr:  .asciz "ERROR: invalid dataset dims (in_dim=%u, classes=%u, tags=%u, emb=%u)\n"
str_banner1:  .asciz "=== SPES Stage A0: 8-Thread Pure ARM64 + NEON Sparse MoE ===\n"
str_banner2:  .asciz "=== SPES Stage A2: 8-Thread Multi-Head + 128D Retrieval Sparse MoE ===\n"
str_meta1:    .asciz "Model: in_dim=%u, z_dim=%u, experts=%u (Top-2), classes=%u | Threads: %d\n"
str_meta2:    .asciz "Model v2: in_dim=%u, z_dim=%u, experts=%u (Top-2), risk=%u, tag=%u, emb=%u | Threads: %d\n"
str_data:     .asciz "Dataset: train=%u, test=%u | Aux-loss-free barrier balancing (%d substeps/epoch)\n"
str_hdr1:     .asciz "epoch | train_loss | train_acc | test_loss | test_acc\n"
str_sep1:     .asciz "------+------------+-----------+-----------+----------\n"
str_row1:     .asciz "%5d | %10.4f | %8.2f%% | %9.4f | %7.2f%%\n"
str_hdr2:     .asciz "epoch | train_loss | risk_tr%% | risk_te%% |  tag_te%% | emb_cos\n"
str_sep2:     .asciz "------+------------+----------+----------+----------+--------\n"
str_row2:     .asciz "%5d | %10.4f | %7.2f%% | %7.2f%% | %7.2f%% |  %.4f\n"
str_exp_hd:   .asciz "\nExpert routing hits (last epoch, Top-2 across 16 experts):\n "
str_exp_it:   .asciz " E%02d:%u"
str_saved:    .asciz "\nSaved best checkpoint -> %s (best score = %.2f%%)\n"
str_done:     .asciz "\nDone! Best score = %.2f%%\n"

// ----------------------------------------------------------------------------
// Shared global state & weight pointers (all .quad 8-byte aligned!)
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 4
rng_state:    .word 0x53504553
cur_lr:       .float 0.04
cur_decay:    .float 0.999984
cur_bal_lr:   .float 0.12
best_acc:     .float 0.0
model_ready:  .word 0
last_corr:    .word 0
last_tag_corr:.word 0
last_loss:    .float 0.0
last_emb_sim: .float 0.0
hdr_version:  .word 1
hdr_n_train:  .word 0
hdr_n_test:   .word 0
hdr_in_dim:   .word 0
hdr_n_cls:    .word 0
hdr_n_tag:    .word 0
hdr_emb_dim:  .word 0

.p2align 3
hdr_in_bytes: .quad 0
hdr_emb_bytes:.quad 0

.p2align 4
spmoe_hdr:    .space 64
ep_hits:      .space 64
sub_hits:     .space 64
tids:         .space 64

.p2align 3
ptr_X:        .quad 0
ptr_Y:        .quad 0
ptr_Y_tag:    .quad 0
ptr_Y_emb:    .quad 0
p_enc_w:      .quad 0
p_enc_b:      .quad 0
p_rtr_w:      .quad 0
p_rtr_b:      .quad 0
p_rtr_bal:    .quad 0
p_exp_w:      .quad 0
p_exp_b:      .quad 0
p_dec_w:      .quad 0
p_dec_b:      .quad 0
p_tag_w:      .quad 0
p_tag_b:      .quad 0
p_emb_w:      .quad 0
p_emb_b:      .quad 0
p_ctxs:       .quad 0
p_infer_ctx:  .quad 0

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
// free_slot(x0 = &ptr)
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
    adrp x0, p_tag_w@PAGE
    add  x0, x0, p_tag_w@PAGEOFF
    bl   free_slot
    adrp x0, p_tag_b@PAGE
    add  x0, x0, p_tag_b@PAGEOFF
    bl   free_slot
    adrp x0, p_emb_w@PAGE
    add  x0, x0, p_emb_w@PAGEOFF
    bl   free_slot
    adrp x0, p_emb_b@PAGE
    add  x0, x0, p_emb_b@PAGEOFF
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
    adrp x0, ptr_Y_tag@PAGE
    add  x0, x0, ptr_Y_tag@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y_emb@PAGE
    add  x0, x0, ptr_Y_emb@PAGEOFF
    bl   free_slot

    adrp x9, hdr_version@PAGE
    mov  w10, #1
    str  w10, [x9, hdr_version@PAGEOFF]
    adrp x9, hdr_in_dim@PAGE
    str  wzr, [x9, hdr_in_dim@PAGEOFF]
    adrp x9, hdr_n_cls@PAGE
    str  wzr, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, hdr_n_tag@PAGE
    str  wzr, [x9, hdr_n_tag@PAGEOFF]
    adrp x9, hdr_emb_dim@PAGE
    str  wzr, [x9, hdr_emb_dim@PAGEOFF]
    adrp x9, hdr_in_bytes@PAGE
    str  xzr, [x9, hdr_in_bytes@PAGEOFF]
    adrp x9, hdr_emb_bytes@PAGE
    str  xzr, [x9, hdr_emb_bytes@PAGEOFF]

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
    add  x9,  x9, rng_state@PAGEOFF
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
// alloc_linear_head(w0 = init_random, w1 = out_dim, s0 = scale, x2 = &p_w, x3 = &p_b)
// Shared allocator helper for dec / tag / emb heads.
// ----------------------------------------------------------------------------
alloc_linear_head:
    stp  x29, x30, [sp, #-64]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    str  d8,  [sp, #48]
    mov  x29, sp

    mov  w19, w0
    mov  w20, w1
    fmov s8,  s0
    mov  x21, x2                        // &p_w
    mov  x22, x3                        // &p_b

    uxtw x0, w20
    mov  x9, #Z_DIM
    mul  x0, x0, x9
    cbz  w19, 1f
    fmov s0, s8
    bl   alloc_init_rand
    b    2f
1:
    mov  x1, #4
    bl   _calloc
2:
    str  x0, [x21]

    uxtw x0, w20
    mov  x1, #4
    bl   _calloc
    str  x0, [x22]

    ldr  d8,  [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// alloc_model_buffers(w0 = init_random)
// ----------------------------------------------------------------------------
alloc_model_buffers:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    str  x21, [sp, #32]
    mov  x29, sp

    mov  w19, w0
    adrp x9,  hdr_in_dim@PAGE
    ldr  w20, [x9, hdr_in_dim@PAGEOFF]
    adrp x9,  hdr_n_cls@PAGE
    ldr  w21, [x9, hdr_n_cls@PAGEOFF]

    // Encoder: Z_DIM * in_dim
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

    // Router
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

    // 16 Experts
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

    // Head 1 (Primary / Risk classes)
    mov  w0, w19
    mov  w1, w21
    adrp x9, const_scale_d@PAGE
    ldr  s0, [x9, const_scale_d@PAGEOFF]
    adrp x2, p_dec_w@PAGE
    add  x2, x2, p_dec_w@PAGEOFF
    adrp x3, p_dec_b@PAGE
    add  x3, x3, p_dec_b@PAGEOFF
    bl   alloc_linear_head

    // Head 2 (Tag / Goal head, if hdr_n_tag > 0)
    adrp x9, hdr_n_tag@PAGE
    ldr  w1, [x9, hdr_n_tag@PAGEOFF]
    cbz  w1, 7f
    mov  w0, w19
    adrp x9, const_scale_d@PAGE
    ldr  s0, [x9, const_scale_d@PAGEOFF]
    adrp x2, p_tag_w@PAGE
    add  x2, x2, p_tag_w@PAGEOFF
    adrp x3, p_tag_b@PAGE
    add  x3, x3, p_tag_b@PAGEOFF
    bl   alloc_linear_head
7:
    // Head 3 (Retrieval embedding projection, if hdr_emb_dim > 0)
    adrp x9, hdr_emb_dim@PAGE
    ldr  w1, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w1, 8f
    mov  w0, w19
    adrp x9, const_scale_d@PAGE
    ldr  s0, [x9, const_scale_d@PAGEOFF]
    adrp x2, p_emb_w@PAGE
    add  x2, x2, p_emb_w@PAGEOFF
    adrp x3, p_emb_b@PAGE
    add  x3, x3, p_emb_b@PAGEOFF
    bl   alloc_linear_head
8:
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
    add  x19, x19, x9, lsl #20

    adrp x10, p_exp_b@PAGE
    ldr  x20, [x10, p_exp_b@PAGEOFF]
    add  x20, x20, x9, lsl #11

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
// head_linear_softmax(w0=n_cls, x1=w_ptr, x2=b_ptr, x3=z_out, x4=logits, x5=probs)
//   -> w0 = argmax class
// Shared linear + softmax forward pass for Head 1 (risk) & Head 2 (tag).
// ----------------------------------------------------------------------------
head_linear_softmax:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  d8,  d9,  [sp, #80]
    mov  x29, sp

    mov  w19, w0                        // n_cls
    mov  x20, x1                        // w_ptr
    mov  x21, x2                        // b_ptr
    mov  x22, x3                        // z_out
    mov  x23, x4                        // logits
    mov  x24, x5                        // probs

    mov  w25, #0
1:
    mov  x0, x20
    mov  x1, x22
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x25, lsl #2]
    fadd s0, s0, s1
    str  s0, [x23, x25, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w25, w25, #1
    cmp  w25, w19
    b.lt 1b

    ldr  s8, [x23, #0]                  // max_logit
    mov  w26, #0                        // argmax
    mov  w25, #1
2:
    cmp  w25, w19
    b.ge 3f
    ldr  s0, [x23, x25, lsl #2]
    fcmp s0, s8
    b.le 4f
    fmov s8, s0
    mov  w26, w25
4:
    add  w25, w25, #1
    b    2b

3:
    fmov s9, wzr                        // sum_exp
    mov  w25, #0
5:
    ldr  s0, [x23, x25, lsl #2]
    fsub s0, s0, s8
    bl   _expf
    str  s0, [x24, x25, lsl #2]
    fadd s9, s9, s0
    add  w25, w25, #1
    cmp  w25, w19
    b.lt 5b

    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s9, s1, s9
    mov  w25, #0
6:
    ldr  s0, [x24, x25, lsl #2]
    fmul s0, s0, s9
    str  s0, [x24, x25, lsl #2]
    add  w25, w25, #1
    cmp  w25, w19
    b.lt 6b

    mov  w0, w26

    ldp  d8,  d9,  [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// embed_forward(w0=emb_dim, x1=w_ptr, x2=b_ptr, x3=z_out, x4=ctx_ptr)
// Computes L2-normalized retrieval embedding into CTX_EMB_OUT & stores CTX_INV_NORM.
// ----------------------------------------------------------------------------
embed_forward:
    stp  x29, x30, [sp, #-80]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    mov  x29, sp

    mov  w19, w0                        // emb_dim
    mov  x20, x1                        // w_ptr
    mov  x21, x2                        // b_ptr
    mov  x22, x3                        // z_out
    mov  x23, x4                        // ctx_ptr
    mov  x9, #CTX_EMB_OUT
    add  x24, x23, x9                   // emb_out

    mov  w25, #0
1:
    mov  x0, x20
    mov  x1, x22
    mov  w2, #Z_DIM
    bl   dot_neon16
    ldr  s1, [x21, x25, lsl #2]
    fadd s0, s0, s1
    str  s0, [x24, x25, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w25, w25, #1
    cmp  w25, w19
    b.lt 1b

    mov  x0, x24
    mov  x1, x24
    mov  w2, w19
    bl   dot_neon16                     // ||r||^2
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    fsqrt s0, s0
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fdiv s0, s1, s0                     // inv_norm
    mov  x9, #CTX_INV_NORM
    str  s0, [x23, x9]

    dup  v20.4s, v0.s[0]
    mov  x0, x24
    mov  w9, w19
2:
    ld1  {v0.4s}, [x0]
    fmul v0.4s, v0.4s, v20.4s
    st1  {v0.4s}, [x0], #16
    subs w9, w9, #4
    b.gt 2b

    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// head_ce_backward(w0=target, w1=n_cls, x2=w_ptr, x3=b_ptr, x4=probs, x5=dlog, x6=z_out, x7=d_zout)
//   -> s0 = CE loss (accumulates into d_zout without zeroing it!)
// ----------------------------------------------------------------------------
head_ce_backward:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    mov  w19, w0                        // target
    mov  w20, w1                        // n_cls
    mov  x21, x2                        // w_ptr
    mov  x22, x3                        // b_ptr
    mov  x23, x4                        // probs
    mov  x24, x5                        // dlog
    mov  x25, x6                        // z_out
    mov  x26, x7                        // d_zout

    // CE loss = -log(probs[target] + eps)
    ldr  s0, [x23, w19, uxtw #2]
    adrp x9, const_eps@PAGE
    ldr  s1, [x9, const_eps@PAGEOFF]
    fadd s0, s0, s1
    bl   _logf
    fneg s8, s0                         // s8 = loss

    // dlog[c] = probs[c] - (c == target)
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    mov  w27, #0
1:
    ldr  s0, [x23, x27, lsl #2]
    cmp  w27, w19
    b.ne 2f
    fsub s0, s0, s1
2:
    str  s0, [x24, x27, lsl #2]
    add  w27, w27, #1
    cmp  w27, w20
    b.lt 1b

    adrp x9, cur_lr@PAGE
    ldr  s9, [x9, cur_lr@PAGEOFF]

    mov  w27, #0
3:
    ldr  s0, [x24, x27, lsl #2]
    mov  x0, x26                        // d_zout += dlog[c] * w_ptr[c]
    mov  x1, x21
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x24, x27, lsl #2]
    fmul s1, s9, s0
    ldr  s2, [x22, x27, lsl #2]
    fsub s2, s2, s1
    str  s2, [x22, x27, lsl #2]

    fneg s0, s1
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  x0, x21
    mov  x1, x25
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    add  x21, x21, #(Z_DIM * 4)
    add  w27, w27, #1
    cmp  w27, w20
    b.lt 3b

    fmov s0, s8

    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret

// ----------------------------------------------------------------------------
// embed_cosine_backward(w0=emb_dim, x1=ctx_ptr, x2=target_emb)
//   -> s0 = weighted_loss, s1 = cosine_similarity
// Exact grad: d_r = emb_w * inv_norm * (sim * u - target)
// ----------------------------------------------------------------------------
embed_cosine_backward:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    mov  w19, w0                        // emb_dim
    mov  x20, x1                        // ctx_ptr
    mov  x21, x2                        // target_emb

    mov  x9, #CTX_EMB_OUT
    add  x22, x20, x9                   // u = CTX_EMB_OUT
    mov  x9, #CTX_EMB_DEMB
    add  x23, x20, x9                   // d_r = CTX_EMB_DEMB

    mov  x0, x22
    mov  x1, x21
    mov  w2, w19
    bl   dot_neon16
    fmov s8, s0                         // s8 = cos_sim

    mov  x9, #CTX_INV_NORM
    ldr  s1, [x20, x9]
    adrp x9, const_emb_w@PAGE
    ldr  s2, [x9, const_emb_w@PAGEOFF]
    fmul s3, s1, s2                     // scale = emb_w * inv_norm

    // Vector loop: d_r[k] = scale * (sim * u[k] - target[k])
    dup  v16.4s, v8.s[0]
    dup  v17.4s, v3.s[0]
    mov  x0, x22
    mov  x1, x21
    mov  x2, x23
    mov  w9, w19
1:
    ld1  {v0.4s}, [x0], #16
    ld1  {v1.4s}, [x1], #16
    fmul v0.4s, v0.4s, v16.4s
    fsub v0.4s, v0.4s, v1.4s
    fmul v0.4s, v0.4s, v17.4s
    st1  {v0.4s}, [x2], #16
    subs w9, w9, #4
    b.gt 1b

    adrp x9, p_emb_w@PAGE
    ldr  x24, [x9, p_emb_w@PAGEOFF]
    adrp x9, p_emb_b@PAGE
    ldr  x25, [x9, p_emb_b@PAGEOFF]
    mov  x9, #CTX_ZOUT
    add  x26, x20, x9
    mov  x9, #CTX_DZOUT
    add  x27, x20, x9
    adrp x9, cur_lr@PAGE
    ldr  s9, [x9, cur_lr@PAGEOFF]

    mov  w28, #0
2:
    ldr  s0, [x23, x28, lsl #2]
    mov  x0, x27
    mov  x1, x24
    mov  w2, #Z_DIM
    bl   axpy_neon16

    ldr  s0, [x23, x28, lsl #2]
    fmul s1, s9, s0
    ldr  s2, [x25, x28, lsl #2]
    fsub s2, s2, s1
    str  s2, [x25, x28, lsl #2]

    fneg s0, s1
    adrp x9, cur_decay@PAGE
    ldr  s1, [x9, cur_decay@PAGEOFF]
    mov  x0, x24
    mov  x1, x26
    mov  w2, #Z_DIM
    bl   axpy_wd_neon16

    add  x24, x24, #(Z_DIM * 4)
    add  w28, w28, #1
    cmp  w28, w19
    b.lt 2b

    // Return s0 = emb_w * (1.0 - sim), s1 = sim
    adrp x9, const_one@PAGE
    ldr  s0, [x9, const_one@PAGEOFF]
    fsub s0, s0, s8
    adrp x9, const_emb_w@PAGE
    ldr  s2, [x9, const_emb_w@PAGEOFF]
    fmul s0, s0, s2
    fmov s1, s8

    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret

// ----------------------------------------------------------------------------
// moe_forward(x0 = ctx_ptr, x1 = x[hdr_in_dim]) -> w0 = Head 1 predicted class
// Also computes Head 2 (CTX_TAG_PRED, CTX_TAG_PROBS) and Head 3 (CTX_EMB_OUT) when active.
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

    mov  x25, x0
    mov  x19, x1
    adrp x9,  hdr_in_dim@PAGE
    ldr  w27, [x9, hdr_in_dim@PAGEOFF]
    adrp x9,  hdr_in_bytes@PAGE
    ldr  x28, [x9, hdr_in_bytes@PAGEOFF]

    adrp x9, const_leaky@PAGE
    ldr  s8, [x9, const_leaky@PAGEOFF]
    fmov s9, wzr

    // 1. Shared Encoder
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

    // 2. Router: Z_DIM -> 16 raw logits
    adrp x9,  p_rtr_w@PAGE
    ldr  x20, [x9, p_rtr_w@PAGEOFF]
    adrp x9,  p_rtr_b@PAGE
    ldr  x21, [x9, p_rtr_b@PAGEOFF]
    adrp x9,  p_rtr_bal@PAGE
    ldr  x27, [x9, p_rtr_bal@PAGEOFF]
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
    str  s0, [x22, x24, lsl #2]
    add  x20, x20, #(Z_DIM * 4)
    add  w24, w24, #1
    cmp  w24, #N_EXPERTS
    b.lt 2b

    // Top-2 scan using selection score = raw + rtr_bal
    adrp x9, const_neg_inf@PAGE
    ldr  s8, [x9, const_neg_inf@PAGEOFF]
    fmov s9, s8
    mov  w19, #0
    mov  w26, #1
    mov  w24, #0
3:
    ldr  s0, [x22, x24, lsl #2]
    ldr  s1, [x27, x24, lsl #2]
    fadd s0, s0, s1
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

    add  x9, x25, #CTX_HITS
    ldr  w10, [x9, w19, uxtw #2]
    add  w10, w10, #1
    str  w10, [x9, w19, uxtw #2]
    ldr  w10, [x9, w26, uxtw #2]
    add  w10, w10, #1
    str  w10, [x9, w26, uxtw #2]

    // NaN-proof Top-2 Softmax on pure raw logits
    ldr  s8, [x22, w19, uxtw #2]
    ldr  s9, [x22, w26, uxtw #2]
    fcmp s8, s9
    b.lt 50f
    fsub s0, s9, s8
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0
    fdiv s8, s1, s2
    fdiv s9, s0, s2
    b    51f
50:
    fsub s0, s8, s9
    bl   _expf
    adrp x9, const_one@PAGE
    ldr  s1, [x9, const_one@PAGEOFF]
    fadd s2, s1, s0
    fdiv s8, s0, s2
    fdiv s9, s1, s2
51:
    mov  x9, #CTX_G1
    str  s8, [x25, x9]
    mov  x9, #CTX_G2
    str  s9, [x25, x9]

    // 3. Top-2 Experts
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

    // z_out = z0 + g1 * e1_act + g2 * e2_act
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

    // 4A. Primary / Risk Head
    adrp x9, hdr_n_cls@PAGE
    ldr  w0, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, p_dec_w@PAGE
    ldr  x1, [x9, p_dec_w@PAGEOFF]
    adrp x9, p_dec_b@PAGE
    ldr  x2, [x9, p_dec_b@PAGEOFF]
    mov  x3, x22
    mov  x9, #CTX_LOGITS
    add  x4, x25, x9
    mov  x9, #CTX_PROBS
    add  x5, x25, x9
    bl   head_linear_softmax
    mov  w19, w0                        // save Head 1 pred

    // 4B. Tag / Goal Head (if hdr_n_tag > 0)
    adrp x9, hdr_n_tag@PAGE
    ldr  w0, [x9, hdr_n_tag@PAGEOFF]
    cbz  w0, 7f
    adrp x9, p_tag_w@PAGE
    ldr  x1, [x9, p_tag_w@PAGEOFF]
    adrp x9, p_tag_b@PAGE
    ldr  x2, [x9, p_tag_b@PAGEOFF]
    mov  x3, x22
    mov  x9, #CTX_TAG_LOGITS
    add  x4, x25, x9
    mov  x9, #CTX_TAG_PROBS
    add  x5, x25, x9
    bl   head_linear_softmax
    mov  x9, #CTX_TAG_PRED
    str  w0, [x25, x9]
7:
    // 4C. Retrieval Embedding Head (if hdr_emb_dim > 0)
    adrp x9, hdr_emb_dim@PAGE
    ldr  w0, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w0, 8f
    adrp x9, p_emb_w@PAGE
    ldr  x1, [x9, p_emb_w@PAGEOFF]
    adrp x9, p_emb_b@PAGE
    ldr  x2, [x9, p_emb_b@PAGEOFF]
    mov  x3, x22
    mov  x4, x25
    bl   embed_forward
8:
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
// moe_train_sample(x0 = ctx_ptr, x1 = x[in_dim], w2 = target_risk, w3 = target_tag, x4 = target_emb)
//   -> s0 = total_loss, w0 = risk_correct (writes tag_correct to stack/ctx if v2)
// ----------------------------------------------------------------------------
moe_train_sample:
    stp  x29, x30, [sp, #-144]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    mov  x29, sp

    mov  x25, x0
    mov  x19, x1
    mov  w20, w2                        // target_risk
    str  w3,  [sp, #116]                // target_tag
    str  x4,  [sp, #120]                // target_emb

    bl   moe_forward
    cmp  w0, w20
    cset w26, eq                        // risk_correct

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

    // Backprop Head 1 (Risk / Primary)
    mov  w0, w20
    adrp x9, hdr_n_cls@PAGE
    ldr  w1, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, p_dec_w@PAGE
    ldr  x2, [x9, p_dec_w@PAGEOFF]
    adrp x9, p_dec_b@PAGE
    ldr  x3, [x9, p_dec_b@PAGEOFF]
    mov  x9, #CTX_PROBS
    add  x4, x25, x9
    mov  x9, #CTX_DLOG
    add  x5, x25, x9
    mov  x9, #CTX_ZOUT
    add  x6, x25, x9
    mov  x7, x23
    bl   head_ce_backward
    fmov s8, s0                         // accumulate total_loss in s8

    // Backprop Head 2 (Tag, if active)
    adrp x9, hdr_n_tag@PAGE
    ldr  w1, [x9, hdr_n_tag@PAGEOFF]
    cbz  w1, 10f
    ldr  w0, [sp, #116]                 // target_tag
    adrp x9, p_tag_w@PAGE
    ldr  x2, [x9, p_tag_w@PAGEOFF]
    adrp x9, p_tag_b@PAGE
    ldr  x3, [x9, p_tag_b@PAGEOFF]
    mov  x9, #CTX_TAG_PROBS
    add  x4, x25, x9
    mov  x9, #CTX_TAG_DLOG
    add  x5, x25, x9
    mov  x9, #CTX_ZOUT
    add  x6, x25, x9
    mov  x7, x23
    bl   head_ce_backward
    fadd s8, s8, s0
10:
    // Backprop Head 3 (Embedding Cosine, if active)
    adrp x9, hdr_emb_dim@PAGE
    ldr  w0, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w0, 11f
    ldr  x2, [sp, #120]
    cbz  x2, 11f
    mov  x1, x25
    bl   embed_cosine_backward
    fadd s8, s8, s0
11:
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

    // --- Router Top-2 Gradient ---
    mov  x0, x23
    mov  x9, #CTX_E1_ACT
    add  x1, x25, x9
    mov  w2, #Z_DIM
    bl   dot_neon16
    str  s0, [sp, #112]                 // save d_g1 across dot_neon16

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
    adrp x9, cur_lr@PAGE
    ldr  s9, [x9, cur_lr@PAGEOFF]

    fsub s1, s16, s0
    fmul s2, s17, s18
    fmul s16, s1, s2                    // d_m1

    ldr  w21, [x25, #CTX_E1]
    ldr  w22, [x25, #CTX_E2]

    adrp x9,  p_rtr_b@PAGE
    ldr  x10, [x9, p_rtr_b@PAGEOFF]
    fmul s1, s9, s16
    str  s1, [sp, #112]                 // save lr * d_m1 across axpy_wd_neon16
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

    // --- Backprop Shared Encoder ---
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
    ldp  x29, x30, [sp], #144
    ret

// ----------------------------------------------------------------------------
// worker_train(x0 = ctx_ptr) -> x0 = NULL
// ----------------------------------------------------------------------------
worker_train:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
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
    adrp x9, ptr_Y_tag@PAGE
    ldr  x26, [x9, ptr_Y_tag@PAGEOFF]
    adrp x9, ptr_Y_emb@PAGE
    ldr  x27, [x9, ptr_Y_emb@PAGEOFF]
    adrp x9, hdr_emb_bytes@PAGE
    ldr  x28, [x9, hdr_emb_bytes@PAGEOFF]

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
    add  x1, x22, x9                    // X[i]
    uxtw x10, w20
    ldr  w2, [x23, x10, lsl #2]         // Y_risk[i]
    mov  w3, #0
    cbz  x26, 3f
    ldr  w3, [x26, x10, lsl #2]         // Y_tag[i]
3:
    mov  x4, #0
    cbz  x27, 4f
    mul  x11, x10, x28
    add  x4, x27, x11                   // Y_emb[i]
4:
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
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// worker_eval(x0 = ctx_ptr) -> x0 = NULL
// Computes risk_corr (CTX_CORRECT), tag_corr (CTX_TAG_CORR), loss (CTX_LOSS),
// and total cosine similarity (CTX_EMB_SIM) for v2.
// ----------------------------------------------------------------------------
worker_eval:
    stp  x29, x30, [sp, #-112]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    stp  x27, x28, [sp, #80]
    stp  d8,  d9,  [sp, #96]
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
    adrp x9, ptr_Y_tag@PAGE
    ldr  x26, [x9, ptr_Y_tag@PAGEOFF]
    adrp x9, ptr_Y_emb@PAGE
    ldr  x27, [x9, ptr_Y_emb@PAGEOFF]

    fmov s8, wzr                        // loss sum
    fmov s9, wzr                        // emb cosine sim sum
    mov  w24, #0                        // risk correct
    mov  w28, #0                        // tag correct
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

    // Tag accuracy if ptr_Y_tag != NULL
    cbz  x26, 4f
    uxtw x10, w20
    ldr  w1, [x26, x10, lsl #2]
    mov  x9, #CTX_TAG_PRED
    ldr  w2, [x19, x9]
    cmp  w2, w1
    b.ne 4f
    add  w28, w28, #1
4:
    // Embedding cosine similarity if ptr_Y_emb != NULL
    cbz  x27, 5f
    adrp x9, hdr_emb_dim@PAGE
    ldr  w2, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w2, 5f
    adrp x9, hdr_emb_bytes@PAGE
    ldr  x11, [x9, hdr_emb_bytes@PAGEOFF]
    uxtw x10, w20
    mul  x11, x10, x11
    add  x1, x27, x11
    mov  x9, #CTX_EMB_OUT
    add  x0, x19, x9
    bl   dot_neon16
    fadd s9, s9, s0
5:
    add  w20, w20, #1
    b    1b

2:
    str  w24, [x19, #CTX_CORRECT]
    str  w28, [x19, #CTX_TAG_CORR]
    str  s8,  [x19, #CTX_LOSS]
    mov  x9, #CTX_EMB_SIM
    str  s9,  [x19, x9]

    mov  x0, #0
    ldp  d8,  d9,  [sp, #96]
    ldp  x27, x28, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #112
    ret

// ----------------------------------------------------------------------------
// run_parallel(x0 = fn_ptr, w1 = range_start, w2 = range_count)
//   -> s0 = avg_loss, s1 = risk_acc_pct, s2 = tag_acc_pct, s3 = avg_cos_sim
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
    str  wzr, [x3, #CTX_TAG_CORR]
    mov  x9,  #CTX_EMB_SIM
    str  wzr, [x3, x9]

    add  x0,  x23, x24, lsl #3
    mov  x1,  #0
    mov  x2,  x19
    bl   _pthread_create

    add  w24, w24, #1
    cmp  w24, #N_THREADS
    b.lt 1b

    fmov s8, wzr                        // total_loss
    fmov s9, wzr                        // total_emb_sim
    mov  w20, #0                        // risk_correct
    mov  w19, #0                        // borrow w19 for tag_correct (reusable after join!)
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
    ldr  w10, [x9, #CTX_TAG_CORR]
    add  w19, w19, w10
    ldr  s0,  [x9, #CTX_LOSS]
    fadd s8,  s8, s0
    mov  x10, #CTX_EMB_SIM
    ldr  s1,  [x9, x10]
    fadd s9,  s9, s1

    add  w24, w24, #1
    cmp  w24, #N_THREADS
    b.lt 2b

    adrp x9, last_corr@PAGE
    str  w20, [x9, last_corr@PAGEOFF]
    adrp x9, last_tag_corr@PAGE
    str  w19, [x9, last_tag_corr@PAGEOFF]
    adrp x9, last_loss@PAGE
    str  s8,  [x9, last_loss@PAGEOFF]

    ucvtf s5, w21                       // count
    fdiv  s0, s8, s5                    // s0 = avg_loss
    adrp  x9, const_hundred@PAGE
    ldr   s4, [x9, const_hundred@PAGEOFF]
    ucvtf s1, w20
    fmul  s1, s1, s4
    fdiv  s1, s1, s5                    // s1 = risk_acc_pct
    ucvtf s2, w19
    fmul  s2, s2, s4
    fdiv  s2, s2, s5                    // s2 = tag_acc_pct
    fdiv  s3, s9, s5                    // s3 = avg_emb_sim
    adrp  x9, last_emb_sim@PAGE
    str   s3, [x9, last_emb_sim@PAGEOFF]

    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// update_load_balance(w0 = sub_cnt)
// ----------------------------------------------------------------------------
update_load_balance:
    adrp x9,  p_ctxs@PAGE
    ldr  x10, [x9, p_ctxs@PAGEOFF]
    adrp x11, sub_hits@PAGE
    add  x11, x11, sub_hits@PAGEOFF
    adrp x12, ep_hits@PAGE
    add  x12, x12, ep_hits@PAGEOFF

    mov  w13, #0
1:
    mov  w14, #0
    mov  w15, #0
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

    ucvtf s0, w0
    adrp x9, const_eighth@PAGE
    ldr  s1, [x9, const_eighth@PAGEOFF]
    fmul s0, s0, s1
    adrp x9, const_one@PAGE
    ldr  s2, [x9, const_one@PAGEOFF]
    fmax s3, s0, s2
    adrp x9, const_neg_one@PAGE
    ldr  s4, [x9, const_neg_one@PAGEOFF]
    adrp x9, cur_bal_lr@PAGE
    ldr  s5, [x9, cur_bal_lr@PAGEOFF]

    adrp x9, p_rtr_bal@PAGE
    ldr  x13, [x9, p_rtr_bal@PAGEOFF]
    fmov s6, wzr
    mov  w14, #0
3:
    ldr  w15, [x11, w14, uxtw #2]
    ucvtf s7, w15
    fsub s7, s0, s7
    fdiv s7, s7, s3
    fmin s7, s7, s2
    fmax s7, s7, s4
    fmul s7, s7, s5
    ldr  s16, [x13, w14, uxtw #2]
    fadd s16, s16, s7
    str  s16, [x13, w14, uxtw #2]
    fadd s6, s6, s16
    add  w14, w14, #1
    cmp  w14, #N_EXPERTS
    b.lt 3b

    adrp x9, const_sixt@PAGE
    ldr  s1, [x9, const_sixt@PAGEOFF]
    fmul s6, s6, s1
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
    mov  x19, x0

    adrp x20, spmoe_hdr@PAGE
    add  x20, x20, spmoe_hdr@PAGEOFF
    movi v0.4s, #0
    stp  q0, q0, [x20, #0]
    stp  q0, q0, [x20, #32]

    movz w9, #0x5053
    movk w9, #0x4F4D, lsl #16
    str  w9, [x20, #0]
    adrp x10, hdr_version@PAGE
    ldr  w9, [x10, hdr_version@PAGEOFF]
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
    adrp x10, hdr_n_tag@PAGE
    ldr  w9, [x10, hdr_n_tag@PAGEOFF]
    str  w9, [x20, #24]
    adrp x10, hdr_emb_dim@PAGE
    ldr  w9, [x10, hdr_emb_dim@PAGEOFF]
    str  w9, [x20, #28]
    adrp x10, best_acc@PAGE
    ldr  s0, [x10, best_acc@PAGEOFF]
    str  s0, [x20, #32]

    mov  x0, x20
    mov  x1, #1
    mov  x2, #64
    mov  x3, x19
    bl   _fwrite

    // Base v1 tensors (1..9)
    adrp x9, p_enc_w@PAGE
    ldr  x0, [x9, p_enc_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    uxtw x9, w21
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_enc_b@PAGE
    ldr  x0, [x9, p_enc_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #Z_DIM
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_rtr_w@PAGE
    ldr  x0, [x9, p_rtr_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_rtr_b@PAGE
    ldr  x0, [x9, p_rtr_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_rtr_bal@PAGE
    ldr  x0, [x9, p_rtr_bal@PAGEOFF]
    mov  x1, #4
    mov  x2, #N_EXPERTS
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_exp_w@PAGE
    ldr  x0, [x9, p_exp_w@PAGEOFF]
    mov  x1, #4
    mov  x2, #4194304
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_exp_b@PAGE
    ldr  x0, [x9, p_exp_b@PAGEOFF]
    mov  x1, #4
    mov  x2, #(N_EXPERTS * Z_DIM)
    mov  x3, x19
    bl   _fwrite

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

    adrp x9, p_dec_b@PAGE
    ldr  x0, [x9, p_dec_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fwrite

    // Optional v2 Tag & Embed tensors
    adrp x9, hdr_n_tag@PAGE
    ldr  w20, [x9, hdr_n_tag@PAGEOFF]
    cbz  w20, 1f
    adrp x9, p_tag_w@PAGE
    ldr  x0, [x9, p_tag_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_tag_b@PAGE
    ldr  x0, [x9, p_tag_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fwrite
1:
    adrp x9, hdr_emb_dim@PAGE
    ldr  w20, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w20, 2f
    adrp x9, p_emb_w@PAGE
    ldr  x0, [x9, p_emb_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fwrite

    adrp x9, p_emb_b@PAGE
    ldr  x0, [x9, p_emb_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fwrite
2:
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

    ldr  w9, [x20, #0]
    movz w10, #0x5053
    movk w10, #0x4F4D, lsl #16
    cmp  w9, w10
    b.ne load_close_fail

    ldr  w9, [x20, #4]                  // version (1 or 2)
    cmp  w9, #1
    b.lt load_close_fail
    cmp  w9, #2
    b.gt load_close_fail
    adrp x10, hdr_version@PAGE
    str  w9, [x10, hdr_version@PAGEOFF]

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

    ldr  w9, [x20, #20]                 // n_cls / n_risk
    cmp  w9, #2
    b.lt load_close_fail
    cmp  w9, #MAX_CLASSES
    b.gt load_close_fail

    ldr  w10, [x20, #24]                // n_tag
    cmp  w10, #MAX_CLASSES
    b.gt load_close_fail
    ldr  w11, [x20, #28]                // emb_dim
    cmp  w11, #MAX_EMB_DIM
    b.gt load_close_fail
    tst  w11, #15
    b.ne load_close_fail

    adrp x12, hdr_in_dim@PAGE
    str  w21, [x12, hdr_in_dim@PAGEOFF]
    adrp x12, hdr_n_cls@PAGE
    str  w9,  [x12, hdr_n_cls@PAGEOFF]
    adrp x12, hdr_n_tag@PAGE
    str  w10, [x12, hdr_n_tag@PAGEOFF]
    adrp x12, hdr_emb_dim@PAGE
    str  w11, [x12, hdr_emb_dim@PAGEOFF]

    uxtw x13, w21
    lsl  x13, x13, #2
    adrp x12, hdr_in_bytes@PAGE
    str  x13, [x12, hdr_in_bytes@PAGEOFF]
    uxtw x13, w11
    lsl  x13, x13, #2
    adrp x12, hdr_emb_bytes@PAGE
    str  x13, [x12, hdr_emb_bytes@PAGEOFF]

    ldr  s0, [x20, #32]
    adrp x12, best_acc@PAGE
    str  s0, [x12, best_acc@PAGEOFF]

    mov  w0, #0
    bl   alloc_model_buffers

    // Read base v1 tensors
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

    // Read optional v2 tensors
    adrp x9, hdr_n_tag@PAGE
    ldr  w20, [x9, hdr_n_tag@PAGEOFF]
    cbz  w20, 1f
    adrp x9, p_tag_w@PAGE
    ldr  x0, [x9, p_tag_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fread

    adrp x9, p_tag_b@PAGE
    ldr  x0, [x9, p_tag_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fread
1:
    adrp x9, hdr_emb_dim@PAGE
    ldr  w20, [x9, hdr_emb_dim@PAGEOFF]
    cbz  w20, 2f
    adrp x9, p_emb_w@PAGE
    ldr  x0, [x9, p_emb_w@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x9, #Z_DIM
    mul  x2, x2, x9
    mov  x3, x19
    bl   _fread

    adrp x9, p_emb_b@PAGE
    ldr  x0, [x9, p_emb_b@PAGEOFF]
    mov  x1, #4
    uxtw x2, w20
    mov  x3, x19
    bl   _fread
2:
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
// copy_floats_helper(x0=dst, x1=src, w2=count)
// ----------------------------------------------------------------------------
copy_floats_helper:
    cbz  x0, 2f
    cbz  x1, 2f
    mov  w9, #0
1:
    cmp  w9, w2
    b.ge 2f
    ldr  s0, [x1, w9, uxtw #2]
    str  s0, [x0, w9, uxtw #2]
    add  w9, w9, #1
    b    1b
2:
    ret

// ----------------------------------------------------------------------------
// int spes_moe_infer(const float *x, float *out_probs, int *out_e1, int *out_e2)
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

    mov  x19, x1
    mov  x20, x2
    mov  x21, x3

    mov  x1, x0
    adrp x9, p_infer_ctx@PAGE
    ldr  x22, [x9, p_infer_ctx@PAGEOFF]
    mov  x0, x22
    bl   moe_forward

    cbz  x20, 1f
    ldr  w9, [x22, #CTX_E1]
    str  w9, [x20]
1:
    cbz  x21, 2f
    ldr  w9, [x22, #CTX_E2]
    str  w9, [x21]
2:
    mov  w20, w0
    mov  x0, x19
    mov  x9, #CTX_PROBS
    add  x1, x22, x9
    adrp x9, hdr_n_cls@PAGE
    ldr  w2, [x9, hdr_n_cls@PAGEOFF]
    bl   copy_floats_helper
    mov  w0, w20
    b    infer_ret

infer_fail:
    mov  w0, #-1
infer_ret:
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// int spes_moe_infer_v2(
//   x0 = x, x1 = out_risk_probs, x2 = out_tag_probs, x3 = out_embed,
//   x4 = out_risk_cls, x5 = out_tag_cls, x6 = out_e1, x7 = out_e2)
// Returns 0 on success, -1 on error.
// ----------------------------------------------------------------------------
_spes_moe_infer_v2:
    stp  x29, x30, [sp, #-96]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    stp  x23, x24, [sp, #48]
    stp  x25, x26, [sp, #64]
    str  x27, [sp, #80]
    mov  x29, sp

    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, iv2_fail
    cbz  x0, iv2_fail

    mov  x19, x1                        // out_risk_probs
    mov  x20, x2                        // out_tag_probs
    mov  x21, x3                        // out_embed
    mov  x22, x4                        // out_risk_cls
    mov  x23, x5                        // out_tag_cls
    mov  x24, x6                        // out_e1
    mov  x25, x7                        // out_e2

    mov  x1, x0
    adrp x9, p_infer_ctx@PAGE
    ldr  x26, [x9, p_infer_ctx@PAGEOFF]
    mov  x0, x26
    bl   moe_forward
    mov  w27, w0                        // risk_cls

    cbz  x22, 1f
    str  w27, [x22]
1:
    cbz  x23, 2f
    mov  x9, #CTX_TAG_PRED
    ldr  w10, [x26, x9]
    str  w10, [x23]
2:
    cbz  x24, 3f
    ldr  w10, [x26, #CTX_E1]
    str  w10, [x24]
3:
    cbz  x25, 4f
    ldr  w10, [x26, #CTX_E2]
    str  w10, [x25]
4:
    mov  x0, x19
    mov  x9, #CTX_PROBS
    add  x1, x26, x9
    adrp x9, hdr_n_cls@PAGE
    ldr  w2, [x9, hdr_n_cls@PAGEOFF]
    bl   copy_floats_helper

    mov  x0, x20
    mov  x9, #CTX_TAG_PROBS
    add  x1, x26, x9
    adrp x9, hdr_n_tag@PAGE
    ldr  w2, [x9, hdr_n_tag@PAGEOFF]
    bl   copy_floats_helper

    mov  x0, x21
    mov  x9, #CTX_EMB_OUT
    add  x1, x26, x9
    adrp x9, hdr_emb_dim@PAGE
    ldr  w2, [x9, hdr_emb_dim@PAGEOFF]
    bl   copy_floats_helper

    mov  w0, #0
    b    iv2_ret

iv2_fail:
    mov  w0, #-1
iv2_ret:
    ldr  x27, [sp, #80]
    ldp  x25, x26, [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #96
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

_spes_moe_n_tags:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    adrp x9, hdr_n_tag@PAGE
    ldr  w0, [x9, hdr_n_tag@PAGEOFF]
    ret
1:
    mov  w0, #0
    ret

_spes_moe_embed_dim:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    adrp x9, hdr_emb_dim@PAGE
    ldr  w0, [x9, hdr_emb_dim@PAGEOFF]
    ret
1:
    mov  w0, #0
    ret

_spes_moe_version:
    adrp x9, model_ready@PAGE
    ldr  w10, [x9, model_ready@PAGEOFF]
    cbz  w10, 1f
    adrp x9, hdr_version@PAGE
    ldr  w0, [x9, hdr_version@PAGEOFF]
    ret
1:
    mov  w0, #0
    ret

// ----------------------------------------------------------------------------
// int spes_moe_train_file(x0 = dataset_path, x1 = out_spmoe_path, w2 = epochs, x3 = out_best_score)
// Auto-detects v1 (.bin) vs v2 (.spbin2 "SPB2") header.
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
    mov  x25, x0
    mov  x26, x1
    cmp  w2, #1
    mov  w9, #DEF_EPOCHS
    csel w27, w2, w9, ge
    mov  x28, x3

    bl   _spes_moe_free

    // Reset optimizer state & RNG cleanly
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

    // Read first 16 bytes into spmoe_hdr
    adrp x0, spmoe_hdr@PAGE
    add  x0, x0, spmoe_hdr@PAGEOFF
    mov  x1, #4
    mov  x2, #4
    mov  x3, x19
    bl   _fread

    adrp x9, spmoe_hdr@PAGE
    add  x9, x9, spmoe_hdr@PAGEOFF
    ldr  w10, [x9, #0]
    movz w11, #0x5053
    movk w11, #0x3242, lsl #16          // SPBIN2_MAGIC "SPB2"
    cmp  w10, w11
    b.eq tf_v2_hdr

    // Version 1 header
    ldr  w20, [x9, #0]                  // n_train
    ldr  w21, [x9, #4]                  // n_test
    ldr  w22, [x9, #8]                  // in_dim
    ldr  w23, [x9, #12]                 // n_cls
    mov  w14, #1                        // version
    mov  w15, #0                        // n_tag
    mov  w16, #0                        // emb_dim
    b    tf_check_hdr

tf_v2_hdr:
    add  x0, x9, #16
    mov  x1, #4
    mov  x2, #4
    mov  x3, x19
    bl   _fread

    adrp x9, spmoe_hdr@PAGE
    add  x9, x9, spmoe_hdr@PAGEOFF
    ldr  w14, [x9, #4]                  // version (2)
    cmp  w14, #2
    b.ne tf_bad_hdr
    ldr  w20, [x9, #8]                  // n_train
    ldr  w21, [x9, #12]                 // n_test
    ldr  w22, [x9, #16]                 // in_dim
    ldr  w23, [x9, #20]                 // n_risk
    ldr  w15, [x9, #24]                 // n_tag
    ldr  w16, [x9, #28]                 // emb_dim

tf_check_hdr:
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
    cmp  w14, #2
    b.ne tf_store_hdr
    cmp  w15, #2
    b.lt tf_bad_hdr
    cmp  w15, #MAX_CLASSES
    b.gt tf_bad_hdr
    cmp  w16, #16
    b.lt tf_bad_hdr
    cmp  w16, #MAX_EMB_DIM
    b.gt tf_bad_hdr
    tst  w16, #15
    b.ne tf_bad_hdr

tf_store_hdr:
    adrp x9, hdr_version@PAGE
    str  w14, [x9, hdr_version@PAGEOFF]
    adrp x9, hdr_n_train@PAGE
    str  w20, [x9, hdr_n_train@PAGEOFF]
    adrp x9, hdr_n_test@PAGE
    str  w21, [x9, hdr_n_test@PAGEOFF]
    adrp x9, hdr_in_dim@PAGE
    str  w22, [x9, hdr_in_dim@PAGEOFF]
    adrp x9, hdr_n_cls@PAGE
    str  w23, [x9, hdr_n_cls@PAGEOFF]
    adrp x9, hdr_n_tag@PAGE
    str  w15, [x9, hdr_n_tag@PAGEOFF]
    adrp x9, hdr_emb_dim@PAGE
    str  w16, [x9, hdr_emb_dim@PAGEOFF]

    uxtw x9, w22
    lsl  x9, x9, #2
    adrp x10, hdr_in_bytes@PAGE
    str  x9, [x10, hdr_in_bytes@PAGEOFF]
    uxtw x9, w16
    lsl  x9, x9, #2
    adrp x10, hdr_emb_bytes@PAGE
    str  x9, [x10, hdr_emb_bytes@PAGEOFF]

    add  w24, w20, w21                  // n_total

    // Print version-specific banner & meta
    cmp  w14, #2
    b.eq tf_print_v2
    adrp x0, str_banner1@PAGE
    add  x0, x0, str_banner1@PAGEOFF
    bl   _printf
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
    adrp x0, str_meta1@PAGE
    add  x0, x0, str_meta1@PAGEOFF
    bl   _printf
    add  sp, sp, #48
    b    tf_print_data

tf_print_v2:
    adrp x0, str_banner2@PAGE
    add  x0, x0, str_banner2@PAGEOFF
    bl   _printf
    sub  sp, sp, #64
    uxtw x9,  w22
    mov  x10, #Z_DIM
    mov  x11, #N_EXPERTS
    uxtw x12, w23
    adrp x15, hdr_n_tag@PAGE
    ldr  w13, [x15, hdr_n_tag@PAGEOFF]
    adrp x15, hdr_emb_dim@PAGE
    ldr  w14, [x15, hdr_emb_dim@PAGEOFF]
    uxtw x13, w13
    uxtw x14, w14
    mov  x15, #N_THREADS
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    str  x12, [sp, #24]
    str  x13, [sp, #32]
    str  x14, [sp, #40]
    str  x15, [sp, #48]
    adrp x0, str_meta2@PAGE
    add  x0, x0, str_meta2@PAGEOFF
    bl   _printf
    add  sp, sp, #64

tf_print_data:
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

    adrp x9, hdr_version@PAGE
    ldr  w10, [x9, hdr_version@PAGEOFF]
    cmp  w10, #2
    b.ne tf_close_file

    // Read v2 Y_tag & Y_emb
    uxtw x0, w24
    lsl  x0, x0, #2
    bl   _malloc
    adrp x9, ptr_Y_tag@PAGE
    str  x0, [x9, ptr_Y_tag@PAGEOFF]
    mov  x1, #4
    uxtw x2, w24
    mov  x3, x19
    bl   _fread

    adrp x9, hdr_emb_bytes@PAGE
    ldr  x25, [x9, hdr_emb_bytes@PAGEOFF]
    uxtw x0, w24
    mul  x0, x0, x25
    bl   _malloc
    adrp x9, ptr_Y_emb@PAGE
    str  x0, [x9, ptr_Y_emb@PAGEOFF]
    mov  x1, x25
    uxtw x2, w24
    mov  x3, x19
    bl   _fread

tf_close_file:
    mov  x0, x19
    bl   _fclose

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

    adrp x9, hdr_version@PAGE
    ldr  w10, [x9, hdr_version@PAGEOFF]
    cmp  w10, #2
    b.eq tf_hdr_v2
    adrp x0, str_hdr1@PAGE
    add  x0, x0, str_hdr1@PAGEOFF
    bl   _printf
    adrp x0, str_sep1@PAGE
    add  x0, x0, str_sep1@PAGEOFF
    bl   _printf
    b    tf_start_ep
tf_hdr_v2:
    adrp x0, str_hdr2@PAGE
    add  x0, x0, str_hdr2@PAGEOFF
    bl   _printf
    adrp x0, str_sep2@PAGE
    add  x0, x0, str_sep2@PAGEOFF
    bl   _printf

tf_start_ep:
    mov  w19, #0
ep_loop:
    adrp x9, ep_hits@PAGE
    add  x9, x9, ep_hits@PAGEOFF
    movi v0.4s, #0
    stp  q0, q0, [x9, #0]
    stp  q0, q0, [x9, #32]

    fmov s8, wzr
    mov  w23, #0
    mov  w25, #0
sub_loop:
    mul  w9,  w25, w20
    lsr  w9,  w9,  #3
    add  w10, w25, #1
    mul  w10, w10, w20
    lsr  w10, w10, #3
    sub  w24, w10, w9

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

    ucvtf s2, w20
    fdiv  s8, s8, s2
    ucvtf s3, w23
    adrp  x9, const_hundred@PAGE
    ldr   s4, [x9, const_hundred@PAGEOFF]
    fmul  s3, s3, s4
    fdiv  s9, s3, s2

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
    bl   run_parallel                   // s0=test_loss, s1=risk_te, s2=tag_te, s3=emb_cos

    adrp x9, hdr_version@PAGE
    ldr  w10, [x9, hdr_version@PAGEOFF]
    cmp  w10, #2
    b.eq eval_v2_print

    fmov w25, s1                        // score = risk_te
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
    adrp x0, str_row1@PAGE
    add  x0, x0, str_row1@PAGEOFF
    bl   _printf
    add  sp, sp, #48
    b    check_best

eval_v2_print:
    // score = 0.5 * (risk_te + tag_te)
    fadd s4, s1, s2
    adrp x9, const_half@PAGE
    ldr  s5, [x9, const_half@PAGEOFF]
    fmul s4, s4, s5
    fmov w25, s4

    sub  sp, sp, #48
    uxtw x9, w19
    fcvt d4, s3                         // emb_cos (reverse order avoids v2/v3/v4 alias!)
    fcvt d3, s2                         // tag_te%
    fcvt d2, s1                         // risk_te%
    fcvt d1, s9                         // risk_tr%
    fcvt d0, s8                         // train_loss
    str  x9, [sp, #0]
    str  d0, [sp, #8]
    str  d1, [sp, #16]
    str  d2, [sp, #24]
    str  d3, [sp, #32]
    str  d4, [sp, #40]
    adrp x0, str_row2@PAGE
    add  x0, x0, str_row2@PAGEOFF
    bl   _printf
    add  sp, sp, #48

check_best:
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
    adrp x0, ptr_X@PAGE
    add  x0, x0, ptr_X@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y@PAGE
    add  x0, x0, ptr_Y@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y_tag@PAGE
    add  x0, x0, ptr_Y_tag@PAGEOFF
    bl   free_slot
    adrp x0, ptr_Y_emb@PAGE
    add  x0, x0, ptr_Y_emb@PAGEOFF
    bl   free_slot

    cbz  x28, 1f
    adrp x9, best_acc@PAGE
    ldr  s0, [x9, best_acc@PAGEOFF]
    str  s0, [x28]
1:
    mov  w0, #0
    b    train_ret

tf_bad_hdr:
    sub  sp, sp, #32
    uxtw x9, w22
    uxtw x10, w23
    uxtw x11, w15
    uxtw x12, w16
    str  x9,  [sp, #0]
    str  x10, [sp, #8]
    str  x11, [sp, #16]
    str  x12, [sp, #24]
    adrp x0, str_err_hdr@PAGE
    add  x0, x0, str_err_hdr@PAGEOFF
    bl   _printf
    add  sp, sp, #32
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
