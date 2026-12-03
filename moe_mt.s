// ============================================================================
// SPES Stage A0 — CLI Runner for 8-Thread ARM64 Sparse MoE Trainer
// Links against spes_moe.s (libspes_moe.a).
// Usage:
//   ./build/moe_mt [dataset_bin] [out_spmoe] [epochs]
// Defaults:
//   dataset_bin = data/method_2048.bin
//   out_spmoe   = data/method_router.spmoe
//   epochs      = 16
// ============================================================================

.global _main
.p2align 2

.section __TEXT,__cstring
def_dataset: .asciz "data/method_2048.bin"
def_out:     .asciz "data/method_router.spmoe"

.section __TEXT,__text
.p2align 2

_main:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  x21, x22, [sp, #32]
    mov  x29, sp

    mov  w19, w0                        // argc
    mov  x20, x1                        // argv

    adrp x21, def_dataset@PAGE
    add  x21, x21, def_dataset@PAGEOFF
    cmp  w19, #2
    b.lt 1f
    ldr  x21, [x20, #8]                 // argv[1]
1:
    adrp x22, def_out@PAGE
    add  x22, x22, def_out@PAGEOFF
    cmp  w19, #3
    b.lt 2f
    ldr  x22, [x20, #16]                // argv[2]
2:
    mov  w2, #16
    cmp  w19, #4
    b.lt 3f
    ldr  x0, [x20, #24]                 // argv[3]
    bl   _atoi
    mov  w2, w0
3:
    mov  x0, x21
    mov  x1, x22
    mov  x3, #0
    bl   _spes_moe_train_file
    mov  w19, w0

    bl   _spes_moe_free
    mov  w0, w19

    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
    ret
