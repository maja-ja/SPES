// ============================================================================
// SPES Native ARM64 Neural Network (Stage 1)
// 100% Pure Apple Silicon ARM64 Assembly — Zero C, Zero Python, Zero libm
//
// Architecture: 2 -> 8 (LeakyReLU) -> 1 (Linear), MSE Loss, Online SGD
// Task: Learn non-linear XOR completely from scratch in native ARM64 assembly
// ============================================================================

.global _main
.p2align 2

// Constants
.equ HID_DIM, 8
.equ EPOCHS,  5000

// ----------------------------------------------------------------------------
// Read-only data
// ----------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4

// XOR dataset: 4 samples of (x0, x1)
xor_x:
    .float 0.0, 0.0
    .float 0.0, 1.0
    .float 1.0, 0.0
    .float 1.0, 1.0

// XOR targets
xor_y:
    .float 0.0, 1.0, 1.0, 0.0

// Hyperparameters & scalar constants
const_lr:       .float 0.05
const_leaky:    .float 0.1
const_zero:     .float 0.0
const_half:     .float 0.5
const_quarter:  .float 0.25
const_inv_24:   .float 5.9604645e-8     // 1.0 / 2^24 for PRNG -> [0, 1)

.section __TEXT,__cstring
str_banner:  .asciz "=== SPES Native ARM64 Neural Network (2 -> 8 -> 1, Pure Assembly) ===\n"
str_epoch:   .asciz "epoch %4d | MSE loss = %.6f\n"
str_eval_hd: .asciz "\n--- Inference (Forward Pass) ---\n"
str_eval:    .asciz "XOR(%.0f, %.0f) -> pred = %.6f  (target = %.0f)\n"

// ----------------------------------------------------------------------------
// Mutable data (PRNG state)
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 2
rng_state: .word 0x53504553             // "SPES" seed

// ----------------------------------------------------------------------------
// Uninitialized memory (weights, biases, activations)
// ----------------------------------------------------------------------------
.section __DATA,__bss
.p2align 4
nn_w1: .space 64    // 8 * 2 floats
nn_b1: .space 32    // 8 floats
nn_w2: .space 32    // 8 floats
nn_b2: .space 4     // 1 float
.p2align 4
nn_z1: .space 32    // 8 floats (hidden pre-activation)
nn_a1: .space 32    // 8 floats (hidden post-activation)

// ----------------------------------------------------------------------------
// Code
// ----------------------------------------------------------------------------
.section __TEXT,__text
.p2align 2

// ----------------------------------------------------------------------------
// rand_uniform() -> s0 in [-0.5, +0.5)
// Pure ARM64 Xorshift32 PRNG
// ----------------------------------------------------------------------------
rand_uniform:
    adrp x9, rng_state@PAGE
    add  x9, x9, rng_state@PAGEOFF
    ldr  w10, [x9]
    eor  w10, w10, w10, lsl #13
    eor  w10, w10, w10, lsr #17
    eor  w10, w10, w10, lsl #5
    str  w10, [x9]

    lsr  w10, w10, #8                   // top 24 bits -> [0, 2^24 - 1]
    ucvtf s0, w10
    adrp x11, const_inv_24@PAGE
    ldr  s1, [x11, const_inv_24@PAGEOFF]
    fmul s0, s0, s1                     // [0.0, 1.0)
    adrp x11, const_half@PAGE
    ldr  s2, [x11, const_half@PAGEOFF]
    fsub s0, s0, s2                     // [-0.5, +0.5)
    ret

// ----------------------------------------------------------------------------
// init_weights()
// Initializes W1 (16), b1 (8), W2 (8), b2 (1)
// ----------------------------------------------------------------------------
init_weights:
    stp  x29, x30, [sp, #-32]!
    stp  x19, x20, [sp, #16]
    mov  x29, sp

    // Init W1 (16 floats)
    adrp x19, nn_w1@PAGE
    add  x19, x19, nn_w1@PAGEOFF
    mov  w20, #16
1:
    bl   rand_uniform
    str  s0, [x19], #4
    subs w20, w20, #1
    b.ne 1b

    // Init b1 (8 floats) -> 0.0
    adrp x19, nn_b1@PAGE
    add  x19, x19, nn_b1@PAGEOFF
    mov  w20, #8
    fmov s0, wzr
2:
    str  s0, [x19], #4
    subs w20, w20, #1
    b.ne 2b

    // Init W2 (8 floats)
    adrp x19, nn_w2@PAGE
    add  x19, x19, nn_w2@PAGEOFF
    mov  w20, #8
3:
    bl   rand_uniform
    str  s0, [x19], #4
    subs w20, w20, #1
    b.ne 3b

    // Init b2 (1 float) -> 0.0
    adrp x19, nn_b2@PAGE
    fmov s0, wzr
    str  s0, [x19, nn_b2@PAGEOFF]

    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// forward(x0 = ptr to float[2]) -> s0 = y_hat
// Writes z1[0..7] and a1[0..7]
// ----------------------------------------------------------------------------
forward:
    ldr  s16, [x0, #0]                  // x[0]
    ldr  s17, [x0, #4]                  // x[1]

    adrp x9,  nn_w1@PAGE
    add  x9,  x9,  nn_w1@PAGEOFF
    adrp x10, nn_b1@PAGE
    add  x10, x10, nn_b1@PAGEOFF
    adrp x11, nn_z1@PAGE
    add  x11, x11, nn_z1@PAGEOFF
    adrp x12, nn_a1@PAGE
    add  x12, x12, nn_a1@PAGEOFF

    adrp x13, const_leaky@PAGE
    ldr  s18, [x13, const_leaky@PAGEOFF]
    fmov s19, wzr                       // 0.0

    mov  w14, #0                        // h = 0
1:
    ldr  s0, [x10, x14, lsl #2]         // b1[h]
    lsl  w15, w14, #3                   // h * 8 bytes (2 floats)
    ldr  s1, [x9, x15]                  // W1[h*2 + 0]
    add  w15, w15, #4
    ldr  s2, [x9, x15]                  // W1[h*2 + 1]

    fmadd s0, s1, s16, s0               // b1[h] + W1[h,0]*x[0]
    fmadd s0, s2, s17, s0               // + W1[h,1]*x[1]
    str  s0, [x11, x14, lsl #2]         // z1[h] = z

    // LeakyReLU(z)
    fmul s3, s0, s18                    // 0.1 * z
    fcmp s0, s19                        // z > 0.0 ?
    fcsel s4, s0, s3, gt
    str  s4, [x12, x14, lsl #2]         // a1[h] = a

    add  w14, w14, #1
    cmp  w14, #HID_DIM
    b.lt 1b

    // Output layer: y_hat = b2 + sum(a1[h] * W2[h])
    adrp x9,  nn_w2@PAGE
    add  x9,  x9,  nn_w2@PAGEOFF
    adrp x10, nn_b2@PAGE
    ldr  s0,  [x10, nn_b2@PAGEOFF]

    mov  w14, #0
2:
    ldr  s1, [x12, x14, lsl #2]         // a1[h]
    ldr  s2, [x9,  x14, lsl #2]         // W2[h]
    fmadd s0, s1, s2, s0
    add  w14, w14, #1
    cmp  w14, #HID_DIM
    b.lt 2b

    ret

// ----------------------------------------------------------------------------
// train_sample(x0 = ptr to float[2], s0 = target) -> s0 = squared_error
// Forward + Backprop + SGD update
// ----------------------------------------------------------------------------
train_sample:
    stp  x29, x30, [sp, #-48]!
    stp  x19, x20, [sp, #16]
    stp  d8,  d9,  [sp, #32]
    mov  x29, sp

    mov  x19, x0                        // save input_ptr
    fmov s8,  s0                        // save target

    bl   forward                        // s0 = y_hat
    fsub s9,  s0, s8                    // err = y_hat - target (d_out)

    // Load lr, leaky, zero
    adrp x9,  const_lr@PAGE
    ldr  s20, [x9, const_lr@PAGEOFF]    // lr
    adrp x9,  const_leaky@PAGE
    ldr  s21, [x9, const_leaky@PAGEOFF] // 0.1
    fmov s22, wzr                       // 0.0

    // Load x[0], x[1]
    ldr  s23, [x19, #0]
    ldr  s24, [x19, #4]

    // Update b2 -= lr * err
    adrp x9,  nn_b2@PAGE
    add  x9,  x9, nn_b2@PAGEOFF
    ldr  s1,  [x9]
    fmsub s1, s20, s9, s1               // b2 - lr * err
    str  s1,  [x9]

    // Pointers for hidden loop
    adrp x9,  nn_w1@PAGE
    add  x9,  x9,  nn_w1@PAGEOFF
    adrp x10, nn_b1@PAGE
    add  x10, x10, nn_b1@PAGEOFF
    adrp x11, nn_w2@PAGE
    add  x11, x11, nn_w2@PAGEOFF
    adrp x12, nn_z1@PAGE
    add  x12, x12, nn_z1@PAGEOFF
    adrp x13, nn_a1@PAGE
    add  x13, x13, nn_a1@PAGEOFF

    fmul s25, s20, s9                   // step_out = lr * err

    mov  w14, #0                        // h = 0
1:
    // Load old W2[h] and a1[h]
    ldr  s1, [x11, x14, lsl #2]         // w2_old
    ldr  s2, [x13, x14, lsl #2]         // a1[h]

    // W2[h] = w2_old - (lr * err) * a1[h]
    fmsub s3, s25, s2, s1
    str  s3, [x11, x14, lsl #2]

    // d_a1 = err * w2_old
    fmul s4, s9, s1

    // d_z1 = (z1[h] > 0.0) ? d_a1 : (0.1 * d_a1)
    ldr  s5, [x12, x14, lsl #2]         // z1[h]
    fmul s6, s4, s21
    fcmp s5, s22
    fcsel s4, s4, s6, gt                // d_z1

    // step_h = lr * d_z1
    fmul s7, s20, s4

    // b1[h] -= step_h
    ldr  s1, [x10, x14, lsl #2]
    fsub s1, s1, s7
    str  s1, [x10, x14, lsl #2]

    // W1[h, 0] -= step_h * x[0]
    lsl  w15, w14, #3
    ldr  s1, [x9, x15]
    fmsub s1, s7, s23, s1
    str  s1, [x9, x15]

    // W1[h, 1] -= step_h * x[1]
    add  w15, w15, #4
    ldr  s1, [x9, x15]
    fmsub s1, s7, s24, s1
    str  s1, [x9, x15]

    add  w14, w14, #1
    cmp  w14, #HID_DIM
    b.lt 1b

    // Return squared error = err * err
    fmul s0, s9, s9

    ldp  d8,  d9,  [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #48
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

    // Print banner
    adrp x0, str_banner@PAGE
    add  x0, x0, str_banner@PAGEOFF
    bl   _printf

    // Initialize weights with pure-ASM PRNG
    bl   init_weights

    // Load dataset pointers
    adrp x21, xor_x@PAGE
    add  x21, x21, xor_x@PAGEOFF
    adrp x22, xor_y@PAGE
    add  x22, x22, xor_y@PAGEOFF
    adrp x9,  const_quarter@PAGE
    ldr  s9,  [x9, const_quarter@PAGEOFF] // 0.25 (divide by 4 samples)

    // Training loop: epoch = 0 .. EPOCHS-1
    mov  w19, #0
epoch_loop:
    fmov s8, wzr                        // epoch_loss = 0.0
    mov  w20, #0                        // sample i = 0..3

sample_loop:
    add  x0, x21, x20, lsl #3           // &xor_x[i*2] (8 bytes per sample)
    ldr  s0, [x22, x20, lsl #2]         // xor_y[i]
    bl   train_sample                   // returns sq_err in s0
    fadd s8, s8, s0                     // epoch_loss += sq_err

    add  w20, w20, #1
    cmp  w20, #4
    b.lt sample_loop

    // MSE = epoch_loss * 0.25
    fmul s8, s8, s9

    // Print on epoch 0, every 500 epochs, and last epoch
    mov  w23, #500
    udiv w24, w19, w23
    msub w24, w24, w23, w19             // epoch % 500
    cbz  w24, do_print_epoch
    mov  w23, #(EPOCHS - 1)
    cmp  w19, w23
    b.ne next_epoch

do_print_epoch:
    // macOS ARM64 ABI: variadic args to _printf go on stack (8 bytes each)
    sub  sp, sp, #16
    mov  x9, x19                        // epoch (zero-extended int)
    fcvt d0, s8                         // promote float MSE to double
    str  x9, [sp, #0]
    str  d0, [sp, #8]
    adrp x0, str_epoch@PAGE
    add  x0, x0, str_epoch@PAGEOFF
    bl   _printf
    add  sp, sp, #16

next_epoch:
    add  w19, w19, #1
    mov  w23, #EPOCHS
    cmp  w19, w23
    b.lt epoch_loop

    // Final evaluation
    adrp x0, str_eval_hd@PAGE
    add  x0, x0, str_eval_hd@PAGEOFF
    bl   _printf

    mov  w20, #0
eval_loop:
    add  x0, x21, x20, lsl #3
    bl   forward                        // s0 = pred

    // Load x0, x1, target and promote all 4 floats to double for _printf
    add  x9, x21, x20, lsl #3
    ldr  s1, [x9, #0]
    ldr  s2, [x9, #4]
    ldr  s3, [x22, x20, lsl #2]

    fcvt d1, s1                         // x0
    fcvt d2, s2                         // x1
    fcvt d0, s0                         // pred
    fcvt d3, s3                         // target

    sub  sp, sp, #32
    str  d1, [sp, #0]
    str  d2, [sp, #8]
    str  d0, [sp, #16]
    str  d3, [sp, #24]
    adrp x0, str_eval@PAGE
    add  x0, x0, str_eval@PAGEOFF
    bl   _printf
    add  sp, sp, #32

    add  w20, w20, #1
    cmp  w20, #4
    b.lt eval_loop

    mov  w0, #0
    ldp  d8,  d9,  [sp, #64]
    ldp  x23, x24, [sp, #48]
    ldp  x21, x22, [sp, #32]
    ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #80
    ret
