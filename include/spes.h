#ifndef SPES_H
#define SPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * SPES Native ARM64 Hardware-SDOT INT8 Transformer / MoE Engine
 * Zero external dependencies — ready for macOS (Apple Silicon) & iOS (iPhone/iPad).
 */

/* Load a .spq8 INT8 model file (Dense or Sparse Top-2 MoE). Returns 0 on success. */
int spes_load(const char *model_path);

/* Zero out the KV cache to start a fresh conversation turn. */
void spes_reset_kv(void);

/* Run 1 autoregressive token step at position `pos`.
 * Returns argmax next token ID (and writes raw logits if `out_logits != NULL`). */
int spes_forward(int token, int pos, float *out_logits);

/* Fast prompt prefill step: updates KV cache at `pos` without computing LM head logits. */
int spes_forward_kv(int token, int pos);

/* Generate `steps` tokens given `prompt[0..n_prompt-1]`, writing all tokens to `out_tokens`.
 * Returns number of tokens written. */
int spes_generate(const int *prompt, int n_prompt, int steps, int *out_tokens);

/* Query loaded model vocab size / max sequence length (0 if no model loaded). */
int spes_vocab_size(void);
int spes_seq_len(void);

/* Pure ARM64 Top-16 + Temperature + Repetition Penalty sampler on last forward logits. */
int spes_sample(const int *recent, int n_recent, float rep_pen, float temp);

/* Free all allocated model weights and runtime buffers. */
void spes_free(void);

#ifdef __cplusplus
}
#endif

#endif /* SPES_H */
