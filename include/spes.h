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

/* Batched multi-token prompt prefill: processes tokens[0..n_tokens-1] starting at `start_pos`.
 * Returns 0 on success. Uses tiled Metal GEMM when GPU is available (5x-10x faster prefill). */
int spes_prefill_batch(const int *tokens, int n_tokens, int start_pos);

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

/* --- Stage A0: Lightweight Owned Sparse MoE Router (.spmoe) --- */

/* Load a .spmoe weight file (zero external dependencies). Returns 0 on success. */
int spes_moe_load(const char *model_path);

/* Save the active in-memory Sparse MoE model to a .spmoe file. Returns 0 on success. */
int spes_moe_save(const char *model_path);

/* Run 1 forward pass on feature vector `x[0..spes_moe_in_dim()-1]`.
 * Returns predicted class index (>= 0) or -1 on error.
 * Optional outputs (`out_probs[spes_moe_n_classes()]`, `out_e1`, `out_e2`) may be NULL. */
int spes_moe_infer(const float *x, float *out_probs, int *out_e1, int *out_e2);

/* Query loaded Sparse MoE dimensions (0 if no model loaded). */
int spes_moe_in_dim(void);
int spes_moe_n_classes(void);
int spes_moe_n_experts(void);
int spes_moe_n_tags(void);
int spes_moe_embed_dim(void);
int spes_moe_version(void);

/* Stage A2 Multi-Head + 128-dim Retrieval Inference (.spmoe v2).
 * Returns 0 on success, -1 on error. Any output pointer may be NULL. */
int spes_moe_infer_v2(
    const float *x,
    float *out_risk_probs,
    float *out_tag_probs,
    float *out_embed,
    int *out_risk_cls,
    int *out_tag_cls,
    int *out_e1,
    int *out_e2
);

/* Train a Sparse MoE model from a binary dataset (.bin v1 or .spbin2 v2) and save best checkpoint. */
int spes_moe_train_file(const char *dataset_path, const char *out_spmoe_path, int epochs, float *out_best_acc);

/* Phase H2: Batched Sparse MoE Inference (Zero-Copy Metal GPU + ARM64 NEON CPU). */
int spes_moe_infer_batch(
    const float *x_batch,
    int n_samples,
    float *out_probs,
    int *out_preds,
    int *out_e1,
    int *out_e2
);

int spes_moe_infer_v2_batch(
    const float *x_batch,
    int n_samples,
    float *out_risk_probs,
    float *out_tag_probs,
    float *out_embed,
    int *out_risk_cls,
    int *out_tag_cls,
    int *out_e1,
    int *out_e2
);

/* Free all Sparse MoE weights and contexts. */
void spes_moe_free(void);

/* --- Heterogeneous Metal GPU + ARM64 CPU Co-Execution Diagnostics --- */
int spes_hetero_gpu_available(void);
int spes_hetero_gpu_pct(void);
void spes_hetero_set_gpu_pct(int pct);
const char *spes_hetero_device_name(void);

int spes_moe_hetero_gpu_available(void);
int spes_moe_hetero_gpu_pct(void);
void spes_moe_hetero_set_gpu_pct(int pct);
const char *spes_moe_hetero_device_name(void);

#ifdef __cplusplus
}
#endif

#endif /* SPES_H */
