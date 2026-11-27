/*
 * SPES Minimal C / iOS / macOS Integration Demo
 * Links directly against the 13 KB pure ARM64 static library (build/libspes_qwen.a).
 *
 * Build & run:
 *   make demo
 */

#include <stdio.h>
#include <time.h>
#include "../include/spes.h"

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "data/qwen05/qwen05.spq9";

    printf("Loading %s into pure ARM64 libspes_qwen.a...\n", model_path);
    if (spes_load(model_path) != 0) {
        fprintf(stderr, "Failed to load %s (run tools/export_qwen.py first)\n", model_path);
        return 1;
    }

    printf("Loaded! vocab_size=%d, max_seq_len=%d\n", spes_vocab_size(), spes_seq_len());

    /* Run 16 autoregressive steps from a short prompt */
    int prompt[] = {151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198};
    int out[24];
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int n = spes_generate(prompt, 9, 24, out);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Generated %d tokens in %.3f s (%.2f tok/s):", n, dt, n / dt);
    for (int i = 0; i < n; i++) printf(" %d", out[i]);
    printf("\n");

    spes_free();
    return 0;
}
