"""Numerical equivalence and C ABI tests for libspes_hetero_q4.dylib vs libspes_q4.dylib."""

from __future__ import annotations

import ctypes
import math
import os
import unittest
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parent.parent
HETERO_LIB = SPES_ROOT / "build" / "libspes_hetero_q4.dylib"
CPU_LIB = SPES_ROOT / "build" / "libspes_q4.dylib"


def _find_test_spq4() -> Path | None:
    candidates: list[Path] = []
    env_model = os.environ.get("SPES_TEST_SPQ4", "").strip()
    if env_model:
        candidates.append(Path(env_model))
    candidates.extend(
        [
            SPES_ROOT.parent / "SPES_models" / "qwen15" / "qwen15.spq4",
            SPES_ROOT / "data" / "llama32_3b" / "llama32_3b.spq4",
            SPES_ROOT / "data" / "llama31_8b" / "llama31_8b.spq4",
        ]
    )
    for path in candidates:
        try:
            if path.is_file():
                return path
        except PermissionError:
            continue
    return None


TEST_SPQ4 = _find_test_spq4()


def _bind_q4_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_vocab_size.restype = ctypes.c_int
    lib.spes_seq_len.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.spes_forward.restype = ctypes.c_int
    lib.spes_forward_kv.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.spes_forward_kv.restype = ctypes.c_int
    lib.spes_sample.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.spes_sample.restype = ctypes.c_int
    lib.spes_free.argtypes = []
    return lib


class TestHeteroQ4Engine(unittest.TestCase):
    def test_hetero_symbols_and_split_control(self) -> None:
        self.assertTrue(HETERO_LIB.is_file(), f"Missing compiled library: {HETERO_LIB}")
        lib = _bind_q4_lib(HETERO_LIB)
        lib.spes_hetero_gpu_available.restype = ctypes.c_int
        lib.spes_hetero_gpu_pct.restype = ctypes.c_int
        lib.spes_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
        lib.spes_hetero_device_name.restype = ctypes.c_char_p

        gpu_avail = lib.spes_hetero_gpu_available()
        self.assertIn(gpu_avail, (0, 1))
        name = lib.spes_hetero_device_name().decode("utf-8")
        self.assertTrue(len(name) > 0)

        prev_pct = lib.spes_hetero_gpu_pct()
        lib.spes_hetero_set_gpu_pct(60)
        self.assertEqual(lib.spes_hetero_gpu_pct(), 60)
        lib.spes_hetero_set_gpu_pct(150)
        self.assertEqual(lib.spes_hetero_gpu_pct(), 100)
        lib.spes_hetero_set_gpu_pct(-10)
        self.assertEqual(lib.spes_hetero_gpu_pct(), 0)
        lib.spes_hetero_set_gpu_pct(prev_pct)

    @unittest.skipUnless(TEST_SPQ4 is not None, "Requires a .spq4 weight file on disk")
    def test_logits_and_tokens_match_pure_asm_baseline(self) -> None:
        assert TEST_SPQ4 is not None
        cpu = _bind_q4_lib(CPU_LIB)
        het = _bind_q4_lib(HETERO_LIB)
        het.spes_hetero_gpu_available.restype = ctypes.c_int
        het.spes_hetero_set_gpu_pct.argtypes = [ctypes.c_int]
        het.spes_hetero_gpu_pct.restype = ctypes.c_int

        self.assertEqual(cpu.spes_load(str(TEST_SPQ4).encode("utf-8")), 0)
        self.assertEqual(het.spes_load(str(TEST_SPQ4).encode("utf-8")), 0)
        try:
            vocab = cpu.spes_vocab_size()
            self.assertEqual(het.spes_vocab_size(), vocab)
            self.assertEqual(het.spes_seq_len(), cpu.spes_seq_len())

            cpu_logits = (ctypes.c_float * vocab)()
            het_logits = (ctypes.c_float * vocab)()
            prompt_tokens = [1, 23, 456, 789, 1024, 2048, 3072, 4096]
            last_pos = len(prompt_tokens) - 1

            # 1. CPU fallback (gpu_pct=0) strictly matches pure ARM64 ASM baseline
            cpu_pos0 = cpu.spes_forward(prompt_tokens[0], 0, cpu_logits)
            prev_pct = het.spes_hetero_gpu_pct()
            try:
                het.spes_hetero_set_gpu_pct(0)
                het.spes_reset_kv()
                het_pos0 = het.spes_forward(prompt_tokens[0], 0, het_logits)
                self.assertEqual(het_pos0, cpu_pos0, "pos=0 token mismatch at gpu_pct=0")
                pos0_diff = max(abs(cpu_logits[i] - het_logits[i]) for i in range(0, vocab, 17))
                self.assertLess(pos0_diff, 1.0e-3, f"pos=0 logit drift {pos0_diff} at gpu_pct=0")

                cpu.spes_reset_kv()
                for pos, tok in enumerate(prompt_tokens[:-1]):
                    self.assertEqual(cpu.spes_forward_kv(tok, pos), 0)
                cpu_next = cpu.spes_forward(prompt_tokens[-1], last_pos, cpu_logits)
                cpu_tok2 = cpu.spes_forward(cpu_next, last_pos + 1, None)

                het.spes_reset_kv()
                for pos, tok in enumerate(prompt_tokens[:-1]):
                    self.assertEqual(het.spes_forward_kv(tok, pos), 0)
                het_next = het.spes_forward(prompt_tokens[-1], last_pos, het_logits)
                self.assertEqual(het_next, cpu_next, "Mismatch at gpu_pct=0")
                het_tok2 = het.spes_forward(het_next, last_pos + 1, None)
                self.assertEqual(het_tok2, cpu_tok2, "Step-2 mismatch at gpu_pct=0")

                # 2. Metal FP16-activation path: verify GPU+CPU split (55%) matches 100% GPU
                if het.spes_hetero_gpu_available():
                    gpu100_logits = (ctypes.c_float * vocab)()
                    het.spes_hetero_set_gpu_pct(100)
                    het.spes_reset_kv()
                    for pos, tok in enumerate(prompt_tokens[:-1]):
                        self.assertEqual(het.spes_forward_kv(tok, pos), 0)
                    tok100 = het.spes_forward(prompt_tokens[-1], last_pos, gpu100_logits)
                    self.assertTrue(all(math.isfinite(gpu100_logits[i]) for i in range(0, vocab, 17)))

                    het.spes_hetero_set_gpu_pct(55)
                    het.spes_reset_kv()
                    for pos, tok in enumerate(prompt_tokens[:-1]):
                        self.assertEqual(het.spes_forward_kv(tok, pos), 0)
                    tok55 = het.spes_forward(prompt_tokens[-1], last_pos, het_logits)
                    self.assertEqual(tok55, tok100, "GPU+CPU split LM-Head mismatch vs 100% GPU")
                    dot = sum(gpu100_logits[i] * het_logits[i] for i in range(0, vocab, 17))
                    n1 = sum(gpu100_logits[i] * gpu100_logits[i] for i in range(0, vocab, 17)) ** 0.5
                    n2 = sum(het_logits[i] * het_logits[i] for i in range(0, vocab, 17)) ** 0.5
                    self.assertGreater(dot / max(1e-12, n1 * n2), 0.995)

                    # 3. Verify spes_prefill_batch matches token-by-token prefill
                    het.spes_prefill_batch.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
                    het.spes_prefill_batch.restype = ctypes.c_int
                    het.spes_hetero_set_gpu_pct(100)
                    het.spes_reset_kv()
                    c_pref = (ctypes.c_int * (len(prompt_tokens) - 1))(*prompt_tokens[:-1])
                    self.assertEqual(het.spes_prefill_batch(c_pref, len(prompt_tokens) - 1, 0), 0)
                    tok_batch = het.spes_forward(prompt_tokens[-1], last_pos, het_logits)
                    self.assertEqual(tok_batch, tok100, "Batched prefill mismatch vs token-by-token GPU prefill")
                    dot_b = sum(gpu100_logits[i] * het_logits[i] for i in range(0, vocab, 17))
                    nb = sum(het_logits[i] * het_logits[i] for i in range(0, vocab, 17)) ** 0.5
                    self.assertGreater(dot_b / max(1e-12, n1 * nb), 0.999)
            finally:
                het.spes_hetero_set_gpu_pct(prev_pct)
        finally:
            cpu.spes_free()
            het.spes_free()


if __name__ == "__main__":
    unittest.main()
