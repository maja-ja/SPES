#!/usr/bin/env python3
"""
Test calling libspes.dylib (100% pure ARM64 Hardware-SDOT INT8 library) directly
in-process via ctypes — the exact same FFI surface Kadus (macOS/iOS Swift or Python) uses!
"""

import ctypes
import time
import spes_chat

import os
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(ROOT_DIR, "build", "libspes.dylib")
MODEL_PATH = os.path.join(ROOT_DIR, "data", "stories15M.spq8")


def main():
    lib = ctypes.CDLL(LIB_PATH)
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_vocab_size.restype = ctypes.c_int
    lib.spes_generate.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.spes_generate.restype = ctypes.c_int
    lib.spes_free.argtypes = []

    t0 = time.perf_counter()
    rc = lib.spes_load(MODEL_PATH.encode("utf-8"))
    assert rc == 0, f"spes_load failed with {rc}"
    t_load = (time.perf_counter() - t0) * 1000.0
    print(f"Loaded {MODEL_PATH} into libspes.dylib in {t_load:.1f} ms (vocab={lib.spes_vocab_size()})")

    vocab, scores, p2i = spes_chat.load_tokenizer(spes_chat.TOK_PATH)

    prompts = [
        "Once upon a time, a little robot",
        "One sunny morning, Timmy found a magic",
    ]
    steps = 80
    for idx, p in enumerate(prompts, 1):
        ids = spes_chat.encode_bpe(p, vocab, scores, p2i)
        c_prompt = (ctypes.c_int * len(ids))(*ids)
        c_out = (ctypes.c_int * steps)()

        ts = time.perf_counter()
        n = lib.spes_generate(c_prompt, len(ids), steps, c_out)
        dt = time.perf_counter() - ts
        text = spes_chat.decode_tokens(list(c_out[:n]), vocab)
        print(f"\n[Turn {idx}] {n} tokens in {dt*1000:.1f} ms ({n/dt:.1f} tok/s)")
        print(text)

    lib.spes_free()
    print("\nlibspes.dylib clean shutdown OK!")


if __name__ == "__main__":
    main()
