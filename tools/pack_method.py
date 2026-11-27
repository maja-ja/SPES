#!/usr/bin/env python3
"""
Pack /Users/cpr/Developer/自己用/data/method_retrieval/all_subjects.json
into a flat 16-byte-aligned binary file (data/method.bin) for pure ARM64 assembly.

Read-only on source data. Uses ONLY question_text (no title/subject leakage).
Binary layout:
  Header (16 bytes): uint32 n_train, uint32 n_test, uint32 in_dim, uint32 n_classes
  X (float32[n_total * in_dim]): L2-normalized 1-gram + 2-gram FNV-1a hashed features
  Y (uint32[n_total]): primary method_type class id in [0, n_classes-1]
"""

import json
import math
import os
import random
import struct

SRC = "/Users/cpr/Developer/自己用/data/method_retrieval/all_subjects.json"
OUT_DIR = "/Users/cpr/SPES/data"
OUT_BIN = os.path.join(OUT_DIR, "method.bin")
OUT_LABELS = os.path.join(OUT_DIR, "method_labels.txt")
IN_DIM = 512
SEED = 42


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def featurize(text: str, dim: int = IN_DIM) -> list[float]:
    vec = [0.0] * dim
    s = "".join(ch for ch in text.strip() if not ch.isspace())
    n = len(s)
    # 1-grams
    for ch in s:
        b = ch.encode("utf-8")
        h = fnv1a_32(b)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    # 2-grams (higher weight for multi-char domain terms)
    for i in range(n - 1):
        b = s[i : i + 2].encode("utf-8")
        h = fnv1a_32(b)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += 1.5 * sign
    # L2 normalize
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-8:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SRC, encoding="utf-8") as f:
        raw = json.load(f)

    records = raw.get("records", [])
    # Deterministic sorted class list
    class_set = set()
    usable = []
    for r in records:
        q = (r.get("question_text") or "").strip()
        methods = r.get("methods") or []
        if not q or not methods:
            continue
        mtype = methods[0].get("type")
        if not mtype:
            continue
        class_set.add(mtype)
        usable.append((q, mtype))

    classes = sorted(class_set)
    cls2id = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)

    # Deterministic shuffle for 80/20 train/test split
    rng = random.Random(SEED)
    rng.shuffle(usable)
    n_total = len(usable)
    n_train = int(n_total * 0.8)
    n_test = n_total - n_train

    with open(OUT_LABELS, "w", encoding="utf-8") as lf:
        for i, c in enumerate(classes):
            cnt = sum(1 for _, m in usable if m == c)
            lf.write(f"{i}\t{c}\t{cnt}\n")

    with open(OUT_BIN, "wb") as bf:
        bf.write(struct.pack("<4I", n_train, n_test, IN_DIM, n_classes))
        for q, _ in usable:
            vec = featurize(q, IN_DIM)
            bf.write(struct.pack(f"<{IN_DIM}f", *vec))
        for _, mtype in usable:
            bf.write(struct.pack("<I", cls2id[mtype]))

    # Majority class baseline on test set
    test_labels = [cls2id[m] for _, m in usable[n_train:]]
    counts = [test_labels.count(i) for i in range(n_classes)]
    maj_acc = max(counts) / n_test * 100.0
    print(f"Packed {n_total} samples -> {OUT_BIN} ({os.path.getsize(OUT_BIN):,} bytes)")
    print(f"Split: train={n_train}, test={n_test}, in_dim={IN_DIM}, n_classes={n_classes}")
    print(f"Majority-class baseline on test set: {maj_acc:.2f}%")
    print("Classes:", ", ".join(f"{i}:{c}" for i, c in enumerate(classes)))


if __name__ == "__main__":
    main()
