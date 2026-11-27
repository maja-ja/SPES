#!/usr/bin/env python3
"""
Pack /Users/cpr/Developer/自己用/data/method_retrieval/all_subjects.json
into a flat 16-byte-aligned binary file for pure ARM64 + NEON assembly.

Read-only on source data. Uses ONLY question_text (no title/subject leakage).
Usage:
  python3 tools/pack_method.py [dim] [out_bin]
Default: dim=2048, out_bin=data/method_2048.bin
"""

import json
import math
import os
import random
import struct
import sys

SRC = "/Users/cpr/Developer/自己用/data/method_retrieval/all_subjects.json"
OUT_DIR = "/Users/cpr/SPES/data"
OUT_LABELS = os.path.join(OUT_DIR, "method_labels.txt")
SEED = 42


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def featurize(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    s = "".join(ch for ch in text.strip() if not ch.isspace())
    n = len(s)
    # 1-grams
    for ch in s:
        h = fnv1a_32(ch.encode("utf-8"))
        idx = h % dim
        vec[idx] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
    # 2-grams
    for i in range(n - 1):
        h = fnv1a_32(s[i : i + 2].encode("utf-8"))
        idx = h % dim
        vec[idx] += 1.5 if ((h >> 16) & 1) == 0 else -1.5
    # 3-grams
    for i in range(n - 2):
        h = fnv1a_32(s[i : i + 3].encode("utf-8"))
        idx = h % dim
        vec[idx] += 1.2 if ((h >> 16) & 1) == 0 else -1.2
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-8:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def main():
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    out_bin = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT_DIR, f"method_{dim}.bin")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SRC, encoding="utf-8") as f:
        raw = json.load(f)

    records = raw.get("records", [])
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

    rng = random.Random(SEED)
    rng.shuffle(usable)
    n_total = len(usable)
    n_train = int(n_total * 0.8)
    n_test = n_total - n_train

    with open(OUT_LABELS, "w", encoding="utf-8") as lf:
        for i, c in enumerate(classes):
            cnt = sum(1 for _, m in usable if m == c)
            lf.write(f"{i}\t{c}\t{cnt}\n")

    with open(out_bin, "wb") as bf:
        bf.write(struct.pack("<4I", n_train, n_test, dim, n_classes))
        for q, _ in usable:
            vec = featurize(q, dim)
            bf.write(struct.pack(f"<{dim}f", *vec))
        for _, mtype in usable:
            bf.write(struct.pack("<I", cls2id[mtype]))

    test_labels = [cls2id[m] for _, m in usable[n_train:]]
    counts = [test_labels.count(i) for i in range(n_classes)]
    maj_acc = max(counts) / n_test * 100.0
    print(f"Packed {n_total} samples -> {out_bin} ({os.path.getsize(out_bin):,} bytes)")
    print(f"Split: train={n_train}, test={n_test}, in_dim={dim}, n_classes={n_classes}")
    print(f"Majority-class baseline on test set: {maj_acc:.2f}%")


if __name__ == "__main__":
    main()
