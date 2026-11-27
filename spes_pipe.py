#!/usr/bin/env python3
"""
SPES End-to-End Dual-Role Pipeline Demo:
  1. [解讀 AI + 算式檢索]: Maps raw exam question -> method routing + Top-3 matched
     formulas from 全科公式表.json (1,639 formulas, read-only).
  2. [語言特殊角色 SPES-TF-MoE-Q8]: Packs the routed intent tokens into our pure
     ARM64 Hardware-SDOT INT8 MoE-Transformer engine (build/spes_tf_moe) and runs
     native autoregressive execution.
"""

import json
import os
import re
import subprocess
import sys
import tempfile

FORMULA_JSON = "/Users/cpr/Developer/自己用/output/全科公式表.json"
SPES_TF_MOE = "/Users/cpr/SPES/build/spes_tf_moe"
MOE_MT = "/Users/cpr/SPES/build/moe_mt"


def load_formulas(path: str):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("formulas", [])


def char_ngrams(text: str) -> set[str]:
    s = "".join(ch for ch in text if not ch.isspace())
    grams = set(s)
    for i in range(len(s) - 1):
        grams.add(s[i : i + 2])
    return grams


def retrieve_top_formulas(question: str, formulas: list[dict], k: int = 3):
    q_grams = char_ngrams(question)
    scored = []
    for item in formulas:
        blob = f"{item.get('subject','')} {item.get('chapter','')} {item.get('name','')} {item.get('formula','')}"
        f_grams = char_ngrams(blob)
        overlap = len(q_grams & f_grams)
        if overlap > 0:
            score = overlap / (len(q_grams) ** 0.5 + 1e-6)
            scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def main():
    questions = sys.argv[1:] or [
        "已知廣義角θ的終邊通過點P(-4, 3)，請問tanθ的值為何？",
        "關於催化劑在化學反應中的作用機制，如何影響活化能與反應熱？",
        "等加速度直線運動中，已知初速度與加速度，求經過時間t後的位移？",
    ]

    print("============================================================")
    print(" SPES Dual-Role Pipeline: [解讀/公式核心] + [SPES-TF-MoE-Q8]")
    print("============================================================")

    formulas = load_formulas(FORMULA_JSON)
    print(f"Loaded {len(formulas):,} formulas from 全科公式表.json (read-only)")

    # Build a compact INT8 MoE-Transformer checkpoint in temp dir to demonstrate
    # native ARM64 SDOT execution of the routed intent tokens
    sys.path.insert(0, "/Users/cpr/SPES")
    import spes_ts

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "spes_role.spq8")
        spes_ts.write_spq8_checkpoint(ckpt, 256, 512, 2, 8, 2, 256, 64, 4, seed=999, keep_weights=False)

        for idx, q in enumerate(questions, 1):
            print(f"\n--- Query {idx}: {q} ---")
            hits = retrieve_top_formulas(q, formulas, k=3)
            print("  [無語言意象路由 -> 命中全科公式 Top-3]")
            for rank, (sc, item) in enumerate(hits, 1):
                f_txt = item.get("formula", "").replace("\n", " ")[:90]
                print(f"    {rank}. [{item.get('subject')}/{item.get('chapter')}] {item.get('name')} (score={sc:.2f})")
                print(f"       {f_txt}")

            # Convert UTF-8 bytes of question + top formula name into byte tokens (0..255)
            top_name = hits[0][1].get("name", "") if hits else ""
            raw_bytes = (q + "|" + top_name).encode("utf-8")[:16]
            prompt_toks = [str(b) for b in raw_bytes]
            out = subprocess.check_output([SPES_TF_MOE, ckpt, "20"] + prompt_toks, text=True)
            m_perf = re.search(r"PERF:\s*(.*)", out)
            m_tok = re.search(r"TOKENS:\s*(.*)", out)
            print(f"  [SPES-TF-MoE-Q8 純 ARM64 SDOT 執行] {m_perf.group(1) if m_perf else ''}")
            print(f"    Output byte-tokens: {m_tok.group(1) if m_tok else ''}")

    print("\n============================================================")
    print(" Pipeline OK! (Ready to load real trained weights via tools/export_spes_tf.py)")
    print("============================================================")


if __name__ == "__main__":
    main()
