#!/usr/bin/env python3
"""SPES 離線語意蘊含（NLI）比對與 L4 原子檢核點／迷思樹查核器。"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any

from commercial_loop.spes_engine import SpesLocalBrain

# 嚴格三元 NLI 分類集合
VALID_NLI_LABELS = ("ENTAILMENT", "CONTRADICTION", "NEUTRAL")

# NLI 系統提示詞：強制僅輸出單一英文標籤，避免冗長生成造成延遲與漂移
NLI_SYSTEM_PROMPT = (
    "You are a strict Natural Language Inference (NLI) verifier.\n"
    "Given a PREMISE (ground truth) and a HYPOTHESIS (statement to verify), "
    "output ONLY ONE WORD from: ENTAILMENT, CONTRADICTION, NEUTRAL.\n"
    "- ENTAILMENT: the premise directly supports or entails the hypothesis.\n"
    "- CONTRADICTION: the hypothesis conflicts with, distorts, or misattributes the premise.\n"
    "- NEUTRAL: the premise neither supports nor contradicts the hypothesis (missing evidence or unrelated topic).\n"
    "Output ONLY the single uppercase label and nothing else."
)


# 將模型短輸出正規化為標準 NLI 三元標籤
def normalize_nli_label(raw_text: str) -> str:
    upper = (raw_text or "").strip().upper()
    for label in VALID_NLI_LABELS:
        if re.search(rf"\b{label}\b", upper):
            return label
    if "CONTRADICT" in upper or "矛盾" in upper or "不符" in upper:
        return "CONTRADICTION"
    if "ENTAIL" in upper or "蘊含" in upper or "支持" in upper:
        return "ENTAILMENT"
    return "NEUTRAL"


# 使用本機 SPES 執行單次低延遲 NLI 比對（Greedy temp=0.0, 極短解碼）
def classify_nli(brain: SpesLocalBrain, premise: str, hypothesis: str) -> dict[str, Any]:
    prev_max = brain.max_new_tokens
    prev_temp = brain.temperature
    brain.max_new_tokens = 8
    brain.temperature = 0.0
    prompt = f"PREMISE:\n{premise.strip()}\n\nHYPOTHESIS:\n{hypothesis.strip()}\n\nLABEL:"
    started = time.perf_counter()
    try:
        raw, _ = brain.generate_with_system(NLI_SYSTEM_PROMPT, prompt)
    finally:
        brain.max_new_tokens = prev_max
        brain.temperature = prev_temp
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {
        "label": normalize_nli_label(raw),
        "raw": raw.strip(),
        "latency_ms": elapsed_ms,
    }


# 依預先打包的原子檢核點與迷思錨點，對 L4 簡短輸出進行零幻覺查核
def verify_atomic_checkpoints(
    brain: SpesLocalBrain,
    user_response: str,
    checkpoints: list[str],
    misconceptions: list[str] | None = None,
) -> dict[str, Any]:
    checkpoint_results: list[dict[str, Any]] = []
    for cp in checkpoints:
        res = classify_nli(brain, premise=user_response, hypothesis=cp)
        checkpoint_results.append(
            {
                "checkpoint": cp,
                "passed": res["label"] == "ENTAILMENT",
                "label": res["label"],
                "latency_ms": res["latency_ms"],
            }
        )

    misconception_hits: list[dict[str, Any]] = []
    for pitfall in misconceptions or []:
        res = classify_nli(brain, premise=user_response, hypothesis=pitfall)
        if res["label"] == "ENTAILMENT":
            misconception_hits.append(
                {
                    "misconception": pitfall,
                    "label": res["label"],
                    "latency_ms": res["latency_ms"],
                }
            )

    passed_count = sum(1 for item in checkpoint_results if item["passed"])
    return {
        "passed_count": passed_count,
        "total_checkpoints": len(checkpoint_results),
        "all_passed": passed_count == len(checkpoint_results) and not misconception_hits,
        "checkpoints": checkpoint_results,
        "misconception_hits": misconception_hits,
    }


# 執行內建三組實戰煙霧測試（卡片假陽性攔截、民法 440 蘊含、L4 原子檢核）
def run_builtin_smoke(model_name: str) -> list[dict[str, Any]]:
    brain = SpesLocalBrain(model_arg=model_name, max_new_tokens=8, temperature=0.0, rep_penalty=1.0)
    cases = [
        {
            "name": "卡片假陽性攔截（吳寶春條款 vs Indemnification）",
            "premise": "吳寶春條款修正《入學大學同等學力認定標準》，放寬具專業卓越成就者得以同等學力報考大學碩士在職專班。",
            "hypothesis": "吳寶春條款是規範跨國商務契約損害賠償責任（Indemnification）的法律條款。",
            "expected": ("CONTRADICTION", "NEUTRAL"),
        },
        {
            "name": "法規證據蘊含（民法第 440 條房屋欠租）",
            "premise": "承租人租金支付有遲延者，出租人得定相當期限，催告承租人支付租金，如承租人於其期限內不為支付，出租人得終止契約。租賃物為房屋者，遲付租金之總額，非達二個月之租額，不得依前項之規定，終止契約。",
            "hypothesis": "房屋租賃中，房客欠租總額必須達到兩個月租額，且經房東定相當期限催告仍未支付，房東才能終止契約。",
            "expected": ("ENTAILMENT",),
        },
        {
            "name": "L4 原子檢核點（現金流生存律）",
            "premise": "公司會倒閉通常不是因為帳面上沒有獲利，而是因為應收帳款還沒進來，導致當天帳上沒有現金可以付薪水和貨款。",
            "hypothesis": "企業破產的直接觸發點是現金流斷裂，而非單純帳面無利潤。",
            "expected": ("ENTAILMENT",),
        },
    ]
    results: list[dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases, start=1):
            out = classify_nli(brain, case["premise"], case["hypothesis"])
            matched = out["label"] in case["expected"]
            row = {
                "case": case["name"],
                "label": out["label"],
                "expected": list(case["expected"]),
                "matched": matched,
                "latency_ms": out["latency_ms"],
                "raw": out["raw"],
            }
            results.append(row)
            status = "PASS" if matched else "MISS"
            print(
                f"[{idx}/{len(cases)}] {status} | {case['name']} -> {out['label']} "
                f"(expected {'/'.join(case['expected'])}) | {out['latency_ms']}ms | raw={out['raw']!r}",
                flush=True,
            )
    finally:
        brain.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SPES 離線 NLI 語意蘊含與原子檢核點比對 CLI")
    parser.add_argument("--model", default="llama32_3b", help="SPES 本機模型（llama32_3b / llama31_8b）")
    parser.add_argument("--premise", default="", help="前提（權威原文或使用者作答）")
    parser.add_argument("--hypothesis", default="", help="假設（待檢陳述或原子檢核點）")
    parser.add_argument("--smoke", action="store_true", help="執行三組內建實戰煙霧測試")
    args = parser.parse_args()

    if args.smoke or not (args.premise and args.hypothesis):
        run_builtin_smoke(args.model)
        return

    brain = SpesLocalBrain(model_arg=args.model, max_new_tokens=8, temperature=0.0, rep_penalty=1.0)
    try:
        res = classify_nli(brain, args.premise, args.hypothesis)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        brain.close()


if __name__ == "__main__":
    main()
