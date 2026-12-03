#!/usr/bin/env python3
"""
SPES-Diagnostic — Offline Error-Seam & Level Classifier for Study Chunk Engine.
Reuses spes_kadus.py formula retrieval and ARM64 SDOT engine to output
structured JSON aligned with backend/db/study_schema_migrations.py (spes_seam_diagnostics).

Usage:
  python3 spes_diagnostic.py --question "已知三角形三邊..." --user-answer "12" --correct-answer "14"
  python3 spes_diagnostic.py --question "..." --no-llm --json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from typing import Any

import spes_kadus
import spes_qwen_chat

# 預設公式庫路徑：優先沿用 spes_kadus 設定，若不存在則退回 /Volumes/512 掛載路徑
FALLBACK_FORMULA_DB = "/Volumes/512/自己用/output/全科公式表.json"

# 將全科公式表 level 欄位映射為 L1–L8 整數層級
LEVEL_TEXT_MAP: dict[str, int] = {
    "基礎": 2,
    "學測": 3,
    "分科": 4,
    "奧林匹亞": 5,
    "超綱": 6,
    "超綱·大學專業": 6,
}

VALID_ERROR_TYPES = ("knowledge_gap", "careless", "wrong_method", "calculation")


# 解析實際可用的公式庫路徑
def resolve_formula_db_path(custom_path: str | None = None) -> str:
    if custom_path and os.path.exists(custom_path):
        return custom_path
    if os.path.exists(spes_kadus.DEFAULT_FORMULA_DB):
        return spes_kadus.DEFAULT_FORMULA_DB
    if os.path.exists(FALLBACK_FORMULA_DB):
        return FALLBACK_FORMULA_DB
    return spes_kadus.DEFAULT_FORMULA_DB


# 將公式表的文字難度轉為 L1–L8 整數層級
def map_formula_level(level_text: str) -> int:
    cleaned = (level_text or "").strip()
    if cleaned in LEVEL_TEXT_MAP:
        return LEVEL_TEXT_MAP[cleaned]
    if "超綱" in cleaned or "大學" in cleaned:
        return 6
    if "分科" in cleaned:
        return 4
    return 3


# 在不使用 LLM 時，依公式命中與作答差異產出確定性基準診斷
def build_rule_fallback(
    question: str,
    user_answer: str,
    correct_answer: str,
    hits: list[tuple[float, dict[str, Any]]],
) -> dict[str, Any]:
    top_item = hits[0][1] if hits else {}
    subject = str(top_item.get("subject") or "未分類")
    chapter = str(top_item.get("chapter") or "綜合")
    formula_name = str(top_item.get("name") or "")
    card_path = str(top_item.get("source") or "")
    q_level = map_formula_level(str(top_item.get("level") or ""))

    if not user_answer.strip():
        error_type = "knowledge_gap"
        seam_note = f"未作答，需優先確認「{formula_name or chapter}」的條件觸發。"
        prevent_tip = f"讀題時先圈出與「{formula_name or chapter}」相關的已知量。"
    elif user_answer.strip().lstrip("-").isdigit() and correct_answer.strip().lstrip("-").isdigit():
        error_type = "calculation"
        seam_note = f"方向接近「{formula_name or chapter}」，但數值運算或正負號有誤。"
        prevent_tip = "列完算式後先估算數量級與正負號，再進行數值化簡。"
    else:
        error_type = "wrong_method"
        seam_note = f"題目條件未正確對齊「{formula_name or chapter}」的適用前提。"
        prevent_tip = f"套用「{formula_name or chapter}」前，先口頭核對前提條件。"

    return {
        "subject": subject,
        "chapter": chapter,
        "formula_name": formula_name,
        "card_path": card_path,
        "question_level": q_level,
        "error_type": error_type,
        "seam_note": seam_note,
        "prevent_tip": prevent_tip,
        "spes_model": "rule_fallback",
    }


# 挑選本機可用的 SPES 動態庫與模型檔
def resolve_spes_runtime() -> tuple[str, str, str] | None:
    if os.path.exists(spes_kadus.QWEN15_Q4) and os.path.exists(spes_kadus.LIB_Q4):
        return spes_kadus.LIB_Q4, spes_kadus.QWEN15_Q4, "qwen15_q4"
    if os.path.exists(spes_kadus.QWEN15_Q8) and os.path.exists(spes_kadus.LIB_Q8):
        return spes_kadus.LIB_Q8, spes_kadus.QWEN15_Q8, "qwen15_q8"
    if os.path.exists(spes_kadus.QWEN05_Q8) and os.path.exists(spes_kadus.LIB_Q8):
        return spes_kadus.LIB_Q8, spes_kadus.QWEN05_Q8, "qwen05_q8"
    return None


# 呼叫 SPES ARM64 引擎產出錯題接縫診斷文字
def run_spes_inference(
    runtime: tuple[str, str, str],
    question: str,
    user_answer: str,
    correct_answer: str,
    hits: list[tuple[float, dict[str, Any]]],
) -> str:
    lib_path, model_path, _ = runtime
    tok = spes_qwen_chat.QwenBPE(spes_kadus.TOK_PATH)
    im_end = tok.chat_eos_id()

    lib = ctypes.CDLL(lib_path)
    lib.spes_load.argtypes = [ctypes.c_char_p]
    lib.spes_load.restype = ctypes.c_int
    lib.spes_seq_len.restype = ctypes.c_int
    lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.spes_forward.restype = ctypes.c_int
    lib.spes_sample.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.spes_sample.restype = ctypes.c_int
    lib.spes_reset_kv.argtypes = []
    lib.spes_free.argtypes = []

    if lib.spes_load(model_path.encode("utf-8")) != 0:
        return ""
    try:
        max_seq = lib.spes_seq_len()
        ctx = "\n".join(
            f"- [{h[1].get('subject')}/{h[1].get('chapter')}] {h[1].get('name')}: {h[1].get('formula', '')[:100]}"
            for h in hits
        )
        sys_prompt = (
            "你是離線錯題診斷器，只輸出單一 JSON 物件，不要任何多餘文字。\n"
            "欄位：error_type（只能是 knowledge_gap, careless, wrong_method, calculation）、"
            "seam_note（30字內說明卡在哪個觀念接縫）、prevent_tip（30字內防呆句）。\n"
            f"參考公式：\n{ctx}"
        )
        user_msg = f"題目：{question}\n學生作答：{user_answer}\n正確答案：{correct_answer}"
        prompt_ids = tok.encode_chat(user_msg, system=sys_prompt)
        lib.spes_reset_kv()
        for pos, tid in enumerate(prompt_ids):
            if pos >= max_seq - 1:
                break
            lib.spes_forward(tid, pos, None)

        gen_ids: list[int] = []
        pos = len(prompt_ids)
        for _ in range(180):
            if pos >= max_seq:
                break
            recent = gen_ids[-64:]
            c_rec = (ctypes.c_int * len(recent))(*recent) if recent else None
            next_tok = lib.spes_sample(c_rec, len(recent), ctypes.c_float(1.05), ctypes.c_float(0.0))
            if next_tok == im_end:
                break
            gen_ids.append(next_tok)
            if pos < max_seq - 1:
                lib.spes_forward(next_tok, pos, None)
            pos += 1
        return tok.decode(gen_ids)
    finally:
        lib.spes_free()


# 解析模型輸出並合併為標準診斷 JSON
def diagnose_question(
    question: str,
    user_answer: str = "",
    correct_answer: str = "",
    formula_db_path: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    db_path = resolve_formula_db_path(formula_db_path)
    formulas = spes_kadus.load_formulas(db_path)
    hits = spes_kadus.retrieve_formulas(question, formulas, k=3)
    result = build_rule_fallback(question, user_answer, correct_answer, hits)

    if not use_llm:
        return result

    runtime = resolve_spes_runtime()
    if runtime is None or not os.path.exists(spes_kadus.TOK_PATH):
        return result

    raw_txt = run_spes_inference(runtime, question, user_answer, correct_answer, hits)
    match = re.search(r"\{[^{}]*\}", raw_txt, re.DOTALL)
    if not match:
        return result

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return result

    if parsed.get("error_type") in VALID_ERROR_TYPES:
        result["error_type"] = parsed["error_type"]
    if isinstance(parsed.get("seam_note"), str) and parsed["seam_note"].strip():
        result["seam_note"] = parsed["seam_note"].strip()
    if isinstance(parsed.get("prevent_tip"), str) and parsed["prevent_tip"].strip():
        result["prevent_tip"] = parsed["prevent_tip"].strip()
    result["spes_model"] = runtime[2]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="SPES 離線錯題層級與接縫診斷 CLI")
    parser.add_argument("--question", required=True, help="錯題題幹")
    parser.add_argument("--user-answer", default="", help="學生作答")
    parser.add_argument("--correct-answer", default="", help="正確答案")
    parser.add_argument("--formula-db", default=None, help="全科公式表.json 路徑")
    parser.add_argument("--no-llm", action="store_true", help="僅使用公式檢索與規則診斷")
    args = parser.parse_args()

    diag = diagnose_question(
        question=args.question,
        user_answer=args.user_answer,
        correct_answer=args.correct_answer,
        formula_db_path=args.formula_db,
        use_llm=not args.no_llm,
    )
    print(json.dumps(diag, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
