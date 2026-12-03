#!/usr/bin/env python3
"""SPES 開書練記號產題與拆解管線。

讀取 `自己用/features/knowledge/data/exam_scope_questions.jsonl` 與
`exam_scope_worked_solutions.json`，以本機 ARM64 SPES 引擎（預設 qwen15.spq4）
採「小回合雙段拆解（Pass A 記號選項 → Pass B 下方開書知識卡）」產出標準標籤行，
通過驗證後寫入 `exam_open_book_notations.json`。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SPES_ROOT = Path(__file__).resolve().parents[1]
if str(SPES_ROOT) not in sys.path:
    sys.path.insert(0, str(SPES_ROOT))

from commercial_loop.spes_engine import SpesLocalBrain  # noqa: E402

DEFAULT_QUESTIONS_PATH = Path("/Volumes/512/自己用/features/knowledge/data/exam_scope_questions.jsonl")
DEFAULT_SOLUTIONS_PATH = Path("/Volumes/512/自己用/features/knowledge/data/exam_scope_worked_solutions.json")
DEFAULT_OUTPUT_PATH = Path("/Volumes/512/自己用/features/knowledge/data/exam_open_book_notations.json")

PASS_A_TAGS = ("PROMPT", "OK", "OK_WHY", "ERR1", "ERR1_WHY", "ERR2", "ERR2_WHY")
PASS_B_TAGS = ("CARD_TITLE", "CARD_RULE", "CARD_PREMISE", "CARD_STARTER", "SUMMARY")

# Pass A 系統提示詞：只輸出 7 行記號選擇與錯因回饋，確保 1.5B 模型不漏行。
PASS_A_SYSTEM = (
    "你是學測題目拆解器。請根據題目與正確解法，只輸出嚴格 7 行標籤（禁止多餘說明、禁止表情符號或比喻）：\n"
    "PROMPT: 這一步要辨識哪個關鍵算式或條件？\n"
    "OK: 唯一正確的記號或算式\n"
    "OK_WHY: 一句話說明為什麼正確\n"
    "ERR1: 第一個常見錯誤寫法\n"
    "ERR1_WHY: 一句話說明哪裡違反規則\n"
    "ERR2: 第二個常見錯誤寫法\n"
    "ERR2_WHY: 一句話說明哪裡違反規則\n"
    "範例：\n"
    "PROMPT: 向量 $(a,b)$ 與直線 $y=bx-1$ 垂直，哪條等式正確？\n"
    "OK: $(a,b) \\cdot (1,b) = 0 \\Rightarrow a + b^2 = 0$\n"
    "OK_WHY: 直線斜率 $b$ 對應方向向量 $(1,b)$，垂直時內積為零。\n"
    "ERR1: $(a,b) = k(1,b)$\n"
    "ERR1_WHY: 成比例代表兩向量平行，不是垂直。\n"
    "ERR2: $\\frac{b}{a} + b = 0$\n"
    "ERR2_WHY: 垂直直線斜率乘積為 $-1$，不是相加為零。"
)

# Pass B 系統提示詞：只輸出 5 行開書知識卡與總結槽位。
PASS_B_SYSTEM = (
    "你是知識卡整理器。請針對剛才那一步記號，只輸出嚴格 5 行標籤（禁止多餘說明、禁止表情符號或比喻）：\n"
    "CARD_TITLE: 知識卡標題\n"
    "CARD_RULE: 一句話核心規則\n"
    "CARD_PREMISE: 一句話隱藏前提\n"
    "CARD_STARTER: 一句話解題起手式\n"
    "SUMMARY: 一句話總結本題核心結論\n"
    "範例：\n"
    "CARD_TITLE: 兩向量垂直內積判定\n"
    "CARD_RULE: 向量 $(x_1,y_1)$ 與 $(x_2,y_2)$ 垂直時 $x_1 x_2 + y_1 y_2 = 0$。\n"
    "CARD_PREMISE: 斜截式 $y=mx+k$ 的方向向量為 $(1,m)$。\n"
    "CARD_STARTER: 看到兩者垂直立刻寫下方向向量內積等於零。\n"
    "SUMMARY: 由方向向量內積為零消去 $a$，代入配方得最大值 $\\frac{1}{4}$。"
)


class OpenBookSplitBrain(SpesLocalBrain):
    """複用 SpesLocalBrain 原生模型連線，以自訂拆題系統提示詞執行本地推論。"""

    # 函式功能：以指定系統提示詞對單題拆解輸入執行本地自回歸生成。
    # 邏輯原因：沿用已載入的 KV cache 與動態連結庫，避免重複載入權重。
    def generate_with_system(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        self.lib.spes_reset_kv()
        prompt_ids = self.tok.encode_chat(user_prompt, system=system_prompt)
        started = time.perf_counter()
        self._prefill(prompt_ids)
        gen_ids = self._decode(len(prompt_ids))
        elapsed = time.perf_counter() - started
        return self.tok.decode(gen_ids).strip(), elapsed


# 函式功能：解析固定前綴標籤行並驗證是否齊備指定標籤集。
# 邏輯原因：切分少標籤數的小段輸出可大幅提高本地模型遵循格式率。
def parse_required_tags(raw_text: str, required: tuple[str, ...]) -> dict[str, str] | None:
    parsed: dict[str, str] = {}
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if ":" not in line and "：" not in line:
            continue
        sep = ":" if (":" in line and ("：" not in line or line.index(":") < line.index("："))) else "："
        key, val = line.split(sep, 1)
        clean_key = key.strip().upper()
        if clean_key in required and val.strip():
            parsed[clean_key] = val.strip()
    if not all(tag in parsed for tag in required):
        return None
    return parsed


# 函式功能：清理已驗證解法步驟裡的前綴代號（如 - C₁），避免 1.5B 模型模仿錯行。
# 邏輯原因：讓參考解法呈現純淨敘述句與算式。
def clean_worked_steps(worked_steps: list[str]) -> str:
    cleaned: list[str] = []
    for idx, line in enumerate(worked_steps[:5], start=1):
        text = re.sub(r"^-\s*C[₀-₉0-9]+\s*", "", line.strip())
        if text and not text.startswith("\\boxed"):
            cleaned.append(f"{idx}. {text}")
    return "\n".join(cleaned)[:420]


# 函式功能：組合 Pass A（記號選擇）提示詞。
# 邏輯原因：提供標準題幹、答案與乾淨推導步驟作為事實依據。
def build_pass_a_prompt(record: dict[str, Any], worked_steps: list[str], step_title: str) -> str:
    ans = record.get("derivedAnswer") or ",".join(record.get("answer") or [])
    stem = str(record.get("stem") or "").strip()[:480]
    solution_text = clean_worked_steps(worked_steps)
    return (
        f"科目：{record.get('subjectLabel')}（{record.get('year')} 年第 {record.get('number')} 題）\n"
        f"關卡目標：{step_title}\n"
        f"標準答案：{ans}\n"
        f"題目：{stem}\n"
        f"推導依據：\n{solution_text}\n"
        "請輸出這一步的 7 行標籤："
    )


# 函式功能：組合 Pass B（下方開書知識卡與總結槽）提示詞。
# 邏輯原因：將 Pass A 已產出的正確記號與錯誤誘答一起送入，確保知識卡緊扣同一關卡。
def build_pass_b_prompt(record: dict[str, Any], pass_a: dict[str, str]) -> str:
    ans = record.get("derivedAnswer") or ",".join(record.get("answer") or [])
    return (
        f"科目：{record.get('subjectLabel')}（標準答案：{ans}）\n"
        f"問題：{pass_a['PROMPT']}\n"
        f"正確記號：{pass_a['OK']}（{pass_a['OK_WHY']}）\n"
        f"常見錯誤：{pass_a['ERR1']}（{pass_a['ERR1_WHY']}）\n"
        "請輸出這一步對應的 5 行開書知識卡與總結標籤："
    )


# 函式功能：將 Pass A 與 Pass B 的標籤字典組裝為標準步驟物件與總結字串。
# 邏輯原因：確保每步驟同時包含記號選項與開書參照知識卡。
def assemble_step(step_title: str, pass_a: dict[str, str], pass_b: dict[str, str]) -> tuple[dict[str, Any], str]:
    step = {
        "stepTitle": step_title,
        "prompt": pass_a["PROMPT"],
        "options": [
            {"notation": pass_a["OK"], "isCorrect": True, "feedback": pass_a["OK_WHY"]},
            {"notation": pass_a["ERR1"], "isCorrect": False, "feedback": pass_a["ERR1_WHY"]},
            {"notation": pass_a["ERR2"], "isCorrect": False, "feedback": pass_a["ERR2_WHY"]},
        ],
        "openBookCards": [
            {
                "title": pass_b["CARD_TITLE"],
                "rule": pass_b["CARD_RULE"],
                "hiddenPremise": pass_b["CARD_PREMISE"],
                "starter": pass_b["CARD_STARTER"],
            }
        ],
    }
    return step, pass_b["SUMMARY"]


# 函式功能：以重試機制執行單一 Pass（Pass A 或 Pass B）並解析標籤。
# 邏輯原因：將重試與日誌列印抽成單一小函式，保持主流程淺層清晰。
def run_tagged_pass(
    brain: OpenBookSplitBrain,
    system_prompt: str,
    user_prompt: str,
    required: tuple[str, ...],
    label: str,
    debug: bool,
) -> dict[str, str] | None:
    for attempt in range(2):
        raw_text, elapsed = brain.generate_with_system(system_prompt, user_prompt)
        if debug:
            print(f"--- RAW ({label} / try {attempt + 1}) ---\n{raw_text}\n---")
        parsed = parse_required_tags(raw_text, required)
        if parsed is not None:
            print(f"[OK] {label} ({elapsed:.2f}s)")
            return parsed
        print(f"[RETRY {attempt + 1}] {label} ({elapsed:.2f}s)")
    return None


# 函式功能：載入考點題庫 JSONL 並依條件篩選待拆題目清單。
# 邏輯原因：支援依題號列表、科目或上限快速執行批次或試拆。
def load_target_questions(
    questions_path: Path,
    ids: list[str],
    subject: str | None,
    existing_ids: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    wanted = set(ids)
    selected: list[dict[str, Any]] = []
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if wanted and row["id"] not in wanted:
            continue
        if subject and row.get("subject") != subject:
            continue
        if not wanted and row["id"] in existing_ids:
            continue
        selected.append(row)
        if not wanted and len(selected) >= limit:
            break
    return selected


# 函式功能：讀取或初始化開書練記號 JSON 容器檔。
# 邏輯原因：保留既有人工與歷史 SPES 拆解成果，避免覆蓋舊資料。
def load_container(output_path: Path) -> dict[str, Any]:
    if output_path.is_file():
        return json.loads(output_path.read_text(encoding="utf-8"))
    return {"version": 1, "schema": "open_book_notation_v1", "updatedAt": "", "items": {}}


# 函式功能：對單題依序產出兩關「Pass A 記號選項 ＋ Pass B 開書知識卡」。
# 邏輯原因：分關產出使小型量化模型穩定對齊題意與標準答案。
def split_single_question(
    brain: OpenBookSplitBrain,
    record: dict[str, Any],
    worked_steps: list[str],
    debug: bool = False,
) -> dict[str, Any] | None:
    step_titles = ("第一步：辨識關鍵條件並列出正確記號", "第二步：選出正確計算推導與結論記號")
    steps: list[dict[str, Any]] = []
    summary_slot = ""
    for idx, step_title in enumerate(step_titles, start=1):
        pass_a = run_tagged_pass(
            brain,
            PASS_A_SYSTEM,
            build_pass_a_prompt(record, worked_steps, step_title),
            PASS_A_TAGS,
            f"{record['id']} step{idx}-A",
            debug,
        )
        if pass_a is None:
            return None
        pass_b = run_tagged_pass(
            brain,
            PASS_B_SYSTEM,
            build_pass_b_prompt(record, pass_a),
            PASS_B_TAGS,
            f"{record['id']} step{idx}-B",
            debug,
        )
        if pass_b is None:
            return None
        step, summary_slot = assemble_step(step_title, pass_a, pass_b)
        steps.append(step)
    return {
        "questionId": record["id"],
        "source": "spes",
        "model": brain.label,
        "steps": steps,
        "summarySlot": summary_slot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="使用 SPES 本地模型將學測題目拆進開書練記號容器")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS_PATH))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--model", default=None)
    parser.add_argument("--ids", nargs="*", default=[])
    parser.add_argument("--subject", default=None)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output)
    container = load_container(output_path)
    existing_ids = set(container.get("items", {}).keys())
    targets = load_target_questions(Path(args.questions), args.ids, args.subject, existing_ids, args.limit)
    if not targets:
        print("沒有符合條件的待拆題目。")
        return 0

    solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8")) if Path(args.solutions).is_file() else {}
    brain = OpenBookSplitBrain(model_arg=args.model, max_new_tokens=280, temperature=0.2)
    added = 0
    try:
        for row in targets:
            worked_steps = (solutions.get(row["id"]) or {}).get("steps") or []
            drill = split_single_question(brain, row, worked_steps, debug=args.debug)
            if drill is None:
                continue
            container["items"][row["id"]] = drill
            added += 1
    finally:
        brain.close()

    if added > 0 and not args.dry_run:
        container["updatedAt"] = datetime.now(timezone.utc).isoformat()
        output_path.write_text(json.dumps(container, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已寫入 {added} 題到 {output_path}")
    else:
        print(f"完成測試（新增 {added} 題，dry_run={args.dry_run}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
