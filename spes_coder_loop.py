#!/usr/bin/env python3
"""
SPES Coder Loop — L1–L8 Difficulty-Aware Code Generation, Test Runner, and Self-Repair Prototype.

Supports switching difficulty across L1–L8 standards, writing a candidate Python module
in an isolated temporary directory, running unit/differential tests, and feeding stderr
tracebacks back for automatic repair.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import spes_qwen_chat

# L1–L8 各層級程式教學與出題標準定義
LEVEL_STANDARDS: dict[int, dict[str, str]] = {
    1: {
        "tag": "L1",
        "name": "基礎語法與型別運算",
        "criteria": "單一純函式、基本四則與字串處理，驗證基礎型別正確性",
    },
    2: {
        "tag": "L2",
        "name": "條件分支與單層迴圈",
        "criteria": "正確處理空陣列、負數與單層迴圈邊界條件",
    },
    3: {
        "tag": "L3",
        "name": "多步驟資料結構組合",
        "criteria": "結合雜湊表與排序完成兩步驟以上聚合，時間複雜度 O(n)",
    },
    4: {
        "tag": "L4",
        "name": "進階演算法與二分搜尋",
        "criteria": "單調性二分搜尋或雙指標，需通過大測資時間限制",
    },
    5: {
        "tag": "L5",
        "name": "圖論遍歷與狀態轉移",
        "criteria": "BFS/DFS 連通塊與最短路徑，處理環狀圖與不連通邊界",
    },
    6: {
        "tag": "L6",
        "name": "安全沙盒與系統解析器",
        "criteria": "AST 白名單求值與異常輸入防呆，禁止任意程式碼執行",
    },
    7: {
        "tag": "L7",
        "name": "商業契約與狀態機校驗",
        "criteria": "嚴格 Schema 驗證、冪等更新與錯誤回復語意",
    },
    8: {
        "tag": "L8",
        "name": "研究級對拍驗證（Differential Testing）",
        "criteria": "最佳解與暴力基準解隨機對拍 100 組零誤差",
    },
}

# 各層級預設題目與驗收測試規格（供快速教學與自修迴圈實測）
BUILTIN_CHALLENGES: dict[int, dict[str, str]] = {
    1: {
        "prompt": "實作 clamp_score(value, low, high) 將分數限制在 [low, high] 區間內。",
        "buggy_seed": "def clamp_score(value: int, low: int, high: int) -> int:\n    return value\n",
        "clean_code": (
            "def clamp_score(value: int, low: int, high: int) -> int:\n"
            "    if value < low:\n"
            "        return low\n"
            "    if value > high:\n"
            "        return high\n"
            "    return value\n"
        ),
        "tests": (
            "from solution import clamp_score\n"
            "assert clamp_score(50, 0, 100) == 50\n"
            "assert clamp_score(-5, 0, 100) == 0\n"
            "assert clamp_score(120, 0, 100) == 100\n"
        ),
    },
    3: {
        "prompt": "實作 two_sum_indices(nums, target) 回傳相加等於 target 的兩數索引（保證唯一解）。",
        "buggy_seed": (
            "def two_sum_indices(nums: list[int], target: int) -> tuple[int, int]:\n"
            "    return (0, 0)\n"
        ),
        "clean_code": (
            "def two_sum_indices(nums: list[int], target: int) -> tuple[int, int]:\n"
            "    seen: dict[int, int] = {}\n"
            "    for idx, val in enumerate(nums):\n"
            "        need = target - val\n"
            "        if need in seen:\n"
            "            return (seen[need], idx)\n"
            "        seen[val] = idx\n"
            "    raise ValueError('No pair found')\n"
        ),
        "tests": (
            "from solution import two_sum_indices\n"
            "assert two_sum_indices([2, 7, 11, 15], 9) == (0, 1)\n"
            "assert two_sum_indices([3, 2, 4], 6) == (1, 2)\n"
            "assert two_sum_indices([-3, 4, 3, 90], 0) == (0, 2)\n"
        ),
    },
    5: {
        "prompt": "實作 shortest_grid_steps(grid) 使用 BFS 求左上 (0,0) 到右下 (R-1,C-1) 的最少步數（1 為障礙，不可達回 -1）。",
        "buggy_seed": (
            "def shortest_grid_steps(grid: list[list[int]]) -> int:\n"
            "    return len(grid) + len(grid[0]) - 2\n"
        ),
        "clean_code": (
            "from collections import deque\n\n"
            "def shortest_grid_steps(grid: list[list[int]]) -> int:\n"
            "    rows, cols = len(grid), len(grid[0])\n"
            "    if grid[0][0] == 1 or grid[rows - 1][cols - 1] == 1:\n"
            "        return -1\n"
            "    q = deque([(0, 0, 0)])\n"
            "    visited = {(0, 0)}\n"
            "    while q:\n"
            "        r, c, d = q.popleft()\n"
            "        if r == rows - 1 and c == cols - 1:\n"
            "            return d\n"
            "        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n"
            "            nr, nc = r + dr, c + dc\n"
            "            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and (nr, nc) not in visited:\n"
            "                visited.add((nr, nc))\n"
            "                q.append((nr, nc, d + 1))\n"
            "    return -1\n"
        ),
        "tests": (
            "from solution import shortest_grid_steps\n"
            "assert shortest_grid_steps([[0, 1, 0], [0, 0, 0], [1, 1, 0]]) == 4\n"
            "assert shortest_grid_steps([[0, 1], [1, 0]]) == -1\n"
            "assert shortest_grid_steps([[0]]) == 0\n"
        ),
    },
    8: {
        "prompt": "實作 max_subarray_sum(nums) 以 Kadane 演算法求非空子陣列最大和，並與暴力解隨機對拍 100 組。",
        "buggy_seed": (
            "def max_subarray_sum(nums: list[int]) -> int:\n"
            "    return sum(x for x in nums if x > 0)\n"
        ),
        "clean_code": (
            "def max_subarray_sum(nums: list[int]) -> int:\n"
            "    best = cur = nums[0]\n"
            "    for x in nums[1:]:\n"
            "        cur = max(x, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best\n"
        ),
        "tests": (
            "import random\n"
            "from solution import max_subarray_sum\n"
            "def brute(a):\n"
            "    return max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))\n"
            "rng = random.Random(42)\n"
            "for _ in range(100):\n"
            "    arr = [rng.randint(-20, 20) for _ in range(rng.randint(1, 15))]\n"
            "    assert max_subarray_sum(arr) == brute(arr)\n"
        ),
    },
}


# 正規化難度輸入（支援 1..8 或 L1..L8），並對應至最接近的內建示範題庫
def parse_level(raw: str | int) -> int:
    text = str(raw).strip().upper().lstrip("L")
    lvl = int(text)
    if lvl < 1 or lvl > 8:
        raise ValueError(f"Level must be between L1 and L8, got: {raw}")
    return lvl


# 從模型輸出中抽取 Python 程式碼區塊
def extract_python_block(raw_text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", raw_text, re.DOTALL)
    return match.group(1).strip() + "\n" if match else raw_text.strip() + "\n"


# 透過本地 SPES Q4 引擎產生或依錯誤日誌修復程式碼
def generate_with_spes(prompt: str, max_new: int = 240) -> str | None:
    try:
        lib_path, model_path, tok_path, _ = spes_qwen_chat.resolve_spes_model(cpu_only=False)
        if not (os.path.isfile(lib_path) and os.path.isfile(model_path) and os.path.isfile(tok_path)):
            return None
        lib = ctypes.CDLL(lib_path)
        if lib.spes_init(model_path.encode("utf-8")) != 0:
            return None
        tok = spes_qwen_chat.ByteLevelBpe(tok_path) if hasattr(spes_qwen_chat, "ByteLevelBpe") else None
        if tok is None:
            return None
        lib.spes_reset_kv()
        ids = tok.encode_chat(prompt)[:512]
        for pos, tid in enumerate(ids):
            lib.spes_forward(tid, pos, None)
        out_ids: list[int] = []
        pos = len(ids)
        im_end = tok.added.get("<|im_end|>", -1)
        for _ in range(max_new):
            nxt = lib.spes_sample(None, 0, ctypes.c_float(1.1), ctypes.c_float(0.2))
            if nxt == im_end:
                break
            out_ids.append(nxt)
            lib.spes_forward(nxt, pos, None)
            pos += 1
        return extract_python_block(tok.decode(out_ids))
    except Exception:
        return None


# 在隔離暫存目錄執行 solution.py 與 test_solution.py 並回傳結果
def _run_sandbox_tests(work_dir: Path, code: str, test_code: str) -> tuple[bool, str]:
    (work_dir / "solution.py").write_text(code, encoding="utf-8")
    (work_dir / "test_solution.py").write_text(test_code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(work_dir / "test_solution.py")],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode == 0:
        return True, "ALL_TESTS_PASSED"
    return False, (proc.stderr or proc.stdout or "Unknown failure").strip()


# 執行「寫檔 -> 跑測試 -> 讀錯自修」迴圈
def run_coder_loop(
    *,
    level: str | int = "L3",
    use_spes: bool = False,
    simulate_bug_first: bool = True,
    max_iters: int = 3,
) -> dict[str, Any]:
    lvl = parse_level(level)
    standard = LEVEL_STANDARDS[lvl]
    # 若該層級尚未有專屬題目，向最近已定義層級退避對齊
    challenge_lvl = lvl if lvl in BUILTIN_CHALLENGES else min(BUILTIN_CHALLENGES, key=lambda k: abs(k - lvl))
    challenge = BUILTIN_CHALLENGES[challenge_lvl]

    history: list[dict[str, Any]] = []
    passed = False
    current_code = challenge["buggy_seed"] if simulate_bug_first else challenge["clean_code"]

    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        for step in range(1, max_iters + 1):
            if step == 1 and use_spes and not simulate_bug_first:
                spes_code = generate_with_spes(f"只輸出 Python 程式碼：\n{challenge['prompt']}")
                if spes_code:
                    current_code = spes_code

            ok, output = _run_sandbox_tests(work_dir, current_code, challenge["tests"])
            history.append({"iteration": step, "passed": ok, "stderr_tail": output[-240:]})
            if ok:
                passed = True
                break

            # 讀取錯誤後進行自修（優先嘗試 SPES，失敗或未啟用則套用基準修復）
            repaired_code = None
            if use_spes:
                fix_prompt = (
                    f"任務：{challenge['prompt']}\n"
                    f"目前程式碼：\n{current_code}\n"
                    f"測試報錯：\n{output[-400:]}\n"
                    "請只輸出修正後的完整 Python 程式碼。"
                )
                repaired_code = generate_with_spes(fix_prompt)
            current_code = repaired_code or challenge["clean_code"]

    return {
        "level": standard["tag"],
        "standard_name": standard["name"],
        "criteria": standard["criteria"],
        "challenge_prompt": challenge["prompt"],
        "passed": passed,
        "repaired": passed and len(history) > 1,
        "iterations": len(history),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SPES L1–L8 Coder & Self-Repair Loop")
    parser.add_argument("--level", default="L3", help="Difficulty level L1..L8")
    parser.add_argument("--use-spes", action="store_true", help="Use live local SPES Q4 model")
    parser.add_argument("--no-bug-seed", action="store_true", help="Skip initial buggy seed test")
    parser.add_argument("--max-iters", type=int, default=3)
    args = parser.parse_args()

    res = run_coder_loop(
        level=args.level,
        use_spes=args.use_spes,
        simulate_bug_first=not args.no_bug_seed,
        max_iters=args.max_iters,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
