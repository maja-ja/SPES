#!/usr/bin/env python3
"""
SPES Lightweight Autonomous Multi-Language Explorer & Recorder (Zero PyTorch).

Autonomously explores candidate programs & proofs across target languages
(Python, Lean 4, SPES-32), verifies them against real sandboxes/compilers,
harvests failures into # TRY -> # ERR -> # FIX repair episodes, and saves:
  1. Reusable verified libraries: living_stdlib.py, living_lean.lean, living_spes32.json
  2. Cumulative skill registry: registry.json (fed back into later explorations)
  3. Training-ready datasets for future NL <-> Code dialogue:
     explore_sft.jsonl, explore_dpo.jsonl, episodes.txt
"""

import argparse
import hashlib
import json
import os
import random
import re
import time

from dual_runtime import (
    get_lean_status,
    run_lean_verified,
    run_py_verified,
    run_spes32_verified,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "explorations")


def _python_task_bank(rng, known_skills):
    """Generate parameterized Python exploration tasks + faulty/fixed candidates."""
    a = rng.randint(2, 15)
    b = rng.randint(1, 9)
    n = rng.randint(3, 8)
    lo, hi = rng.randint(1, 4), rng.randint(6, 12)

    tasks = [
        {
            "name": "safe_div",
            "ask": f"寫一個安全整數除法函式 safe_div(a, b)，除以 0 時回傳 0（例如 {a} 除以 {b} 與 0）",
            "pub": f"assert solve({a * b}, {b}) == {a}",
            "edge": "assert solve(9, 0) == 0",
            "candidates": [
                "def solve(a, b):\n    return a // b",
                "def solve(a, b):\n    return 0 if b == 0 else a // b",
            ],
        },
        {
            "name": "max_safe",
            "ask": "寫一個安全取最大值函式 max_safe(xs)，空列表時回傳 0",
            "pub": f"assert solve([-{a}, -{b}, -{a + b}]) == -{min(a, b)}",
            "edge": "assert solve([]) == 0",
            "candidates": [
                "def solve(xs):\n    return sorted(xs)[-1]",
                "def solve(xs):\n    return max(xs) if xs else 0",
            ],
        },
        {
            "name": "sq_sum",
            "ask": f"計算 1 到 n 的平方和函式 sq_sum(n)，需支援 n <= 0 回傳 0（測試 n={n}）",
            "pub": f"assert solve({n}) == {sum(i * i for i in range(1, n + 1))}",
            "edge": "assert solve(0) == 0 and solve(-2) == 0",
            "candidates": [
                "def solve(n):\n    return sum(i * i for i in range(1, n))",
                "def solve(n):\n    return sum(i * i for i in range(1, n + 1)) if n > 0 else 0",
            ],
        },
        {
            "name": "clamp_val",
            "ask": f"將數值 x 限制在區間 [{lo}, {hi}] 內",
            "pub": f"assert solve({lo + 1}, {lo}, {hi}) == {lo + 1}",
            "edge": f"assert solve({lo - 5}, {lo}, {hi}) == {lo} and solve({hi + 7}, {lo}, {hi}) == {hi}",
            "candidates": [
                "def solve(x, lo, hi):\n    return x if x < hi else hi",
                "def solve(x, lo, hi):\n    return max(lo, min(hi, x))",
            ],
        },
        {
            "name": "dedup_count",
            "ask": "統計列表不重複元素數量，支援空列表",
            "pub": "assert solve([1, 2, 2, 3, 1]) == 3",
            "edge": "assert solve([]) == 0",
            "candidates": [
                "def solve(xs):\n    return len(xs)",
                "def solve(xs):\n    return len(set(xs))",
            ],
        },
        {
            "name": "fib_n",
            "ask": f"計算第 n 項費氏數列 fib_n(n)（n=0 回傳 0，測試 n={n}）",
            "pub": (
                f"assert solve({n}) == "
                + str((lambda k: (lambda st: [st.__setitem__(0, (st[0][1], st[0][0] + st[0][1])) for _ in range(k)] and st[0][0])([(0, 1)]))(n))
            ),
            "edge": "assert solve(0) == 0 and solve(1) == 1",
            "candidates": [
                "def solve(n):\n    return n if n < 2 else solve(n - 1)",
                "def solve(n):\n    a, b = 0, 1\n    for _ in range(max(0, n)):\n        a, b = b, a + b\n    return a",
            ],
        },
    ]

    # Compositional task built from previously discovered Python skills
    if "spes_sq_sum" in known_skills and "spes_safe_div" in known_skills:
        val_n = rng.randint(2, 5)
        sq_val = sum(i * i for i in range(1, val_n + 1))
        tasks.append({
            "name": "avg_sq_sum",
            "ask": f"組合平方和與安全除法，計算 1..{val_n} 平方和對 n 的整數平均（n<=0 回 0）",
            "pub": f"assert solve({val_n}) == {sq_val // val_n}",
            "edge": "assert solve(0) == 0",
            "candidates": [
                "def solve(n):\n    return sum(i * i for i in range(1, n + 1)) // n",
                "def solve(n):\n    if n <= 0:\n        return 0\n    return sum(i * i for i in range(1, n + 1)) // n",
            ],
        })
    return tasks


def _lean_task_bank(rng, known_skills):
    """Generate core Lean 4 (zero-Mathlib) theorem & function exploration tasks."""
    k = rng.randint(2, 9)
    m = rng.randint(1, 7)
    tasks = [
        {
            "name": "add_zero_right",
            "ask": "用 Lean 4 證明任何自然數 n 加上 0 等於 n",
            "candidates": [
                "theorem add_zero_right (n : Nat) : n + 0 = n := by\n  rfl",
                "theorem add_zero_right (n : Nat) : n + 0 = n := by\n  simp",
            ],
        },
        {
            "name": "zero_add_left",
            "ask": "用 Lean 4 證明 0 加上任何自然數 n 等於 n",
            "candidates": [
                "theorem zero_add_left (n : Nat) : 0 + n = n := by\n  rfl",
                "theorem zero_add_left (n : Nat) : 0 + n = n := by\n  omega",
            ],
        },
        {
            "name": "double_eq_add",
            "ask": "用 Lean 4 證明 2 * n = n + n",
            "candidates": [
                "theorem double_eq_add (n : Nat) : 2 * n = n + n := by\n  rfl",
                "theorem double_eq_add (n : Nat) : 2 * n = n + n := by\n  omega",
            ],
        },
        {
            "name": "nat_add_comm",
            "ask": "用 Lean 4 證明自然數加法交換律 a + b = b + a",
            "candidates": [
                "theorem nat_add_comm (a b : Nat) : a + b = b + a := by\n  rfl",
                "theorem nat_add_comm (a b : Nat) : a + b = b + a := by\n  omega",
            ],
        },
        {
            "name": "safe_sub_zero",
            "ask": "在 Lean 4 定義安全減法並證明 n - n = 0",
            "candidates": [
                "def safeSub (a b : Nat) : Nat := a - b\ntheorem safe_sub_self (n : Nat) : safeSub n n = 0 := by\n  rfl",
                "def safeSub (a b : Nat) : Nat := a - b\ntheorem safe_sub_self (n : Nat) : safeSub n n = 0 := by\n  simp [safeSub]",
            ],
        },
        {
            "name": "sum_upto_check",
            "ask": f"在 Lean 4 定義遞迴平方和 sqSum 並驗證 sqSum {k % 5 + 2} 的計算結果",
            "candidates": [
                f"def sqSum : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sqSum n + (n + 1) * (n + 1)\n#eval sqSum {k % 5 + 2}",
            ],
        },
        {
            "name": "bool_not_not",
            "ask": "用 Lean 4 證明布林值雙重否定 !(!b) = b",
            "candidates": [
                "theorem bool_not_not (b : Bool) : (!(!b)) = b := by\n  cases b <;> rfl",
            ],
        },
    ]

    if "add_zero_right" in known_skills and "nat_add_comm" in known_skills:
        tasks.append({
            "name": "add_assoc_concrete",
            "ask": f"用 Lean 4 驗證三數相加結合律 ({k} + {m}) + n = {k} + ({m} + n)",
            "candidates": [
                f"theorem add_assoc_concrete (n : Nat) : ({k} + {m}) + n = {k} + ({m} + n) := by\n  omega",
            ],
        })
    return tasks


def _spes32_task_bank(rng):
    """Generate SPES-32 assembly exploration tasks executed via `./vm`."""
    x = rng.randint(10, 40)
    y = rng.randint(1, 9)
    ch = rng.randint(65, 90)
    return [
        {
            "name": "uart_char",
            "ask": f"用 SPES-32 組合語言透過 MMIO UART (0xF000) 輸出字元 '{chr(ch)}' (ASCII {ch})",
            "expected": chr(ch),
            "candidates": [
                f".org 0x1000\nLDI R10, 0xF000\nLDI R1, {ch}\nST [R10], R1\n",
                f".org 0x1000\nLDI R10, 0xF000\nLDI R1, {ch}\nST [R10], R1\nHLT\n",
            ],
        },
        {
            "name": "spes_add_digit",
            "ask": f"用 SPES-32 組合語言計算 {x % 5} + {y % 4} 並轉成 ASCII 數字字元輸出",
            "expected": str((x % 5) + (y % 4)),
            "candidates": [
                f".org 0x1000\nLDI R10, 0xF000\nLDI R1, {x % 5}\nLDI R2, {y % 4}\nADD R1, R1, R2\nADDI R1, R1, 48\nST [R10], R1\nHLT\n",
            ],
        },
        {
            "name": "spes_dual_lock_ok",
            "ask": "用 SPES-32 組合語言示範先寫 MMIO_DUAL_ASSERT (0xF04C=1) 再切入 CH_LOCKED (0xF048=2) 寫入 RAM 並輸出 'K'",
            "expected": "K",
            "candidates": [
                (
                    ".org 0x1000\n"
                    "LDI R10, 0xF000\nLDI R11, 0xF048\nLDI R12, 0xF04C\n"
                    "LDI R1, 1\nST [R12], R1\n"
                    "LDI R1, 2\nST [R11], R1\n"
                    "LDI R2, 0x3000\nLDI R3, 75\nST [R2], R3\n"
                    "LD R4, [R2]\nST [R10], R4\nHLT\n"
                ),
            ],
        },
    ]


def _make_record_texts(lang, task, try_code, err, fix_code, out):
    """Format verified exploration as dual-channel episode + SFT + DPO records."""
    hdr = {"python": "# CODE:\n", "lean": "# LEAN:\n", "spes32": "# SPES32:\n"}[lang]
    if err and fix_code:
        say = f"已驗證並自動修復 {lang} 錯誤 ({err})，結果為 {out}。"
        ep = (
            f"# ASK: {task['ask']}\n"
            f"# TRY:\n{try_code}\n"
            f"# ERR: {err}\n"
            f"# FIX:\n{fix_code}\n"
            f"# OUT: {out}\n# RC: 0\n# SAY: {say}\n"
        )
        assistant = f"# TRY:\n{try_code}\n# ERR: {err}\n# FIX:\n{fix_code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}"
        dpo = {
            "prompt": f"# ASK: {task['ask']}\n{hdr}",
            "chosen": fix_code,
            "rejected": try_code,
            "lang": lang,
        }
    else:
        say = f"已在 {lang} 沙盒驗證通過，結果為 {out}。"
        ep = (
            f"# ASK: {task['ask']}\n"
            f"{hdr}{fix_code}\n"
            f"# OUT: {out}\n# RC: 0\n# SAY: {say}\n"
        )
        assistant = f"{hdr}{fix_code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}"
        dpo = None

    sft = {
        "messages": [
            {"role": "system", "content": f"SPES Dual-Channel Verified Agent ({lang})"},
            {"role": "user", "content": f"# ASK: {task['ask']}"},
            {"role": "assistant", "content": assistant},
        ],
        "lang": lang,
        "skill": task["name"],
    }
    return ep, sft, dpo


def _materialize_python(py_skills, out_dir):
    """Write reusable verified Python functions into living_stdlib.py and re-verify."""
    path = os.path.join(out_dir, "living_stdlib.py")
    lines = ['"""Autonomous Explorer Living Stdlib (verified by SPES Dual-Channel Sandbox)."""', ""]
    asserts = []
    for name in sorted(py_skills):
        info = py_skills[name]
        fn_name = f"spes_{name}"
        code = re.sub(r"\bdef\s+solve\b", f"def {fn_name}", info["code"], count=1)
        lines.append(code)
        lines.append("")
        for a in info.get("asserts", []):
            asserts.append(re.sub(r"\bsolve\s*\(", f"{fn_name}(", a))
    lines.append("# Self-verification assertions (public + adversarial edge):")
    lines.extend(asserts)
    src = "\n".join(lines) + "\n"
    _, rc, err, _ = run_py_verified(src)
    if rc == 0:
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
    return {"ok": rc == 0, "err": err, "path": path, "count": len(py_skills)}


def _materialize_lean(lean_skills, out_dir):
    """Write reusable verified Lean 4 theorems/defs into living_lean.lean and re-verify."""
    path = os.path.join(out_dir, "living_lean.lean")
    if not lean_skills:
        return {"ok": True, "err": None, "path": path, "count": 0}
    lines = ["/- Autonomous Explorer Living Lean 4 Library (zero-Mathlib core) -/", ""]
    for name in sorted(lean_skills):
        lines.append(f"-- skill: {name}")
        lines.append(lean_skills[name]["code"])
        lines.append("")
    src = "\n".join(lines) + "\n"
    out, rc, err, meta = run_lean_verified(src)
    if rc == 0:
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
    return {"ok": rc == 0, "err": err, "path": path, "count": len(lean_skills), "lean_available": meta.get("lean_available", False), "out": out}


def _materialize_spes32(spes_skills, out_dir):
    """Write verified SPES-32 assembly snippets to living_spes32.json."""
    path = os.path.join(out_dir, "living_spes32.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spes_skills, f, ensure_ascii=False, indent=2)
    return {"ok": True, "path": path, "count": len(spes_skills)}


def _load_registry(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {
                    "python": data.get("python", {}),
                    "lean": data.get("lean", {}),
                    "spes32": data.get("spes32", {}),
                    "runs": data.get("runs", 0),
                }
        except Exception:
            pass
    return {"python": {}, "lean": {}, "spes32": {}, "runs": 0}


def run_exploration_cycle(langs=("python", "lean", "spes32"), steps=6, out_dir=DEFAULT_OUT_DIR, seed=None):
    """Run one zero-PyTorch autonomous exploration + verification + recording cycle."""
    os.makedirs(out_dir, exist_ok=True)
    seed_val = int(seed if seed is not None else (int(time.time()) & 0xFFFF))
    rng = random.Random(seed_val)
    lean_status = get_lean_status()

    reg_path = os.path.join(out_dir, "registry.json")
    registry = _load_registry(reg_path)
    py_skills = registry["python"]
    lean_skills = registry["lean"]
    spes_skills = registry["spes32"]

    active_langs = [l for l in langs if l in ("python", "lean", "spes32")]
    if not active_langs:
        active_langs = ["python"]

    episodes, sft_rows, dpo_rows, trace_events = [], [], [], []
    stats = {"attempted": 0, "passed": 0, "repaired": 0, "skipped_lean": 0}

    for step_idx in range(steps):
        lang = active_langs[step_idx % len(active_langs)]

        if lang == "python":
            task = rng.choice(_python_task_bank(rng, {f"spes_{k}" for k in py_skills}))
            asserts = f"{task['pub']}\n{task['edge']}"
            cands = list(task["candidates"])
            first_try = cands[0]
            out1, rc1, err1, _ = run_py_verified(first_try, assert_code=asserts)
            stats["attempted"] += 1
            if rc1 == 0:
                chosen, err_msg, final_out = first_try, None, out1
                passed = True
            else:
                chosen = cands[-1]
                out2, rc2, err2, _ = run_py_verified(chosen, assert_code=asserts)
                passed = (rc2 == 0)
                err_msg = err1 or "Error"
                final_out = out2 if passed else (err2 or "Failed")
                if passed:
                    stats["repaired"] += 1
            if passed:
                stats["passed"] += 1
                py_skills[task["name"]] = {"code": chosen, "asserts": [task["pub"], task["edge"]]}
                ep, sft, dpo = _make_record_texts("python", task, first_try, err_msg, chosen, final_out)
                episodes.append(ep)
                sft_rows.append(sft)
                if dpo:
                    dpo_rows.append(dpo)
            trace_events.append({"step": step_idx + 1, "lang": "python", "skill": task["name"], "passed": passed, "repaired": bool(err_msg and passed), "err": err_msg})

        elif lang == "lean":
            if not lean_status["available"]:
                stats["skipped_lean"] += 1
                trace_events.append({"step": step_idx + 1, "lang": "lean", "skill": "lean_check", "passed": False, "repaired": False, "err": "LeanNotInstalled"})
                continue
            task = rng.choice(_lean_task_bank(rng, set(lean_skills.keys())))
            cands = list(task["candidates"])
            first_try = cands[0]
            out1, rc1, err1, _ = run_lean_verified(first_try)
            stats["attempted"] += 1
            if rc1 == 0:
                chosen, err_msg, final_out = first_try, None, out1
                passed = True
            elif len(cands) > 1:
                chosen = cands[-1]
                out2, rc2, err2, _ = run_lean_verified(chosen)
                passed = (rc2 == 0)
                err_msg = err1 or "LeanError"
                final_out = out2 if passed else (err2 or "LeanError")
                if passed:
                    stats["repaired"] += 1
            else:
                chosen, err_msg, final_out, passed = first_try, err1, out1, False
            if passed:
                stats["passed"] += 1
                lean_skills[task["name"]] = {"code": chosen, "out": final_out}
                ep, sft, dpo = _make_record_texts("lean", task, first_try, err_msg, chosen, final_out)
                episodes.append(ep)
                sft_rows.append(sft)
                if dpo:
                    dpo_rows.append(dpo)
            trace_events.append({"step": step_idx + 1, "lang": "lean", "skill": task["name"], "passed": passed, "repaired": bool(err_msg and passed), "err": err_msg})

        elif lang == "spes32":
            task = rng.choice(_spes32_task_bank(rng))
            cands = list(task["candidates"])
            first_try = cands[0]
            out1, rc1, err1, _ = run_spes32_verified(first_try)
            stats["attempted"] += 1
            ok1 = (rc1 == 0 and out1 == task["expected"])
            if ok1:
                chosen, err_msg, final_out, passed = first_try, None, out1, True
            elif len(cands) > 1:
                chosen = cands[-1]
                out2, rc2, err2, _ = run_spes32_verified(chosen)
                passed = (rc2 == 0 and out2 == task["expected"])
                err_msg = err1 or f"UnexpectedOutput({out1!r})"
                final_out = out2 if passed else (err2 or out2)
                if passed:
                    stats["repaired"] += 1
            else:
                chosen, err_msg, final_out, passed = first_try, err1 or f"UnexpectedOutput({out1!r})", out1, False
            if passed:
                stats["passed"] += 1
                spes_skills[task["name"]] = {"code": chosen, "expected": task["expected"]}
                ep, sft, dpo = _make_record_texts("spes32", task, first_try, err_msg, chosen, final_out)
                episodes.append(ep)
                sft_rows.append(sft)
                if dpo:
                    dpo_rows.append(dpo)
            trace_events.append({"step": step_idx + 1, "lang": "spes32", "skill": task["name"], "passed": passed, "repaired": bool(err_msg and passed), "err": err_msg})

    # Append deduplicated training records so long-running exploration accumulates cleanly
    ep_path = os.path.join(out_dir, "episodes.txt")
    sft_path = os.path.join(out_dir, "explore_sft.jsonl")
    dpo_path = os.path.join(out_dir, "explore_dpo.jsonl")

    if episodes:
        existing_eps = set()
        if os.path.exists(ep_path):
            with open(ep_path, "r", encoding="utf-8") as f:
                existing_eps = {c.strip() for c in f.read().split("<SEP>") if c.strip()}
        new_eps = [e.strip() for e in episodes if e.strip() not in existing_eps]
        if new_eps:
            prefix = "<SEP>\n" if os.path.exists(ep_path) and os.path.getsize(ep_path) > 0 else ""
            with open(ep_path, "a", encoding="utf-8") as f:
                f.write(prefix + "\n<SEP>\n".join(new_eps) + "\n")

    def _append_unique_jsonl(path, rows):
        if not rows:
            return 0
        seen = set()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        seen.add(hashlib.sha1(ln.strip().encode("utf-8")).hexdigest())
        added = 0
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                line = json.dumps(r, ensure_ascii=False, sort_keys=True)
                h = hashlib.sha1(line.encode("utf-8")).hexdigest()
                if h not in seen:
                    seen.add(h)
                    f.write(line + "\n")
                    added += 1
        return added

    sft_added = _append_unique_jsonl(sft_path, sft_rows)
    dpo_added = _append_unique_jsonl(dpo_path, dpo_rows)

    registry["runs"] = registry.get("runs", 0) + 1
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    py_mat = _materialize_python(py_skills, out_dir)
    lean_mat = _materialize_lean(lean_skills, out_dir)
    spes_mat = _materialize_spes32(spes_skills, out_dir)

    return {
        "seed": seed_val,
        "out_dir": out_dir,
        "lean_status": lean_status,
        "stats": stats,
        "sft_added": sft_added,
        "dpo_added": dpo_added,
        "total_skills": {
            "python": len(py_skills),
            "lean": len(lean_skills),
            "spes32": len(spes_skills),
        },
        "artifacts": {
            "living_stdlib": py_mat,
            "living_lean": lean_mat,
            "living_spes32": spes_mat,
            "sft_jsonl": sft_path,
            "dpo_jsonl": dpo_path,
            "episodes_txt": ep_path,
        },
        "trace": trace_events,
    }


def main():
    parser = argparse.ArgumentParser(description="SPES Zero-PyTorch Multi-Language Explorer & Recorder")
    parser.add_argument("--lang", default="all", choices=["all", "python", "lean", "spes32"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    langs = ("python", "lean", "spes32") if args.lang == "all" else (args.lang,)
    res = run_exploration_cycle(langs=langs, steps=args.steps, out_dir=args.out_dir, seed=args.seed)
    print(f"SPES Explorer (Zero PyTorch) | seed={res['seed']} | lean_available={res['lean_status']['available']}")
    print(f"  stats={res['stats']} | sft_added={res['sft_added']} | dpo_added={res['dpo_added']}")
    print(f"  skills={res['total_skills']}")
    for ev in res["trace"]:
        print(f"  [{ev['step']:02d}] {ev['lang']:6s} {ev['skill']:18s} pass={ev['passed']} repaired={ev['repaired']} err={ev['err']}")


if __name__ == "__main__":
    main()
