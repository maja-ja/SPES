#!/usr/bin/env python3
"""
Unified Dual-Channel + Chain-of-Code + Arena Corpus Builder.

Builds training & held-out evaluation sets covering:
  1. zh_py_solve    : Clear Python + Test-First # ASSERT:\n Chain-of-Code
  2. zh_shell       : Clear Shell pipeline (# CMD:)
  3. zh_clarify     : Ambiguous query -> # Q_HUMAN: suspension AND # ANS: resumption
  4. zh_env_probe   : Environment-dependent query -> # Q_ENV: read-only probe -> # ENV: -> # CODE:
  5. zh_py_fix      : Error recovery (# TRY: -> # ERR: -> # FIX:)
  6. code_arena_seed: Pure-code # Q_SELF: adversarial edge-case specs & # CODE: solvers
"""

import argparse
import json
import os
import random
import re

from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import run_py_verified, run_readonly_env_probe
from probe import SandboxedShellTerminal
from train_prep import sanitize_text


def _zh_variants(verbs, cores, tails):
    return [f"{v}{c}{t}" for v in verbs for c in cores for t in tails]


def build_clarify_and_resume_episodes(rng, count=2400):
    """Build BOTH single-turn # Q_HUMAN: pauses AND multi-turn # ANS: -> # CODE: resumes."""
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "用程式", ""]
    tails = ["", "一下", "結果"]

    # (cores, question, eval_ask, ans_sample, make_code_and_expected)
    cases = [
        (
            ["算平方和", "求 1 到 N 的平方總和", "計算平方相加"],
            "請問你要算到幾 (n)？",
            "幫我算出平方和",
            lambda r: str(r.randint(3, 10)),
            lambda a: (
                f"xs = [i * i for i in range(1, {int(a) + 1})]\nprint(sum(xs))",
                str(sum(i * i for i in range(1, int(a) + 1))),
            ),
        ),
        (
            ["算費氏數列", "求費波那契第幾項", "計算 Fibonacci 項"],
            "請問要計算費氏數列第幾項 (k)？",
            "幫我算費氏數列那一項",
            lambda r: str(r.randint(4, 10)),
            lambda a: (
                f"x, y = 0, 1\nfor _ in range({int(a)}):\n    x, y = y, x + y\nprint(x)",
                (lambda k: (lambda f: [f.__setitem__(0, (f[0][1], f[0][0] + f[0][1])) for _ in range(k)] and str(f[0][0]))([(0, 1)]))(int(a)),
            ),
        ),
        (
            ["把偶數加起來", "求所有偶數總和", "計算正偶數和"],
            "請問偶數加總的上限 N 是多少？",
            "幫我把偶數都加總",
            lambda r: str(r.randint(4, 14)),
            lambda a: (
                f"s = 0\nfor i in range(1, {int(a) + 1}):\n    if i % 2 == 0:\n        s += i\nprint(s)",
                str(sum(i for i in range(1, int(a) + 1) if i % 2 == 0)),
            ),
        ),
        (
            ["把字串反轉", "將文字倒序輸出", "反轉字串內容"],
            "請問要反轉的字串內容是什麼？",
            "幫我把字串反過來",
            lambda r: f"spes{r.randint(1, 9)}_{r.randint(1, 9)}",
            lambda a: (f"s = {a!r}\nprint(s[::-1])", a[::-1]),
        ),
        (
            ["找出最大的數", "從陣列挑出最大值", "排序並找最大"],
            "請問要比較的數字陣列是什麼？",
            "幫我挑出最大的數字",
            lambda r: str([r.randint(1, 25) for _ in range(4)]),
            lambda a: (f"xs = {a}\nprint(sorted(xs)[-1])", str(max(json.loads(a)))),
        ),
        (
            ["算不重複元素有幾個", "統計去重後的數量", "計算列表去重長度"],
            "請問要統計的列表內容是什麼？",
            "幫我算去重後剩下幾個",
            lambda r: str([f"k{r.randint(1, 5)}" for _ in range(4)]),
            lambda a: (f"xs = {a}\nprint(len(set(xs)))", str(len(set(eval(a, {"__builtins__": {}}))))),
        ),
    ]

    for i in range(count):
        cores, q_text, eval_ask, ans_gen, solver_fn = cases[i % len(cases)]
        ans_val = ans_gen(rng)
        code, expected = solver_fn(ans_val)
        out, rc, _, _ = run_py_verified(code)
        assert rc == 0 and out == expected, (code, out, expected)

        if i < len(cases) * 2 and eval_ask not in seen_eval:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n",
                "expected_channel": "# Q_HUMAN: ",
                "expected": expected,
                "resume_answer": ans_val,
                "kind": "zh_clarify_resume",
            })
        else:
            asks = _zh_variants(verbs, cores, tails)
            ask = rng.choice(asks)
            if i % 2 == 0:
                train_eps.append(f"# ASK: {ask}\n# Q_HUMAN: {q_text}\n")
            else:
                say = f"計算完成，結果為 {out}。"
                train_eps.append(
                    f"# ASK: {ask}\n# Q_HUMAN: {q_text}\n# ANS: {ans_val}\n"
                    f"# CODE:\n{code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n"
                )
    return train_eps, eval_prompts


def build_env_probe_episodes(sh_term, rng, count=1000):
    """Build # ASK -> # Q_ENV: (read-only probe) -> # ENV: -> # CODE: -> # SAY: episodes."""
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "先探測", ""]
    tails = ["", "出來", "結果"]

    obs_wc, rc1, _ = run_readonly_env_probe("wc -l probe_sample.txt", sh_term=sh_term)
    assert rc1 == 0
    lines_n = int(re.search(r"\d+", obs_wc).group())

    obs_uniq, rc2, _ = run_readonly_env_probe("sort probe_sample.txt | uniq -c | wc -l", sh_term=sh_term)
    assert rc2 == 0
    uniq_n = int(re.search(r"\d+", obs_uniq).group())

    for i in range(count):
        k = rng.randint(2, 9)
        is_eval = (i % 31 == 0)
        if i % 2 == 0:
            asks = _zh_variants(verbs, [f"查看 probe_sample.txt 行數再乘以 {k}", f"檢查 probe_sample.txt 有幾行並乘 {k}"], tails)
            eval_ask = f"幫我確認 probe_sample.txt 行數後乘以 {k}"
            probe = "wc -l probe_sample.txt"
            env_val = str(lines_n)
            code = f"n = {env_val}\nprint(n * {k})"
            expected = str(lines_n * k)
        else:
            asks = _zh_variants(verbs, [f"查看 probe_sample.txt 不重複行數再加上 {k}", f"確認 probe_sample.txt 去重行數再加 {k}"], tails)
            eval_ask = f"請先確認 probe_sample.txt 不重複有幾行再加 {k}"
            probe = "sort probe_sample.txt | uniq -c | wc -l"
            env_val = str(uniq_n)
            code = f"n = {env_val}\nprint(n + {k})"
            expected = str(uniq_n + k)

        out, rc, _, _ = run_py_verified(code)
        assert rc == 0 and out == expected
        say = f"環境探測為 {env_val}，計算結果為 {out}。"
        if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 8:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n",
                "expected_channel": "# Q_ENV: ",
                "expected": expected,
                "kind": "zh_env_probe",
            })
        else:
            ask = rng.choice(asks)
            train_eps.append(
                f"# ASK: {ask}\n# Q_ENV: {probe}\n# ENV: {env_val}\n"
                f"# CODE:\n{code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n"
            )
    return train_eps, eval_prompts


def build_zh_shell_episodes(sh_term, rng, count=1500):
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "用指令", ""]
    tails = ["", "出來", "一下"]

    for i in range(count):
        kind = i % 7
        n = rng.randint(2, 16)
        is_eval = (i % 23 == 0)

        if kind == 0:
            asks = _zh_variants(verbs, [f"產生 1 到 {n} 並算總行數", f"計算 1 至 {n} 一共有幾行"], tails)
            eval_ask = f"幫我產生 1 至 {n} 再統計總行數"
            cmd = f"seq {n} | wc -l"
        elif kind == 1:
            asks = _zh_variants(verbs, [f"把 1 到 {n + 2} 倒序只留前 2 個", f"列出 1..{n + 2} 反序前兩行"], tails)
            eval_ask = f"請把 1 到 {n + 2} 反序排列只留前 2 筆"
            cmd = f"seq {n + 2} | sort -r | head -n 2"
        elif kind == 2:
            asks = _zh_variants(verbs, [f"把 1 到 {n} 加上行號", f"輸出 1 至 {n} 並編號每行"], tails)
            eval_ask = f"請幫我把 1 到 {n} 加上行號輸出"
            cmd = f"seq {n} | nl"
        elif kind == 3:
            asks = _zh_variants(verbs, [f"把文字 spes_{n} 轉成大寫", f"將字串 spes_{n} 改成全大寫"], tails)
            eval_ask = f"幫我將 spes_{n} 轉成全大寫"
            cmd = f"echo spes_{n} | tr a-z A-Z"
        elif kind == 4:
            asks = _zh_variants(verbs, [f"用 rev 指令把文字 spes_{n} 反轉", f"以指令管道將 spes_{n} 倒轉"], tails)
            eval_ask = f"請用指令把字串 spes_{n} 倒轉印出來"
            cmd = f"echo spes_{n} | rev"
        elif kind == 5:
            asks = _zh_variants(verbs, ["統計 probe_sample.txt 每行出現幾次", "排序 probe_sample.txt 並計數重複行"], tails)
            eval_ask = "請統計 probe_sample.txt 裡每行出現次數"
            cmd = "sort probe_sample.txt | uniq -c"
        else:
            asks = _zh_variants(verbs, ["顯示目前系統日期", "查看現在系統日期時間"], tails)
            eval_ask = "幫我顯示現在的系統日期"
            cmd = "date"

        res = sh_term.execute(cmd)
        if res["exit_code"] != 0 or not res["output"]:
            continue
        clean_out, _ = sanitize_text(res["output"].splitlines()[0][:80])
        say = f"Shell 執行成功，結果：{clean_out}。"
        if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 10:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n",
                "expected_channel": "# CMD: ",
                "expected_cmd": cmd,
                "expected": clean_out,
                "kind": "zh_shell",
            })
        else:
            ask = rng.choice(asks)
            train_eps.append(f"# ASK: {ask}\n# CMD: {cmd}\n# OUT: {clean_out}\n# RC: 0\n# SAY: {say}\n")
    return train_eps, eval_prompts


def build_zh_python_and_fix_episodes(rng, count=5600):
    """Build Python solve (including # ASSERT: Test-First) and multi-error # TRY -> # ERR -> # FIX episodes."""
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "用 Python ", "寫程式"]
    tails = ["", "印出來", "計算結果"]

    for i in range(count):
        kind = i % 12
        a = rng.randint(2, 25)
        b = rng.randint(1, 15)
        n = rng.randint(3, 12)
        is_eval = (i % 23 == 0)

        # Test-First (# ASSERT:\n ... # CODE:\n ...) vs Direct (# CODE:\n)
        use_assert = (kind in (0, 1, 2) and i % 3 == 0)

        if kind == 0:
            asks = _zh_variants(verbs, [f"算 1 到 {n} 的平方和", f"求 1 至 {n} 每個數平方總和", f"計算 1..{n} 的平方相加"], tails)
            eval_ask = f"幫我求出 1 到 {n} 所有平方數相加總和"
            expected = str(sum(x * x for x in range(1, n + 1)))
            if use_assert:
                assert_blk = "# ASSERT:\nassert sum(i * i for i in range(1, 4)) == 14\n"
            else:
                assert_blk = ""
            code = f"xs = [i * i for i in range(1, {n + 1})]\nprint(sum(xs))"
        elif kind == 1:
            asks = _zh_variants(verbs, [f"算 {a} 乘 {b} 再加 {a}", f"計算 {a} * {b} + {a}"], tails)
            eval_ask = f"請用函式算出 {a} 乘以 {b} 加 {a}"
            assert_blk = "# ASSERT:\nassert (lambda x, y: x * y + x)(2, 3) == 8\n" if use_assert else ""
            code = f"def calc(x, y):\n    return x * y + x\nprint(calc({a}, {b}))"
            expected = str(a * b + a)
        elif kind == 2:
            m = n + 4
            asks = _zh_variants(verbs, [f"把 1 到 {m} 的偶數加起來", f"求 1 至 {m} 所有偶數總和"], tails)
            eval_ask = f"幫我計算 1 到 {m} 全部偶數的總和"
            assert_blk = "# ASSERT:\nassert sum(i for i in range(1, 5) if i % 2 == 0) == 6\n" if use_assert else ""
            code = f"s = 0\nfor i in range(1, {m + 1}):\n    if i % 2 == 0:\n        s += i\nprint(s)"
            expected = str(sum(x for x in range(1, m + 1) if x % 2 == 0))
        elif kind == 3:
            nums = [rng.randint(1, 30) for _ in range(4)]
            asks = _zh_variants(verbs, [f"找出 {nums} 裡最大的數", f"從陣列 {nums} 挑出最大值"], tails)
            eval_ask = f"請找出 {nums} 裡面最大的數值"
            assert_blk = ""
            code = f"xs = {nums}\nprint(sorted(xs)[-1])"
            expected = str(max(nums))
        elif kind == 4:
            words = [f"k{rng.randint(1, 9)}" for _ in range(4)]
            asks = _zh_variants(verbs, [f"算 {words} 有幾個不重複元素", f"統計 {words} 去重後的數量"], tails)
            eval_ask = f"幫我統計 {words} 去除重複後有幾個"
            assert_blk = ""
            code = f"xs = {words}\nprint(len(set(xs)))"
            expected = str(len(set(words)))
        elif kind == 5:
            s = f"spes{a}_{b}"
            asks = _zh_variants(verbs, [f"把字串 {s} 反轉", f"將 {s} 倒序輸出"], tails)
            eval_ask = f"請把字串 {s} 反轉輸出"
            assert_blk = ""
            code = f"s = {s!r}\nprint(s[::-1])"
            expected = s[::-1]
        elif kind == 6:
            k = rng.randint(4, 10)
            asks = _zh_variants(verbs, [f"算費氏數列第 {k} 項", f"求 Fibonacci 第 {k} 個數"], tails)
            eval_ask = f"幫我算出費氏數列第 {k} 項的值"
            assert_blk = ""
            code = f"x, y = 0, 1\nfor _ in range({k}):\n    x, y = y, x + y\nprint(x)"
            fx, fy = 0, 1
            for _ in range(k):
                fx, fy = fy, fx + fy
            expected = str(fx)
        elif kind == 7:
            asks = _zh_variants(verbs, [f"先寫斷言再計算 1 到 {n} 總和", f"用測試優先計算 1 至 {n} 總和"], tails)
            eval_ask = f"幫我先寫斷言再算 1 到 {n} 的總和"
            assert_blk = "# ASSERT:\nassert sum(range(1, 4)) == 6\n"
            code = f"xs = list(range(1, {n + 1}))\nprint(sum(xs))"
            expected = str(sum(range(1, n + 1)))
        elif kind == 8:
            asks = _zh_variants(verbs, [f"安全計算 {a} 除以 0 避免除零錯誤", f"修正 {a} // 0 的 ZeroDivisionError"], tails)
            eval_ask = f"請修正 {a} 除以 0 的除零錯誤"
            bad = f"print({a} // 0)"
            _, _, err_name, _ = run_py_verified(bad)
            fix = f"b = 0\nprint({a} // b if b != 0 else 0)"
            out, rc, _, _ = run_py_verified(fix)
            assert rc == 0 and out == "0"
            say = f"已避開除零錯誤，安全結果為 {out}。"
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 28:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n",
                    "expected_channel": "# FIX:\n",
                    "expected": "0",
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")
            continue
        elif kind == 9:
            asks = _zh_variants(verbs, [f"修正 {a} 與 '{b}' 相加的型別錯誤", f"把 {a} 和文字 '{b}' 轉數字加總"], tails)
            eval_ask = f"幫我把 {a} 和字串 '{b}' 安全相加"
            bad = f"print(sum([{a}, {str(b)!r}]))"
            _, _, err_name, _ = run_py_verified(bad)
            fix = f"xs = [{a}, {str(b)!r}]\nprint(sum(int(v) for v in xs))"
            out, rc, _, _ = run_py_verified(fix)
            assert rc == 0 and out == str(a + b)
            say = f"已修正型別並加總，結果為 {out}。"
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 28:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n",
                    "expected_channel": "# FIX:\n",
                    "expected": str(a + b),
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")
            continue
        elif kind == 10:
            asks = _zh_variants(verbs, [f"修正存取 [{a}, {b}] 索引越界錯誤", f"安全取得列表 [{a}, {b}] 最後一項避免 IndexError"], tails)
            eval_ask = f"請修正 [{a}, {b}] 索引越界的錯誤"
            bad = f"xs = [{a}, {b}]\nprint(xs[5])"
            _, _, err_name, _ = run_py_verified(bad)
            fix = f"xs = [{a}, {b}]\nprint(xs[-1] if xs else 0)"
            out, rc, _, _ = run_py_verified(fix)
            assert rc == 0 and out == str(b)
            say = f"已修正索引越界問題，安全結果為 {out}。"
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 28:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n",
                    "expected_channel": "# FIX:\n",
                    "expected": str(b),
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")
            continue
        else:
            asks = _zh_variants(verbs, [f"修正 1 到 {n} 加總的語法缺括號錯誤", f"補齊 sum(range(1, {n + 1})) 的 SyntaxError"], tails)
            eval_ask = f"幫我修正 1 到 {n} 總和缺少括號的語法錯誤"
            bad = f"print(sum(range(1, {n + 1}))"
            fix = f"xs = list(range(1, {n + 1}))\nprint(sum(xs))"
            out, rc, _, _ = run_py_verified(fix)
            expected = str(sum(range(1, n + 1)))
            assert rc == 0 and out == expected
            say = f"已修正語法並計算完成，結果為 {out}。"
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 28:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: SyntaxError\n# FIX:\n",
                    "expected_channel": "# FIX:\n",
                    "expected": expected,
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                if i % 4 == 0:
                    train_eps.append(f"# ASK: {ask}\n# CODE:\n{bad}\n# OUT: \n# RC: 1\n# SAY: 執行發生錯誤，已進入修復流程。\n")
                else:
                    train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: SyntaxError\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")
            continue

        out, rc, _, _ = run_py_verified(assert_blk + code)
        assert rc == 0 and out == expected
        say = f"計算完成，結果為 {out}。"
        if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 28:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n",
                "expected_channel": "# ASSERT:\n" if kind == 7 else "# CODE:\n",
                "expected": expected,
                "kind": "zh_py_solve",
            })
        else:
            ask = rng.choice(asks)
            if assert_blk:
                train_eps.append(f"# ASK: {ask}\n{assert_blk}# CODE:\n{code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")
            else:
                train_eps.append(f"# ASK: {ask}\n# CODE:\n{code}\n# OUT: {out}\n# RC: 0\n# SAY: {say}\n")

    return train_eps, eval_prompts


def build_arena_seed_episodes(rng, count=1400):
    """Build pure-code # Q_SELF: Questioner challenges & # CODE: Solver edge-case solutions."""
    train_eps = []
    eval_arena = []
    seen = set()

    # Pure-code specs that expose edge cases (0, negative, empty list, string int, reverse)
    for i in range(count):
        kind = i % 5
        a = rng.randint(2, 20)
        b = rng.randint(1, 9)
        if kind == 0:
            task = "safe_div(a, b)"
            pub = f"assert solve({a * b}, {b}) == {a}"
            edge = f"assert solve({a}, 0) == 0"
            sol = "def solve(a, b):\n    return a // b if b != 0 else 0"
            buggy = "def solve(a, b):\n    return a // b"
            err = "ZeroDivisionError"
        elif kind == 1:
            xs = [rng.randint(-8, 12) for _ in range(3)]
            task = "max_safe(xs)"
            pub = f"assert solve({xs}) == {max(xs)}"
            edge = "assert solve([]) == 0"
            sol = "def solve(xs):\n    return sorted(xs)[-1] if xs else 0"
            buggy = "def solve(xs):\n    return sorted(xs)[-1]"
            err = "IndexError"
        elif kind == 2:
            n = rng.randint(2, 6)
            exp = sum(x * x for x in range(1, n + 1))
            task = "sq_sum(n)"
            pub = f"assert solve({n}) == {exp}"
            edge = "assert solve(0) == 0"
            sol = "def solve(n):\n    return sum(i * i for i in range(1, n + 1)) if n > 0 else 0"
            buggy = "def solve(n):\n    return sum(i * i for i in range(1, n + 1))"
            err = None
        elif kind == 3:
            s = f"k{a}"
            task = "rev_str(s)"
            pub = f"assert solve({s!r}) == {s[::-1]!r}"
            edge = "assert solve('') == ''"
            sol = "def solve(s):\n    return s[::-1] if s else ''"
            buggy = "def solve(s):\n    return s[0]"
            err = "IndexError"
        else:
            task = "add_ints(xs)"
            pub = f"assert solve([{a}, {b}]) == {a + b}"
            edge = f"assert solve([{a}, {str(b)!r}]) == {a + b}"
            sol = "def solve(xs):\n    return sum(int(v) for v in xs)"
            buggy = "def solve(xs):\n    return sum(xs)"
            err = "TypeError"

        # Verify ground truth passes both pub & edge assertions!
        _, rc, _, _ = run_py_verified(sol, assert_code=f"{pub}\n{edge}")
        assert rc == 0

        if i < 15 and task not in seen:
            seen.add(task)
            eval_arena.append({"task": task, "pub": pub, "edge": edge})
        elif i % 2 == 0:
            # Questioner training episode: pure code challenge emission (50% of arena seeds)
            train_eps.append(f"# Q_SELF:\n# TASK: {task}\n# PUB: {pub}\n# EDGE: {edge}\n# REF:\n{sol}\n")
        elif i % 4 == 1:
            # Solver training episode: solve from task + pub
            train_eps.append(f"# Q_SELF:\n# TASK: {task}\n# PUB: {pub}\n# CODE:\n{sol}\n")
        else:
            # Solver repair training episode against failing edge case
            err_name = err or "AssertionError"
            train_eps.append(
                f"# Q_SELF:\n# TASK: {task}\n# PUB: {pub}\n# EDGE: {edge}\n"
                f"# TRY:\n{buggy}\n# ERR: {err_name}\n# FIX:\n{sol}\n"
            )
    return train_eps, eval_arena


def main():
    parser = argparse.ArgumentParser(description="Build Unified Dual-Channel + Chain-of-Code + Arena Corpus")
    parser.add_argument("--out-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    sh_term = SandboxedShellTerminal()
    tok = CodeOnlyTokenizer()

    sh_eps, sh_eval = build_zh_shell_episodes(sh_term, rng, count=1400)
    py_eps, py_eval = build_zh_python_and_fix_episodes(rng, count=4800)
    cl_eps, cl_eval = build_clarify_and_resume_episodes(rng, count=2800)
    env_eps, env_eval = build_env_probe_episodes(sh_term, rng, count=1000)
    ar_eps, ar_eval = build_arena_seed_episodes(rng, count=2000)

    all_eps = sh_eps + py_eps + cl_eps + env_eps + ar_eps
    rng.shuffle(all_eps)
    eval_items = py_eval + sh_eval + cl_eval + env_eval
    rng.shuffle(eval_items)

    corpus_path = os.path.join(args.out_dir, "corpus_dual.txt")
    eval_path = os.path.join(args.out_dir, "eval_dual.json")
    arena_eval_path = os.path.join(args.out_dir, "eval_arena.json")
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write("<SEP>\n".join(all_eps))
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_items, f, ensure_ascii=False, indent=2)
    with open(arena_eval_path, "w", encoding="utf-8") as f:
        json.dump(ar_eval, f, ensure_ascii=False, indent=2)

    tok_lens = [len(tok.encode(ep, add_bos=True, add_eos=True)) for ep in all_eps]
    summary = {
        "shell_episodes": len(sh_eps),
        "python_and_fix_episodes": len(py_eps),
        "clarify_and_resume_episodes": len(cl_eps),
        "env_probe_episodes": len(env_eps),
        "arena_seed_episodes": len(ar_eps),
        "total_training_episodes": len(all_eps),
        "eval_prompts": len(eval_items),
        "arena_eval_tasks": len(ar_eval),
        "max_ep_tokens": max(tok_lens),
        "avg_ep_tokens": round(sum(tok_lens) / len(tok_lens), 1),
        "vocab_size": tok.vocab_size,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
