#!/usr/bin/env python3
"""
Bilingual-Input (Chinese/English/Code) -> Code-Only Output Corpus Builder.

Every training episode pairs a natural-language or code prompt (# ASK: / # OBS:)
with strictly prose-free, verified executable Python or Shell code (# CODE: / # CMD: / # FIX:)
and real observed output (# OUT: / # RC:).
"""

import argparse
import io
import json
import os
import random
from contextlib import redirect_stdout

from code_tokenizer import CodeOnlyTokenizer
from probe import SandboxedShellTerminal
from train_prep import sanitize_text

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "int": int, "len": len,
    "list": list, "map": map, "max": max, "min": min, "print": print,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}


def run_py_verified(code):
    """Execute pure Python snippet in-process safely and capture stdout or Exception type."""
    buf = io.StringIO()
    ns = {"__builtins__": SAFE_BUILTINS}
    try:
        compiled = compile(code, "<spes_code>", "exec")
        with redirect_stdout(buf):
            exec(compiled, ns, ns)
        out = buf.getvalue().strip()
        return (out if out else "<NONE>"), 0, None
    except Exception as e:
        return "", 1, type(e).__name__


def _zh_variants(verbs, cores, tails):
    return [f"{v}{c}{t}" for v in verbs for c in cores for t in tails]


def build_zh_shell_episodes(sh_term, rng, count=2000):
    """Generate verified Chinese/English natural-language -> Shell # CMD: episodes."""
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "用指令", ""]
    tails = ["", "出來", "一下"]

    for i in range(count):
        kind = i % 7
        n = rng.randint(2, 16)
        is_eval = (i % 19 == 0)

        if kind == 0:
            asks = _zh_variants(verbs, [f"產生 1 到 {n} 並算總行數", f"用 seq 產 {n} 行再統計行數", f"計算 1 至 {n} 一共有幾行"], tails)
            eval_ask = f"幫我產生 1 至 {n} 再統計總行數"
            cmd = f"seq {n} | wc -l"
        elif kind == 1:
            asks = _zh_variants(verbs, [f"把 1 到 {n + 2} 倒序只留前 2 個", f"列出 1..{n + 2} 反序前兩行", f"產生 1 至 {n + 2} 反序取前兩筆"], tails)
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
            asks = _zh_variants(verbs, [f"把文字 spes_{n} 反轉", f"將 spes_{n} 倒轉輸出"], tails)
            eval_ask = f"請把字串 spes_{n} 倒轉印出來"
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
        if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 15:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n# CMD: ",
                "expected_cmd": cmd,
                "expected": clean_out,
                "kind": "zh_shell",
            })
        else:
            ask = rng.choice(asks)
            train_eps.append(f"# ASK: {ask}\n# CMD: {cmd}\n# OUT: {clean_out}\n# RC: 0\n")
    return train_eps, eval_prompts


def build_zh_python_episodes(rng, count=8000):
    """Generate verified Chinese/English -> pure Python (# CODE: / # FIX:) episodes."""
    train_eps = []
    eval_prompts = []
    seen_eval = set()
    verbs = ["幫我", "請", "用 Python ", "寫程式"]
    tails = ["", "印出來", "計算結果"]

    for i in range(count):
        kind = i % 9
        a = rng.randint(2, 25)
        b = rng.randint(1, 15)
        n = rng.randint(3, 12)
        is_eval = (i % 17 == 0)

        if kind == 0:
            asks = _zh_variants(verbs, [f"算 1 到 {n} 的平方和", f"求 1 至 {n} 每個數平方總和", f"計算 1..{n} 的平方相加"], tails)
            eval_ask = f"幫我求出 1 到 {n} 所有平方數相加總和"
            code = f"xs = [i * i for i in range(1, {n + 1})]\nprint(sum(xs))"
            expected = str(sum(x * x for x in range(1, n + 1)))
        elif kind == 1:
            asks = _zh_variants(verbs, [f"算 {a} 乘 {b} 再加 {a}", f"計算 {a} * {b} + {a}"], tails)
            eval_ask = f"請用函式算出 {a} 乘以 {b} 加 {a}"
            code = f"def calc(x, y):\n    return x * y + x\nprint(calc({a}, {b}))"
            expected = str(a * b + a)
        elif kind == 2:
            m = n + 4
            asks = _zh_variants(verbs, [f"把 1 到 {m} 的偶數加起來", f"求 1 至 {m} 所有偶數總和"], tails)
            eval_ask = f"幫我計算 1 到 {m} 全部偶數的總和"
            code = f"s = 0\nfor i in range(1, {m + 1}):\n    if i % 2 == 0:\n        s += i\nprint(s)"
            expected = str(sum(x for x in range(1, m + 1) if x % 2 == 0))
        elif kind == 3:
            nums = [rng.randint(1, 30) for _ in range(4)]
            asks = _zh_variants(verbs, [f"找出 {nums} 裡最大的數", f"從陣列 {nums} 挑出最大值"], tails)
            eval_ask = f"請找出 {nums} 裡面最大的數值"
            code = f"xs = {nums}\nprint(sorted(xs)[-1])"
            expected = str(max(nums))
        elif kind == 4:
            words = [f"k{rng.randint(1, 9)}" for _ in range(4)]
            asks = _zh_variants(verbs, [f"算 {words} 有幾個不重複元素", f"統計 {words} 去重後的數量"], tails)
            eval_ask = f"幫我統計 {words} 去除重複後有幾個"
            code = f"xs = {words}\nprint(len(set(xs)))"
            expected = str(len(set(words)))
        elif kind == 5:
            s = f"spes{a}_{b}"
            asks = _zh_variants(verbs, [f"把字串 {s} 反轉", f"將 {s} 倒序輸出"], tails)
            eval_ask = f"請把字串 {s} 反轉輸出"
            code = f"s = {s!r}\nprint(s[::-1])"
            expected = s[::-1]
        elif kind == 6:
            k = rng.randint(4, 10)
            asks = _zh_variants(verbs, [f"算費氏數列第 {k} 項", f"求 Fibonacci 第 {k} 個數"], tails)
            eval_ask = f"幫我算出費氏數列第 {k} 項的值"
            code = f"x, y = 0, 1\nfor _ in range({k}):\n    x, y = y, x + y\nprint(x)"
            fx, fy = 0, 1
            for _ in range(k):
                fx, fy = fy, fx + fy
            expected = str(fx)
        elif kind == 7:
            asks = _zh_variants(verbs, [f"安全計算 {a} 除以 0 避免除零錯誤", f"修正 {a} // 0 的 ZeroDivisionError"], tails)
            eval_ask = f"請修正 {a} 除以 0 的除零錯誤"
            bad = f"print({a} // 0)"
            _, _, err_name = run_py_verified(bad)
            fix = f"b = 0\nprint({a} // b if b != 0 else 0)"
            out, rc, _ = run_py_verified(fix)
            assert rc == 0 and out == "0"
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 40:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n",
                    "expected": "0",
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n")
            continue
        else:
            asks = _zh_variants(verbs, [f"修正 {a} 與 '{b}' 相加的型別錯誤", f"把 {a} 和文字 '{b}' 轉數字加總"], tails)
            eval_ask = f"幫我把 {a} 和字串 '{b}' 安全相加"
            bad = f"print(sum([{a}, {str(b)!r}]))"
            _, _, err_name = run_py_verified(bad)
            fix = f"xs = [{a}, {str(b)!r}]\nprint(sum(int(v) for v in xs))"
            out, rc, _ = run_py_verified(fix)
            assert rc == 0 and out == str(a + b)
            if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 40:
                seen_eval.add(eval_ask)
                eval_prompts.append({
                    "prompt": f"# ASK: {eval_ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n",
                    "expected": str(a + b),
                    "kind": "zh_py_fix",
                })
            else:
                ask = rng.choice(asks)
                train_eps.append(f"# ASK: {ask}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n")
            continue

        out, rc, _ = run_py_verified(code)
        assert rc == 0 and out == expected
        if is_eval and eval_ask not in seen_eval and len(eval_prompts) < 45:
            seen_eval.add(eval_ask)
            eval_prompts.append({
                "prompt": f"# ASK: {eval_ask}\n# CODE:\n",
                "expected": expected,
                "kind": "zh_py_solve",
            })
        else:
            ask = rng.choice(asks)
            train_eps.append(f"# ASK: {ask}\n# CODE:\n{code}\n# OUT: {out}\n# RC: 0\n")

    return train_eps, eval_prompts


def main():
    parser = argparse.ArgumentParser(description="Build Bilingual-Input / Code-Only-Output Corpus")
    parser.add_argument("--out-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--py-count", type=int, default=8000)
    parser.add_argument("--sh-count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    sh_term = SandboxedShellTerminal()
    tok = CodeOnlyTokenizer()

    sh_eps, sh_eval = build_zh_shell_episodes(sh_term, rng, count=args.sh_count)
    py_eps, py_eval = build_zh_python_episodes(rng, count=args.py_count)

    all_eps = sh_eps + py_eps
    rng.shuffle(all_eps)
    eval_prompts = py_eval + sh_eval

    corpus_path = os.path.join(args.out_dir, "corpus_zh2code.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for ep in all_eps:
            f.write(ep + "<SEP>\n")

    eval_path = os.path.join(args.out_dir, "eval_zh2code.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_prompts, f, indent=2, ensure_ascii=False)

    raw_text = open(corpus_path, "r", encoding="utf-8").read()
    token_ids = tok.encode(raw_text)
    stats = {
        "shell_episodes": len(sh_eps),
        "python_episodes": len(py_eps),
        "total_training_episodes": len(all_eps),
        "eval_prompts": len(eval_prompts),
        "corpus_chars": len(raw_text),
        "corpus_tokens": len(token_ids),
        "vocab_size": tok.vocab_size,
        "corpus_path": corpus_path,
        "eval_path": eval_path,
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
