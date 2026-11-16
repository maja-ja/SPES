#!/usr/bin/env python3
"""
Pure Code-Only Corpus Builder for From-Scratch SPES Code-LM.

Produces 100% prose-free code episodes grounded by actual execution:
  1. Harvested verified Shell / pipeline executions from Swarm SFT logs
  2. Verified Python micro-programs (loops, functions, list/str/dict ops)
  3. Verified Code-Only Error-Recovery dialogues (# TRY -> # ERR -> # FIX -> # OUT)
  4. Held-out benchmark prompts with exact programmatic verification criteria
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


def harvest_shell_episodes(sft_paths, sh_term, max_episodes=1500, seed=42):
    """Extract unique verified Shell commands/pipelines from Swarm traces and re-verify."""
    rng = random.Random(seed)
    seen_cmds = set()
    candidates = []
    for path in sft_paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    msgs = row.get("messages", [])
                    if len(msgs) < 3:
                        continue
                    act = json.loads(msgs[2]["content"])
                    for item in act.get("chord", []):
                        if item.get("target") == "shell":
                            c = item.get("cmd", "").strip()
                            if c and not c.startswith(("spes_asm", "spes_py", "jail_")) and c not in seen_cmds:
                                seen_cmds.add(c)
                                candidates.append(c)
                except Exception:
                    continue

    # Add systematic safe pipeline variations inside jail
    for n in range(2, 16):
        for pipe in (
            f"seq {n} | wc -l",
            f"seq {n} | sort -r | head -n 2",
            f"seq {n} | tail -n 2",
            f"seq {n} | nl",
            f"echo spes_{n} | rev",
            f"echo spes_{n} | tr a-z A-Z",
        ):
            if pipe not in seen_cmds:
                seen_cmds.add(pipe)
                candidates.append(pipe)

    rng.shuffle(candidates)
    episodes = []
    for cmd in candidates[:max_episodes]:
        res = sh_term.execute(cmd)
        if res["exit_code"] != 0 or not res["output"]:
            continue
        clean_out, _ = sanitize_text(res["output"].splitlines()[0][:80])
        if not clean_out or any(ord(c) > 126 for c in clean_out):
            continue
        task_tag = cmd.split()[0]
        ep = (
            f"# OBS: env=shell bin={task_tag}\n"
            f"# CMD: {cmd}\n"
            f"# OUT: {clean_out}\n"
            f"# RC: 0\n"
        )
        episodes.append(ep)
    return episodes


def build_python_episodes(rng, count=4500, heldout_mod=11):
    """Generate and execute-verify pure Python + Error-Fix episodes, keeping heldout split."""
    train_eps = []
    eval_prompts = []
    seen_prompts = set()

    for i in range(count):
        kind = i % 9
        a = rng.randint(2, 25)
        b = rng.randint(1, 15)
        n = rng.randint(3, 12)
        is_eval = (i % heldout_mod == 0)

        if kind == 0:
            obs = f"# OBS: task=sum_sq n={n}"
            code = f"xs = [i * i for i in range(1, {n + 1})]\nprint(sum(xs))"
            expected = str(sum(x * x for x in range(1, n + 1)))
        elif kind == 1:
            obs = f"# OBS: task=add_mul a={a} b={b}"
            code = f"def calc(x, y):\n    return x * y + x\nprint(calc({a}, {b}))"
            expected = str(a * b + a)
        elif kind == 2:
            obs = f"# OBS: task=even_sum n={n + 4}"
            code = f"s = 0\nfor i in range(1, {n + 5}):\n    if i % 2 == 0:\n        s += i\nprint(s)"
            expected = str(sum(x for x in range(1, n + 5) if x % 2 == 0))
        elif kind == 3:
            nums = [rng.randint(1, 30) for _ in range(4)]
            obs = f"# OBS: task=sort_max xs={nums}"
            code = f"xs = {nums}\nprint(sorted(xs)[-1])"
            expected = str(max(nums))
        elif kind == 4:
            words = [f"k{rng.randint(1, 9)}" for _ in range(4)]
            obs = f"# OBS: task=uniq_len xs={words}"
            code = f"xs = {words}\nprint(len(set(xs)))"
            expected = str(len(set(words)))
        elif kind == 5:
            s = f"spes{a}_{b}"
            obs = f"# OBS: task=rev_str s={s}"
            code = f"s = {s!r}\nprint(s[::-1])"
            expected = s[::-1]
        elif kind == 6:
            # Fibonacci loop
            k = rng.randint(4, 10)
            obs = f"# OBS: task=fib k={k}"
            code = f"x, y = 0, 1\nfor _ in range({k}):\n    x, y = y, x + y\nprint(x)"
            fx, fy = 0, 1
            for _ in range(k):
                fx, fy = fy, fx + fy
            expected = str(fx)
        elif kind == 7:
            # Error -> Fix self-dialogue (ZeroDivisionError)
            obs = f"# OBS: task=safe_div a={a} b=0"
            bad = f"print({a} // 0)"
            _, _, err_name = run_py_verified(bad)
            fix = f"b = 0\nprint({a} // b if b != 0 else 0)"
            out, rc, _ = run_py_verified(fix)
            assert rc == 0 and out == "0"
            ep = f"{obs}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n"
            if is_eval and obs not in seen_prompts and len(eval_prompts) < 40:
                seen_prompts.add(obs)
                eval_prompts.append({"prompt": f"{obs}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n", "expected": "0", "kind": "py_fix"})
            else:
                train_eps.append(ep)
            continue
        else:
            # Error -> Fix self-dialogue (TypeError)
            obs = f"# OBS: task=safe_sum a={a} b={b}"
            bad = f"print(sum([{a}, {str(b)!r}]))"
            _, _, err_name = run_py_verified(bad)
            fix = f"xs = [{a}, {str(b)!r}]\nprint(sum(int(v) for v in xs))"
            out, rc, _ = run_py_verified(fix)
            assert rc == 0 and out == str(a + b)
            ep = f"{obs}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n{fix}\n# OUT: {out}\n# RC: 0\n"
            if is_eval and obs not in seen_prompts and len(eval_prompts) < 40:
                seen_prompts.add(obs)
                eval_prompts.append({"prompt": f"{obs}\n# TRY:\n{bad}\n# ERR: {err_name}\n# FIX:\n", "expected": str(a + b), "kind": "py_fix"})
            else:
                train_eps.append(ep)
            continue

        out, rc, err = run_py_verified(code)
        assert rc == 0 and out == expected, f"Verification mismatch: {out!r} != {expected!r}"
        ep = f"{obs}\n# TRY:\n{code}\n# OUT: {out}\n# RC: 0\n"
        if is_eval and obs not in seen_prompts and len(eval_prompts) < 60:
            seen_prompts.add(obs)
            eval_prompts.append({"prompt": f"{obs}\n# TRY:\n", "expected": expected, "kind": "py_solve"})
        else:
            train_eps.append(ep)

    return train_eps, eval_prompts


def main():
    parser = argparse.ArgumentParser(description="Build Pure Code-Only Corpus for SPES Code-LM")
    parser.add_argument("--out-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--py-count", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    sh_term = SandboxedShellTerminal()
    tok = CodeOnlyTokenizer()

    sft_sources = [
        "/tmp/spes_flywheel/session_8766_sft.jsonl",
        "/tmp/spes_flywheel/master_sft.jsonl",
        "/tmp/spes_sft_dataset.jsonl",
    ]
    shell_eps = harvest_shell_episodes(sft_sources, sh_term, max_episodes=1200, seed=args.seed)
    py_eps, eval_prompts = build_python_episodes(rng, count=args.py_count)

    # Mix shell + python episodes cleanly
    all_eps = shell_eps * 2 + py_eps
    rng.shuffle(all_eps)

    corpus_path = os.path.join(args.out_dir, "corpus.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for ep in all_eps:
            f.write(ep + "<SEP>\n")

    eval_path = os.path.join(args.out_dir, "eval_prompts.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_prompts, f, indent=2)

    raw_text = open(corpus_path, "r", encoding="utf-8").read()
    token_ids = tok.encode(raw_text)
    stats = {
        "shell_episodes": len(shell_eps),
        "python_episodes": len(py_eps),
        "total_training_episodes": len(all_eps),
        "eval_prompts": len(eval_prompts),
        "corpus_chars": len(raw_text),
        "corpus_tokens": len(token_ids),
        "vocab_size": tok.vocab_size,
        "corpus_path": corpus_path,
        "eval_path": eval_path,
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
