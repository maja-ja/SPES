#!/usr/bin/env python3
"""
SPES-Kadus — Offline Formula-Grounded + Calculator-Core AI Tutor
Powered by 15 KB Pure ARM64 4-Bit Hardware-SDOT Library (build/libspes_q4.dylib).

Architecture (Dual-Role: Language Interpreter + Exact Compute Core):
  1. Formula Grounding : Retrieves Top-3 matching formulas from 全科公式表.json (1,639 formulas)
  2. Language Role     : 15 KB Pure ARM64 4-bit SDOT Qwen2.5-1.5B (~51 tok/s) sets up equations
  3. Exact Compute Core: Intercepts <<expr>> mid-stream, computes exact math, and feeds
                         '= result' directly back into the ARM64 KV Cache (zero arithmetic errors!)

Usage:
  python3 spes_kadus.py "一質點初速度為 4 m/s，以等加速度 2 m/s^2 直線運動 5 秒，求總位移是多少公尺？"
  python3 spes_kadus.py --repl
"""

import ast
import ctypes
import json
import math
import operator
import os
import re
import sys
import time
import spes_qwen_chat

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_Q4 = os.path.join(ROOT_DIR, "build", "libspes_q4.dylib")
LIB_Q8 = os.path.join(ROOT_DIR, "build", "libspes_qwen.dylib")
QWEN15_Q4 = os.path.join(ROOT_DIR, "data", "qwen15", "qwen15.spq4")
QWEN15_Q8 = os.path.join(ROOT_DIR, "data", "qwen15", "qwen15.spq9")
QWEN05_Q8 = os.path.join(ROOT_DIR, "data", "qwen05", "qwen05.spq9")
TOK_PATH = os.path.join(ROOT_DIR, "data", "qwen05", "tokenizer.json")
DEFAULT_FORMULA_DB = os.path.expanduser("~/Developer/自己用/output/全科公式表.json")

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
SAFE_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "abs": abs, "log": math.log, "log10": math.log10, "exp": math.exp,
    "pi": math.pi, "e": math.e,
}


def safe_eval_expr(expr: str):
    expr = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="eval")
        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.Name) and node.id in SAFE_FUNCS:
                return SAFE_FUNCS[node.id]
            if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
                return SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
                return SAFE_OPS[type(node.op)](_eval(node.operand))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
                fn = SAFE_FUNCS[node.func.id]
                args = [_eval(a) for a in node.args]
                return fn(*args)
            raise ValueError("Unsupported AST node")
        val = _eval(tree)
        if isinstance(val, float) and abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}" if isinstance(val, float) else str(val)
    except Exception:
        return None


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


def retrieve_formulas(question: str, formulas: list[dict], k: int = 3):
    if not formulas:
        return []
    q_grams = char_ngrams(question)
    scored = []
    for item in formulas:
        blob = f"{item.get('subject','')} {item.get('chapter','')} {item.get('name','')} {item.get('formula','')}"
        overlap = len(q_grams & char_ngrams(blob))
        if overlap > 0:
            score = overlap / (len(q_grams) ** 0.5 + 1e-6)
            scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def ask_kadus(lib, tok, im_end, max_seq, formulas, question: str, max_new: int = 320,
              rep_pen: float = 1.08, temp: float = 0.0):
    hits = retrieve_formulas(question, formulas, k=3)
    ctx_lines = []
    if hits:
        print("  [參考公式命中]")
        for i, (sc, item) in enumerate(hits, 1):
            f_txt = item.get("formula", "").replace("\n", " ")[:120]
            print(f"    {i}. [{item.get('subject')}/{item.get('chapter')}] {item.get('name')}: {f_txt}")
            ctx_lines.append(f"- {item.get('name')}: {f_txt}")

    sys_prompt = (
        "你是 Kadus 離線 AI 助教，請一律使用繁體中文簡潔解答。\n"
        "重要規則：任何數字運算都不要心算，必須直接寫出 <<算式>> 讓計算機算出結果。\n"
        "範例：若 v0=3, a=4, t=2，則位移為 <<3*2 + 0.5*4*2**2>> = 14 公尺。\n"
        "參考公式：\n" + "\n".join(ctx_lines)
    )
    prompt_ids = tok.encode_chat(question, system=sys_prompt)

    lib.spes_reset_kv()
    print("\nKadus (ARM64 + CalcCore)> ", end="", flush=True)

    t0 = time.perf_counter()
    for pos, tid in enumerate(prompt_ids):
        if pos >= max_seq - 1:
            break
        lib.spes_forward(tid, pos, None)

    gen_ids = []
    pos = len(prompt_ids)
    printed_len = 0
    evaluated_spans = 0

    for _ in range(max_new):
        if pos >= max_seq:
            break
        recent = gen_ids[-64:]
        if recent:
            c_rec = (ctypes.c_int * len(recent))(*recent)
            next_tok = lib.spes_sample(c_rec, len(recent), ctypes.c_float(rep_pen), ctypes.c_float(temp))
        else:
            next_tok = lib.spes_sample(None, 0, ctypes.c_float(rep_pen), ctypes.c_float(temp))
        if next_tok == im_end:
            break
        gen_ids.append(next_tok)
        if pos < max_seq - 1:
            lib.spes_forward(next_tok, pos, None)
        pos += 1

        full_txt = tok.decode(gen_ids)
        if not full_txt.endswith("\ufffd") and len(full_txt) > printed_len:
            print(full_txt[printed_len:], end="", flush=True)
            printed_len = len(full_txt)

        # Check if a new <<expr>> just closed -> evaluate & inject exact result into KV Cache!
        matches = list(re.finditer(r"<<([^<>]+)>>", full_txt))
        if len(matches) > evaluated_spans:
            expr = matches[-1].group(1)
            evaluated_spans = len(matches)
            res = safe_eval_expr(expr)
            if res is not None:
                inject_str = f" = {res} "
                print(inject_str, end="", flush=True)
                inj_ids = tok.encode_text(inject_str)
                for itok in inj_ids:
                    if pos >= max_seq - 1:
                        break
                    gen_ids.append(itok)
                    lib.spes_forward(itok, pos, None)
                    pos += 1
                printed_len = len(tok.decode(gen_ids))

    full_txt = tok.decode(gen_ids)
    if len(full_txt) > printed_len:
        print(full_txt[printed_len:], end="", flush=True)

    dt = time.perf_counter() - t0
    tot = len(prompt_ids) + len(gen_ids)
    print(f"\n\n[Perf: {len(gen_ids)} new ({tot} total) tokens in {dt:.2f} s -> {tot/dt:.2f} tok/s]\n")


def main():
    args = [a for a in sys.argv[1:] if a != "--repl"]
    repl = "--repl" in sys.argv[1:] or len(args) == 0

    if os.path.exists(QWEN15_Q4) and os.path.exists(LIB_Q4):
        lib_path, model_path, tag = LIB_Q4, QWEN15_Q4, "Qwen2.5-1.5B 4-bit Q4_0 (15KB ARM64 SDOT)"
    elif os.path.exists(QWEN15_Q8):
        lib_path, model_path, tag = LIB_Q8, QWEN15_Q8, "Qwen2.5-1.5B INT8 (13KB ARM64 SDOT)"
    else:
        lib_path, model_path, tag = LIB_Q8, QWEN05_Q8, "Qwen2.5-0.5B INT8 (13KB ARM64 SDOT)"

    formulas = load_formulas(DEFAULT_FORMULA_DB)
    tok = spes_qwen_chat.QwenBPE(TOK_PATH)
    im_end = tok.added["<|im_end|>"]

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

    t0 = time.perf_counter()
    assert lib.spes_load(model_path.encode("utf-8")) == 0, f"Failed to load {model_path}"
    max_seq = lib.spes_seq_len()
    print(f"=== SPES-Kadus Offline AI Tutor [{tag} | {len(formulas):,} Formulas + CalcCore] ===")
    print(f"Loaded in {(time.perf_counter()-t0)*1000:.0f} ms (seq_len={max_seq})\n")

    if repl:
        print("Interactive Kadus Tutor — enter a question (or 'quit'):\n")
        try:
            while True:
                q = input("You> ").strip()
                if not q or q.lower() in ("quit", "exit", "/quit"):
                    break
                ask_kadus(lib, tok, im_end, max_seq, formulas, q)
        except (EOFError, KeyboardInterrupt):
            print()
    else:
        ask_kadus(lib, tok, im_end, max_seq, formulas, args[0])

    lib.spes_free()


if __name__ == "__main__":
    main()
