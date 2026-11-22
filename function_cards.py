#!/usr/bin/env python3
"""
SPES Function Knowledge Card Engine.

Scans the SPES Python codebase with AST analysis and indexes both:
  1. Codebase functions & methods (signature, docstring, parameters, calls, callers, source snippet)
  2. Python builtins used in the codebase (including SAFE_BUILTINS status and real call-site examples)
"""

import argparse
import ast
import builtins
import inspect
import json
import os
from collections import defaultdict

from dual_runtime import SAFE_BUILTINS

SKIP_DIRS = {".venv", "__pycache__", ".git", "node_modules"}

FILE_CATEGORIES = {
    "dual_runtime.py": "Dual-Channel Runtime",
    "dual_web.py": "Web Studio",
    "explorer.py": "Autonomous Explorer",
    "explorations/living_stdlib.py": "Explored Living Stdlib",
    "code_arena.py": "M301 Arena & Living Stdlib",
    "code_lm.py": "SpesCodeGPT Model",
    "code_corpus.py": "Dual-Channel Corpus",
    "code_tokenizer.py": "Code Tokenizer",
    "resource_guard.py": "Resource Guardrail",
    "probe.py": "OS / Shell Probe",
    "play.py": "SPES Petri Dish UI",
    "asm.py": "SPES-32 Assembler",
    "analyze.py": "SPES Analyzer",
    "train_prep.py": "SFT / DPO Prep",
    "bench_swarm.py": "Swarm Benchmark",
    "function_cards.py": "Knowledge Cards",
}

BUILTIN_ZH_NOTES = {
    "print": "將物件輸出至標準輸出（預設以空白分隔、結尾換行）；在 Dual-Channel 沙盒中屬於 SAFE_BUILTINS，stdout 會被 redirect_stdout 擷取作為執行結果。",
    "len": "回傳容器或序列（字串、list、dict、set 等）的元素個數；O(1) 時間複雜度。",
    "sum": "加總可迭代物件中的數值元素，可指定起始值 start。",
    "sorted": "回傳排序後的新 list，不修改原物件；支援 key 與 reverse 參數。",
    "range": "產生不可變的整數等差序列，常用於 for 迴圈迭代。",
    "set": "建立無序不重複元素集合，常用於快速去重與成員測試。",
    "int": "將數值或字串轉為整數，可指定進位 base。",
    "str": "將物件轉為可讀字串表示。",
    "list": "建立或轉換為可變串列。",
    "dict": "建立鍵值對雜湊字典。",
    "max": "回傳可迭代物件或多個引數中的最大值。",
    "min": "回傳可迭代物件或多個引數中的最小值。",
    "enumerate": "迭代時同時取得索引與元素值 (index, value)。",
    "zip": "將多個可迭代物件依位置配對為元組序列。",
    "abs": "回傳數值的絕對值。",
    "round": "將浮點數四捨五入至指定小數位數。",
    "all": "當可迭代物件內所有元素皆為真時回傳 True。",
    "any": "當可迭代物件內任一元素為真時回傳 True。",
    "map": "對可迭代物件的每個元素套用指定函式並回傳迭代器。",
    "filter": "依條件函式過濾可迭代物件的元素並回傳迭代器。",
    "open": "開啟檔案進行讀取或寫入；在 Dual-Channel Read-Only Inquiry 中禁止寫入模式 (w/a/+)。",
}

BUILTIN_SIGNATURES = {
    "print": "print(*values, sep=' ', end='\\n', file=sys.stdout, flush=False)",
    "len": "len(obj, /)",
    "sum": "sum(iterable, /, start=0)",
    "sorted": "sorted(iterable, /, *, key=None, reverse=False)",
    "range": "range(start, stop[, step])",
    "open": "open(file, mode='r', buffering=-1, encoding=None, ...)",
}


def _safe_unparse(node):
    if node is None:
        return None
    if hasattr(ast, "unparse"):
        try:
            return ast.unparse(node)
        except Exception:
            return None
    return None


def _extract_params(args_node):
    params = []
    pos_args = list(args_node.posonlyargs) + list(args_node.args)
    num_pos = len(pos_args)
    defaults = [None] * (num_pos - len(args_node.defaults)) + list(args_node.defaults)
    for arg, default in zip(pos_args, defaults):
        params.append({
            "name": arg.arg,
            "annotation": _safe_unparse(arg.annotation),
            "default": _safe_unparse(default),
        })
    if args_node.vararg:
        params.append({
            "name": f"*{args_node.vararg.arg}",
            "annotation": _safe_unparse(args_node.vararg.annotation),
            "default": None,
        })
    for arg, default in zip(args_node.kwonlyargs, args_node.kw_defaults):
        params.append({
            "name": arg.arg,
            "annotation": _safe_unparse(arg.annotation),
            "default": _safe_unparse(default),
        })
    if args_node.kwarg:
        params.append({
            "name": f"**{args_node.kwarg.arg}",
            "annotation": _safe_unparse(args_node.kwarg.annotation),
            "default": None,
        })
    return params


def _format_signature(name, params, returns, is_async=False):
    parts = []
    for p in params:
        seg = p["name"]
        if p["annotation"]:
            seg += f": {p['annotation']}"
        if p["default"] is not None:
            seg += f" = {p['default']}"
        parts.append(seg)
    prefix = "async def" if is_async else "def"
    sig = f"{prefix} {name}({', '.join(parts)})"
    if returns:
        sig += f" -> {returns}"
    return sig


def _collect_calls(node):
    calls = []
    seen = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                cname = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                cname = sub.func.attr
            else:
                continue
            if cname not in seen:
                seen.add(cname)
                calls.append(cname)
    return calls


class _FunctionVisitor(ast.NodeVisitor):
    def __init__(self, rel_path, lines):
        self.rel_path = rel_path
        self.lines = lines
        self.class_stack = []
        self.cards = []

    def visit_ClassDef(self, node):
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def _handle_func(self, node, is_async=False):
        qualname = ".".join(self.class_stack + [node.name]) if self.class_stack else node.name
        params = _extract_params(node.args)
        returns = _safe_unparse(node.returns)
        sig = _format_signature(node.name, params, returns, is_async=is_async)
        doc = ast.get_docstring(node) or ""
        summary = doc.splitlines()[0].strip() if doc.strip() else f"{self.rel_path} 中的函式 {qualname}()"
        line_start = node.lineno
        line_end = getattr(node, "end_lineno", node.lineno)
        snippet_lines = self.lines[line_start - 1 : min(line_end, line_start + 14)]
        if line_end > line_start + 14:
            snippet_lines = snippet_lines + ["    # ..."]
        calls = _collect_calls(node)
        self.cards.append({
            "id": f"{self.rel_path}:{qualname}",
            "name": node.name,
            "qualname": qualname,
            "kind": "codebase",
            "file": self.rel_path,
            "line_start": line_start,
            "line_end": line_end,
            "lines_count": line_end - line_start + 1,
            "category": FILE_CATEGORIES.get(self.rel_path, "SPES Module"),
            "signature": sig,
            "params": params,
            "returns": returns,
            "summary": summary,
            "docstring": doc,
            "calls": calls,
            "called_by": [],
            "safe_builtin": False,
            "usage_count": 0,
            "examples": [],
            "snippet": "\n".join(snippet_lines),
        })
        # Visit nested functions only if needed; keep top-level & methods clean
        for child in node.body:
            if isinstance(child, ast.ClassDef):
                self.visit(child)

    def visit_FunctionDef(self, node):
        self._handle_func(node, is_async=False)

    def visit_AsyncFunctionDef(self, node):
        self._handle_func(node, is_async=True)


def build_knowledge_cards(root_dir=None):
    """Scan Python files in root_dir and build codebase + builtin knowledge cards."""
    root = os.path.abspath(root_dir or os.path.dirname(os.path.abspath(__file__)))
    codebase_cards = []
    builtin_hits = defaultdict(list)

    py_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                py_files.append(os.path.join(dirpath, fname))

    tracked_builtins = set(SAFE_BUILTINS.keys()) | {
        "open", "isinstance", "hasattr", "getattr", "setattr",
        "type", "eval", "exec", "compile", "repr", "super", "input",
    }

    for fpath in py_files:
        rel_path = os.path.relpath(fpath, root)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                src = f.read()
            tree = ast.parse(src, filename=rel_path)
        except Exception:
            continue
        lines = src.splitlines()
        visitor = _FunctionVisitor(rel_path, lines)
        visitor.visit(tree)
        codebase_cards.extend(visitor.cards)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                bname = node.func.id
                if bname in tracked_builtins:
                    lineno = getattr(node, "lineno", 1)
                    code_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
                    builtin_hits[bname].append({
                        "file": rel_path,
                        "line": lineno,
                        "code": code_line[:140],
                    })

    # Populate cross-references (called_by) among codebase functions
    name_to_ids = defaultdict(list)
    for c in codebase_cards:
        name_to_ids[c["name"]].append(c["id"])

    called_by_map = defaultdict(list)
    for c in codebase_cards:
        for callee in c["calls"]:
            if callee in name_to_ids:
                for target_id in name_to_ids[callee]:
                    if target_id != c["id"] and c["id"] not in called_by_map[target_id]:
                        called_by_map[target_id].append(c["id"])

    for c in codebase_cards:
        c["called_by"] = called_by_map.get(c["id"], [])[:12]

    # Build builtin knowledge cards
    builtin_cards = []
    for bname in sorted(tracked_builtins):
        hits = builtin_hits.get(bname, [])
        is_safe = bname in SAFE_BUILTINS
        if not hits and not is_safe:
            continue
        obj = getattr(builtins, bname, None)
        sig = BUILTIN_SIGNATURES.get(bname)
        if not sig and obj is not None:
            try:
                sig = f"{bname}{inspect.signature(obj)}"
            except Exception:
                sig = f"{bname}(...)"
        raw_doc = inspect.getdoc(obj) if obj is not None else ""
        zh_note = BUILTIN_ZH_NOTES.get(bname, "")
        summary = zh_note or (raw_doc.splitlines()[0].strip() if raw_doc else f"Python 內建函式 {bname}()")
        used_files = sorted({h["file"] for h in hits})
        # Pick diverse examples across different files
        examples = []
        seen_files = set()
        for h in hits:
            if h["file"] not in seen_files:
                examples.append(h)
                seen_files.add(h["file"])
            if len(examples) >= 5:
                break
        if len(examples) < 5:
            for h in hits:
                if h not in examples:
                    examples.append(h)
                if len(examples) >= 5:
                    break

        builtin_cards.append({
            "id": f"builtin:{bname}",
            "name": bname,
            "qualname": f"builtins.{bname}",
            "kind": "builtin",
            "file": "Python Builtins",
            "line_start": 0,
            "line_end": 0,
            "lines_count": 0,
            "category": "SAFE_BUILTINS" if is_safe else "Python Builtin",
            "signature": sig or f"{bname}(...)",
            "params": [],
            "returns": None,
            "summary": summary,
            "docstring": raw_doc,
            "calls": [],
            "called_by": used_files,
            "safe_builtin": is_safe,
            "usage_count": len(hits),
            "examples": examples,
            "snippet": "\n".join(f"# {e['file']}:{e['line']}\n{e['code']}" for e in examples[:3]),
        })

    all_cards = builtin_cards + codebase_cards
    files_indexed = sorted({c["file"] for c in codebase_cards})
    return {
        "cards": all_cards,
        "files": files_indexed,
        "stats": {
            "total": len(all_cards),
            "codebase_count": len(codebase_cards),
            "builtin_count": len(builtin_cards),
            "safe_builtin_count": sum(1 for c in builtin_cards if c["safe_builtin"]),
            "files_count": len(files_indexed),
        },
    }


def search_cards(index, query="", kind="all", file_filter="all", safe_only=False, limit=60):
    """Filter and rank knowledge cards by query, kind, file, and SAFE_BUILTINS."""
    q = (query or "").strip().lower()
    # Strip trailing () so searching "print()" matches "print"
    q_clean = q[:-2] if q.endswith("()") else q

    matched = []
    for card in index["cards"]:
        if kind != "all" and card["kind"] != kind:
            continue
        if file_filter != "all" and card["file"] != file_filter:
            continue
        if safe_only and not card["safe_builtin"]:
            continue

        if not q_clean:
            score = (1 if card["kind"] == "builtin" and card["name"] == "print" else 2, -card["usage_count"], card["name"].lower())
            matched.append((score, card))
            continue

        name_l = card["name"].lower()
        qual_l = card["qualname"].lower()
        haystack = " ".join([
            name_l,
            qual_l,
            card["file"].lower(),
            card["category"].lower(),
            card["summary"].lower(),
            card["docstring"].lower(),
            " ".join(card["calls"]).lower(),
        ])
        if q_clean not in haystack:
            continue

        if name_l == q_clean:
            rank = 0
        elif name_l.startswith(q_clean):
            rank = 1
        elif q_clean in qual_l:
            rank = 2
        else:
            rank = 3
        matched.append(((rank, -card["usage_count"], name_l), card))

    matched.sort(key=lambda item: item[0])
    cards = [item[1] for item in matched[:limit]]
    return {
        "cards": cards,
        "matched_total": len(matched),
        "stats": index["stats"],
        "files": index["files"],
    }


def main():
    parser = argparse.ArgumentParser(description="SPES Function Knowledge Card CLI")
    parser.add_argument("--search", default="", help="Filter cards by keyword (e.g. print, verify_dual_ast)")
    parser.add_argument("--kind", default="all", choices=["all", "codebase", "builtin"])
    parser.add_argument("--safe-only", action="store_true", help="Show only SAFE_BUILTINS")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--export", default="", help="Export full knowledge cards JSON to path")
    args = parser.parse_args()

    index = build_knowledge_cards()
    if args.export:
        os.makedirs(os.path.dirname(os.path.abspath(args.export)), exist_ok=True)
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2)
        print(f"Exported {index['stats']['total']} cards -> {args.export}")
        return

    res = search_cards(index, query=args.search, kind=args.kind, safe_only=args.safe_only, limit=args.limit)
    st = res["stats"]
    print(f"SPES Function Cards: total={st['total']} (codebase={st['codebase_count']}, builtin={st['builtin_count']}, files={st['files_count']})")
    print(f"Matched: {res['matched_total']} (showing {len(res['cards'])})\n")
    for c in res["cards"]:
        loc = f"{c['file']}:{c['line_start']}-{c['line_end']}" if c["kind"] == "codebase" else f"builtin (used {c['usage_count']}x)"
        safe_tag = " [SAFE_BUILTINS]" if (c["safe_builtin"] and c["category"] != "SAFE_BUILTINS") else ""
        print(f"[{c['category']}{safe_tag}] {c['signature']}  ({loc})")
        print(f"  {c['summary']}")
        if c["examples"]:
            ex = c["examples"][0]
            print(f"  ex: {ex['file']}:{ex['line']} -> {ex['code']}")
        print()


if __name__ == "__main__":
    main()
