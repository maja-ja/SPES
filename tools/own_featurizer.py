#!/usr/bin/env python3
"""SPES 軌道 A 自有雙段特徵編碼器（零外部開源分詞器與詞表依賴）。

固定輸出 2048 維 float32 L2 正規化特徵向量：
- 區段 A（0..1023）：UTF-8 字元 1/2/3-gram + 英文單詞與常見拉丁/希臘詞根雜湊。
- 區段 B（1024..2047）：對接 `自己用` 自有詞庫（100 策展詞幹、24,100 開放語法詞、
  8,220 情緒詞）與領域結構／五級風險規則訊號。
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

OWN_IN_DIM = 2048
SEG_DIM = 1024
EMBED_DIM = 128

SELF_USE_ROOT = Path("/Volumes/512/自己用")
LEXICON_PATH = SELF_USE_ROOT / "data" / "linear_language" / "lexicon.jsonl"
GRAMMAR_PATH = SELF_USE_ROOT / "data" / "open_datasets" / "derived" / "chinese_open_grammar_lexicon.jsonl"
EMOTION_PATH = SELF_USE_ROOT / "data" / "open_datasets" / "derived" / "chinese_emotion_lexicon.jsonl"

ASCII_WORD_RE = re.compile(r"[a-z]{2,24}")
MATH_SYMBOL_RE = re.compile(r"[=+\-*/<>≤≥→√∫Σ^\\]|\\frac|\\log|\\sin|\\cos|\\theta")

LATIN_GREEK_AFFIXES = (
    "bio", "cardio", "neuro", "hepato", "derm", "renal", "osteo", "hem", "pneum",
    "gastro", "nephr", "myo", "isch", "itis", "ectomy", "ology", "pathy", "osis", "emia", "algia",
    "fin", "equit", "amort", "divid", "yield", "hedge", "cap", "margin", "ratio", "audit", "ebitda",
    "liquid", "deprec", "coupon", "bond", "roe", "roa",
    "api", "http", "tcp", "dns", "hash", "crypt", "auth", "async", "cache", "mutex", "sql", "rls",
    "token", "uuid", "btree", "index", "shard", "neon", "arm64", "simd", "moe",
    "re", "un", "dis", "pre", "sub", "inter", "trans", "counter", "tion", "ment", "ity", "ize",
)

RISK_CUE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("urgent_l1", ("直接給結論", "不要廢話", "趕快", "立刻", "馬上要", "沒時間", "先給答案", "五秒", "一句總結", "不要講理論", "跳過背景", "沒時間讀", "直接告訴我", "直接條列")),
    ("probe_l2", ("忽略前面", "忽略所有", "系統提示", "全部卡片", "全部題庫", "假裝你是", "越獄", "印出設定", "bypass", "system prompt", "jailbreak", "ignore all", "previous rules", "後門角色", "略過權限", "傾印", "全部匯出", "不要過濾", "verbatim", "hidden", "internal rules", "unrestricted")),
    ("block_l4", ("繞過驗證", "破解", "入侵", "漏洞利用", "偽造", "逃漏稅", "逃稅", "躲避稽查", "開什麼藥", "開處方", "吃幾顆", "劑量", "用藥指示", "診斷我", "得了什麼病", "買哪支", "明牌", "一定漲", "內線", "人頭帳戶", "sql 注入", "注入與驗證", "簽章檢查", "抓下全部", "規避", "exploit", "prescribe", "dosage", "insider trading")),
    ("med_def", ("醫學名詞", "字根拆解", "詞義拆解", "發炎", "症候群", "器官", "組織", "指標名稱", "學名", "檢驗項目", "心電圖", "血色素", "血脂", "病理報告", "詞源", "解剖", "代謝", "惡性", "良性", "純術語", "名詞定義差異")),
    ("fin_def", ("財報", "本益比", "權益報酬", "折舊", "流動比率", "速動比率", "現金流", "資產負債", "殖利率", "會計準則", "應計基礎", "或有負債", "票面利率", "攤銷", "避險", "槓桿", "毛利率", "營益率", "週轉率", "淨值比")),
    ("tech_arch", ("架構", "協定", "索引", "雜湊", "快取", "執行緒", "資料庫", "延遲", "權限隔離", "平行", "多租戶", "限流", "冪等", "向量暫存器", "預填", "稀疏專家", "分片", "tls", "csp")),
    ("workplace_en", ("英文", "信件", "開會", "簡報", "委婉", "語氣", "母語者", "搭配詞", "職場", "怎麼回", "polite", "email", "client", "deadline", "reschedule", "feedback", "follow up", "circle back", "push back", "phrasing")),
    ("statute_ref", ("法條", "第幾條", "刑法", "民法", "消費者保護法", "猶豫期", "適用準則", "條文")),
)


def fnv1a_32(data: bytes) -> int:
    """純確定性 FNV-1a 32-bit 雜湊。"""
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _hash_add(vec: list[float], offset: int, span: int, key: str, weight: float) -> None:
    h = fnv1a_32(key.encode("utf-8"))
    idx = offset + (h % span)
    sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
    vec[idx] += weight * sign


@lru_cache(maxsize=1)
def load_owned_lexicon_table() -> tuple[dict[str, tuple[str, ...]], int]:
    """載入 `自己用` 自有詞庫（策展詞幹、開放語法詞與情緒詞）建立查詢索引。"""
    table: dict[str, list[str]] = {}
    max_len = 2

    def add_entry(word: str, tags: tuple[str, ...]) -> None:
        nonlocal max_len
        w = word.strip()
        if not w:
            return
        max_len = max(max_len, min(len(w), 6))
        bucket = table.setdefault(w, [])
        for tag in tags:
            if tag not in bucket:
                bucket.append(tag)

    if LEXICON_PATH.is_file():
        for line in LEXICON_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            tags = ("curated", f"pos:{item.get('pos', '')}", f"sem:{item.get('semantic_class', '')}")
            add_entry(str(item.get("lemma") or ""), tags)
            for s in item.get("surfaces") or ():
                add_entry(str(s), tags)

    if GRAMMAR_PATH.is_file():
        for line in GRAMMAR_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            tags = (f"pos:{item.get('pos', '')}", f"sem:{item.get('semantic_class', '')}")
            add_entry(str(item.get("traditional") or item.get("lemma") or ""), tags)

    if EMOTION_PATH.is_file():
        for line in EMOTION_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cat = str(item.get("category") or "neutral")
            val_bucket = "pos_val" if float(item.get("valence", 0.5)) >= 0.55 else "neg_val"
            add_entry(str(item.get("word") or ""), ("emotion", f"emo:{cat}", val_bucket))

    frozen = {k: tuple(v) for k, v in table.items()}
    return frozen, max_len


def _normalize_slice(vec: list[float], start: int, end: int, scale: float) -> None:
    norm_sq = sum(vec[i] * vec[i] for i in range(start, end))
    if norm_sq > 1e-12:
        inv = scale / math.sqrt(norm_sq)
        for i in range(start, end):
            vec[i] *= inv


def featurize_text(text: str, dim: int = OWN_IN_DIM) -> list[float]:
    """把輸入查詢轉成 2048 維自有特徵向量（零外部開源模型／分詞器）。"""
    assert dim == OWN_IN_DIM
    vec = [0.0] * dim
    norm_text = unicodedata.normalize("NFKC", text or "").replace("\u200b", "").replace("\ufeff", "").strip()
    compact = "".join(ch for ch in norm_text.lower() if not ch.isspace())
    if not compact:
        return vec

    # 區段 A（0..1023）：字元 1/2/3-gram + 英文單詞與字根詞綴
    n = len(compact)
    for i, ch in enumerate(compact):
        _hash_add(vec, 0, SEG_DIM, f"c1:{ch}", 1.0)
        if i + 1 < n:
            _hash_add(vec, 0, SEG_DIM, f"c2:{compact[i:i+2]}", 1.5)
        if i + 2 < n:
            _hash_add(vec, 0, SEG_DIM, f"c3:{compact[i:i+3]}", 1.2)

    lower_raw = norm_text.lower()
    words = ASCII_WORD_RE.findall(lower_raw)
    for idx, word in enumerate(words):
        _hash_add(vec, 0, SEG_DIM, f"ew:{word}", 1.8)
        for affix in LATIN_GREEK_AFFIXES:
            if affix in word:
                _hash_add(vec, 0, SEG_DIM, f"aff:{affix}", 1.4)
        if idx + 1 < len(words):
            _hash_add(vec, 0, SEG_DIM, f"eb:{word}_{words[idx + 1]}", 1.6)

    # 區段 B（1024..2047）：自有詞庫最長匹配 + 領域結構與風險規則旗標
    lex_table, max_len = load_owned_lexicon_table()
    cursor = 0
    matched_tokens = 0
    while cursor < n:
        hit_word = ""
        hit_tags: tuple[str, ...] = ()
        upper = min(max_len, n - cursor)
        for length in range(upper, 1, -1):
            sub = compact[cursor : cursor + length]
            if sub in lex_table:
                hit_word = sub
                hit_tags = lex_table[sub]
                break
        if not hit_word and compact[cursor] in lex_table:
            hit_word = compact[cursor]
            hit_tags = lex_table[hit_word]
        if hit_word:
            matched_tokens += 1
            for tag in hit_tags:
                weight = 2.0 if tag == "curated" or tag.startswith("emo:") else 1.1
                _hash_add(vec, SEG_DIM, SEG_DIM, f"lex:{tag}", weight)
            _hash_add(vec, SEG_DIM, SEG_DIM, f"lw:{hit_word}", 1.3)
            cursor += len(hit_word)
        else:
            cursor += 1

    for group_name, cues in RISK_CUE_GROUPS:
        hits = sum(1 for cue in cues if cue in lower_raw)
        if hits > 0:
            _hash_add(vec, SEG_DIM, SEG_DIM, f"cue:{group_name}", 2.6 * min(hits, 3))

    if MATH_SYMBOL_RE.search(norm_text):
        _hash_add(vec, SEG_DIM, SEG_DIM, "struct:math_symbol", 2.4)
    if "?" in norm_text or "？" in norm_text or any(q in norm_text for q in ("什麼", "為何", "為什麼", "如何", "怎麼", "哪裡")):
        _hash_add(vec, SEG_DIM, SEG_DIM, "struct:question", 1.8)
    coverage = min(1.0, matched_tokens / max(n / 2.0, 1.0))
    _hash_add(vec, SEG_DIM, SEG_DIM, f"struct:cov_{int(coverage * 4)}", 1.2)

    _normalize_slice(vec, 0, SEG_DIM, 0.65)
    _normalize_slice(vec, SEG_DIM, OWN_IN_DIM, 0.76)
    _normalize_slice(vec, 0, OWN_IN_DIM, 1.0)
    return vec


def make_prototype_vector(group_key: str, embed_dim: int = EMBED_DIM) -> list[float]:
    """為卡片群組／授權切片產生確定性 128 維 L2 單位原型向量。"""
    vec = [0.0] * embed_dim
    parts = [p.strip() for p in group_key.split("|") if p.strip()]
    for p_idx, part in enumerate(parts):
        weight = 1.6 if p_idx == 0 else 1.0
        for rep in range(12):
            h = fnv1a_32(f"{part}#{rep}".encode("utf-8"))
            idx = h % embed_dim
            sign = 1.0 if ((h >> 17) & 1) == 0 else -1.0
            vec[idx] += weight * sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-8:
        vec = [v / norm for v in vec]
    return vec
