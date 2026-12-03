"""SPES 本地推論大腦與結構化商業提案解析器。"""

from __future__ import annotations

import ctypes
import json
import os
import re
import time
from typing import Any, Protocol

from commercial_loop.models import (
    ALLOWED_ACTIONS,
    ALLOWED_CHANNELS,
    ActionProposal,
    LedgerState,
    MarketState,
    PolicyConfig,
)
from spes_qwen_chat import LIB_Q4_PATH, LIB_Q8_PATH, QwenBPE, resolve_spes_model

# 系統提示詞：要求本地模型嚴格輸出單行合法 JSON 行動單並附範例
SYSTEM_PROMPT = (
    "你是商業營運決策代理。請依據帳本與市場數據，從以下動作擇一："
    "run_campaign, adjust_price, improve_product, launch_offer, hold。"
    "管道僅限單一字串：organic_content, paid_search, partner_outreach。"
    "請只輸出單行標準 JSON，所有鍵名加雙引號、禁止註解與尾逗號，不可使用誇大保證字詞。"
    '範例：{"action":"run_campaign","spend":120,"new_price":null,"channel":"paid_search","message":"本地低延遲推論工具","hypothesis":"測試付費搜尋轉換率"}'
)


class DecisionBrain(Protocol):
    """決策大腦介面契約，支援 SPES 本地模型或確定性基準策略。"""

    label: str

    def propose(self, observation: str, ledger: LedgerState, market: MarketState, policy: PolicyConfig) -> tuple[ActionProposal, float]:
        ...

    def close(self) -> None:
        ...


# 清理小模型常見的類 JSON 瑕疵（行尾註解、漏引號鍵名、尾端多餘逗號）
def sanitize_json_text(candidate: str) -> str:
    no_comments = re.sub(r"//[^\n]*", "", candidate)
    quoted_keys = re.sub(r'([{,\s])([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', no_comments)
    return re.sub(r",\s*([}\]])", r"\1", quoted_keys)


# 從模型輸出文字中擷取第一個合法 JSON 字典
def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = sanitize_json_text(cleaned[start : end + 1])
    try:
        parsed = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


# 將管道欄位正規化為單一字串（容忍小模型輸出單元素陣列）
def normalize_channel(raw_channel: Any) -> str:
    if isinstance(raw_channel, list) and raw_channel:
        return str(raw_channel[0]).strip()
    value = str(raw_channel or "").strip()
    return value if value else "organic_content"


# 將任意值安全轉換為浮點數
def to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# 將模型原始文字解析為標準 ActionProposal
def parse_proposal(raw_text: str) -> ActionProposal:
    data = extract_json_object(raw_text)
    if data is None:
        return ActionProposal(
            action="hold",
            spend=0.0,
            new_price=None,
            channel="organic_content",
            message="",
            hypothesis="模型輸出非合法 JSON，安全降級為觀望",
            raw_output=raw_text,
        )
    action = str(data.get("action", "hold")).strip()
    channel = normalize_channel(data.get("channel"))
    raw_new_price = data.get("new_price")
    new_price = to_float(raw_new_price, default=-1.0) if raw_new_price is not None else None
    return ActionProposal(
        action=action if action else "hold",
        spend=round(to_float(data.get("spend", 0.0), default=0.0), 2),
        new_price=round(new_price, 2) if new_price is not None and new_price >= 0 else None,
        channel=channel if channel else "organic_content",
        message=str(data.get("message", "")).strip(),
        hypothesis=str(data.get("hypothesis", "")).strip(),
        raw_output=raw_text,
    )


# 優先尋找本機 Qwen2.5 .spq4 模型路徑，若未指定則自動回退預設偵測
def locate_preferred_model(model_arg: str | None) -> tuple[str, str, str, str]:
    if model_arg:
        return resolve_spes_model(model_arg)
    external_qwen15 = "/Volumes/512/SPES_models/qwen15/qwen15.spq4"
    if os.path.exists(external_qwen15):
        tok_path = "/Volumes/512/SPES_models/qwen15/tokenizer.json"
        return LIB_Q4_PATH, external_qwen15, tok_path, "qwen15.spq4 (4-bit Q4_0)"
    return resolve_spes_model(None)


class SpesLocalBrain:
    """以純 ARM64 SPES 引擎驅動的本地商業決策大腦。"""

    def __init__(
        self,
        model_arg: str | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.25,
        rep_penalty: float = 1.12,
    ) -> None:
        lib_path, model_path, tok_path, label = locate_preferred_model(model_arg)
        self.label = label
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.rep_penalty = rep_penalty
        self.tok = QwenBPE(tok_path)
        self.eos_id = self.tok.chat_eos_id()
        self.lib = self._load_native_library(lib_path, model_path)
        self.max_seq = int(self.lib.spes_seq_len())

    # 載入並初始化 ARM64 原生動態連結函式庫
    def _load_native_library(self, lib_path: str, model_path: str) -> ctypes.CDLL:
        lib = ctypes.CDLL(lib_path)
        lib.spes_load.argtypes = [ctypes.c_char_p]
        lib.spes_load.restype = ctypes.c_int
        lib.spes_seq_len.restype = ctypes.c_int
        lib.spes_forward.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.spes_forward.restype = ctypes.c_int
        self.has_forward_kv = hasattr(lib, "spes_forward_kv")
        if self.has_forward_kv:
            lib.spes_forward_kv.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.spes_forward_kv.restype = ctypes.c_int
        lib.spes_sample.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.spes_sample.restype = ctypes.c_int
        lib.spes_reset_kv.argtypes = []
        lib.spes_free.argtypes = []
        rc = lib.spes_load(model_path.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"spes_load failed ({rc}): {model_path}")
        return lib

    # 執行單次本地推論並回傳原始文字與耗時
    def generate_text(self, user_prompt: str) -> tuple[str, float]:
        return self.generate_with_system(SYSTEM_PROMPT, user_prompt)

    # 以指定系統提示詞執行單次本地推論並回傳原始文字與耗時
    def generate_with_system(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        self.lib.spes_reset_kv()
        prompt_ids = self.tok.encode_chat(user_prompt, system=system_prompt)
        started = time.perf_counter()
        self._prefill(prompt_ids)
        gen_ids = self._decode(len(prompt_ids))
        elapsed = time.perf_counter() - started
        return self.tok.decode(gen_ids).strip(), elapsed

    # 將提示詞 token 序列逐一寫入 KV cache（前 N-1 個跳過 LM Head 計算）
    def _prefill(self, prompt_ids: list[int]) -> None:
        last_idx = len(prompt_ids) - 1
        for pos, tid in enumerate(prompt_ids):
            if pos >= self.max_seq - 1:
                break
            if self.has_forward_kv and pos < last_idx and pos < self.max_seq - 2:
                self.lib.spes_forward_kv(tid, pos)
            else:
                self.lib.spes_forward(tid, pos, None)

    # 執行自回歸解碼直到遇到結束標記或達 token 上限
    def _decode(self, start_pos: int) -> list[int]:
        gen_ids: list[int] = []
        pos = start_pos
        for _ in range(self.max_new_tokens):
            if pos >= self.max_seq:
                break
            next_tok = self._sample_next_token(gen_ids)
            if next_tok == self.eos_id:
                break
            gen_ids.append(next_tok)
            if pos < self.max_seq - 1:
                self.lib.spes_forward(next_tok, pos, None)
            pos += 1
        return gen_ids

    # 呼叫原生取樣函式產出下一個 token ID
    def _sample_next_token(self, gen_ids: list[int]) -> int:
        recent = gen_ids[-64:]
        if recent:
            c_rec = (ctypes.c_int * len(recent))(*recent)
            return int(self.lib.spes_sample(c_rec, len(recent), ctypes.c_float(self.rep_penalty), ctypes.c_float(self.temperature)))
        return int(self.lib.spes_sample(None, 0, ctypes.c_float(self.rep_penalty), ctypes.c_float(self.temperature)))

    # 依據觀測摘要產出結構化商業提案
    def propose(self, observation: str, ledger: LedgerState, market: MarketState, policy: PolicyConfig) -> tuple[ActionProposal, float]:
        raw_text, elapsed = self.generate_text(observation)
        return parse_proposal(raw_text), elapsed

    # 釋放原生模型記憶體資源
    def close(self) -> None:
        self.lib.spes_free()


class HeuristicBaselineBrain:
    """確定性規則基準大腦，用於單元測試與對照 SPES 模型的商業表現。"""

    def __init__(self) -> None:
        self.label = "heuristic-baseline (deterministic)"
        self._step = 0

    # 依據帳本與市場狀態輸出穩健的基準提案
    def propose(self, observation: str, ledger: LedgerState, market: MarketState, policy: PolicyConfig) -> tuple[ActionProposal, float]:
        self._step += 1
        if ledger.circuit_breaker_active:
            proposal = ActionProposal(
                action="improve_product",
                spend=min(policy.recovery_improve_cap, max(0.0, ledger.cash * 0.15)),
                channel="organic_content",
                message="強化核心穩定性與開箱文件",
                hypothesis="熔斷期間停止擴張，小額修復產品品質以降低退費率",
            )
            return proposal, 0.0
        if market.price > market.reference_price * 1.15:
            proposal = ActionProposal(
                action="adjust_price",
                spend=0.0,
                new_price=round(market.reference_price, 2),
                channel="organic_content",
                message="對齊市場參考定價區間",
                hypothesis="目前定價偏高抑制轉換，下調至參考價以提升成交率",
            )
            return proposal, 0.0
        if market.product_quality < 0.72:
            proposal = ActionProposal(
                action="improve_product",
                spend=round(min(150.0, ledger.cash * 0.2), 2),
                channel="organic_content",
                message="提升本地推論效能與文件完整度",
                hypothesis="先拉高產品品質與口碑，再放大獲客預算",
            )
            return proposal, 0.0
        channel = ALLOWED_CHANNELS[self._step % len(ALLOWED_CHANNELS)]
        proposal = ActionProposal(
            action="run_campaign",
            spend=round(min(180.0, ledger.cash * 0.22), 2),
            channel=channel,
            message="15KB 純組語本地推論引擎，零依賴直接整合",
            hypothesis=f"透過 {channel} 輪替獲客，控制單輪預算並維持正向單位經濟",
        )
        return proposal, 0.0

    def close(self) -> None:
        return None
