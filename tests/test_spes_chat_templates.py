"""SPES 多模型對話模板與模型解析單元測試（驗證 Qwen 與 Llama-3 3B/8B 相容性）。"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

SPES_ROOT = Path(__file__).resolve().parents[1]
if str(SPES_ROOT) not in sys.path:
    sys.path.insert(0, str(SPES_ROOT))

from spes_qwen_chat import QwenBPE, resolve_spes_model  # noqa: E402


class TestSpesChatTemplates(unittest.TestCase):
    """確認 QwenBPE 與模型解析器同時支援 Qwen2.5 與 Llama-3 8B/3B 規格。"""

    def test_llama31_8b_resolution_and_chat_tokens(self) -> None:
        tok_path = SPES_ROOT / "data" / "llama31_8b" / "tokenizer.json"
        if not tok_path.is_file():
            self.skipTest("llama31_8b tokenizer not present")
        lib_path, model_path, resolved_tok, label = resolve_spes_model("llama31_8b")
        self.assertTrue(model_path.endswith("llama31_8b.spq4"))
        self.assertTrue(lib_path.endswith("libspes_q4.dylib"))
        self.assertIn("8b", label.lower())

        tok = QwenBPE(resolved_tok)
        self.assertEqual(tok.chat_eos_id(), tok.added["<|eot_id|>"])
        ids = tok.encode_chat("測試問題", system="系統提示")
        self.assertEqual(ids[0], tok.added["<|begin_of_text|>"])
        self.assertIn(tok.added["<|start_header_id|>"], ids)
        self.assertIn(tok.added["<|eot_id|>"], ids)

    def test_qwen_chat_tokens_remain_compatible(self) -> None:
        tok_path = Path("/Volumes/512/SPES_models/qwen15/tokenizer.json")
        if not tok_path.is_file():
            tok_path = SPES_ROOT / "data" / "qwen05" / "tokenizer.json"
        if not tok_path.is_file():
            self.skipTest("qwen tokenizer not present")
        tok = QwenBPE(str(tok_path))
        self.assertEqual(tok.chat_eos_id(), tok.added["<|im_end|>"])
        ids = tok.encode_chat("測試問題", system="系統提示")
        self.assertEqual(ids[0], tok.added["<|im_start|>"])
        self.assertIn(tok.added["<|im_end|>"], ids)


if __name__ == "__main__":
    unittest.main()
