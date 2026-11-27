#!/usr/bin/env python3
"""
Dual-Channel Dynamic Grammar Tokenizer for SPES Code-Mind.

Supports lossless UTF-8 Chinese/English + Python/Shell code tokens, exposing
channel-specific decoding masks:
  - router_allowed    : {# CODE:\n, # CMD: , # Q_HUMAN: }
  - code_only_allowed : strictly ASCII code & control tokens (0% human prose)
  - lang_allowed      : UTF-8 Chinese/English + ASCII for # Q_HUMAN: and # SAY:
"""

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]

INPUT_ONLY_MARKERS = ["# ASK: ", "# ANS: ", "# ENV: "]

CODE_TOKENS = [
    "# CODE:\n",
    "# CMD: ",
    "# Q_HUMAN: ",
    "# Q_ENV: ",
    "# Q_SELF:\n",
    "# ASSERT:\n",
    "# SAY: ",
    "# OBS: ",
    "# TRY:\n",
    "# ERR: ",
    "# FIX:\n",
    "# OUT: ",
    "# RC: ",
    "AssertionError",
    "ZeroDivisionError",
    "SyntaxError",
    "IndexError",
    "ValueError",
    "TypeError",
    "NameError",
    "KeyError",
    "def solve(",
    "assert ",
    "probe_sample.txt",
    "s12_stream.txt",
    "spes_py ",
    "sorted(",
    "return ",
    "lambda ",
    "range(",
    "print(",
    "while ",
    "else:\n",
    "elif ",
    "True",
    "False",
    "None",
    "def ",
    "for ",
    " in ",
    "if ",
    "sum(",
    "len(",
    "min(",
    "max(",
    "abs(",
    "str(",
    "int(",
    "list(",
    "set(",
    "dict(",
    "zip(",
    "enumerate(",
    "wc -l",
    "wc -w",
    "wc -c",
    "sort -r",
    "uniq -c",
    "head -n ",
    "tail -n ",
    "tr a-z A-Z",
    "tr A-Z a-z",
    "cksum",
    "seq ",
    "echo ",
    "cat ",
    "date",
    "cal",
    "rev",
    "cut",
    "nl",
    " | ",
    "    ",
    " == ",
    " != ",
    " <= ",
    " >= ",
    " // ",
    " ** ",
    " -> ",
]

LEAN_TOKENS = [
    "# LEAN:\n",
    "theorem ",
    "lemma ",
    "example ",
    "by\n",
    "Nat",
    "Bool",
    "Prop",
    "rfl",
    "simp",
    "omega",
    "decide",
    "#eval ",
    "#check ",
    ":= ",
]


class CodeOnlyTokenizer:
    def __init__(self, include_lean=False):
        self.include_lean = include_lean
        extra = list(LEAN_TOKENS) if include_lean else []
        self.id_to_tok = list(SPECIAL_TOKENS) + list(INPUT_ONLY_MARKERS) + list(CODE_TOKENS) + extra
        existing = set(self.id_to_tok)
        for code_pt in [9, 10] + list(range(32, 127)):
            ch = chr(code_pt)
            if ch not in existing:
                self.id_to_tok.append(ch)
                existing.add(ch)

        self.byte_tok_start = len(self.id_to_tok)
        for b in range(0x80, 0x100):
            self.id_to_tok.append(f"<B_{b:02X}>")

        self.tok_to_id = {t: i for i, t in enumerate(self.id_to_tok)}
        self.pad_id = self.tok_to_id["<PAD>"]
        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.sep_id = self.tok_to_id["<SEP>"]

        self.code_hdr_id = self.tok_to_id["# CODE:\n"]
        self.cmd_hdr_id = self.tok_to_id["# CMD: "]
        self.qhuman_hdr_id = self.tok_to_id["# Q_HUMAN: "]
        self.qenv_hdr_id = self.tok_to_id["# Q_ENV: "]
        self.qself_hdr_id = self.tok_to_id["# Q_SELF:\n"]
        self.assert_hdr_id = self.tok_to_id["# ASSERT:\n"]
        self.say_hdr_id = self.tok_to_id["# SAY: "]
        self.fix_hdr_id = self.tok_to_id["# FIX:\n"]
        self.lean_hdr_id = self.tok_to_id["# LEAN:\n"] if include_lean else None

        self._multi = sorted(INPUT_ONLY_MARKERS + CODE_TOKENS + extra, key=len, reverse=True)

        n_vocab = len(self.id_to_tok)
        input_marker_ids = [self.tok_to_id[m] for m in INPUT_ONLY_MARKERS]
        # 1. Strict Code-Only output mask (forbids UTF-8 bytes & language headers)
        self.output_allowed = [True] * n_vocab
        for idx in [self.pad_id, self.bos_id, self.qhuman_hdr_id, self.say_hdr_id] + input_marker_ids:
            self.output_allowed[idx] = False
        for idx in range(self.byte_tok_start, n_vocab):
            self.output_allowed[idx] = False

        # 2. Natural-language output mask (for # Q_HUMAN: and # SAY: channels)
        self.lang_allowed = [True] * n_vocab
        for idx in [
            self.pad_id, self.bos_id, self.code_hdr_id, self.cmd_hdr_id,
            self.qhuman_hdr_id, self.qenv_hdr_id, self.qself_hdr_id,
            self.assert_hdr_id, self.say_hdr_id, self.fix_hdr_id,
        ] + ([self.lean_hdr_id] if self.lean_hdr_id is not None else []) + input_marker_ids:
            self.lang_allowed[idx] = False

        # 3. 1-token channel router mask right after # ASK: / # ANS: / # ENV:
        self.router_allowed = [False] * n_vocab
        router_ids = [self.code_hdr_id, self.cmd_hdr_id, self.qhuman_hdr_id, self.qenv_hdr_id, self.assert_hdr_id]
        if self.lean_hdr_id is not None:
            router_ids.append(self.lean_hdr_id)
        for idx in router_ids:
            self.router_allowed[idx] = True

    @property
    def vocab_size(self):
        return len(self.id_to_tok)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [self.bos_id] if add_bos else []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ord(ch) > 127:
                for b in ch.encode("utf-8"):
                    ids.append(self.byte_tok_start + (b - 0x80))
                i += 1
                continue
            matched = None
            for tok in self._multi:
                if text.startswith(tok, i):
                    matched = tok
                    break
            if matched is not None:
                ids.append(self.tok_to_id[matched])
                i += len(matched)
            else:
                if ch in self.tok_to_id:
                    ids.append(self.tok_to_id[ch])
                i += 1
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=True):
        out = []
        byte_buf = bytearray()

        def flush_bytes():
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_tok):
                continue
            if idx >= self.byte_tok_start:
                byte_buf.append(0x80 + (idx - self.byte_tok_start))
                continue
            flush_bytes()
            tok = self.id_to_tok[idx]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        flush_bytes()
        return "".join(out)


if __name__ == "__main__":
    tok = CodeOnlyTokenizer()
    sample = (
        "# ASK: 幫我算平方和\n"
        "# Q_HUMAN: 請問要從 1 算到多少 (n)？\n"
        "# ASK: 幫我算 1 到 5 的平方和\n"
        "# CODE:\nxs = [i * i for i in range(1, 6)]\nprint(sum(xs))\n"
        "# OUT: 55\n# RC: 0\n# SAY: 已完成計算，結果為 55。\n"
    )
    enc = tok.encode(sample, add_bos=True, add_eos=True)
    dec = tok.decode(enc)
    assert dec == sample, f"Roundtrip mismatch: {dec!r} != {sample!r}"
    print(f"vocab_size={tok.vocab_size}, code_out={sum(tok.output_allowed)}, lang_out={sum(tok.lang_allowed)}, dual roundtrip OK ({len(enc)} tokens)")
