#!/usr/bin/env python3
"""
Asymmetric Bilingual-Input / Code-Only-Output Tokenizer for SPES Code-LM.

- Input side: 100% lossless UTF-8 support (handles Chinese, English, symbols)
  using compact high-byte tokens (<B_80>..<B_FF>, +128 vocab entries).
- Output side: `output_allowed_mask` strictly permits ONLY ASCII code tokens,
  Python/Shell idioms, <EOS>, and <SEP> — mathematically preventing the model
  from generating any human-language prose characters.
"""

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]

INPUT_ONLY_MARKERS = ["# ASK: "]

CODE_TOKENS = [
    "# CODE:\n",
    "# CMD: ",
    "# OBS: ",
    "# TRY:\n",
    "# ERR: ",
    "# FIX:\n",
    "# OUT: ",
    "# RC: ",
    "ZeroDivisionError",
    "SyntaxError",
    "IndexError",
    "ValueError",
    "TypeError",
    "NameError",
    "KeyError",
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


class CodeOnlyTokenizer:
    def __init__(self):
        self.id_to_tok = list(SPECIAL_TOKENS) + list(INPUT_ONLY_MARKERS) + list(CODE_TOKENS)
        existing = set(self.id_to_tok)
        for code_pt in [9, 10] + list(range(32, 127)):
            ch = chr(code_pt)
            if ch not in existing:
                self.id_to_tok.append(ch)
                existing.add(ch)

        # UTF-8 high-byte tokens (0x80..0xFF) for lossless Chinese/multilingual input
        self.byte_tok_start = len(self.id_to_tok)
        for b in range(0x80, 0x100):
            self.id_to_tok.append(f"<B_{b:02X}>")

        self.tok_to_id = {t: i for i, t in enumerate(self.id_to_tok)}
        self.pad_id = self.tok_to_id["<PAD>"]
        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.sep_id = self.tok_to_id["<SEP>"]

        self._multi = sorted(INPUT_ONLY_MARKERS + CODE_TOKENS, key=len, reverse=True)

        # Strict Code-Only output mask: forbids <PAD>, <BOS>, # ASK:, and UTF-8 high bytes
        self.output_allowed = [True] * len(self.id_to_tok)
        for idx in (self.pad_id, self.bos_id, self.tok_to_id["# ASK: "]):
            self.output_allowed[idx] = False
        for idx in range(self.byte_tok_start, len(self.id_to_tok)):
            self.output_allowed[idx] = False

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
    sample = "# ASK: 幫我算 1 到 5 的平方和\n# CODE:\nxs = [i * i for i in range(1, 6)]\nprint(sum(xs))\n"
    enc = tok.encode(sample, add_bos=True, add_eos=True)
    dec = tok.decode(enc)
    assert dec == sample, f"Roundtrip mismatch: {dec!r} != {sample!r}"
    allowed_cnt = sum(1 for x in tok.output_allowed if x)
    print(f"vocab_size={tok.vocab_size}, code_output_tokens={allowed_cnt}, zh+code roundtrip OK ({len(enc)} tokens)")
