#!/usr/bin/env python3
"""
Code-Only Lossless Tokenizer for From-Scratch SPES Code-LM.

Vocabulary consists strictly of:
  - 4 control tokens (<PAD>, <BOS>, <EOS>, <SEP>)
  - Code protocol tags (# OBS:, # CMD:, # TRY:, # ERR:, # FIX:, # OUT:, # RC:)
  - Python & POSIX Shell keywords/operators/filenames
  - Printable ASCII characters + newline/tab (100% lossless round-trip on code)

No human prose vocabulary exists in this tokenizer.
"""

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]

CODE_TOKENS = [
    "# OBS: ",
    "# CMD: ",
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
        self.id_to_tok = list(SPECIAL_TOKENS) + list(CODE_TOKENS)
        existing = set(self.id_to_tok)
        for code_pt in [9, 10] + list(range(32, 127)):
            ch = chr(code_pt)
            if ch not in existing:
                self.id_to_tok.append(ch)
                existing.add(ch)

        self.tok_to_id = {t: i for i, t in enumerate(self.id_to_tok)}
        self.pad_id = self.tok_to_id["<PAD>"]
        self.bos_id = self.tok_to_id["<BOS>"]
        self.eos_id = self.tok_to_id["<EOS>"]
        self.sep_id = self.tok_to_id["<SEP>"]

        # Sort multi-char tokens by descending length for greedy longest-match
        self._multi = sorted(CODE_TOKENS, key=len, reverse=True)

    @property
    def vocab_size(self):
        return len(self.id_to_tok)

    def sanitize_ascii(self, text):
        """Strip any non-ASCII human prose characters; keep pure code ASCII."""
        return "".join(ch for ch in text if ch in ("\n", "\t") or 32 <= ord(ch) <= 126)

    def encode(self, text, add_bos=False, add_eos=False):
        clean = self.sanitize_ascii(text)
        ids = [self.bos_id] if add_bos else []
        i = 0
        n = len(clean)
        while i < n:
            matched = None
            for tok in self._multi:
                if clean.startswith(tok, i):
                    matched = tok
                    break
            if matched is not None:
                ids.append(self.tok_to_id[matched])
                i += len(matched)
            else:
                ch = clean[i]
                if ch in self.tok_to_id:
                    ids.append(self.tok_to_id[ch])
                i += 1
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=True):
        out = []
        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_tok):
                continue
            tok = self.id_to_tok[idx]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        return "".join(out)


if __name__ == "__main__":
    tok = CodeOnlyTokenizer()
    sample = "# OBS: task=sum_sq n=5\n# TRY:\nxs = [i * i for i in range(1, 6)]\nprint(sum(xs))\n# OUT: 55\n# RC: 0\n"
    enc = tok.encode(sample, add_bos=True, add_eos=True)
    dec = tok.decode(enc)
    assert dec == sample, f"Roundtrip mismatch: {dec!r} != {sample!r}"
    print(f"vocab_size={tok.vocab_size}, chars={len(sample)} -> tokens={len(enc)} (roundtrip OK)")
