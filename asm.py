#!/usr/bin/env python3
"""Two-pass assembler for the SPES-32 custom architecture."""

import re
import struct
import sys

OPCODES = {
    "NOP": 0x00,
    "HLT": 0x01,
    "MOV": 0x02,
    "LDI": 0x03,
    "ADD": 0x04,
    "ADDI": 0x05,
    "SUB": 0x06,
    "MUL": 0x07,
    "AND": 0x08,
    "OR": 0x09,
    "XOR": 0x0A,
    "SHL": 0x0B,
    "SHR": 0x0C,
    "CMP": 0x0D,
    "CMPI": 0x0E,
    "LD": 0x10,
    "ST": 0x11,
    "LDB": 0x12,
    "STB": 0x13,
    "PUSH": 0x14,
    "POP": 0x15,
    "JMP": 0x16,
    "JEQ": 0x17,
    "JNE": 0x18,
    "JLT": 0x19,
    "JGT": 0x1A,
    "CALL": 0x1B,
    "RET": 0x1C,
    "SYSCALL": 0x1D,
    "IRET": 0x1E,
    "STI": 0x1F,
    "CLI": 0x20,
}


def strip_comment(line: str) -> str:
    in_str = False
    in_chr = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"' and not in_chr:
            if i == 0 or line[i - 1] != '\\':
                in_str = not in_str
        elif c == "'" and not in_str:
            if i == 0 or line[i - 1] != '\\':
                in_chr = not in_chr
        elif not in_str and not in_chr:
            if c == ';':
                return line[:i]
            if c == '/' and i + 1 < len(line) and line[i + 1] == '/':
                return line[:i]
        i += 1
    return line


def parse_reg(tok: str) -> int:
    t = tok.strip().upper()
    if t == "SP":
        return 15
    if t.startswith("R") and t[1:].isdigit():
        idx = int(t[1:])
        if 0 <= idx <= 15:
            return idx
    raise ValueError(f"Invalid register: {tok}")


def parse_imm(tok: str, labels: dict, allow_unresolved: bool = False) -> int:
    t = tok.strip()
    if t in labels:
        return labels[t]
    if t.startswith("'") and t.endswith("'") and len(t) >= 3:
        inner = bytes(t[1:-1], "utf-8").decode("unicode_escape")
        if len(inner) != 1:
            raise ValueError(f"Invalid char literal: {tok}")
        return ord(inner)
    try:
        return int(t, 0)
    except ValueError:
        if allow_unresolved:
            return 0
        raise ValueError(f"Unknown symbol or immediate: {tok}")


def parse_mem(tok: str, labels: dict, allow_unresolved: bool = False):
    t = tok.strip()
    if not (t.startswith("[") and t.endswith("]")):
        raise ValueError(f"Invalid memory operand: {tok}")
    inner = t[1:-1].strip()
    m = re.match(r'^([A-Za-z0-9_]+)\s*([+-])\s*(.+)$', inner)
    if m:
        rs = parse_reg(m.group(1))
        off = parse_imm(m.group(3), labels, allow_unresolved)
        if m.group(2) == "-":
            off = -off
        return rs, off
    return parse_reg(inner), 0


def split_args(arg_str: str) -> list:
    args = []
    cur = []
    in_chr = False
    in_brk = False
    for i, c in enumerate(arg_str):
        if c == "'" and (i == 0 or arg_str[i - 1] != '\\'):
            in_chr = not in_chr
        elif c == '[' and not in_chr:
            in_brk = True
        elif c == ']' and not in_chr:
            in_brk = False
        elif c == ',' and not in_chr and not in_brk:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(c)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def encode_inst(op_name: str, args: list, labels: dict, pass1: bool) -> int:
    op = OPCODES[op_name]
    rd = rs1 = rs2 = imm = 0

    if op_name in ("NOP", "HLT", "RET", "SYSCALL", "IRET", "STI", "CLI"):
        if args:
            raise ValueError(f"{op_name} takes no arguments")
    elif op_name in ("PUSH", "POP"):
        if len(args) != 1:
            raise ValueError(f"{op_name} takes 1 register")
        rd = parse_reg(args[0])
    elif op_name == "MOV":
        rd = parse_reg(args[0])
        rs1 = parse_reg(args[1])
    elif op_name == "LDI":
        rd = parse_reg(args[0])
        imm = parse_imm(args[1], labels, pass1)
    elif op_name in ("ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SHR"):
        rd = parse_reg(args[0])
        rs1 = parse_reg(args[1])
        rs2 = parse_reg(args[2])
    elif op_name == "ADDI":
        rd = parse_reg(args[0])
        rs1 = parse_reg(args[1])
        imm = parse_imm(args[2], labels, pass1)
    elif op_name == "CMP":
        rs1 = parse_reg(args[0])
        rs2 = parse_reg(args[1])
    elif op_name == "CMPI":
        rd = parse_reg(args[0])
        imm = parse_imm(args[1], labels, pass1)
    elif op_name in ("LD", "LDB"):
        rd = parse_reg(args[0])
        rs1, imm = parse_mem(args[1], labels, pass1)
    elif op_name in ("ST", "STB"):
        rs1, imm = parse_mem(args[0], labels, pass1)
        rd = parse_reg(args[1])
    elif op_name in ("JMP", "JEQ", "JNE", "JLT", "JGT", "CALL"):
        imm = parse_imm(args[0], labels, pass1)
    else:
        raise ValueError(f"Unhandled opcode: {op_name}")

    if op_name in ("ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SHR", "CMP"):
        imm_field = (rs2 & 0xF) << 14
    else:
        imm_field = imm & 0x3FFFF

    return ((op & 0x3F) << 26) | ((rd & 0xF) << 22) | ((rs1 & 0xF) << 18) | imm_field


def parse_asciz(arg: str) -> bytes:
    arg = arg.strip()
    if not (arg.startswith('"') and arg.endswith('"')):
        raise ValueError(f"Invalid .asciz string: {arg}")
    raw = arg[1:-1]
    decoded = bytes(raw, "utf-8").decode("unicode_escape").encode("utf-8")
    return decoded + b"\x00"


def assemble(src_path: str, out_path: str):
    with open(src_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    labels = {}
    mem = bytearray(65536)
    max_addr = 0

    for pass_num in (1, 2):
        pc = 0
        for lineno, raw_line in enumerate(lines, 1):
            line = strip_comment(raw_line).strip()
            if not line:
                continue

            # Handle labels
            while ":" in line:
                # Make sure ':' isn't inside a string literal
                q_idx = line.find('"')
                c_idx = line.find(":")
                if q_idx != -1 and q_idx < c_idx:
                    break
                lbl = line[:c_idx].strip()
                if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', lbl):
                    raise ValueError(f"Line {lineno}: invalid label '{lbl}'")
                if pass_num == 1:
                    if lbl in labels:
                        raise ValueError(f"Line {lineno}: duplicate label '{lbl}'")
                    labels[lbl] = pc
                line = line[c_idx + 1 :].strip()
                if not line:
                    break

            if not line:
                continue

            parts = line.split(None, 1)
            mnemonic = parts[0]
            rest = parts[1].strip() if len(parts) > 1 else ""

            try:
                if mnemonic == ".org":
                    pc = parse_imm(rest, labels, pass_num == 1)
                elif mnemonic == ".word":
                    val = parse_imm(rest, labels, pass_num == 1) & 0xFFFFFFFF
                    if pass_num == 2:
                        struct.pack_into("<I", mem, pc, val)
                    pc += 4
                elif mnemonic == ".asciz":
                    data = parse_asciz(rest)
                    if pass_num == 2:
                        mem[pc : pc + len(data)] = data
                    pc += len(data)
                elif mnemonic == ".space":
                    n = parse_imm(rest, labels, pass_num == 1)
                    pc += n
                elif mnemonic.upper() in OPCODES:
                    if pc % 4 != 0:
                        raise ValueError(f"Unaligned instruction at 0x{pc:04X}")
                    args = split_args(rest) if rest else []
                    word = encode_inst(mnemonic.upper(), args, labels, pass_num == 1)
                    if pass_num == 2:
                        struct.pack_into("<I", mem, pc, word)
                    pc += 4
                else:
                    raise ValueError(f"Unknown instruction or directive '{mnemonic}'")
            except Exception as e:
                raise RuntimeError(f"Line {lineno} ({raw_line.strip()}): {e}") from e

            if pc > max_addr:
                max_addr = pc

    with open(out_path, "wb") as f:
        f.write(mem[:max_addr])
    print(f"Assembled {src_path} -> {out_path} ({max_addr} bytes, {len(labels)} labels)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.spes> <output.bin>", file=sys.stderr)
        sys.exit(1)
    assemble(sys.argv[1], sys.argv[2])
