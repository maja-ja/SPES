#!/usr/bin/env python3
"""
SPES Era-2 Offline Experimental & Information-Geometry Pipeline (M179).

Covers:
  - M110: zlib/LZ77 compression ratio evolution of 4096-byte field_mem
  - M131: Lyapunov 1-bit butterfly Hamming divergence curve (out of 32,768 bits)
  - M132/M150/M151/M152: Edge-of-Chaos thermostat (cooling chaos & melting crystals)
  - M154: 16x16 Bit-Flip Heatmap analysis & UART 'h' map output
  - M159: Spatial hemisphere isolation barrier ('b') & secondary fusion
  - M161/M162/M174: Bit/byte Mutual Information, East/South directional asymmetry,
                    & cross-wall causal decoupling test
  - M169/M182/M188: Convergent opcode distribution & SHA-256 state fingerprints
"""

import hashlib
import math
import os
import struct
import subprocess
import sys
import zlib
from collections import Counter

SNAP_SIZE = 65664
MEM_OFFSET = 124
FIELD_ADDR = 0x5000
FIELD_SIZE = 4096
ENERGY_ADDR = 0x6000
HEAT_ADDR = 0x6800

OP_NAMES = {
    0: "H0--", 1: "H0++", 2: "H1--", 3: "H1++",
    4: "*H0++", 5: "*H0--", 6: "*H1=*H0", 7: "*H0=*H1",
    8: "[", 9: "]",
}


def run_until_gen(args, target_gen, init_bytes=b"", mid_events=None, capture_all=False):
    """Run ./vm interactively until Gen >= target_gen, then send 'q'."""
    mid_events = sorted(mid_events or [], key=lambda x: x[0])
    idx = 0
    proc = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if init_bytes:
        proc.stdin.write(init_bytes)
        proc.stdin.flush()

    gen_lines = []
    all_lines = []
    sent_q = False
    while True:
        raw = proc.stdout.readline()
        if not raw:
            break
        line = raw.decode(errors="replace").rstrip("\r\n")
        if capture_all:
            all_lines.append(line)
        if line.startswith("Gen "):
            gen_lines.append(line)
            try:
                g = int(line.split()[1])
            except Exception:
                g = -1
            while idx < len(mid_events) and g >= mid_events[idx][0]:
                proc.stdin.write(mid_events[idx][1])
                proc.stdin.flush()
                idx += 1
            if g >= target_gen and not sent_q:
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
                sent_q = True
    rc = proc.wait(timeout=30)
    return rc, gen_lines, all_lines


def read_snapshot(path):
    """Extract field_mem (4096B), energy_map (256 u32), flip_heat (256 u32) from snapshot."""
    with open(path, "rb") as f:
        blob = f.read()
    assert len(blob) == SNAP_SIZE, f"Unexpected snapshot size {len(blob)} != {SNAP_SIZE}"
    f_off = MEM_OFFSET + FIELD_ADDR
    e_off = MEM_OFFSET + ENERGY_ADDR
    h_off = MEM_OFFSET + HEAT_ADDR
    field = blob[f_off : f_off + FIELD_SIZE]
    energies = struct.unpack("<256I", blob[e_off : e_off + 1024])
    heat = struct.unpack("<256I", blob[h_off : h_off + 1024])
    return field, energies, heat, blob


def slot_word0(field, slot):
    off = slot * 16
    return struct.unpack("<I", field[off : off + 4])[0]


def shannon_entropy_bits(seq):
    n = len(seq)
    if n == 0:
        return 0.0
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def mutual_information_bits(pairs):
    """Compute exact Shannon Mutual Information I(X;Y) in bits for (x, y) pairs."""
    n = len(pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    mi = 0.0
    for (x, y), c in cxy.items():
        pxy = c / n
        px = cx[x] / n
        py = cy[y] / n
        mi += pxy * math.log2(pxy / (px * py))
    return mi


def slot_signatures(field):
    """Same FNV/additive word0 signature representation per slot (first 4 bytes of each 16B cell)."""
    return [field[i * 16 : i * 16 + 16] for i in range(256)]


def field_stats(field):
    """Compute compression ratio (M110), active opcode share (M182), and SHA-256 prefix (M188)."""
    comp_len = len(zlib.compress(field, level=9))
    comp_ratio = comp_len / len(field)
    nibbles = [b & 0xF for b in field]
    active_ops = sum(1 for op in nibbles if op <= 9)
    active_pct = 100.0 * active_ops / len(nibbles)
    op_counts = Counter(nibbles)
    top3 = ", ".join(
        f"{OP_NAMES.get(op, f'NOP({op})')}:{100.0*cnt/len(nibbles):.1f}%"
        for op, cnt in op_counts.most_common(3)
    )
    digest = hashlib.sha256(field).hexdigest()[:16]
    cells = slot_signatures(field)
    uniq = len(set(cells))
    dom_cnt = Counter(cells).most_common(1)[0][1]
    return {
        "comp_bytes": comp_len,
        "comp_ratio": comp_ratio,
        "active_pct": active_pct,
        "top3_ops": top3,
        "sha256": digest,
        "uniq": uniq,
        "dom_cnt": dom_cnt,
    }


_POPCNT8 = [bin(i).count("1") for i in range(256)]


def hamming_bits(a, b):
    return sum(_POPCNT8[x ^ y] for x, y in zip(a, b))


def exp_compression_and_convergence():
    print("\n=== [M110 / M169 / M182 / M188] Compression, Opcode Emergence & Convergence ===")
    snaps = []
    for seed, gen in [(42, 8192), (42, 65536), (42, 131072), (101, 131072), (777, 131072)]:
        p = f"/tmp/spes_s{seed}_g{gen}.bin"
        snaps.append(p)
        if os.path.exists(p):
            os.unlink(p)
        rc, lines, _ = run_until_gen(["./vm", "-s", str(seed), "-D", p, "spes.bin"], gen)
        assert rc == 0
        field, energies, heat, _ = read_snapshot(p)
        st = field_stats(field)
        print(
            f"seed={seed:3d} {lines[-1].split(' | ')[0]:10s} | "
            f"zlib={st['comp_bytes']:4d}/4096 ({st['comp_ratio']:.3f}) | "
            f"activeOps={st['active_pct']:5.1f}% [{st['top3_ops']}] | "
            f"sha={st['sha256']} | Uniq={st['uniq']:3d} Dom={st['dom_cnt']:3d}"
        )
    for p in snaps:
        if os.path.exists(p):
            os.unlink(p)


def exp_lyapunov_and_heatmap():
    print("\n=== [M131 / M154] Lyapunov 1-Bit Butterfly Divergence & Bit-Flip Heatmap ===")
    base_snap = "/tmp/spes_lyap_base.bin"
    a_snap = "/tmp/spes_lyap_a.bin"
    b_snap = "/tmp/spes_lyap_b.bin"
    for p in (base_snap, a_snap, b_snap):
        if os.path.exists(p):
            os.unlink(p)

    rc, l_base, all_out = run_until_gen(
        ["./vm", "-s", "42", "-D", base_snap, "spes.bin"],
        65536,
        mid_events=[(65536, b"h")],
        capture_all=True,
    )
    assert rc == 0
    print(f"Base @ {l_base[-1].split(' | ')[0]}: {l_base[-1]}")
    # Print UART 'h' heatmap snippet (M154)
    hm_idx = [i for i, l in enumerate(all_out) if "Bit-Flip Heatmap" in l]
    if hm_idx:
        start = hm_idx[-1]
        print("M154 UART Heatmap (first 4 rows shown + cold/hot stats from binary):")
        for r in all_out[start : start + 5]:
            print("  " + r)

    field_0, energies_0, heat_0, blob_0 = read_snapshot(base_snap)
    cold = sum(1 for h in heat_0 if h == 0)
    print(f"M154 Binary Heat stats: min={min(heat_0)} max={max(heat_0)} avg={sum(heat_0)/256:.1f} zero_cells={cold}/256")

    # Clone and flip 1 bit in slot 0x88 (0x5880) so global Rule (field[0]&3) stays identical
    flip_off = MEM_OFFSET + FIELD_ADDR + 0x880
    blob_b0 = bytearray(blob_0)
    blob_b0[flip_off] ^= 0x01
    with open(a_snap, "wb") as f:
        f.write(blob_0)
    with open(b_snap, "wb") as f:
        f.write(blob_b0)

    print("1-bit flip @ 0x5880 (same Rule; measuring delta_bits / 32768):")
    prev_h = 1
    for target in (65536 + 8192, 65536 + 16384, 65536 + 32768, 65536 + 65536):
        sa = f"/tmp/spes_lyap_a_{target}.bin"
        sb = f"/tmp/spes_lyap_b_{target}.bin"
        rc_a, la, _ = run_until_gen(["./vm", "-L", a_snap, "-D", sa], target)
        rc_b, lb, _ = run_until_gen(["./vm", "-L", b_snap, "-D", sb], target)
        assert rc_a == 0 and rc_b == 0
        fa, _, _, _ = read_snapshot(sa)
        fb, _, _, _ = read_snapshot(sb)
        hd = hamming_bits(fa, fb)
        slot_diff = sum(1 for i in range(256) if fa[i*16:(i+1)*16] != fb[i*16:(i+1)*16])
        print(f"  [Ordered Mut=1/128] +{(target-65536):5d} gens: Hamming={hd:5d}/32768 ({100.0*hd/32768:5.2f}%) | DivergedCells={slot_diff:3d}/256")
        os.unlink(sa)
        os.unlink(sb)

    print("1-bit flip @ 0x5880 in Chaotic regime (Mut=1/8):")
    for target in (65536 + 8192, 65536 + 16384):
        sa = f"/tmp/spes_lyap_ca_{target}.bin"
        sb = f"/tmp/spes_lyap_cb_{target}.bin"
        rc_a, _, _ = run_until_gen(["./vm", "-L", a_snap, "-D", sa], target, init_bytes=b"++++")
        rc_b, _, _ = run_until_gen(["./vm", "-L", b_snap, "-D", sb], target, init_bytes=b"++++")
        assert rc_a == 0 and rc_b == 0
        fa, _, _, _ = read_snapshot(sa)
        fb, _, _, _ = read_snapshot(sb)
        hd = hamming_bits(fa, fb)
        slot_diff = sum(1 for i in range(256) if fa[i*16:(i+1)*16] != fb[i*16:(i+1)*16])
        print(f"  [Chaotic Mut=1/8  ] +{(target-65536):5d} gens: Hamming={hd:5d}/32768 ({100.0*hd/32768:5.2f}%) | DivergedCells={slot_diff:3d}/256")
        os.unlink(sa)
        os.unlink(sb)

    for p in (base_snap, a_snap, b_snap):
        if os.path.exists(p):
            os.unlink(p)


def exp_eoc_thermostat():
    print("\n=== [M132 / M150 / M151 / M152] Edge-of-Chaos Thermostat ===")
    # Start -s 42 at high mutation ('+++++' -> Mut: 1/4, chaos H ~ 7.1), then turn on 'e' (EoC: 1)
    rc, lines, _ = run_until_gen(
        ["./vm", "-s", "42", "spes.bin"],
        163840,
        init_bytes=b"+++++",
        mid_events=[(32768, b"e")],
    )
    assert rc == 0
    for l in lines:
        if any(tag in l for tag in ("Gen 8192 ", "Gen 32768 ", "Gen 40960 ", "Gen 65536 ", "Gen 98304 ", "Gen 131072 ", "Gen 163840 ")):
            print("  [Chaos->EoC] " + l)

    # Also test Crystal->Melt ('----' -> Mut: 1/2048 low-H crystal, then 'e' to melt back to EoC)
    rc2, lines2, _ = run_until_gen(
        ["./vm", "-s", "42", "spes.bin"],
        163840,
        init_bytes=b"",
        mid_events=[(65536, b"----"), (98304, b"e")],
    )
    assert rc2 == 0
    for l in lines2:
        if any(tag in l for tag in ("Gen 65536 ", "Gen 98304 ", "Gen 106496 ", "Gen 131072 ", "Gen 163840 ")):
            print("  [Crys ->EoC] " + l)


def exp_spatial_barrier_and_mi():
    print("\n=== [M159 / M161 / M162] Allopatric Spatial Isolation, Fusion & Mutual Information ===")
    iso_snap = "/tmp/spes_iso.bin"
    fuse_snap = "/tmp/spes_fuse.bin"
    for p in (iso_snap, fuse_snap):
        if os.path.exists(p):
            os.unlink(p)

    # Phase 1: Isolated evolution (x<8 vs x>=8) for 98,304 generations
    rc1, l1, _ = run_until_gen(
        ["./vm", "-s", "42", "-D", iso_snap, "spes.bin"],
        98304,
        init_bytes=b"b",
    )
    assert rc1 == 0
    f_iso, e_iso, _, _ = read_snapshot(iso_snap)
    west_cells = [f_iso[(y * 16 + x) * 16 : (y * 16 + x) * 16 + 16] for y in range(16) for x in range(8)]
    east_cells = [f_iso[(y * 16 + x) * 16 : (y * 16 + x) * 16 + 16] for y in range(16) for x in range(8, 16)]
    w_top, w_cnt = Counter(west_cells).most_common(1)[0]
    e_top, e_cnt = Counter(east_cells).most_common(1)[0]
    w_e = sum(e_iso[y * 16 + x] for y in range(16) for x in range(8))
    e_e = sum(e_iso[y * 16 + x] for y in range(16) for x in range(8, 16))

    # Measure byte0 Mutual Information intra-hemisphere vs cross-barrier (x=7 <-> x=8)
    w0 = [slot_word0(f_iso, i) & 0xFF for i in range(256)]
    intra_pairs = [(w0[y * 16 + x], w0[y * 16 + (x + 1)]) for y in range(16) for x in range(16) if x not in (7, 15)]
    wall_pairs = [(w0[y * 16 + 7], w0[y * 16 + 8]) for y in range(16)] + [(w0[y * 16 + 15], w0[y * 16 + 0]) for y in range(16)]
    mi_intra = mutual_information_bits(intra_pairs)
    mi_wall = mutual_information_bits(wall_pairs)
    w_exact_match = sum(1 for a, b in wall_pairs if a == b)
    i_exact_match = sum(1 for a, b in intra_pairs if a == b)

    print(f"Phase 1 Isolated @ {l1[-1]}")
    print(
        f"  West(x<8):  Uniq={len(set(west_cells)):3d}/128 Dom={w_cnt:3d}/128 Top={w_top[:4].hex()} Energy={w_e}"
    )
    print(
        f"  East(x>=8): Uniq={len(set(east_cells)):3d}/128 Dom={e_cnt:3d}/128 Top={e_top[:4].hex()} Energy={e_e}"
    )
    print(f"  Same top species across wall? {w_top == e_top}")
    print(
        f"  M161/M162 Intra-hemisphere exact-byte0={100*i_exact_match/len(intra_pairs):.1f}% I(X;Y)={mi_intra:.3f} bits | "
        f"Cross-wall(7<->8,15<->0) exact-byte0={100*w_exact_match/len(wall_pairs):.1f}% I(X;Y)={mi_wall:.3f} bits"
    )

    # Phase 2: Tear down wall ('b' again -> Wall: 0) and evolve 65,536 gens
    rc2, l2, _ = run_until_gen(
        ["./vm", "-L", iso_snap, "-D", fuse_snap],
        98304 + 65536,
        init_bytes=b"b",
    )
    assert rc2 == 0
    f_fuse, e_fuse, _, _ = read_snapshot(fuse_snap)
    west2 = [f_fuse[(y * 16 + x) * 16 : (y * 16 + x) * 16 + 16] for y in range(16) for x in range(8)]
    east2 = [f_fuse[(y * 16 + x) * 16 : (y * 16 + x) * 16 + 16] for y in range(16) for x in range(8, 16)]
    wf0 = [slot_word0(f_fuse, i) & 0xFF for i in range(256)]
    wall_pairs2 = [(wf0[y * 16 + 7], wf0[y * 16 + 8]) for y in range(16)] + [(wf0[y * 16 + 15], wf0[y * 16 + 0]) for y in range(16)]
    w_exact2 = sum(1 for a, b in wall_pairs2 if a == b)
    print(f"Phase 2 Re-fused (+65536 gens) @ {l2[-1]}")
    print(
        f"  West Dom={Counter(west2).most_common(1)[0][0][:4].hex()} ({Counter(west2).most_common(1)[0][1]}/128) | "
        f"East Dom={Counter(east2).most_common(1)[0][0][:4].hex()} ({Counter(east2).most_common(1)[0][1]}/128) | "
        f"Cross-wall exact-byte0={100*w_exact2/len(wall_pairs2):.1f}% I(X;Y)={mutual_information_bits(wall_pairs2):.3f} bits"
    )

    for p in (iso_snap, fuse_snap):
        if os.path.exists(p):
            os.unlink(p)


if __name__ == "__main__":
    exp_compression_and_convergence()
    exp_lyapunov_and_heatmap()
    exp_eoc_thermostat()
    exp_spatial_barrier_and_mi()
