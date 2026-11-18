#!/usr/bin/env python3
"""
M301 Pure-Code Adversarial Arena: Questioner <-> Solver Co-Evolution.

Both agents are initialized from the trained SpesCodeGPT checkpoint and
communicate strictly inside code_only_allowed (0% human prose):
  - Questioner emits `# Q_SELF:` challenges (# TASK, # PUB, # EDGE, # REF)
    validated for truthfulness by executing `# REF` against `# PUB` + `# EDGE`.
  - Solver receives ONLY `# TASK` + `# PUB`, generates `# CODE:\n`, and if it
    breaks on Questioner's hidden `# EDGE:` assertion, runs `# TRY -> # ERR -> # FIX`.
  - Both agents update via KL-anchored GRPO; evaluates Solver Before vs After Arena
    on held-out hidden edge-case tasks and writes match transcripts.
"""

import argparse
import copy
import json
import math
import os
import random
import re
import time
import urllib.request

import torch
import torch.nn.functional as F

from code_lm import SpesCodeGPT, build_masks, extract_code_block, load_spes_checkpoint
from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import run_py_verified
from resource_guard import enforce_arena_budget, mps_job_lock


def spes_entropy_bytes(seed=42):
    """M701: Sample deterministic non-linear SPES bitfield bytes from spes.bin (or fallback RNG)."""
    spes_path = os.path.join(os.path.dirname(__file__), "spes.bin")
    if os.path.exists(spes_path):
        data = open(spes_path, "rb").read()
        if len(data) >= 256:
            ring = []
            acc = seed & 0xFF
            for idx in range(0, min(len(data), 4096), 64):
                acc = (acc ^ data[idx] ^ ((data[idx + 17] + idx) & 0xFF)) & 0xFF
                ring.append(acc)
            return ring
    r = random.Random(seed)
    return [r.randint(0, 255) for _ in range(64)]


def spes_live_petri_entropy(seed=42):
    """Read live SPES Petri Dish (:8765) bitfield entropy when reachable, else spes.bin."""
    try:
        raw = urllib.request.urlopen("http://127.0.0.1:8765/api/state", timeout=0.35).read().decode()
        st = json.loads(raw)
        grid = st.get("wavefront") or st.get("heatmap") or []
        flat = [int(v) & 0xFF for row in grid for v in (row if isinstance(row, list) else [row])]
        if flat:
            ring = [(flat[i % len(flat)] ^ ((i * 31 + seed) & 0xFF)) & 0xFF for i in range(64)]
            ones = sum(bin(b).count("1") for b in ring)
            p = max(1e-6, min(1.0 - 1e-6, ones / (len(ring) * 8)))
            bits = round(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)), 4)
            return {"source": "live_petri_8765", "shannon_bits": bits, "ticks": st.get("ticks", 0), "ring": ring}
    except Exception:
        pass
    ring = spes_entropy_bytes(seed)
    ones = sum(bin(b).count("1") for b in ring)
    p = max(1e-6, min(1.0 - 1e-6, ones / (len(ring) * 8)))
    bits = round(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)), 4)
    return {"source": "spes_bin", "shannon_bits": bits, "ticks": 0, "ring": ring}


def synthesize_living_stdlib(records, out_path="/tmp/spes_code_lm/living_stdlib.py"):
    """M336 Living Stdlib: materialize verified Arena functions + compositional asserts into .py."""
    by_name = {}
    for rec in records:
        if not rec.get("passed"):
            continue
        task = rec.get("task", "")
        code = (rec.get("fix") or rec.get("solver_r1") or "").strip()
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", task)
        if not m or "def solve(" not in code:
            continue
        fn_name = f"spes_{m.group(1)}"
        renamed = re.sub(r"\bdef\s+solve\b", f"def {fn_name}", code, count=1)
        pub_a = re.sub(r"\bsolve\s*\(", f"{fn_name}(", rec["pub"])
        edge_a = re.sub(r"\bsolve\s*\(", f"{fn_name}(", rec["edge"])
        by_name[fn_name] = {"code": renamed, "asserts": [pub_a, edge_a]}

    lines = [
        '"""Auto-evolved Living Stdlib distilled from M301 Questioner <-> Solver Arena."""',
        "",
    ]
    for fn_name in sorted(by_name):
        lines.append(by_name[fn_name]["code"])
        lines.append("")
    lines.append("# Self-verification assertions (public + hidden adversarial edge cases):")
    for fn_name in sorted(by_name):
        for a in by_name[fn_name]["asserts"]:
            lines.append(a)

    # Level-2 Compositional cross-function synthesis tests
    comp_tests = []
    if "spes_sq_sum" in by_name and "spes_max_safe" in by_name:
        comp_tests.append("assert spes_max_safe([spes_sq_sum(2), spes_sq_sum(3)]) == 14")
    if "spes_sq_sum" in by_name and "spes_rev_str" in by_name:
        comp_tests.append("assert spes_rev_str(str(spes_sq_sum(4))) == '03'")
    if "spes_safe_div" in by_name and "spes_sq_sum" in by_name and "spes_max_safe" in by_name:
        comp_tests.append("assert spes_safe_div(spes_sq_sum(3), spes_max_safe([])) == 0")
        comp_tests.append("assert spes_safe_div(spes_sq_sum(4), spes_max_safe([2, 5])) == 6")
    if "spes_add_ints" in by_name and "spes_sq_sum" in by_name and "spes_max_safe" in by_name:
        comp_tests.append("assert spes_add_ints([spes_sq_sum(0), str(spes_max_safe([3, 7]))]) == 7")
    if comp_tests:
        lines.append("")
        lines.append("# Level-2 Compositional pipeline checks:")
        lines.extend(comp_tests)

    src = "\n".join(lines) + "\n"
    _, rc, err, _ = run_py_verified(src)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if rc == 0:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(src)
    return {
        "ok": (rc == 0),
        "err": err,
        "path": out_path,
        "functions": sorted(by_name.keys()),
        "compositional_checks": len(comp_tests),
        "source": src,
    }


def parse_questioner_challenge(raw_text):
    """Parse Questioner output into {task, pub, edge, ref} blocks."""
    task, pub, edge = "", "", ""
    ref_lines = []
    in_ref = False
    for ln in raw_text.splitlines():
        if ln.startswith("# TASK:"):
            task = ln.split("# TASK:", 1)[1].strip()
            in_ref = False
        elif ln.startswith("# PUB:"):
            pub = ln.split("# PUB:", 1)[1].strip()
            in_ref = False
        elif ln.startswith("# EDGE:"):
            edge = ln.split("# EDGE:", 1)[1].strip()
            in_ref = False
        elif ln.startswith("# REF:"):
            in_ref = True
        elif ln.startswith(("# Q_SELF:", "# CODE:", "# TRY:", "# ERR:", "# FIX:", "# SAY:", "# ASK:")):
            in_ref = False
        elif in_ref:
            ref_lines.append(ln)
    ref = "\n".join(ref_lines).strip()
    return {"task": task, "pub": pub, "edge": edge, "ref": ref}


def verify_questioner_challenge(ch):
    """A valid challenge must define solve(), pass # PUB + # EDGE, and be strictly Python."""
    if not (ch["task"] and ch["pub"].startswith("assert ") and ch["edge"].startswith("assert ") and "def solve(" in ch["ref"]):
        return False
    if ch["pub"] == ch["edge"]:
        return False
    _, rc, _, _ = run_py_verified(ch["ref"], assert_code=f"{ch['pub']}\n{ch['edge']}")
    return rc == 0


def solve_with_repair(solver, tok, task, pub, edge, device, code_mask, temperature=0.0, allow_repair=True):
    """Run Solver on (# TASK, # PUB) ONLY, test against (# PUB + # EDGE), and optionally self-repair."""
    solver.eval()
    stop_base = (tok.eos_id, tok.sep_id)
    s_prompt = f"# Q_SELF:\n# TASK: {task}\n# PUB: {pub}\n# CODE:\n"
    p_ids = tok.encode(s_prompt, add_bos=True, add_eos=False)
    x = torch.tensor([p_ids], dtype=torch.long, device=device)
    out_ids = solver.generate(x, max_new_tokens=64, temperature=temperature, stop_ids=stop_base, output_mask=code_mask)
    seq1 = out_ids[0].tolist()
    code1 = extract_code_block(tok.decode(seq1[len(p_ids) :], skip_special=True))

    _, rc1, err1, _ = run_py_verified(code1, assert_code=f"{pub}\n{edge}")
    if rc1 == 0:
        return {"passed": True, "round1": True, "code": code1, "fix_code": "", "err": None, "p_len": len(p_ids), "seq": seq1}

    if not allow_repair:
        return {"passed": False, "round1": False, "code": code1, "fix_code": "", "err": err1 or "Error", "p_len": len(p_ids), "seq": seq1}

    err_name = err1 or "AssertionError"
    fix_prompt = f"# Q_SELF:\n# TASK: {task}\n# PUB: {pub}\n# EDGE: {edge}\n# TRY:\n{code1}\n# ERR: {err_name}\n# FIX:\n"
    f_ids = tok.encode(fix_prompt, add_bos=True, add_eos=False)
    fx = torch.tensor([f_ids], dtype=torch.long, device=device)
    f_out = solver.generate(fx, max_new_tokens=64, temperature=max(0.0, temperature * 0.5), stop_ids=stop_base, output_mask=code_mask)
    seq2 = f_out[0].tolist()
    fix_code = extract_code_block(tok.decode(seq2[len(f_ids) :], skip_special=True))
    _, rc2, err2, _ = run_py_verified(fix_code, assert_code=f"{pub}\n{edge}")
    return {
        "passed": (rc2 == 0),
        "round1": False,
        "code": code1,
        "fix_code": fix_code,
        "err": err_name,
        "fix_err": err2,
        "p_len": len(f_ids),
        "seq": seq2,
    }


def grpo_step(model, ref_model, optimizer, rollouts, prompt_lens, rewards, kl_beta=0.15, device=None):
    mean_r = sum(rewards) / len(rewards)
    std_r = max(0.1, math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)))
    advs = [(r - mean_r) / std_r for r in rewards]
    if max(abs(a) for a in advs) < 1e-4:
        return round(mean_r, 3)

    model.train()
    optimizer.zero_grad()
    loss_acc = torch.tensor(0.0, device=device)
    k = len(rollouts)
    for seq, p_len, adv in zip(rollouts, prompt_lens, advs):
        seq = seq[: model.block_size + 1]
        if len(seq) <= p_len + 1:
            continue
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
        logits, _ = model(inp)
        logp = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            ref_logits, _ = ref_model(inp)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_logp = F.log_softmax(ref_logits, dim=-1)
        gs = p_len - 1
        tok_logp = logp[0, gs:, :].gather(1, tgt[0, gs:].unsqueeze(1)).squeeze(1)
        kl = (ref_probs[0, gs:, :] * (ref_logp[0, gs:, :] - logp[0, gs:, :])).sum(dim=-1).mean()
        loss_acc = loss_acc + (-adv * tok_logp.mean() + kl_beta * kl) / k

    if loss_acc.requires_grad:
        loss_acc.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return round(mean_r, 3)


def evaluate_adversarial_edge(solver, tok, eval_tasks, device, code_mask):
    r1_pass = 0
    repaired_pass = 0
    details = []
    for item in eval_tasks:
        res = solve_with_repair(
            solver, tok, item["task"], item["pub"], item["edge"],
            device, code_mask, temperature=0.0, allow_repair=True,
        )
        if res["round1"]:
            r1_pass += 1
        if res["passed"]:
            repaired_pass += 1
        details.append({**item, **res})
    n = max(1, len(eval_tasks))
    return {
        "total": len(eval_tasks),
        "r1_pass": r1_pass,
        "r1_pct": round(100.0 * r1_pass / n, 1),
        "post_repair_pass": repaired_pass,
        "post_repair_pct": round(100.0 * repaired_pass / n, 1),
        "details": details,
    }


def run_live_duel(questioner, solver, tok, device, code_mask, q_prompt="# Q_SELF:\n", q_temp=0.75):
    """Run one pure-code Questioner <-> Solver duel round and return structured transcript."""
    questioner.eval()
    qp_ids = tok.encode(q_prompt, add_bos=True, add_eos=False)
    qx = torch.tensor([qp_ids], dtype=torch.long, device=device)
    q_out = questioner.generate(qx, max_new_tokens=96, temperature=q_temp, stop_ids=(tok.eos_id, tok.sep_id), output_mask=code_mask)
    q_seq = q_out[0].tolist()
    raw_q = q_prompt + tok.decode(q_seq[len(qp_ids) :], skip_special=True)
    ch = parse_questioner_challenge(raw_q)
    valid = verify_questioner_challenge(ch)
    if not valid:
        return {"valid": False, "raw_q": raw_q, "ch": ch, "q_seq": q_seq, "qp_len": len(qp_ids)}
    s_res = solve_with_repair(solver, tok, ch["task"], ch["pub"], ch["edge"], device, code_mask, temperature=0.4, allow_repair=True)
    return {"valid": True, "raw_q": raw_q, "ch": ch, "q_seq": q_seq, "qp_len": len(qp_ids), "s_res": s_res}


TASK_HINTS = [
    "# Q_SELF:\n# TASK: safe_div(a, b)\n",
    "# Q_SELF:\n# TASK: max_safe(xs)\n",
    "# Q_SELF:\n# TASK: sq_sum(n)\n",
    "# Q_SELF:\n# TASK: rev_str(s)\n",
    "# Q_SELF:\n# TASK: add_ints(xs)\n",
]


def run_symbiosis_cycle(questioner, solver, tok, device, code_mask, data_dir="/tmp/spes_code_lm", seed=42):
    """M336 + M701 Symbiosis: SPES bitfield entropy drives Questioner <-> Solver duels -> Living Stdlib."""
    ent_info = spes_live_petri_entropy(seed)
    ring = ent_info["ring"]
    records = []
    # Sweep across all 5 core task classes perturbed by SPES entropy ring
    for i in range(len(TASK_HINTS) + 2):
        e = ring[(i + seed) % len(ring)]
        q_prompt = TASK_HINTS[(i + (e % 3)) % len(TASK_HINTS)] if i >= len(TASK_HINTS) else TASK_HINTS[i]
        duel = run_live_duel(questioner, solver, tok, device, code_mask, q_prompt=q_prompt, q_temp=0.45 + (e % 4) * 0.05)
        if duel["valid"]:
            ch = duel["ch"]
            sr = duel["s_res"]
            records.append({
                "task": ch["task"],
                "pub": ch["pub"],
                "edge": ch["edge"],
                "solver_r1": sr["code"],
                "fix": sr["fix_code"],
                "round1": sr["round1"],
                "passed": sr["passed"],
            })
    stdlib = synthesize_living_stdlib(records, out_path=os.path.join(data_dir, "living_stdlib.py"))
    return {"entropy": {k: v for k, v in ent_info.items() if k != "ring"}, "duels": records, "stdlib": stdlib}


def main():
    parser = argparse.ArgumentParser(description="M301 Questioner <-> Solver Pure-Code Adversarial Arena")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--group-k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    enforce_arena_budget(args.rounds, args.group_k)
    torch.manual_seed(args.seed)
    ent_info = spes_live_petri_entropy(args.seed)
    entropy_ring = ent_info["ring"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer()
    masks = build_masks(tok, device)

    ckpt_path = os.path.join(args.data_dir, "code_lm_dual.pt")
    with mps_job_lock(args.data_dir):
        questioner, ckpt = load_spes_checkpoint(ckpt_path, tok, device)
        solver, _ = load_spes_checkpoint(ckpt_path, tok, device)

        # Share a single frozen reference model (saves ~33% GPU/RAM over dual copies)
        ref_base = copy.deepcopy(questioner).eval()
        for p in ref_base.parameters():
            p.requires_grad_(False)
        ref_q = ref_base
        ref_s = ref_base

        opt_q = torch.optim.AdamW(questioner.parameters(), lr=args.lr, weight_decay=0.01)
        opt_s = torch.optim.AdamW(solver.parameters(), lr=args.lr, weight_decay=0.01)

        eval_tasks = json.load(open(os.path.join(args.data_dir, "eval_arena.json"), "r", encoding="utf-8"))
        eval_tasks = eval_tasks + [
            {"task": "safe_div(a, b)", "pub": "assert solve(20, 4) == 5", "edge": "assert solve(99, 0) == 0"},
            {"task": "max_safe(xs)", "pub": "assert solve([-5, -2, -9]) == -2", "edge": "assert solve([]) == 0"},
            {"task": "sq_sum(n)", "pub": "assert solve(4) == 30", "edge": "assert solve(0) == 0"},
            {"task": "rev_str(s)", "pub": "assert solve('spes') == 'seps'", "edge": "assert solve('') == ''"},
            {"task": "add_ints(xs)", "pub": "assert solve([8, 9]) == 17", "edge": "assert solve([12, '8']) == 20"},
        ]

        before = evaluate_adversarial_edge(solver, tok, eval_tasks, device, masks["code"])
        print(f"[ARENA BEFORE] Solver Round-1={before['r1_pct']}% ({before['r1_pass']}/{before['total']}) | Post-Repair={before['post_repair_pct']}% ({before['post_repair_pass']}/{before['total']}) | entropy={ent_info['source']} ({ent_info['shannon_bits']}b)", flush=True)

        q_prefix_choices = ["# Q_SELF:\n"] + TASK_HINTS
        duel_logs = []
        stdlib_records = []
        valid_challenges = 0
        q_ko = 0
        s_repairs = 0
        t0 = time.monotonic()

        for rnd in range(1, args.rounds + 1):
            ent = entropy_ring[rnd % len(entropy_ring)]
            q_prompt = q_prefix_choices[(rnd + ent) % len(q_prefix_choices)]
            q_temp = 0.65 + (ent % 5) * 0.05

            q_rollouts, q_lens, q_rewards = [], [], []
            s_rollouts, s_lens, s_rewards = [], [], []

            for _ in range(args.group_k):
                duel = run_live_duel(questioner, solver, tok, device, masks["code"], q_prompt=q_prompt, q_temp=q_temp)
                if not duel["valid"]:
                    q_rew = -1.0
                else:
                    valid_challenges += 1
                    ch = duel["ch"]
                    s_res = duel["s_res"]
                    if s_res["round1"]:
                        q_rew = 0.2
                        s_rew = 1.5
                    elif s_res["passed"]:
                        s_repairs += 1
                        q_rew = 0.8
                        s_rew = 0.9
                    else:
                        q_ko += 1
                        q_rew = 1.5
                        s_rew = -0.8

                    s_rollouts.append(s_res["seq"])
                    s_lens.append(s_res["p_len"])
                    s_rewards.append(s_rew)
                    stdlib_records.append({
                        "task": ch["task"],
                        "pub": ch["pub"],
                        "edge": ch["edge"],
                        "solver_r1": s_res["code"],
                        "fix": s_res["fix_code"],
                        "passed": s_res["passed"],
                    })

                    if len(duel_logs) < 5 or (not s_res["round1"] and len(duel_logs) < 8):
                        duel_logs.append({
                            "round": rnd,
                            "task": ch["task"],
                            "pub": ch["pub"],
                            "edge": ch["edge"],
                            "solver_r1": s_res["code"],
                            "r1_pass": s_res["round1"],
                            "err": s_res["err"],
                            "fix": s_res["fix_code"],
                            "final_pass": s_res["passed"],
                        })

                q_rollouts.append(duel["q_seq"])
                q_lens.append(duel["qp_len"])
                q_rewards.append(q_rew)

            qr_avg = grpo_step(questioner, ref_q, opt_q, q_rollouts, q_lens, q_rewards, kl_beta=0.15, device=device)
            sr_avg = grpo_step(solver, ref_s, opt_s, s_rollouts, s_lens, s_rewards, kl_beta=0.15, device=device) if len(s_rollouts) >= 2 else 0.0
            if rnd in (1, max(1, args.rounds // 2), args.rounds):
                print(f"  arena round {rnd:2d}/{args.rounds} | valid_q={valid_challenges} | q_avgR={qr_avg} | s_avgR={sr_avg} | s_repairs={s_repairs} | q_KO={q_ko} | {time.monotonic() - t0:.1f}s", flush=True)

        after = evaluate_adversarial_edge(solver, tok, eval_tasks, device, masks["code"])
        print(f"[ARENA AFTER]  Solver Round-1={after['r1_pct']}% ({after['r1_pass']}/{after['total']}) | Post-Repair={after['post_repair_pct']}% ({after['post_repair_pass']}/{after['total']})", flush=True)

        stdlib = synthesize_living_stdlib(stdlib_records, out_path=os.path.join(args.data_dir, "living_stdlib.py"))
        print(f"[LIVING STDLIB] ok={stdlib['ok']} | funcs={stdlib['functions']} | compositional_checks={stdlib['compositional_checks']} -> {stdlib['path']}", flush=True)

        arena_ckpt = os.path.join(args.data_dir, "code_lm_arena.pt")
        torch.save({
            "questioner": questioner.state_dict(),
            "solver": solver.state_dict(),
            "n_layer": ckpt.get("n_layer", 6),
            "n_head": ckpt.get("n_head", 8),
            "n_embd": ckpt.get("n_embd", 320),
            "block_size": ckpt.get("block_size", 200),
            "before": {k: v for k, v in before.items() if k != "details"},
            "after": {k: v for k, v in after.items() if k != "details"},
        }, arena_ckpt)

    print("\n=== Pure-Code Duel Transcripts (Questioner <-> Solver) ===")
    for d in duel_logs[:5]:
        print(f"[Round {d['round']}] TASK={d['task']} | PUB={d['pub']} | HIDDEN_EDGE={d['edge']}")
        print(f"  Solver R1: {d['solver_r1']!r} -> pass={d['r1_pass']} err={d['err']}")
        if d["fix"]:
            print(f"  Solver FIX: {d['fix']!r} -> final_pass={d['final_pass']}")


if __name__ == "__main__":
    main()
