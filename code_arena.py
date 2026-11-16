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
import time

import torch
import torch.nn.functional as F

from code_lm import SpesCodeGPT, build_masks, extract_code_block
from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import run_py_verified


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


def main():
    parser = argparse.ArgumentParser(description="M301 Questioner <-> Solver Pure-Code Adversarial Arena")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--group-k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer()
    masks = build_masks(tok, device)

    ckpt_path = os.path.join(args.data_dir, "code_lm_dual.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    bs = ckpt.get("block_size", 224)

    questioner = SpesCodeGPT(tok.vocab_size, block_size=bs).to(device)
    questioner.load_state_dict(ckpt["model"])
    solver = SpesCodeGPT(tok.vocab_size, block_size=bs).to(device)
    solver.load_state_dict(ckpt["model"])

    ref_q = copy.deepcopy(questioner).eval()
    ref_s = copy.deepcopy(solver).eval()
    for m in (ref_q, ref_s):
        for p in m.parameters():
            p.requires_grad_(False)

    opt_q = torch.optim.AdamW(questioner.parameters(), lr=args.lr, weight_decay=0.01)
    opt_s = torch.optim.AdamW(solver.parameters(), lr=args.lr, weight_decay=0.01)

    eval_tasks = json.load(open(os.path.join(args.data_dir, "eval_arena.json"), "r", encoding="utf-8"))
    # Add unseen hidden adversarial variants
    eval_tasks = eval_tasks + [
        {"task": "safe_div(a, b)", "pub": "assert solve(20, 4) == 5", "edge": "assert solve(99, 0) == 0"},
        {"task": "max_safe(xs)", "pub": "assert solve([-5, -2, -9]) == -2", "edge": "assert solve([]) == 0"},
        {"task": "sq_sum(n)", "pub": "assert solve(4) == 30", "edge": "assert solve(0) == 0"},
        {"task": "rev_str(s)", "pub": "assert solve('spes') == 'seps'", "edge": "assert solve('') == ''"},
        {"task": "add_ints(xs)", "pub": "assert solve([8, 9]) == 17", "edge": "assert solve([12, '8']) == 20"},
    ]

    before = evaluate_adversarial_edge(solver, tok, eval_tasks, device, masks["code"])
    print(f"[ARENA BEFORE] Solver Round-1={before['r1_pct']}% ({before['r1_pass']}/{before['total']}) | Post-Repair={before['post_repair_pct']}% ({before['post_repair_pass']}/{before['total']})", flush=True)

    q_prefix_choices = [
        "# Q_SELF:\n",
        "# Q_SELF:\n# TASK: safe_div(a, b)\n",
        "# Q_SELF:\n# TASK: max_safe(xs)\n",
        "# Q_SELF:\n# TASK: sq_sum(n)\n",
        "# Q_SELF:\n# TASK: rev_str(s)\n",
        "# Q_SELF:\n# TASK: add_ints(xs)\n",
    ]
    duel_logs = []
    valid_challenges = 0
    q_ko = 0
    s_repairs = 0
    t0 = time.monotonic()

    for rnd in range(1, args.rounds + 1):
        q_prompt = q_prefix_choices[rnd % len(q_prefix_choices)]
        qp_ids = tok.encode(q_prompt, add_bos=True, add_eos=False)

        q_rollouts, q_lens, q_rewards = [], [], []
        s_rollouts, s_lens, s_rewards = [], [], []

        questioner.eval()
        for _ in range(args.group_k):
            qx = torch.tensor([qp_ids], dtype=torch.long, device=device)
            q_out = questioner.generate(qx, max_new_tokens=96, temperature=0.75, stop_ids=(tok.eos_id, tok.sep_id), output_mask=masks["code"])
            q_seq = q_out[0].tolist()
            raw_q = q_prompt + tok.decode(q_seq[len(qp_ids) :], skip_special=True)
            ch = parse_questioner_challenge(raw_q)

            if not verify_questioner_challenge(ch):
                q_rew = -1.0
            else:
                valid_challenges += 1
                s_res = solve_with_repair(
                    solver, tok, ch["task"], ch["pub"], ch["edge"],
                    device, masks["code"], temperature=0.5, allow_repair=True,
                )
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

            q_rollouts.append(q_seq)
            q_lens.append(len(qp_ids))
            q_rewards.append(q_rew)

        qr_avg = grpo_step(questioner, ref_q, opt_q, q_rollouts, q_lens, q_rewards, kl_beta=0.15, device=device)
        sr_avg = grpo_step(solver, ref_s, opt_s, s_rollouts, s_lens, s_rewards, kl_beta=0.15, device=device) if len(s_rollouts) >= 2 else 0.0
        if rnd in (1, args.rounds // 2, args.rounds):
            print(f"  arena round {rnd:2d}/{args.rounds} | valid_q={valid_challenges} | q_avgR={qr_avg} | s_avgR={sr_avg} | s_repairs={s_repairs} | q_KO={q_ko} | {time.monotonic() - t0:.1f}s", flush=True)

    after = evaluate_adversarial_edge(solver, tok, eval_tasks, device, masks["code"])
    print(f"[ARENA AFTER]  Solver Round-1={after['r1_pct']}% ({after['r1_pass']}/{after['total']}) | Post-Repair={after['post_repair_pct']}% ({after['post_repair_pass']}/{after['total']})", flush=True)

    arena_ckpt = os.path.join(args.data_dir, "code_lm_arena.pt")
    torch.save({
        "questioner": questioner.state_dict(),
        "solver": solver.state_dict(),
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
