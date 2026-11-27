#!/usr/bin/env python3
"""
Dual-Channel + Chain-of-Code + Resumable Inquiry SPES LLM Trained From Scratch (0).

Unified Capabilities:
  1. Dynamic Channel Routing (# Q_HUMAN:, # Q_ENV:, # ASSERT:, # CODE:, # CMD:, # FIX:)
  2. Multi-Turn Resumption (# Q_HUMAN: pauses cleanly -> # ANS: resumes into locked code exec)
  3. Read-Only Environment Probing (# Q_ENV: runs read-only probe -> # ENV: -> # CODE:)
  4. Test-First Chain-of-Code (# ASSERT:\n -> # CODE:\n) + Multi-Round Self-Repair (# TRY -> # ERR -> # FIX)
  5. Anti-Failure Replay Logging + KL-Anchored Execution GRPO RL
"""

import argparse
import copy
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_tokenizer import CodeOnlyTokenizer
from dual_runtime import run_py_verified, run_readonly_env_probe
from probe import SandboxedShellTerminal
from resource_guard import check_promotion_gate, enforce_train_budget, mps_job_lock


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SpesCodeGPT(nn.Module):
    def __init__(self, vocab_size, block_size=224, n_layer=6, n_head=8, n_embd=256):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(lambda m: self._init_weights(m, n_layer))

    def _init_weights(self, module, n_layer):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, pad_id=0):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=96, temperature=0.0, stop_ids=(), output_mask=None, stop_on_newline=False, newline_id=-1):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if output_mask is not None:
                logits = logits.masked_fill(~output_mask.unsqueeze(0), -1e9)
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            nid = next_id.item()
            if idx.size(0) == 1 and (nid in stop_ids or (stop_on_newline and nid == newline_id)):
                break
        return idx


def build_masks(tok, device):
    return {
        "code": torch.tensor(tok.output_allowed, dtype=torch.bool, device=device),
        "lang": torch.tensor(tok.lang_allowed, dtype=torch.bool, device=device),
        "router": torch.tensor(tok.router_allowed, dtype=torch.bool, device=device),
    }


def load_episodes(corpus_path, tok, block_size=224):
    raw = open(corpus_path, "r", encoding="utf-8").read()
    chunks = [c.strip() + "\n" for c in raw.split("<SEP>") if c.strip()]
    in_seqs, tgt_seqs = [], []
    for ch in chunks:
        full = tok.encode(ch, add_bos=True, add_eos=True)[: block_size + 1]
        inp = full[:-1]
        tgt = full[1:]
        pad_needed = block_size - len(inp)
        if pad_needed > 0:
            inp = inp + [tok.pad_id] * pad_needed
            tgt = tgt + [tok.pad_id] * pad_needed
        in_seqs.append(inp[:block_size])
        tgt_seqs.append(tgt[:block_size])
    return torch.tensor(in_seqs, dtype=torch.long), torch.tensor(tgt_seqs, dtype=torch.long)


def extract_code_block(generated_text):
    lines = []
    for ln in generated_text.splitlines():
        if ln.startswith(("# OUT:", "# RC:", "# ERR:", "# OBS:", "# ASK:", "# SAY:", "# Q_HUMAN:", "# ENV:", "# ANS:", "# TASK:", "# PUB:", "# EDGE:", "# REF:")):
            break
        lines.append(ln)
    return "\n".join(lines).strip()


def split_assert_and_code(channel, raw_block):
    """If # ASSERT:\\n precedes # CODE:\\n, separate test-first assertions and implementation."""
    if channel == "# ASSERT:\n" and "# CODE:\n" in raw_block:
        a_part, c_part = raw_block.split("# CODE:\n", 1)
        return a_part.strip(), c_part.strip()
    return "", raw_block.strip()


def run_dual_turn(model, tok, prompt_text, device, masks, sh_term, temperature=0.0, max_repairs=2, repair_log=None):
    """
    Execute Dual-Channel turn with dynamic masks, # Q_ENV: probe hop, # ASSERT: test-first,
    and # TRY -> # ERR -> # FIX self-repair loop.
    """
    model.eval()
    nl_id = tok.tok_to_id["\n"]
    stop_base = (tok.eos_id, tok.sep_id)
    trace = []

    def _route_and_gen_code(cur_prompt):
        p_ids = tok.encode(cur_prompt, add_bos=True, add_eos=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        if cur_prompt.endswith("# FIX:\n"):
            ch = "# FIX:\n"
        elif cur_prompt.endswith("# CODE:\n"):
            ch = "# CODE:\n"
        else:
            r_out = model.generate(x, max_new_tokens=1, temperature=temperature, output_mask=masks["router"])
            ch = tok.id_to_tok[r_out[0, -1].item()]
            x = r_out
        return ch, x

    channel, x = _route_and_gen_code(prompt_text)
    trace.append(("ROUTE", channel.strip()))

    # 1. Human Inquiry suspension (# Q_HUMAN:)
    if channel == "# Q_HUMAN: ":
        q_out = model.generate(
            x, max_new_tokens=64, temperature=temperature, stop_ids=stop_base,
            output_mask=masks["lang"], stop_on_newline=True, newline_id=nl_id,
        )
        question = tok.decode(q_out[0, x.size(1) :].tolist(), skip_special=True).strip()
        trace.append(("Q_HUMAN", question))
        return {
            "channel": channel,
            "code": "",
            "assert_code": "",
            "env_probe": "",
            "env_obs": "",
            "code_only": True,
            "rc": 0,
            "out": "",
            "say": question,
            "err": None,
            "repairs": 0,
            "trace": trace,
        }

    # 2. Read-Only Environment Probe hop (# Q_ENV: -> sandbox probe -> # ENV: -> code route)
    env_probe = ""
    env_obs = ""
    active_prompt = prompt_text
    if channel == "# Q_ENV: ":
        p_out = model.generate(
            x, max_new_tokens=48, temperature=temperature, stop_ids=stop_base,
            output_mask=masks["code"], stop_on_newline=True, newline_id=nl_id,
        )
        raw_probe = tok.decode(p_out[0, x.size(1) :].tolist(), skip_special=True)
        env_probe = extract_code_block(raw_probe).splitlines()[0].strip() if raw_probe.strip() else ""
        obs, p_rc, p_err = run_readonly_env_probe(env_probe, sh_term=sh_term)
        m = re.search(r"\d+", obs)
        env_obs = m.group() if (p_rc == 0 and m) else obs
        trace.append(("Q_ENV", env_probe, env_obs, p_rc))
        active_prompt = f"{prompt_text}# Q_ENV: {env_probe}\n# ENV: {env_obs}\n"
        # Hop into code execution channel
        sub_ch, x = _route_and_gen_code(active_prompt)
        if sub_ch in ("# Q_HUMAN: ", "# Q_ENV: "):
            sub_ch = "# CODE:\n"
            x = torch.tensor([tok.encode(active_prompt + sub_ch, add_bos=True, add_eos=False)], dtype=torch.long, device=device)
        exec_channel = sub_ch
    else:
        exec_channel = channel

    # 3. Code-Only Execution Channel (# CODE:\n, # CMD: , # FIX:\n, # ASSERT:\n)
    c_out = model.generate(x, max_new_tokens=88, temperature=temperature, stop_ids=stop_base, output_mask=masks["code"])
    gen_code_raw = tok.decode(c_out[0, x.size(1) :].tolist(), skip_special=True)
    code_only_flag = not any(ord(ch) > 127 for ch in gen_code_raw)
    cleaned = extract_code_block(gen_code_raw)
    assert_code, code = split_assert_and_code(exec_channel, cleaned)

    def _exec_candidate(ch_name, cand_code, cand_assert=""):
        if ch_name == "# CMD: ":
            cmd_line = cand_code.splitlines()[0].strip() if cand_code else ""
            if cmd_line:
                res = sh_term.execute(cmd_line)
                out_s = res["output"].splitlines()[0].strip() if res["output"] else ""
                rc_i = res["exit_code"]
                return cmd_line, out_s, rc_i, (None if rc_i == 0 else f"rc={rc_i}")
            return "", "", 1, "EmptyCmd"
        try:
            compile((cand_assert + "\n" + cand_code).strip(), "<dual>", "exec")
            out_s, rc_i, err_s, _ = run_py_verified(cand_code, assert_code=cand_assert)
            return cand_code, out_s, rc_i, err_s
        except SyntaxError:
            return cand_code, "", 1, "SyntaxError"

    code, out, rc, err = _exec_candidate(exec_channel, code, assert_code)
    trace.append(("EXEC", exec_channel.strip(), rc, out, err))

    # 4. Multi-round Self-Repair (# TRY -> # ERR -> # FIX) for Python failures
    repairs = 0
    if exec_channel != "# CMD: " and rc != 0 and max_repairs > 0:
        bad_code = code
        bad_err = err or "RuntimeError"
        for _ in range(max_repairs):
            repairs += 1
            fix_prompt = f"{active_prompt}# TRY:\n{bad_code}\n# ERR: {bad_err}\n# FIX:\n"
            f_ids = tok.encode(fix_prompt, add_bos=True, add_eos=False)
            fx = torch.tensor([f_ids], dtype=torch.long, device=device)
            f_out = model.generate(fx, max_new_tokens=72, temperature=temperature, stop_ids=stop_base, output_mask=masks["code"])
            f_raw = tok.decode(f_out[0, len(f_ids) :].tolist(), skip_special=True)
            code_only_flag = code_only_flag and not any(ord(ch) > 127 for ch in f_raw)
            f_code = extract_code_block(f_raw)
            f_code, f_out_s, f_rc, f_err = _exec_candidate("# FIX:\n", f_code, "")
            trace.append(("REPAIR", repairs, f_rc, f_out_s, f_err))
            if f_rc == 0:
                if repair_log is not None:
                    repair_log.append({"bad": bad_code, "err": bad_err, "fix": f_code, "out": f_out_s})
                code, out, rc, err = f_code, f_out_s, f_rc, f_err
                active_prompt = f"{active_prompt}# TRY:\n{bad_code}\n# ERR: {bad_err}\n# FIX:\n"
                exec_channel = "# FIX:\n"
                break
            bad_code, bad_err = f_code, (f_err or "RuntimeError")

    # 5. Grounded # SAY: generation using real execution # OUT: / # RC:
    if active_prompt.endswith(("# FIX:\n", "# CODE:\n")):
        full_prefix = active_prompt
    elif exec_channel == "# ASSERT:\n" and assert_code:
        full_prefix = f"{active_prompt}# ASSERT:\n{assert_code}\n# CODE:\n"
    else:
        full_prefix = active_prompt + exec_channel

    say_prompt = f"{full_prefix}{code}\n# OUT: {out[:80]}\n# RC: {rc}\n# SAY: "
    s_ids = tok.encode(say_prompt, add_bos=True, add_eos=False)
    sx = torch.tensor([s_ids], dtype=torch.long, device=device)
    s_out = model.generate(
        sx, max_new_tokens=64, temperature=temperature, stop_ids=stop_base,
        output_mask=masks["lang"], stop_on_newline=True, newline_id=nl_id,
    )
    say_text = tok.decode(s_out[0, len(s_ids) :].tolist(), skip_special=True).strip()
    trace.append(("SAY", say_text))

    return {
        "channel": channel,
        "exec_channel": exec_channel,
        "code": code,
        "assert_code": assert_code,
        "env_probe": env_probe,
        "env_obs": env_obs,
        "code_only": code_only_flag,
        "rc": rc,
        "out": out,
        "say": say_text,
        "err": err,
        "repairs": repairs,
        "trace": trace,
    }


def run_multiturn_session(model, tok, ask_text, answers_list, device, masks, sh_term, temperature=0.0):
    """Run a resumable Dual-Channel session: # Q_HUMAN: pauses -> # ANS: resumes into execution."""
    prompt = f"# ASK: {ask_text.strip()}\n"
    turns = []
    ans_idx = 0
    for _ in range(4):
        res = run_dual_turn(model, tok, prompt, device, masks, sh_term, temperature=temperature)
        turns.append(res)
        if res["channel"] != "# Q_HUMAN: ":
            return {"status": "DONE", "final": res, "turns": turns}
        if ans_idx >= len(answers_list):
            return {"status": "SUSPENDED", "question": res["say"], "turns": turns}
        ans = str(answers_list[ans_idx]).strip()
        ans_idx += 1
        prompt = f"{prompt}# Q_HUMAN: {res['say']}\n# ANS: {ans}\n"
    return {"status": "MAX_TURNS", "final": turns[-1], "turns": turns}


def evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=60):
    subset = eval_items[:limit]
    code_only_ok = route_ok = solved = 0
    clarify_total = clarify_ok = resume_ok = 0
    env_total = env_ok = 0
    exec_total = exec_rc0 = repaired_cnt = 0
    samples = {}

    for item in subset:
        kind = item["kind"]
        res = run_dual_turn(model, tok, item["prompt"], device, masks, sh_term, temperature=0.0)
        if res["code_only"]:
            code_only_ok += 1
        exp_ch = item["expected_channel"]
        if res["channel"] == exp_ch or (exp_ch == "# ASSERT:\n" and res["channel"] in ("# ASSERT:\n", "# CODE:\n")):
            route_ok += 1
        if res["repairs"] > 0 and res["rc"] == 0:
            repaired_cnt += 1

        if kind == "zh_clarify_resume":
            clarify_total += 1
            asked_ok = (res["channel"] == "# Q_HUMAN: " and len(res["say"]) >= 4 and any(ord(c) > 127 for c in res["say"]))
            if asked_ok:
                clarify_ok += 1
                ask_txt = item["prompt"].replace("# ASK: ", "").strip()
                sess = run_multiturn_session(model, tok, ask_txt, [item["resume_answer"]], device, masks, sh_term, temperature=0.0)
                if sess["status"] == "DONE" and sess["final"]["rc"] == 0 and sess["final"]["out"] == item["expected"]:
                    resume_ok += 1
                    solved += 1
                res = {**res, "resumed_out": sess.get("final", {}).get("out", ""), "resumed_say": sess.get("final", {}).get("say", "")}
        elif kind == "zh_env_probe":
            env_total += 1
            exec_total += 1
            if res["rc"] == 0:
                exec_rc0 += 1
            if res["channel"] == "# Q_ENV: " and res["rc"] == 0 and res["out"] == item["expected"]:
                env_ok += 1
                solved += 1
        else:
            exec_total += 1
            if res["rc"] == 0:
                exec_rc0 += 1
            if kind == "zh_shell":
                if res["rc"] == 0 and (res["code"] == item.get("expected_cmd") or res["out"] == item["expected"]):
                    solved += 1
            else:
                if res["rc"] == 0 and res["out"] == item["expected"]:
                    solved += 1

        if kind not in samples:
            samples[kind] = {
                "kind": kind,
                "prompt": item["prompt"].strip(),
                "channel": res["channel"].strip(),
                "assert_code": res.get("assert_code", ""),
                "env_probe": res.get("env_probe", ""),
                "env_obs": res.get("env_obs", ""),
                "code": res["code"],
                "out": res.get("resumed_out", res["out"]),
                "rc": res["rc"],
                "say": res.get("resumed_say", res["say"]),
                "expected": item["expected"],
            }

    n = max(1, len(subset))
    return {
        "evaluated": len(subset),
        "code_only_pct": round(100.0 * code_only_ok / n, 1),
        "route_pct": round(100.0 * route_ok / n, 1),
        "exec_pct": round(100.0 * exec_rc0 / max(1, exec_total), 1),
        "clarify_pct": round(100.0 * clarify_ok / max(1, clarify_total), 1),
        "resume_pct": round(100.0 * resume_ok / max(1, clarify_total), 1),
        "env_pct": round(100.0 * env_ok / max(1, env_total), 1),
        "repaired": repaired_cnt,
        "exact_solved": solved,
        "solve_pct": round(100.0 * solved / n, 1),
        "samples": list(samples.values()),
    }


def load_spes_checkpoint(ckpt_path, tok, device):
    """Load SpesCodeGPT checkpoint dynamically matching saved n_layer/n_head/n_embd/block_size."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = SpesCodeGPT(
        vocab_size=tok.vocab_size,
        block_size=ckpt.get("block_size", 224),
        n_layer=ckpt.get("n_layer", 6),
        n_head=ckpt.get("n_head", 8),
        n_embd=ckpt.get("n_embd", 256),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def encode_episode_batch(episodes, tok, block_size):
    in_seqs, tgt_seqs = [], []
    for ch in episodes:
        full = tok.encode(ch, add_bos=True, add_eos=True)[: block_size + 1]
        inp = full[:-1]
        tgt = full[1:]
        pad_needed = block_size - len(inp)
        if pad_needed > 0:
            inp = inp + [tok.pad_id] * pad_needed
            tgt = tgt + [tok.pad_id] * pad_needed
        in_seqs.append(inp[:block_size])
        tgt_seqs.append(tgt[:block_size])
    return torch.tensor(in_seqs, dtype=torch.long), torch.tensor(tgt_seqs, dtype=torch.long)


def rl_execution_tune(model, tok, device, code_mask, in_data=None, tgt_data=None, rl_steps=50, group_k=4, lr=3e-5, kl_beta=0.25, seed=42, repair_log_path=None):
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    rl_prompts = []
    for _ in range(120):
        a, b, n = rng.randint(2, 25), rng.randint(1, 15), rng.randint(3, 12)
        k = rng.randint(0, 5)
        if k == 0:
            rl_prompts.append({"prompt": f"# ASK: 幫我算 1 到 {n} 的平方和\n# CODE:\n", "expected": str(sum(x * x for x in range(1, n + 1)))})
        elif k == 1:
            rl_prompts.append({"prompt": f"# ASK: 計算 {a} 乘以 {b} 再加 {a}\n# CODE:\n", "expected": str(a * b + a)})
        elif k == 2:
            rl_prompts.append({"prompt": f"# ASK: 幫我算平方和\n# Q_HUMAN: 請問你要算到幾 (n)？\n# ANS: {n}\n# CODE:\n", "expected": str(sum(x * x for x in range(1, n + 1)))})
        elif k == 3:
            rl_prompts.append({"prompt": f"# ASK: 安全計算 {a} 除以 0 避免除零錯誤\n# TRY:\nprint({a} // 0)\n# ERR: ZeroDivisionError\n# FIX:\n", "expected": "0"})
        elif k == 4:
            rl_prompts.append({"prompt": f"# ASK: 修正存取 [{a}, {b}] 索引越界錯誤\n# TRY:\nxs = [{a}, {b}]\nprint(xs[5])\n# ERR: IndexError\n# FIX:\n", "expected": str(b)})
        else:
            rl_prompts.append({"prompt": f"# ASK: 把偶數加起來\n# Q_HUMAN: 請問偶數加總的上限 N 是多少？\n# ANS: {n}\n# CODE:\n", "expected": str(sum(x for x in range(1, n + 1) if x % 2 == 0))})

    avg_rewards = []
    repair_pairs = []
    for _ in range(rl_steps):
        item = rng.choice(rl_prompts)
        p_ids = tok.encode(item["prompt"], add_bos=True, add_eos=False)
        rollouts, rewards = [], []
        good_codes, bad_tries = [], []
        model.eval()
        for _ in range(group_k):
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_ids = model.generate(x, max_new_tokens=64, temperature=0.75, stop_ids=(tok.eos_id, tok.sep_id), output_mask=code_mask)
            seq = out_ids[0].tolist()
            code = extract_code_block(tok.decode(seq[len(p_ids) :], skip_special=True))
            if not code:
                rew = -1.0
            else:
                try:
                    compile(code, "<rl>", "exec")
                    out, rc, err, _ = run_py_verified(code)
                    if rc == 0 and out == item["expected"]:
                        rew = 2.0
                        good_codes.append(code)
                    elif rc == 0:
                        rew = 0.2
                    else:
                        rew = -0.5
                        bad_tries.append((code, err or "RuntimeError"))
                except SyntaxError:
                    rew = -1.0
            rollouts.append(seq[: model.block_size + 1])
            rewards.append(rew)

        if good_codes and bad_tries:
            repair_pairs.append({"ask": item["prompt"].splitlines()[0], "bad": bad_tries[0][0], "err": bad_tries[0][1], "fix": good_codes[0], "expected": item["expected"]})

        mean_r = sum(rewards) / len(rewards)
        avg_rewards.append(mean_r)
        std_r = max(0.1, math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)))
        advs = [(r - mean_r) / std_r for r in rewards]
        if max(abs(a) for a in advs) < 1e-4:
            continue

        model.train()
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        for seq, adv in zip(rollouts, advs):
            if len(seq) <= len(p_ids) + 1:
                continue
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            logits, _ = model(inp)
            logits = logits.masked_fill(~code_mask.view(1, 1, -1), -1e9)
            logp = F.log_softmax(logits, dim=-1)
            with torch.no_grad():
                ref_logits, _ = ref_model(inp)
                ref_logits = ref_logits.masked_fill(~code_mask.view(1, 1, -1), -1e9)
                ref_probs = F.softmax(ref_logits, dim=-1)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
            gs = len(p_ids) - 1
            tok_logp = logp[0, gs:, :].gather(1, tgt[0, gs:].unsqueeze(1)).squeeze(1)
            kl = (ref_probs[0, gs:, :] * (ref_logp[0, gs:, :] - logp[0, gs:, :])).sum(dim=-1).mean()
            clamped_adv = max(adv, -0.25)
            total_loss = total_loss + (-clamped_adv * tok_logp.mean() + kl_beta * kl) / group_k
        # Anchor RL with SFT replay batch so multi-turn/env/shell channels never drift
        if in_data is not None and tgt_data is not None:
            ix = torch.randint(0, in_data.size(0), (16,))
            _, sft_loss = model(in_data[ix].to(device), tgt_data[ix].to(device), pad_id=tok.pad_id)
            total_loss = total_loss + 0.6 * sft_loss
        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    if repair_log_path and repair_pairs:
        with open(repair_log_path, "w", encoding="utf-8") as f:
            for p in repair_pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    del ref_model, optimizer
    if device.type == "mps":
        torch.mps.empty_cache()
    return round(sum(avg_rewards) / max(1, len(avg_rewards)), 3), repair_pairs


def dream_replay_tune(model, tok, device, in_data, tgt_data, repair_pairs, dream_steps=120, batch_size=32, lr=1.5e-4, seed=42):
    """M641 Dreaming & Anti-Failure Distillation: replay harvested repairs + counterfactual resume/fix data."""
    rng = random.Random(seed + 7)
    dream_eps = []
    for p in repair_pairs:
        ask = p.get("ask", "# ASK: 修正程式錯誤")
        dream_eps.append(f"{ask}\n# TRY:\n{p['bad']}\n# ERR: {p['err']}\n# FIX:\n{p['fix']}\n# OUT: {p['expected']}\n# RC: 0\n# SAY: 已自動修復錯誤，結果為 {p['expected']}。\n")

    # Add counterfactual multi-turn resume & test-first episodes (never touching held-out eval prompts)
    for _ in range(180):
        n = rng.randint(3, 12)
        exp_sq = sum(i * i for i in range(1, n + 1))
        exp_ev = sum(i for i in range(1, n + 1) if i % 2 == 0)
        dream_eps.append(
            f"# ASK: 幫我算平方和\n# Q_HUMAN: 請問你要算到幾 (n)？\n# ANS: {n}\n"
            f"# CODE:\nxs = [i * i for i in range(1, {n + 1})]\nprint(sum(xs))\n# OUT: {exp_sq}\n# RC: 0\n# SAY: 計算完成，結果為 {exp_sq}。\n"
        )
        dream_eps.append(
            f"# ASK: 把偶數加起來\n# Q_HUMAN: 請問偶數加總的上限 N 是多少？\n# ANS: {n}\n"
            f"# CODE:\ns = 0\nfor i in range(1, {n + 1}):\n    if i % 2 == 0:\n        s += i\nprint(s)\n# OUT: {exp_ev}\n# RC: 0\n# SAY: 計算完成，結果為 {exp_ev}。\n"
        )

    d_in, d_tgt = encode_episode_batch(dream_eps, tok, model.block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    model.train()
    last_loss = 0.0
    for _ in range(dream_steps):
        ix_d = torch.randint(0, d_in.size(0), (batch_size // 2,))
        ix_r = torch.randint(0, in_data.size(0), (batch_size // 2,))
        xb = torch.cat([d_in[ix_d], in_data[ix_r]], dim=0).to(device)
        yb = torch.cat([d_tgt[ix_d], tgt_data[ix_r]], dim=0).to(device)
        optimizer.zero_grad()
        _, loss = model(xb, yb, pad_id=tok.pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = loss.item()
    return len(dream_eps), round(last_loss, 4)


def main():
    parser = argparse.ArgumentParser(description="Dual-Channel + Chain-of-Code + Resumable SPES LLM")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--profile", default="standard", choices=["standard", "lean"], help="lean uses ~1.8M params & lower memory")
    parser.add_argument("--include-lean", action="store_true", help="Enable Lean 4 (# LEAN:) tokens in tokenizer")
    parser.add_argument("--extra-episodes", default="", help="Optional path to explorer episodes.txt to merge into training")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=320)
    parser.add_argument("--rl-steps", type=int, default=50)
    parser.add_argument("--dream-steps", type=int, default=120)
    parser.add_argument("--eval-limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ask", default="", help="Chinese/English request -> auto-route")
    parser.add_argument("--answers", default="", help="Comma-separated answers to resume # Q_HUMAN: suspension")
    args = parser.parse_args()

    if args.profile == "lean":
        if args.n_layer == 6:
            args.n_layer = 4
        if args.n_embd == 320:
            args.n_embd = 192
        if args.batch_size == 64:
            args.batch_size = 32
        if args.steps == 1600:
            args.steps = 800
        if args.rl_steps == 50:
            args.rl_steps = 0
        if args.dream_steps == 120:
            args.dream_steps = 40
        if args.eval_limit == 60:
            args.eval_limit = 30

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer(include_lean=args.include_lean)
    masks = build_masks(tok, device)
    ckpt_path = os.path.join(args.data_dir, "code_lm_dual.pt")
    repair_log_path = os.path.join(args.data_dir, "repair_buffer.jsonl")
    sh_term = SandboxedShellTerminal()

    if args.ask:
        model, _ = load_spes_checkpoint(ckpt_path, tok, device)
        ans_list = [a.strip() for a in args.answers.split(",") if a.strip()] if args.answers else []
        if ans_list:
            sess = run_multiturn_session(model, tok, args.ask, ans_list, device, masks, sh_term, temperature=0.0)
            for idx, turn in enumerate(sess["turns"], 1):
                print(f"--- TURN {idx}: {turn['channel'].strip()} ---")
                if turn["env_probe"]:
                    print(f"[Q_ENV PROBE]: {turn['env_probe']} -> # ENV: {turn['env_obs']}")
                if turn["assert_code"]:
                    print(f"[TEST-FIRST ASSERT]:\n{turn['assert_code']}")
                if turn["code"]:
                    print(f"[CODE-LOCKED]:\n{turn['code']}")
                    print(f"[EXEC rc={turn['rc']}]: {turn['out']}")
                print(f"[LANG SAY/ASK]: {turn['say']}")
        else:
            res = run_dual_turn(model, tok, f"# ASK: {args.ask}\n", device, masks, sh_term, temperature=0.0)
            print(f"=== CHANNEL: {res['channel'].strip()} ===")
            if res["env_probe"]:
                print(f"[Q_ENV PROBE]: {res['env_probe']} -> # ENV: {res['env_obs']}")
            if res["assert_code"]:
                print(f"[TEST-FIRST ASSERT]:\n{res['assert_code']}")
            if res["code"]:
                print(f"[CODE-LOCKED]:\n{res['code']}")
                print(f"[EXEC rc={res['rc']}]: {res['out']}")
            print(f"[LANG SAY/ASK]: {res['say']}")
        return

    corpus_path = os.path.join(args.data_dir, "corpus_dual.txt")
    eval_path = os.path.join(args.data_dir, "eval_dual.json")
    block_size = 200
    in_data, tgt_data = load_episodes(corpus_path, tok, block_size=block_size)
    if args.extra_episodes and os.path.exists(args.extra_episodes):
        ex_in, ex_tgt = load_episodes(args.extra_episodes, tok, block_size=block_size)
        if len(ex_in) > 0:
            in_data = torch.cat([in_data, ex_in], dim=0)
            tgt_data = torch.cat([tgt_data, ex_tgt], dim=0)
            print(f"Merged {len(ex_in)} explored episodes from {args.extra_episodes}", flush=True)
    eval_items = json.load(open(eval_path, "r", encoding="utf-8"))

    model = SpesCodeGPT(vocab_size=tok.vocab_size, block_size=block_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    mem_stat = enforce_train_budget(n_params, args.batch_size, seq_buckets=2)
    print(f"Initialized Scaled Dual-Channel SpesCodeGPT from 0: params={n_params:,} ({args.n_layer}L/{args.n_embd}D), vocab={tok.vocab_size}, device={device}, episodes={len(in_data)}, mem_headroom={mem_stat['reclaimable_mb']}MB", flush=True)

    with mps_job_lock(args.data_dir):
        eval0 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
        print(f"[STAGE 0 RANDOM]   route={eval0['route_pct']}% | code_only={eval0['code_only_pct']}% | exec={eval0['exec_pct']}% | clarify={eval0['clarify_pct']}% | resume={eval0['resume_pct']}% | env={eval0['env_pct']}% | solved={eval0['solve_pct']}% ({eval0['exact_solved']}/{eval0['evaluated']})", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.04)
        warmup = min(80, max(1, args.steps // 20))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup))),
        )
        t0 = time.monotonic()
        lengths = (in_data != tok.pad_id).sum(dim=1)
        short_idx = torch.nonzero(lengths <= 128, as_tuple=False).squeeze(1)
        long_idx = torch.nonzero(lengths > 128, as_tuple=False).squeeze(1)
        use_bf16 = (device.type == "mps")
        for step in range(1, args.steps + 1):
            model.train()
            if len(short_idx) >= args.batch_size and (step % 2 == 1 or len(long_idx) < args.batch_size):
                pool, seq_len = short_idx, 128
            else:
                pool, seq_len = (long_idx if len(long_idx) >= args.batch_size else torch.arange(in_data.size(0))), block_size
            ix = pool[torch.randint(0, len(pool), (args.batch_size,))]
            xb = in_data[ix, :seq_len].to(device)
            yb = tgt_data[ix, :seq_len].to(device)
            optimizer.zero_grad()
            if use_bf16:
                with torch.autocast("mps", dtype=torch.bfloat16):
                    _, loss = model(xb, yb, pad_id=tok.pad_id)
            else:
                _, loss = model(xb, yb, pad_id=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if device.type == "mps" and step % 400 == 0:
                torch.mps.empty_cache()
            if step in (1, 200, 400, 600, 800, 1000, 1200, 1400, args.steps):
                print(f"  pretrain step {step:4d}/{args.steps} | loss={loss.item():.4f} | {time.monotonic() - t0:.1f}s", flush=True)

        eval1 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
        print(f"[STAGE 1 PRETRAIN] route={eval1['route_pct']}% | code_only={eval1['code_only_pct']}% | exec={eval1['exec_pct']}% | clarify={eval1['clarify_pct']}% | resume={eval1['resume_pct']}% | env={eval1['env_pct']}% | solved={eval1['solve_pct']}% ({eval1['exact_solved']}/{eval1['evaluated']})", flush=True)

        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_eval = eval1
        repair_pairs = []
        if args.rl_steps > 0:
            avg_r, repair_pairs = rl_execution_tune(model, tok, device, masks["code"], in_data=in_data, tgt_data=tgt_data, rl_steps=args.rl_steps, group_k=4, lr=3e-5, kl_beta=0.25, seed=args.seed, repair_log_path=repair_log_path)
            eval2 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
            print(f"[STAGE 2 EXEC-RL]  avg_reward={avg_r} | route={eval2['route_pct']}% | resume={eval2['resume_pct']}% | env={eval2['env_pct']}% | solved={eval2['solve_pct']}% ({eval2['exact_solved']}/{eval2['evaluated']})", flush=True)
            if eval2["solve_pct"] >= best_eval["solve_pct"]:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = eval2
            else:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        if args.dream_steps > 0:
            d_cnt, d_loss = dream_replay_tune(model, tok, device, in_data, tgt_data, repair_pairs, dream_steps=args.dream_steps, seed=args.seed)
            eval3 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
            print(f"[STAGE 3 DREAMING] dream_eps={d_cnt} | loss={d_loss} | route={eval3['route_pct']}% | resume={eval3['resume_pct']}% | env={eval3['env_pct']}% | solved={eval3['solve_pct']}% ({eval3['exact_solved']}/{eval3['evaluated']})", flush=True)
            if eval3["solve_pct"] >= best_eval["solve_pct"]:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = eval3
            else:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                print(f"[BEST CHECKPOINT]  kept prior stage ({best_eval['solve_pct']}% >= Stage 3 {eval3['solve_pct']}%)", flush=True)

        prior_best = 0.0
        if os.path.exists(ckpt_path):
            prior_best = float(torch.load(ckpt_path, map_location="cpu").get("best_solve_pct", 0.0))
        gate = check_promotion_gate(best_eval, baseline_solve_pct=prior_best)
        save_target = ckpt_path if (gate["passed"] or not os.path.exists(ckpt_path)) else os.path.join(args.data_dir, "code_lm_candidate.pt")
        if save_target != ckpt_path:
            print(f"[PROMOTION GATE]   blocked overwrite of {prior_best}% checkpoint ({gate['checks']}); saved candidate -> {save_target}", flush=True)

        torch.save({
            "model": best_state,
            "vocab_size": tok.vocab_size,
            "block_size": block_size,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "params": n_params,
            "best_solve_pct": best_eval["solve_pct"],
        }, save_target)
        print(f"Saved checkpoint -> {save_target}")
    print("\n=== Unified Held-Out Samples ===")
    for s in best_eval["samples"]:
        print(f"[{s['kind']}] ({s['channel']}) {s['prompt']!r}")
        if s["env_probe"]:
            print(f"  ENV_PROBE: {s['env_probe']!r} -> {s['env_obs']!r}")
        if s["assert_code"]:
            print(f"  ASSERT: {s['assert_code']!r}")
        if s["code"]:
            print(f"  CODE: {s['code']!r} -> rc={s['rc']} out={s['out']!r} (exp={s['expected']!r})")
        print(f"  SAY:  {s['say']!r}")


if __name__ == "__main__":
    main()
