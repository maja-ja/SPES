#!/usr/bin/env python3
"""
Dual-Channel Code-Grounded Bilingual LLM Trained From Scratch (0).

Dynamic Grammar State Machine during decoding:
  1. Router step (# ASK: ...\n -> chooses # CODE:\n, # CMD: , or # Q_HUMAN: )
  2. # Q_HUMAN: -> unlocks UTF-8 natural language to ask clarifying questions
  3. # CODE:\n / # CMD: / # FIX:\n -> locks hard code_only_allowed mask (0% prose),
     executes generated code in real Python/Shell sandbox, feeds real # OUT:/# RC:,
     then unlocks lang_allowed for grounded # SAY: summary.
"""

import argparse
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from code_corpus import run_py_verified
from code_tokenizer import CodeOnlyTokenizer
from probe import SandboxedShellTerminal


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
    def __init__(self, vocab_size, block_size=200, n_layer=6, n_head=8, n_embd=256):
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
    def generate(self, idx, max_new_tokens=72, temperature=0.0, stop_ids=(), output_mask=None, stop_on_newline=False, newline_id=-1):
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


def load_episodes(corpus_path, tok, block_size=200):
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
        if ln.startswith(("# OUT:", "# RC:", "# ERR:", "# OBS:", "# ASK:", "# SAY:", "# Q_HUMAN:")):
            break
        lines.append(ln)
    return "\n".join(lines).strip()


def run_dual_turn(model, tok, prompt_text, device, masks, sh_term, temperature=0.0):
    """Execute Dual-Channel decoding: Route -> (Clarify OR Code-Locked Exec -> Grounded SAY)."""
    model.eval()
    nl_id = tok.tok_to_id["\n"]
    stop_base = (tok.eos_id, tok.sep_id)
    p_ids = tok.encode(prompt_text, add_bos=True, add_eos=False)
    x = torch.tensor([p_ids], dtype=torch.long, device=device)

    # Check if prompt already ended with # FIX:\n
    if prompt_text.endswith("# FIX:\n"):
        channel = "# FIX:\n"
    else:
        r_out = model.generate(x, max_new_tokens=1, temperature=temperature, output_mask=masks["router"])
        ch_id = r_out[0, -1].item()
        channel = tok.id_to_tok[ch_id]
        x = r_out

    if channel == "# Q_HUMAN: ":
        q_out = model.generate(
            x, max_new_tokens=64, temperature=temperature, stop_ids=stop_base,
            output_mask=masks["lang"], stop_on_newline=True, newline_id=nl_id,
        )
        question = tok.decode(q_out[0, x.size(1) :].tolist(), skip_special=True).strip()
        return {
            "channel": channel,
            "code": "",
            "code_only": True,
            "rc": 0,
            "out": "",
            "say": question,
            "err": None,
        }

    # Code-only channel (# CODE:\n, # CMD: , or # FIX:\n)
    c_out = model.generate(
        x, max_new_tokens=64, temperature=temperature, stop_ids=stop_base,
        output_mask=masks["code"],
    )
    gen_code_raw = tok.decode(c_out[0, x.size(1) :].tolist(), skip_special=True)
    code_only_flag = not any(ord(ch) > 127 for ch in gen_code_raw)
    code = extract_code_block(gen_code_raw)

    if channel == "# CMD: ":
        cmd_line = code.splitlines()[0].strip() if code else ""
        if cmd_line:
            res = sh_term.execute(cmd_line)
            out = res["output"].splitlines()[0].strip() if res["output"] else ""
            rc = res["exit_code"]
            err = None if rc == 0 else f"rc={rc}"
        else:
            out, rc, err = "", 1, "EmptyCmd"
        code = cmd_line
    else:
        try:
            compile(code, "<dual>", "exec")
            out, rc, err = run_py_verified(code)
        except SyntaxError:
            out, rc, err = "", 1, "SyntaxError"

    # Grounded # SAY: generation using real execution # OUT: / # RC:
    full_prefix = prompt_text if prompt_text.endswith("# FIX:\n") else prompt_text + channel
    say_prompt = f"{full_prefix}{code}\n# OUT: {out[:80]}\n# RC: {rc}\n# SAY: "
    s_ids = tok.encode(say_prompt, add_bos=True, add_eos=False)
    sx = torch.tensor([s_ids], dtype=torch.long, device=device)
    s_out = model.generate(
        sx, max_new_tokens=64, temperature=temperature, stop_ids=stop_base,
        output_mask=masks["lang"], stop_on_newline=True, newline_id=nl_id,
    )
    say_text = tok.decode(s_out[0, len(s_ids) :].tolist(), skip_special=True).strip()

    return {
        "channel": channel,
        "code": code,
        "code_only": code_only_flag,
        "rc": rc,
        "out": out,
        "say": say_text,
        "err": err,
    }


def evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=60):
    subset = eval_items[:limit]
    code_only_ok = 0
    route_ok = 0
    solved = 0
    clarify_total = 0
    clarify_ok = 0
    exec_total = 0
    exec_rc0 = 0
    samples = {}

    for item in subset:
        res = run_dual_turn(model, tok, item["prompt"], device, masks, sh_term, temperature=0.0)
        if res["code_only"]:
            code_only_ok += 1
        if res["channel"] == item["expected_channel"]:
            route_ok += 1

        kind = item["kind"]
        if kind == "zh_clarify":
            clarify_total += 1
            if res["channel"] == "# Q_HUMAN: " and len(res["say"]) >= 4 and any(ord(c) > 127 for c in res["say"]):
                clarify_ok += 1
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
                "code": res["code"],
                "out": res["out"],
                "rc": res["rc"],
                "say": res["say"],
                "expected": item["expected"],
            }

    n = max(1, len(subset))
    return {
        "evaluated": len(subset),
        "code_only_pct": round(100.0 * code_only_ok / n, 1),
        "route_pct": round(100.0 * route_ok / n, 1),
        "exec_pct": round(100.0 * exec_rc0 / max(1, exec_total), 1),
        "clarify_pct": round(100.0 * clarify_ok / max(1, clarify_total), 1),
        "clarify_ok": clarify_ok,
        "clarify_total": clarify_total,
        "exact_solved": solved,
        "solve_pct": round(100.0 * solved / n, 1),
        "samples": list(samples.values()),
    }


def rl_execution_tune(model, tok, device, code_mask, rl_steps=50, group_k=4, lr=5e-5, kl_beta=0.15, seed=42):
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    rl_prompts = []
    for _ in range(100):
        a, b, n = rng.randint(2, 25), rng.randint(1, 15), rng.randint(3, 12)
        k = rng.randint(0, 3)
        if k == 0:
            rl_prompts.append({"prompt": f"# ASK: 幫我算 1 到 {n} 的平方和\n# CODE:\n", "expected": str(sum(x * x for x in range(1, n + 1)))})
        elif k == 1:
            rl_prompts.append({"prompt": f"# ASK: 計算 {a} 乘以 {b} 再加 {a}\n# CODE:\n", "expected": str(a * b + a)})
        elif k == 2:
            m = n + 4
            rl_prompts.append({"prompt": f"# ASK: 把 1 到 {m} 之間的偶數加起來\n# CODE:\n", "expected": str(sum(x for x in range(1, m + 1) if x % 2 == 0))})
        else:
            rl_prompts.append({"prompt": f"# ASK: 安全計算 {a} 除以 0 避免除零錯誤\n# TRY:\nprint({a} // 0)\n# ERR: ZeroDivisionError\n# FIX:\n", "expected": "0"})

    avg_rewards = []
    for _ in range(rl_steps):
        item = rng.choice(rl_prompts)
        p_ids = tok.encode(item["prompt"], add_bos=True, add_eos=False)
        rollouts, rewards = [], []
        model.eval()
        for _ in range(group_k):
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_ids = model.generate(
                x, max_new_tokens=56, temperature=0.75, stop_ids=(tok.eos_id, tok.sep_id), output_mask=code_mask
            )
            seq = out_ids[0].tolist()
            code = extract_code_block(tok.decode(seq[len(p_ids) :], skip_special=True))
            if not code:
                rew = -1.0
            else:
                try:
                    compile(code, "<rl>", "exec")
                    out, rc, _ = run_py_verified(code)
                    rew = 2.0 if (rc == 0 and out == item["expected"]) else (0.2 if rc == 0 else -0.5)
                except SyntaxError:
                    rew = -1.0
            rollouts.append(seq[: model.block_size + 1])
            rewards.append(rew)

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
            logp = F.log_softmax(logits, dim=-1)
            with torch.no_grad():
                ref_logits, _ = ref_model(inp)
                ref_probs = F.softmax(ref_logits, dim=-1)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
            gs = len(p_ids) - 1
            tok_logp = logp[0, gs:, :].gather(1, tgt[0, gs:].unsqueeze(1)).squeeze(1)
            kl = (ref_probs[0, gs:, :] * (ref_logp[0, gs:, :] - logp[0, gs:, :])).sum(dim=-1).mean()
            total_loss = total_loss + (-adv * tok_logp.mean() + kl_beta * kl) / group_k
        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return round(sum(avg_rewards) / max(1, len(avg_rewards)), 3)


def main():
    parser = argparse.ArgumentParser(description="Dual-Channel Bilingual + Code-Locked SPES LLM")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--rl-steps", type=int, default=50)
    parser.add_argument("--eval-limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ask", default="", help="Chinese/English request -> auto-route (Clarify OR Code+Exec+Say)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer()
    masks = {
        "code": torch.tensor(tok.output_allowed, dtype=torch.bool, device=device),
        "lang": torch.tensor(tok.lang_allowed, dtype=torch.bool, device=device),
        "router": torch.tensor(tok.router_allowed, dtype=torch.bool, device=device),
    }
    ckpt_path = os.path.join(args.data_dir, "code_lm_dual.pt")
    sh_term = SandboxedShellTerminal()

    if args.ask:
        ckpt = torch.load(ckpt_path, map_location=device)
        model = SpesCodeGPT(tok.vocab_size, block_size=200).to(device)
        model.load_state_dict(ckpt["model"])
        res = run_dual_turn(model, tok, f"# ASK: {args.ask}\n", device, masks, sh_term, temperature=0.0)
        print(f"=== CHANNEL: {res['channel'].strip()} ===")
        if res["code"]:
            print(f"[CODE-LOCKED]:\n{res['code']}")
            print(f"[EXEC rc={res['rc']}]: {res['out']}")
        print(f"[LANG SAY/ASK]: {res['say']}")
        return

    corpus_path = os.path.join(args.data_dir, "corpus_dual.txt")
    eval_path = os.path.join(args.data_dir, "eval_dual.json")
    in_data, tgt_data = load_episodes(corpus_path, tok, block_size=200)
    eval_items = json.load(open(eval_path, "r", encoding="utf-8"))

    model = SpesCodeGPT(vocab_size=tok.vocab_size, block_size=200, n_layer=6, n_head=8, n_embd=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized Dual-Channel SpesCodeGPT from 0: params={n_params:,}, vocab={tok.vocab_size}, device={device}, episodes={len(in_data)}", flush=True)

    eval0 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
    print(f"[STAGE 0 RANDOM]   route={eval0['route_pct']}% | code_only={eval0['code_only_pct']}% | exec={eval0['exec_pct']}% | clarify={eval0['clarify_pct']}% | solved={eval0['solve_pct']}% ({eval0['exact_solved']}/{eval0['evaluated']})", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    t0 = time.monotonic()
    N = in_data.size(0)
    for step in range(1, args.steps + 1):
        model.train()
        ix = torch.randint(0, N, (args.batch_size,))
        xb = in_data[ix].to(device)
        yb = tgt_data[ix].to(device)
        optimizer.zero_grad()
        _, loss = model(xb, yb, pad_id=tok.pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, 300, 600, 900, args.steps):
            print(f"  pretrain step {step:4d}/{args.steps} | loss={loss.item():.4f} | {time.monotonic() - t0:.1f}s", flush=True)

    eval1 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
    print(f"[STAGE 1 PRETRAIN] route={eval1['route_pct']}% | code_only={eval1['code_only_pct']}% | exec={eval1['exec_pct']}% | clarify={eval1['clarify_pct']}% ({eval1['clarify_ok']}/{eval1['clarify_total']}) | solved={eval1['solve_pct']}% ({eval1['exact_solved']}/{eval1['evaluated']})", flush=True)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_eval = eval1
    if args.rl_steps > 0:
        avg_r = rl_execution_tune(model, tok, device, masks["code"], rl_steps=args.rl_steps, group_k=4, lr=5e-5, kl_beta=0.15, seed=args.seed)
        eval2 = evaluate_dual(model, tok, eval_items, device, masks, sh_term, limit=args.eval_limit)
        print(f"[STAGE 2 EXEC-RL]  avg_reward={avg_r} | route={eval2['route_pct']}% | code_only={eval2['code_only_pct']}% | exec={eval2['exec_pct']}% | clarify={eval2['clarify_pct']}% | solved={eval2['solve_pct']}% ({eval2['exact_solved']}/{eval2['evaluated']})", flush=True)
        if eval2["solve_pct"] >= best_eval["solve_pct"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = eval2
        else:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(f"[BEST CHECKPOINT]  kept Stage 1 ({best_eval['solve_pct']}% >= Stage 2 {eval2['solve_pct']}%)", flush=True)

    torch.save({"model": best_state, "vocab_size": tok.vocab_size, "params": n_params, "best_solve_pct": best_eval["solve_pct"]}, ckpt_path)
    print(f"Saved checkpoint -> {ckpt_path}")
    print("\n=== Dual-Channel Held-Out Samples ===")
    for s in best_eval["samples"]:
        print(f"[{s['kind']}] ({s['channel']}) {s['prompt']!r}")
        if s["code"]:
            print(f"  CODE: {s['code']!r} -> rc={s['rc']} out={s['out']!r} (exp={s['expected']!r})")
        print(f"  SAY:  {s['say']!r}")


if __name__ == "__main__":
    main()
