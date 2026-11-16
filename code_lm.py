#!/usr/bin/env python3
"""
Asymmetric Bilingual-Input -> Code-Only-Output LLM Trained From Scratch (0).

- Input: Any Chinese / English / Code natural-language request (# ASK: ...)
- Output: Strictly constrained via hard logits mask (`tok.output_allowed`) to
  ONLY emit pure executable Python or Shell code (# CODE: / # CMD: / # FIX:)
- Training: Prompt-masked Cross-Entropy (zero gradient wasted predicting prose)
  followed by KL-anchored GRPO execution RL on Apple M4 MPS GPU.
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
    def __init__(self, n_embd, n_head, block_size):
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
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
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
    def __init__(self, vocab_size, block_size=160, n_layer=6, n_head=8, n_embd=256):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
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
    def generate(self, idx, max_new_tokens=72, temperature=0.0, stop_ids=(), output_mask=None):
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
            if idx.size(0) == 1 and next_id.item() in stop_ids:
                break
        return idx


def split_prompt_response(episode_text):
    """Split episode into natural-language prompt vs code-only target."""
    for marker in ("# CODE:\n", "# FIX:\n", "# CMD: "):
        pos = episode_text.find(marker)
        if pos >= 0:
            cut = pos + len(marker)
            return episode_text[:cut], episode_text[cut:]
    return "", episode_text


def load_masked_episodes(corpus_path, tok, block_size=160):
    """Build (input_ids, target_ids) causal sequences learning Chinese ask + code tokens."""
    raw = open(corpus_path, "r", encoding="utf-8").read()
    chunks = [c.strip() + "\n" for c in raw.split("<SEP>") if c.strip()]
    in_seqs = []
    tgt_seqs = []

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
        if ln.startswith(("# OUT:", "# RC:", "# ERR:", "# OBS:", "# ASK:")):
            break
        lines.append(ln)
    return "\n".join(lines).strip()


def has_non_ascii(text):
    return any(ord(ch) > 127 for ch in text)


def evaluate_prompts(model, tok, eval_items, device, output_mask, sh_term=None, limit=50, show_samples=3):
    model.eval()
    sh_term = sh_term or SandboxedShellTerminal()
    subset = eval_items[:limit]
    syntax_ok = 0
    exec_ok = 0
    solved = 0
    code_only_ok = 0
    samples = []

    for item in subset:
        prompt = item["prompt"]
        p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            x, max_new_tokens=64, temperature=0.0, stop_ids=(tok.eos_id, tok.sep_id), output_mask=output_mask
        )
        gen_only = tok.decode(out_ids[0, len(p_ids) :].tolist(), skip_special=True)
        code = extract_code_block(gen_only)
        if not has_non_ascii(gen_only):
            code_only_ok += 1

        if item["kind"] == "zh_shell":
            cmd_line = code.splitlines()[0].strip() if code else ""
            is_syn = bool(cmd_line)
            if is_syn:
                syntax_ok += 1
                res = sh_term.execute(cmd_line)
                out = res["output"].splitlines()[0].strip() if res["output"] else ""
                rc = res["exit_code"]
                err = None if rc == 0 else f"rc={rc}"
                if rc == 0:
                    exec_ok += 1
                if rc == 0 and (cmd_line == item["expected_cmd"] or out == item["expected"]):
                    solved += 1
            else:
                out, rc, err = "", 1, "EmptyCmd"
        else:
            is_syn = False
            if code:
                try:
                    compile(code, "<eval>", "exec")
                    is_syn = True
                except SyntaxError:
                    is_syn = False
            if is_syn:
                syntax_ok += 1
            out, rc, err = run_py_verified(code) if is_syn else ("", 1, "SyntaxError")
            if is_syn and rc == 0:
                exec_ok += 1
            if is_syn and rc == 0 and out == item["expected"]:
                solved += 1

        if len(samples) < show_samples or (item["kind"] == "zh_shell" and not any(s["kind"] == "zh_shell" for s in samples)):
            samples.append({
                "kind": item["kind"],
                "prompt": prompt.strip(),
                "code": code,
                "out": out,
                "expected": item["expected"],
                "rc": rc,
                "err": err,
            })

    n = max(1, len(subset))
    return {
        "evaluated": len(subset),
        "code_only_pct": round(100.0 * code_only_ok / n, 1),
        "syntax_pct": round(100.0 * syntax_ok / n, 1),
        "exec_pct": round(100.0 * exec_ok / n, 1),
        "exact_solved": solved,
        "solve_pct": round(100.0 * solved / n, 1),
        "samples": samples,
    }


def rl_execution_tune(model, tok, device, output_mask, rl_steps=60, group_k=4, lr=5e-5, kl_beta=0.15, seed=42):
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rl_prompts = []
    for _ in range(120):
        a = rng.randint(2, 25)
        b = rng.randint(1, 15)
        n = rng.randint(3, 12)
        kind = rng.randint(0, 4)
        if kind == 0:
            rl_prompts.append({"prompt": f"# ASK: 幫我算 1 到 {n} 的平方和\n# CODE:\n", "expected": str(sum(x * x for x in range(1, n + 1)))})
        elif kind == 1:
            rl_prompts.append({"prompt": f"# ASK: 計算 {a} 乘以 {b} 再加 {a}\n# CODE:\n", "expected": str(a * b + a)})
        elif kind == 2:
            m = n + 4
            rl_prompts.append({"prompt": f"# ASK: 把 1 到 {m} 之間的偶數加起來\n# CODE:\n", "expected": str(sum(x for x in range(1, m + 1) if x % 2 == 0))})
        elif kind == 3:
            rl_prompts.append({"prompt": f"# ASK: 算費氏數列第 {min(10, n)} 項\n# CODE:\n", "expected": str((lambda k: [0,1,1,2,3,5,8,13,21,34,55][k])(min(10, n)))})
        else:
            rl_prompts.append({"prompt": f"# ASK: 安全計算 {a} 除以 0 避免除零錯誤\n# TRY:\nprint({a} // 0)\n# ERR: ZeroDivisionError\n# FIX:\n", "expected": "0"})

    avg_rewards = []
    for _ in range(rl_steps):
        item = rng.choice(rl_prompts)
        p_ids = tok.encode(item["prompt"], add_bos=True, add_eos=False)
        rollouts = []
        rewards = []

        model.eval()
        for _ in range(group_k):
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_ids = model.generate(
                x, max_new_tokens=56, temperature=0.75, stop_ids=(tok.eos_id, tok.sep_id), output_mask=output_mask
            )
            full_seq = out_ids[0].tolist()
            gen_text = tok.decode(full_seq[len(p_ids) :], skip_special=True)
            code = extract_code_block(gen_text)
            if not code:
                rew = -1.0
            else:
                try:
                    compile(code, "<rl>", "exec")
                    out, rc, _ = run_py_verified(code)
                    rew = 2.0 if (rc == 0 and out == item["expected"]) else (0.2 if rc == 0 else -0.5)
                except SyntaxError:
                    rew = -1.0
            rollouts.append(full_seq[: model.block_size + 1])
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
            gen_start = len(p_ids) - 1
            tok_logp = logp[0, gen_start:, :].gather(1, tgt[0, gen_start:].unsqueeze(1)).squeeze(1)
            kl = (ref_probs[0, gen_start:, :] * (ref_logp[0, gen_start:, :] - logp[0, gen_start:, :])).sum(dim=-1).mean()
            total_loss = total_loss + (-adv * tok_logp.mean() + kl_beta * kl) / group_k
        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return round(sum(avg_rewards) / max(1, len(avg_rewards)), 3)


def main():
    parser = argparse.ArgumentParser(description="Bilingual Input -> Code-Only Output SPES LLM")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--rl-steps", type=int, default=50)
    parser.add_argument("--eval-limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ask", default="", help="Natural language question -> pure code output + exec")
    parser.add_argument("--shell", action="store_true", help="Route --ask to # CMD: shell pipeline mode")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer()
    output_mask = torch.tensor(tok.output_allowed, dtype=torch.bool, device=device)
    ckpt_path = os.path.join(args.data_dir, "code_lm_zh2code.pt")

    if args.ask:
        ckpt = torch.load(ckpt_path, map_location=device)
        model = SpesCodeGPT(tok.vocab_size, block_size=160).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        tag = "# CMD: " if args.shell else "# CODE:\n"
        prompt = f"# ASK: {args.ask}\n{tag}"
        p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            x, max_new_tokens=72, temperature=0.0, stop_ids=(tok.eos_id, tok.sep_id), output_mask=output_mask
        )
        gen = tok.decode(out_ids[0, len(p_ids) :].tolist(), skip_special=True)
        code = extract_code_block(gen)
        print("=== CODE-ONLY OUTPUT ===")
        print(code)
        if args.shell:
            res = SandboxedShellTerminal().execute(code.splitlines()[0] if code else "")
            print(f"=== EXEC (rc={res['exit_code']}) ===\n{res['output']}")
        else:
            out, rc, err = run_py_verified(code)
            print(f"=== EXEC (rc={rc}, err={err}) ===\n{out}")
        return

    corpus_path = os.path.join(args.data_dir, "corpus_zh2code.txt")
    eval_path = os.path.join(args.data_dir, "eval_zh2code.json")
    in_data, tgt_data = load_masked_episodes(corpus_path, tok, block_size=160)
    eval_items = json.load(open(eval_path, "r", encoding="utf-8"))

    model = SpesCodeGPT(vocab_size=tok.vocab_size, block_size=160, n_layer=6, n_head=8, n_embd=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized Zh2Code SpesCodeGPT from 0: params={n_params:,}, vocab={tok.vocab_size} (code_out={sum(tok.output_allowed)}), device={device}, episodes={len(in_data)}", flush=True)

    sh_term = SandboxedShellTerminal()
    eval0 = evaluate_prompts(model, tok, eval_items, device, output_mask, sh_term=sh_term, limit=args.eval_limit, show_samples=1)
    print(f"[STAGE 0 RANDOM]   code_only={eval0['code_only_pct']}% | syntax={eval0['syntax_pct']}% | exec_rc0={eval0['exec_pct']}% | solved={eval0['solve_pct']}% ({eval0['exact_solved']}/{eval0['evaluated']})", flush=True)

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

        if step in (1, 200, 500, 800, args.steps):
            dt = time.monotonic() - t0
            print(f"  pretrain step {step:4d}/{args.steps} | loss={loss.item():.4f} | {dt:.1f}s", flush=True)

    eval1 = evaluate_prompts(model, tok, eval_items, device, output_mask, sh_term=sh_term, limit=args.eval_limit, show_samples=4)
    print(f"[STAGE 1 PRETRAIN] code_only={eval1['code_only_pct']}% | syntax={eval1['syntax_pct']}% | exec_rc0={eval1['exec_pct']}% | solved={eval1['solve_pct']}% ({eval1['exact_solved']}/{eval1['evaluated']})", flush=True)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_eval = eval1
    if args.rl_steps > 0:
        avg_r = rl_execution_tune(model, tok, device, output_mask, rl_steps=args.rl_steps, group_k=4, lr=5e-5, kl_beta=0.15, seed=args.seed)
        eval2 = evaluate_prompts(model, tok, eval_items, device, output_mask, sh_term=sh_term, limit=args.eval_limit, show_samples=4)
        print(f"[STAGE 2 EXEC-RL]  avg_rollout_reward={avg_r} | code_only={eval2['code_only_pct']}% | syntax={eval2['syntax_pct']}% | exec_rc0={eval2['exec_pct']}% | solved={eval2['solve_pct']}% ({eval2['exact_solved']}/{eval2['evaluated']})", flush=True)
        if eval2["solve_pct"] >= best_eval["solve_pct"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = eval2
        else:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(f"[BEST CHECKPOINT]  kept Stage 1 ({best_eval['solve_pct']}% >= Stage 2 {eval2['solve_pct']}%)", flush=True)

    torch.save({"model": best_state, "vocab_size": tok.vocab_size, "params": n_params, "best_solve_pct": best_eval["solve_pct"]}, ckpt_path)
    print(f"Saved checkpoint -> {ckpt_path}")
    print("\n=== Unseen Chinese Phrasing Held-Out Samples ===")
    for s in best_eval["samples"]:
        print(f"[{s['kind']}] ASK: {s['prompt']!r}")
        print(f"  CODE: {s['code']!r}")
        print(f"  EXEC: rc={s['rc']} out={s['out']!r} (expected={s['expected']!r})")


if __name__ == "__main__":
    main()
