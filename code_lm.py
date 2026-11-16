#!/usr/bin/env python3
"""
SPES Code-Only LLM Trained From Scratch (Random Weights 0 -> Executable Code).

Uses PyTorch + Apple Silicon MPS GPU acceleration:
  - Architecture: Causal Pre-LN Transformer (SpesCodeGPT, ~4.8M params)
  - Stage 0: Random weight baseline evaluation (expects ~0% valid code)
  - Stage 1: Autoregressive Code-Only Pretraining on verified episodes
  - Stage 2: GRPO-style Verifiable Execution RL against real Python sandbox
  - Inference: Code-Only generation stopping at # OUT: / <SEP> / <EOS>
"""

import argparse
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
    def __init__(self, vocab_size, block_size=128, n_layer=6, n_head=8, n_embd=256):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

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
    def generate(self, idx, max_new_tokens=96, temperature=0.0, stop_ids=()):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if idx.size(0) == 1 and next_id.item() in stop_ids:
                break
        return idx


def load_episodes_tensor(corpus_path, tok, block_size=128):
    raw = open(corpus_path, "r", encoding="utf-8").read()
    chunks = [c.strip() + "\n" for c in raw.split("<SEP>") if c.strip()]
    sequences = []
    for ch in chunks:
        ids = tok.encode(ch, add_bos=True, add_eos=True)
        if len(ids) > block_size + 1:
            ids = ids[: block_size + 1]
        else:
            ids = ids + [tok.pad_id] * (block_size + 1 - len(ids))
        sequences.append(ids)
    data = torch.tensor(sequences, dtype=torch.long)
    return data


def extract_code_block(generated_text):
    """Extract executable Python block up to # OUT: or # RC: marker."""
    lines = []
    for ln in generated_text.splitlines():
        if ln.startswith(("# OUT:", "# RC:", "# ERR:", "# OBS:")):
            break
        lines.append(ln)
    return "\n".join(lines).strip()


def evaluate_prompts(model, tok, eval_items, device, limit=40, show_samples=2):
    model.eval()
    subset = eval_items[:limit]
    syntax_ok = 0
    exec_ok = 0
    solved = 0
    samples = []

    for item in subset:
        prompt = item["prompt"]
        p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate(x, max_new_tokens=64, temperature=0.0, stop_ids=(tok.eos_id, tok.sep_id))
        gen_only = tok.decode(out_ids[0, len(p_ids) :].tolist(), skip_special=True)
        code = extract_code_block(gen_only)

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

        if len(samples) < show_samples:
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
        "syntax_ok": syntax_ok,
        "syntax_pct": round(100.0 * syntax_ok / n, 1),
        "exec_rc0": exec_ok,
        "exec_pct": round(100.0 * exec_ok / n, 1),
        "exact_solved": solved,
        "solve_pct": round(100.0 * solved / n, 1),
        "samples": samples,
    }


def rl_execution_tune(model, tok, eval_items, device, rl_steps=60, group_k=4, lr=5e-5, kl_beta=0.15, seed=42):
    """Stage 2: GRPO-style verifiable execution RL with KL anchor to Stage-1 reference."""
    import copy
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Build synthetic training prompts disjoint from eval_items
    rl_prompts = []
    for _ in range(120):
        a = rng.randint(2, 25)
        b = rng.randint(1, 15)
        n = rng.randint(3, 12)
        kind = rng.randint(0, 4)
        if kind == 0:
            rl_prompts.append({"prompt": f"# OBS: task=sum_sq n={n}\n# TRY:\n", "expected": str(sum(x * x for x in range(1, n + 1)))})
        elif kind == 1:
            rl_prompts.append({"prompt": f"# OBS: task=add_mul a={a} b={b}\n# TRY:\n", "expected": str(a * b + a)})
        elif kind == 2:
            rl_prompts.append({"prompt": f"# OBS: task=even_sum n={n + 4}\n# TRY:\n", "expected": str(sum(x for x in range(1, n + 5) if x % 2 == 0))})
        elif kind == 3:
            rl_prompts.append({"prompt": f"# OBS: task=safe_div a={a} b=0\n# TRY:\nprint({a} // 0)\n# ERR: ZeroDivisionError\n# FIX:\n", "expected": "0"})
        else:
            rl_prompts.append({"prompt": f"# OBS: task=safe_sum a={a} b={b}\n# TRY:\nprint(sum([{a}, {str(b)!r}]))\n# ERR: TypeError\n# FIX:\n", "expected": str(a + b)})

    avg_rewards = []
    for step in range(1, rl_steps + 1):
        item = rng.choice(rl_prompts)
        p_ids = tok.encode(item["prompt"], add_bos=True, add_eos=False)
        rollouts = []
        rewards = []

        model.eval()
        for _ in range(group_k):
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            out_ids = model.generate(x, max_new_tokens=56, temperature=0.75, stop_ids=(tok.eos_id, tok.sep_id))
            full_seq = out_ids[0].tolist()
            gen_text = tok.decode(full_seq[len(p_ids) :], skip_special=True)
            code = extract_code_block(gen_text)
            if not code:
                rew = -1.0
            else:
                try:
                    compile(code, "<rl>", "exec")
                    out, rc, _ = run_py_verified(code)
                    if rc != 0:
                        rew = -0.5
                    elif out == item["expected"]:
                        rew = 2.0
                    else:
                        rew = 0.2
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
    parser = argparse.ArgumentParser(description="Train Code-Only SPES LLM from scratch (0 -> runnable code)")
    parser.add_argument("--data-dir", default="/tmp/spes_code_lm")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--rl-steps", type=int, default=80)
    parser.add_argument("--eval-limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="", help="Run inference on a code prompt using saved checkpoint")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = CodeOnlyTokenizer()
    ckpt_path = os.path.join(args.data_dir, "code_lm_ckpt.pt")

    if args.prompt:
        ckpt = torch.load(ckpt_path, map_location=device)
        model = SpesCodeGPT(tok.vocab_size).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        p_ids = tok.encode(args.prompt, add_bos=True, add_eos=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate(x, max_new_tokens=72, temperature=0.0, stop_ids=(tok.eos_id, tok.sep_id))
        gen = tok.decode(out_ids[0, len(p_ids) :].tolist(), skip_special=True)
        code = extract_code_block(gen)
        out, rc, err = run_py_verified(code)
        print("=== GENERATED CODE ===")
        print(code)
        print(f"=== EXECUTION (rc={rc}, err={err}) ===")
        print(out)
        return

    corpus_path = os.path.join(args.data_dir, "corpus.txt")
    eval_path = os.path.join(args.data_dir, "eval_prompts.json")
    data = load_episodes_tensor(corpus_path, tok, block_size=128)
    eval_items = json.load(open(eval_path, "r", encoding="utf-8"))

    model = SpesCodeGPT(vocab_size=tok.vocab_size, block_size=128, n_layer=6, n_head=8, n_embd=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized SpesCodeGPT from scratch (0): params={n_params:,}, vocab={tok.vocab_size}, device={device}, episodes={len(data)}", flush=True)

    # Stage 0: Random weights baseline
    eval0 = evaluate_prompts(model, tok, eval_items, device, limit=args.eval_limit, show_samples=1)
    print(f"[STAGE 0 RANDOM]   syntax={eval0['syntax_pct']}% | exec_rc0={eval0['exec_pct']}% | solved={eval0['solve_pct']}% ({eval0['exact_solved']}/{eval0['evaluated']})", flush=True)

    # Stage 1: Autoregressive Code-Only Pretraining
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    t0 = time.monotonic()
    N = data.size(0)
    for step in range(1, args.steps + 1):
        model.train()
        ix = torch.randint(0, N, (args.batch_size,))
        batch = data[ix].to(device)
        xb, yb = batch[:, :-1], batch[:, 1:]
        optimizer.zero_grad()
        _, loss = model(xb, yb, pad_id=tok.pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step in (1, 150, 400, 700, args.steps):
            dt = time.monotonic() - t0
            print(f"  pretrain step {step:4d}/{args.steps} | loss={loss.item():.4f} | {dt:.1f}s", flush=True)

    eval1 = evaluate_prompts(model, tok, eval_items, device, limit=args.eval_limit, show_samples=2)
    print(f"[STAGE 1 PRETRAIN] syntax={eval1['syntax_pct']}% | exec_rc0={eval1['exec_pct']}% | solved={eval1['solve_pct']}% ({eval1['exact_solved']}/{eval1['evaluated']})", flush=True)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_eval = eval1

    # Stage 2: Verifiable Execution RL (GRPO with KL anchor)
    if args.rl_steps > 0:
        avg_r = rl_execution_tune(model, tok, eval_items, device, rl_steps=args.rl_steps, group_k=4, lr=5e-5, kl_beta=0.15, seed=args.seed)
        eval2 = evaluate_prompts(model, tok, eval_items, device, limit=args.eval_limit, show_samples=3)
        print(f"[STAGE 2 EXEC-RL]  avg_rollout_reward={avg_r} | syntax={eval2['syntax_pct']}% | exec_rc0={eval2['exec_pct']}% | solved={eval2['solve_pct']}% ({eval2['exact_solved']}/{eval2['evaluated']})", flush=True)
        if eval2["solve_pct"] >= best_eval["solve_pct"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_eval = eval2
        else:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            print(f"[BEST CHECKPOINT]  kept Stage 1 ({best_eval['solve_pct']}% >= Stage 2 {eval2['solve_pct']}%)", flush=True)

    torch.save({"model": best_state, "vocab_size": tok.vocab_size, "params": n_params, "best_solve_pct": best_eval["solve_pct"]}, ckpt_path)
    print(f"Saved checkpoint -> {ckpt_path}")
    print("\n=== Sample Held-Out Generations ===")
    for s in best_eval["samples"]:
        print(f"[{s['kind']}] PROMPT: {s['prompt']!r}")
        print(f"  CODE: {s['code']!r}")
        print(f"  EXEC: rc={s['rc']} out={s['out']!r} (expected={s['expected']!r})")


if __name__ == "__main__":
    main()
