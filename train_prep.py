#!/usr/bin/env python3
"""
SPES-Swarm LLM Flywheel Dataset Sanitizer & Training Packager (S21-S25).

Reads raw/merged SFT and DPO JSONL trajectories produced by probe.py,
sanitizes host-specific environment secrets (SSH_AUTH_SOCK, LaunchInstanceID,
usernames, home paths), validates schemas, performs a deterministic 90/10
train/valid split compatible with MLX-LM / TRL, and writes training configs.
"""

import argparse
import hashlib
import json
import os
import random
import re

SECRET_PATTERNS = [
    (re.compile(r"SSH_AUTH_SOCK=[^\s\"\\]+"), "SSH_AUTH_SOCK=<REDACTED>"),
    (re.compile(r"LaunchInstanceID=[0-9A-Za-z-]+"), "LaunchInstanceID=<REDACTED>"),
    (re.compile(r"SECURITYSESSIONID=[0-9A-Za-z]+"), "SECURITYSESSIONID=<REDACTED>"),
    (re.compile(r"(USER|LOGNAME)=[^\s\"\\]+"), r"\1=<USER>"),
    (re.compile(r"HOME=/Users/[^\s\"\\]+"), "HOME=/Users/<USER>"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "/Users/<USER>"),
]


def sanitize_text(text):
    redactions = 0
    out = text
    for pat, repl in SECRET_PATTERNS:
        out, n = pat.subn(repl, out)
        redactions += n
    return out, redactions


def sanitize_obj(obj):
    redactions = 0
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        res = []
        for item in obj:
            s_item, n = sanitize_obj(item)
            res.append(s_item)
            redactions += n
        return res, redactions
    if isinstance(obj, dict):
        res = {}
        for k, v in obj.items():
            s_v, n = sanitize_obj(v)
            res[k] = s_v
            redactions += n
        return res, redactions
    return obj, 0


def load_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def validate_sft(row):
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return False
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            return False
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False
    return True


def validate_dpo(row):
    for k in ("prompt", "chosen", "rejected"):
        if not isinstance(row.get(k), str) or not row[k].strip():
            return False
    return row["chosen"] != row["rejected"]


def dedupe_rows(rows, key_fn):
    seen = set()
    out = []
    for r in rows:
        h = hashlib.sha1(key_fn(r).encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(r)
    return out


def split_train_val(rows, val_ratio=0.1, seed=42):
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    val_n = max(1, int(len(rows) * val_ratio)) if len(rows) >= 10 else 0
    val_set = set(idx[:val_n])
    train = [rows[i] for i in range(len(rows)) if i not in val_set]
    val = [rows[i] for i in range(len(rows)) if i in val_set]
    return train, val


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def check_backends():
    avail = {}
    for mod in ("mlx", "mlx_lm", "torch", "transformers", "peft", "trl"):
        try:
            __import__(mod)
            avail[mod] = True
        except ImportError:
            avail[mod] = False
    return avail


def dream_replay_dpo_to_sft(dpo_rows, max_dreams=100):
    """S37: Synthesize error-recovery multi-turn SFT trajectories from verified DPO contrasts."""
    dreams = []
    for row in dpo_rows[:max_dreams]:
        try:
            good = json.loads(row["chosen"])
            bad = json.loads(row["rejected"])
        except Exception:
            continue
        bad_cmd = bad.get("cmd", "")
        bad_reason = bad.get("reason", "<empty>")
        good_cmd = good.get("cmd", "")
        good_rew = good.get("observed_reward", 0)
        if not (bad_cmd and good_cmd):
            continue
        dreams.append({
            "messages": [
                {"role": "system", "content": "你是自主終端試探 Agent，能從失敗的終端回饋中修正策略並產出有效指令。"},
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": json.dumps({"cmd": bad_cmd}, ensure_ascii=False)},
                {"role": "user", "content": f"上次嘗試失敗（reward=0）：{bad_reason}。請根據錯誤修正並重試。"},
                {"role": "assistant", "content": json.dumps({"reflection": "放棄無效試探，改用高資訊回饋指令", "cmd": good_cmd, "expected_reward": good_rew}, ensure_ascii=False)},
            ],
            "dream": True,
        })
    return dreams


def pack_datasets(sft_in, dpo_in, out_dir, seed=42, include_dream=False):
    os.makedirs(out_dir, exist_ok=True)
    raw_sft = load_jsonl(sft_in)
    raw_dpo = load_jsonl(dpo_in)

    total_redactions = 0
    clean_sft = []
    for r in raw_sft:
        if not validate_sft(r):
            continue
        sr, n = sanitize_obj({"messages": r["messages"]})
        total_redactions += n
        if "reward" in r:
            sr["reward"] = r["reward"]
        clean_sft.append(sr)

    clean_dpo = []
    for r in raw_dpo:
        if not validate_dpo(r):
            continue
        sr, n = sanitize_obj(r)
        total_redactions += n
        clean_dpo.append(sr)

    clean_sft = dedupe_rows(clean_sft, lambda r: json.dumps(r["messages"], sort_keys=True, ensure_ascii=False))
    clean_dpo = dedupe_rows(clean_dpo, lambda r: f"{r['prompt']}|{r['chosen']}|{r['rejected']}")

    dream_count = 0
    if include_dream and clean_dpo:
        dreams = dream_replay_dpo_to_sft(clean_dpo)
        dream_count = len(dreams)
        clean_sft.extend(dreams)

    sft_train, sft_val = split_train_val(clean_sft, val_ratio=0.1, seed=seed)
    dpo_train, dpo_val = split_train_val(clean_dpo, val_ratio=0.1, seed=seed)

    # MLX-LM expects train.jsonl / valid.jsonl with {"messages": [...]}
    write_jsonl(os.path.join(out_dir, "train.jsonl"), [{"messages": r["messages"]} for r in sft_train])
    write_jsonl(os.path.join(out_dir, "valid.jsonl"), [{"messages": r["messages"]} for r in sft_val])
    write_jsonl(os.path.join(out_dir, "dpo_train.jsonl"), dpo_train)
    write_jsonl(os.path.join(out_dir, "dpo_valid.jsonl"), dpo_val)

    avg_chars = (
        round(sum(sum(len(m["content"]) for m in r["messages"]) for r in clean_sft) / len(clean_sft), 1)
        if clean_sft else 0.0
    )

    lora_cfg = (
        f"model: Qwen/Qwen2.5-1.5B-Instruct\n"
        f"train: true\n"
        f"data: {out_dir}\n"
        f"fine_tune_type: lora\n"
        f"batch_size: 2\n"
        f"iters: 400\n"
        f"learning_rate: 1e-4\n"
        f"num_layers: 8\n"
        f"adapter_path: {os.path.join(out_dir, 'adapters')}\n"
    )
    cfg_path = os.path.join(out_dir, "mlx_lora_config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(lora_cfg)

    backends = check_backends()
    report = {
        "sft_input_rows": len(raw_sft),
        "sft_clean_unique": len(clean_sft),
        "sft_train": len(sft_train),
        "sft_valid": len(sft_val),
        "dpo_input_rows": len(raw_dpo),
        "dpo_clean_unique": len(clean_dpo),
        "dpo_train": len(dpo_train),
        "dpo_valid": len(dpo_val),
        "avg_sft_chars": avg_chars,
        "dream_replay_added": dream_count,
        "secrets_redacted": total_redactions,
        "out_dir": out_dir,
        "mlx_config": cfg_path,
        "backends_available": backends,
    }
    with open(os.path.join(out_dir, "pack_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main():
    parser = argparse.ArgumentParser(description="SPES-Swarm Dataset Sanitizer & Training Packager")
    parser.add_argument("--sft", default="/tmp/spes_flywheel/master_sft.jsonl")
    parser.add_argument("--dpo", default="/tmp/spes_flywheel/master_dpo.jsonl")
    parser.add_argument("--out", default="/tmp/spes_flywheel/packed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dream", action="store_true", help="S37: synthesize counterfactual error-recovery SFT from DPO")
    args = parser.parse_args()

    rep = pack_datasets(args.sft, args.dpo, args.out, seed=args.seed, include_dream=args.dream)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
