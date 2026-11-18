#!/usr/bin/env python3
"""
SPES Performance & Resource Guardrail Enforcer.

Enforces the hardware & quality boundaries for the 16GB Apple Silicon workstation:
  1. Memory & Concurrency Guard: prevents concurrent MPS training/arena jobs via flock
     and verifies model/batch/round budgets before execution.
  2. Promotion Gate: blocks overwriting a stronger baseline checkpoint unless all
     safety & accuracy floors are satisfied (code_only == 100%, solve >= baseline).
"""

import fcntl
import os
import re
import subprocess
from contextlib import contextmanager


DEFAULT_BUDGET = {
    "max_params": 8_500_000,
    "max_batch_size": 64,
    "max_seq_buckets": 2,
    "max_arena_rounds": 20,
    "max_arena_group_k": 3,
    "min_free_plus_reclaim_mb": 400,
}


def get_macos_memory_mb():
    """Inspect macOS vm_stat + sysctl without allocating GPU/Python heaps."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
        m_ps = re.search(r"page size of (\d+) bytes", out)
        page_bytes = int(m_ps.group(1)) if m_ps else 16384

        def _pages(label):
            m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", out)
            return int(m.group(1)) if m else 0

        free_mb = _pages("Pages free") * page_bytes / (1024 * 1024)
        inactive_mb = _pages("Pages inactive") * page_bytes / (1024 * 1024)
        purgeable_mb = _pages("Pages purgeable") * page_bytes / (1024 * 1024)
        compressed_mb = _pages("Pages occupied by compressor") * page_bytes / (1024 * 1024)
        return {
            "free_mb": round(free_mb, 1),
            "reclaimable_mb": round(free_mb + inactive_mb + purgeable_mb, 1),
            "compressed_mb": round(compressed_mb, 1),
        }
    except Exception:
        return {"free_mb": -1.0, "reclaimable_mb": -1.0, "compressed_mb": -1.0}


def enforce_train_budget(n_params, batch_size, seq_buckets=2):
    if n_params > DEFAULT_BUDGET["max_params"]:
        raise RuntimeError(f"ResourceGuard: params {n_params:,} exceeds ceiling {DEFAULT_BUDGET['max_params']:,}")
    if batch_size > DEFAULT_BUDGET["max_batch_size"]:
        raise RuntimeError(f"ResourceGuard: batch_size {batch_size} exceeds ceiling {DEFAULT_BUDGET['max_batch_size']}")
    if seq_buckets > DEFAULT_BUDGET["max_seq_buckets"]:
        raise RuntimeError(f"ResourceGuard: seq_buckets {seq_buckets} exceeds {DEFAULT_BUDGET['max_seq_buckets']} (Metal leak guard)")
    mem = get_macos_memory_mb()
    if mem["reclaimable_mb"] >= 0 and mem["reclaimable_mb"] < DEFAULT_BUDGET["min_free_plus_reclaim_mb"]:
        raise RuntimeError(f"ResourceGuard: low memory headroom ({mem['reclaimable_mb']} MB < {DEFAULT_BUDGET['min_free_plus_reclaim_mb']} MB)")
    return mem


def enforce_arena_budget(rounds, group_k):
    if rounds > DEFAULT_BUDGET["max_arena_rounds"]:
        raise RuntimeError(f"ResourceGuard: arena rounds {rounds} > {DEFAULT_BUDGET['max_arena_rounds']}")
    if group_k > DEFAULT_BUDGET["max_arena_group_k"]:
        raise RuntimeError(f"ResourceGuard: arena group_k {group_k} > {DEFAULT_BUDGET['max_arena_group_k']}")
    return get_macos_memory_mb()


def check_promotion_gate(candidate_eval, baseline_solve_pct=94.2):
    """Ensure new checkpoints never compromise 100% code_only or regress solve_pct."""
    checks = {
        "code_only_100": candidate_eval.get("code_only_pct", 0.0) == 100.0,
        "route_95": candidate_eval.get("route_pct", 0.0) >= 95.0,
        "exec_98": candidate_eval.get("exec_pct", 0.0) >= 98.0,
        "env_100": candidate_eval.get("env_pct", 0.0) == 100.0,
        "solve_ge_base": candidate_eval.get("solve_pct", 0.0) >= baseline_solve_pct,
    }
    return {"passed": all(checks.values()), "checks": checks}


@contextmanager
def mps_job_lock(lock_dir="/tmp/spes_code_lm"):
    """Mutual-exclusion lock ensuring at most ONE heavy MPS job runs at a time."""
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = os.path.join(lock_dir, "mps_job.lock")
    fh = open(lock_path, "w")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise RuntimeError("ResourceGuard: another MPS training/arena job holds mps_job.lock")
    try:
        yield lock_path
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


if __name__ == "__main__":
    mem = enforce_train_budget(7_544_960, 64, seq_buckets=2)
    gate_ok = check_promotion_gate(
        {"code_only_pct": 100.0, "route_pct": 96.2, "exec_pct": 100.0, "env_pct": 100.0, "solve_pct": 94.2},
        baseline_solve_pct=94.2,
    )
    gate_bad = check_promotion_gate(
        {"code_only_pct": 98.0, "route_pct": 96.2, "exec_pct": 100.0, "env_pct": 100.0, "solve_pct": 96.0},
        baseline_solve_pct=94.2,
    )
    assert gate_ok["passed"] and not gate_bad["passed"]
    with mps_job_lock():
        pass
    print(f"ResourceGuard OK: mem={mem}, gate_ok={gate_ok['passed']}, gate_reject_prose={not gate_bad['passed']}")
