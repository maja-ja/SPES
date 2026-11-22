"""Autonomous Explorer Living Stdlib (verified by SPES Dual-Channel Sandbox)."""

def spes_clamp_val(x, lo, hi):
    return max(lo, min(hi, x))

def spes_max_safe(xs):
    return max(xs) if xs else 0

def spes_sq_sum(n):
    return sum(i * i for i in range(1, n + 1)) if n > 0 else 0

# Self-verification assertions (public + adversarial edge):
assert spes_clamp_val(3, 2, 11) == 3
assert spes_clamp_val(-3, 2, 11) == 2 and spes_clamp_val(18, 2, 11) == 11
assert spes_max_safe([-10, -5, -15]) == -5
assert spes_max_safe([]) == 0
assert spes_sq_sum(5) == 55
assert spes_sq_sum(0) == 0 and spes_sq_sum(-2) == 0
