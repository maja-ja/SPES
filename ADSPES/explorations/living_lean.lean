/- Autonomous Explorer Living Lean 4 Library (zero-Mathlib core) -/

-- skill: add_zero_right
theorem add_zero_right (n : Nat) : n + 0 = n := by
  rfl

-- skill: nat_add_comm
theorem nat_add_comm (a b : Nat) : a + b = b + a := by
  omega

-- skill: zero_add_left
theorem zero_add_left (n : Nat) : 0 + n = n := by
  omega

