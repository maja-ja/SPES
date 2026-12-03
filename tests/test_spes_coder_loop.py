"""Tests for SPES L1-L8 coder & self-repair loop."""

from __future__ import annotations

import spes_coder_loop


def test_l1_to_l8_standards_and_self_repair() -> None:
    assert len(spes_coder_loop.LEVEL_STANDARDS) == 8
    for lvl in ("L1", "L3", "L5", "L8"):
        res = spes_coder_loop.run_coder_loop(level=lvl, use_spes=False, simulate_bug_first=True, max_iters=3)
        assert res["level"] == lvl
        assert res["passed"] is True
        assert res["repaired"] is True
        assert res["iterations"] == 2
        assert res["history"][0]["passed"] is False
        assert res["history"][1]["passed"] is True
    print("ALL_SPES_CODER_LOOP_TESTS_PASSED")


if __name__ == "__main__":
    test_l1_to_l8_standards_and_self_repair()
