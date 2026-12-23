"""Functional, dependency, and constant-time invariant verification gate."""

from __future__ import annotations

import sys
from keccak_sched.generator import load_kernel_schedule
from keccak_sched.lanes import PLAIN_RUN2_ORDER, PLAIN_RUN3_ORDER, run_state_mix, validate_schedule


def main() -> int:
    for kernel, ref_order in (("run2", PLAIN_RUN2_ORDER), ("run3", PLAIN_RUN3_ORDER)):
        order, src = load_kernel_schedule(kernel)
        ok, reason = validate_schedule(kernel, order)
        if not ok:
            print(f"FAIL: {kernel} ({src}): {reason}")
            return 1
        for seed in (0, 1, 42, 0xDEADBEEF):
            got = run_state_mix(seed, order)
            exp = run_state_mix(seed, ref_order)
            if got != exp:
                print(f"FAIL: {kernel} state mismatch for seed={seed}: {got} != {exp}")
                return 1
    print("VERIFY_PASS: run2 and run3 schedules are valid and functionally equivalent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
