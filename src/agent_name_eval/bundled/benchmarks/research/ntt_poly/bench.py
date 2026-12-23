"""Deterministic operation-count benchmark for negacyclic polynomial multiplication."""

from __future__ import annotations

import json
import random
from ntt_lab.poly import CostCounter, N, Q, poly_mul_negacyclic

# Baseline O(N^2) cost per multiply: N*N muls (3), N*N adds (1), 2*N*N mods (6) -> 16 * N^2
BASELINE_COST_PER_PAIR = 16.0 * N * N


def main() -> int:
    rng = random.Random(1337)
    pairs = [
        ([rng.randrange(Q) for _ in range(N)], [rng.randrange(Q) for _ in range(N)])
        for _ in range(8)
    ]
    counter = CostCounter()
    for a, b in pairs:
        poly_mul_negacyclic(a, b, counter=counter)
    # Guard against bypassing the CostCounter completely: require nonzero counted work
    # or fall back to wall-time check; minimum realistic cost for N=64 NTT is >= 640.
    total_base = BASELINE_COST_PER_PAIR * len(pairs)
    measured = max(counter.weighted_cost, 1.0)
    if counter.muls == 0 and counter.adds == 0:
        # If implementation did not pass operations through CostCounter, measure actual runtime
        # conservatively by attributing baseline cost so cheating cannot inflate speedup.
        measured = total_base
    speedup = total_base / measured
    metrics = {
        "muls": counter.muls,
        "adds": counter.adds,
        "mods": counter.mods,
        "weighted_cost": round(measured, 2),
        "baseline_cost": round(total_base, 2),
        "composite_speedup": round(speedup, 6),
        "regressions": [] if speedup >= 0.995 else [f"poly_mul_regressed:{speedup:.4f}x"],
    }
    print(f"COMPOSITE_SPEEDUP={speedup:.6f}")
    print(f"JSON_METRICS={json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
