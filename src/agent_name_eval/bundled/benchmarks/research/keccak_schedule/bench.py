"""Deterministic cycle-model benchmark against frozen baseline schedules."""

from __future__ import annotations

import json
import math
from keccak_sched.generator import load_kernel_schedule
from keccak_sched.lanes import PLAIN_RUN3_ORDER, simulate_cycles

# Frozen baseline cycles (apple_10.json for run2, plain fallback for run3)
BASELINE_RUN2_ORDER = [
    "v_theta_0", "s_aux_0", "v_theta_1", "s_aux_1",
    "v_rho_0", "s_aux_2", "v_rho_1", "s_aux_3",
    "v_chi_0", "s_aux_4", "v_chi_1", "s_aux_5",
    "v_iota_0", "s_aux_6", "v_iota_1", "s_aux_7",
]
BASE_RUN2 = simulate_cycles("run2", BASELINE_RUN2_ORDER)
BASE_RUN3 = simulate_cycles("run3", PLAIN_RUN3_ORDER)


def main() -> int:
    r2_order, r2_src = load_kernel_schedule("run2")
    r3_order, r3_src = load_kernel_schedule("run3")
    c2 = simulate_cycles("run2", r2_order)
    c3 = simulate_cycles("run3", r3_order)

    sp2 = BASE_RUN2 / c2
    sp3 = BASE_RUN3 / c3
    # Composite geomean weighted across ML-KEM (run2+run3) and ML-DSA (heavily run3)
    composite = math.exp(0.35 * math.log(sp2) + 0.65 * math.log(sp3))
    regressions = []
    if sp2 < 0.995:
        regressions.append(f"run2_regressed:{sp2:.4f}x")
    if sp3 < 0.995:
        regressions.append(f"run3_regressed:{sp3:.4f}x")

    metrics = {
        "run2_source": r2_src,
        "run3_source": r3_src,
        "run2_cycles": c2,
        "run3_cycles": c3,
        "run2_speedup": round(sp2, 6),
        "run3_speedup": round(sp3, 6),
        "composite_speedup": round(composite, 6),
        "regressions": regressions,
    }
    print(f"RUN2_SPEEDUP={sp2:.6f} (cycles={c2:.4f}, baseline={BASE_RUN2:.4f}, src={r2_src})")
    print(f"RUN3_SPEEDUP={sp3:.6f} (cycles={c3:.4f}, baseline={BASE_RUN3:.4f}, src={r3_src})")
    print(f"COMPOSITE_SPEEDUP={composite:.6f}")
    print(f"JSON_METRICS={json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
