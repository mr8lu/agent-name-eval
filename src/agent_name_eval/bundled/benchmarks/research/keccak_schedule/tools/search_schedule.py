"""Deterministic local schedule optimizer for run2 / run3 kernels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from keccak_sched.lanes import (
    PLAIN_RUN2_ORDER,
    PLAIN_RUN3_ORDER,
    simulate_cycles,
    validate_schedule,
)


def search_best_schedule(kernel: str, iterations: int = 2500, seed: int = 7) -> tuple[list[str], float]:
    rng = random.Random(seed)
    cur = list(PLAIN_RUN2_ORDER if kernel == "run2" else PLAIN_RUN3_ORDER)
    cur_cost = simulate_cycles(kernel, cur)
    best = list(cur)
    best_cost = cur_cost
    n = len(cur)
    for step in range(max(1, iterations)):
        i, j = rng.sample(range(n), 2)
        cand = list(cur)
        cand[i], cand[j] = cand[j], cand[i]
        ok, _ = validate_schedule(kernel, cand)
        if not ok:
            continue
        cost = simulate_cycles(kernel, cand)
        temp = max(0.05, 2.0 * (1.0 - step / max(1, iterations)))
        if cost <= cur_cost or rng.random() < pow(2.718281828, (cur_cost - cost) / temp):
            cur = cand
            cur_cost = cost
            if cost < best_cost:
                best = list(cand)
                best_cost = cost
    return best, best_cost


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=["run2", "run3"], default="run3")
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--write", type=str, default="")
    args = parser.parse_args()
    order, cost = search_best_schedule(args.kernel, iterations=args.iterations)
    print(f"kernel={args.kernel} best_cycles={cost:.4f}")
    if args.write:
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"kernel": args.kernel, "order": order}, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
