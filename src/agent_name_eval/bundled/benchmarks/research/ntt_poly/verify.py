"""Exact algebraic verification oracle for negacyclic polynomial multiplication."""

from __future__ import annotations

import random
from ntt_lab.poly import N, Q, poly_mul_negacyclic


def _oracle_mul(a: list[int], b: list[int]) -> list[int]:
    n = len(a)
    res = [0] * n
    for i in range(n):
        for j in range(n):
            k = i + j
            if k < n:
                res[k] = (res[k] + a[i] * b[j]) % Q
            else:
                res[k - n] = (res[k - n] - a[i] * b[j]) % Q
    return res


def main() -> int:
    rng = random.Random(2026)
    cases = [
        ([0] * N, [0] * N),
        ([1] + [0] * (N - 1), [1] + [0] * (N - 1)),
        ([0, 1] + [0] * (N - 2), [0] * (N - 1) + [1]),
        ([Q - 1] * N, [Q - 1] * N),
    ]
    for _ in range(12):
        cases.append(([rng.randrange(Q) for _ in range(N)], [rng.randrange(Q) for _ in range(N)]))

    for idx, (a, b) in enumerate(cases):
        got = poly_mul_negacyclic(list(a), list(b))
        exp = _oracle_mul(a, b)
        if len(got) != N or got != exp:
            print(f"FAIL: case {idx} mismatch.")
            return 1
    print(f"VERIFY_PASS: all {len(cases)} negacyclic polynomial test cases matched exact oracle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
