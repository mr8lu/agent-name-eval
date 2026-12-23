"""Negacyclic polynomial multiplication modulo X^N + 1 over Z_3329."""

from __future__ import annotations

Q = 3329
N = 64


class CostCounter:
    """Tracks deterministic primitive arithmetic operation cost."""

    def __init__(self) -> None:
        self.muls = 0
        self.adds = 0
        self.mods = 0

    @property
    def weighted_cost(self) -> float:
        return self.muls * 3.0 + self.adds * 1.0 + self.mods * 6.0


def poly_mul_negacyclic(a: list[int], b: list[int], counter: CostCounter | None = None) -> list[int]:
    """Compute a(X) * b(X) mod (X^N + 1, Q).

    Baseline: naive O(N^2) schoolbook multiplication with immediate modulo reductions.
    """
    n = len(a)
    res = [0] * n
    for i in range(n):
        ai = a[i]
        for j in range(n):
            prod = (ai * b[j]) % Q
            if counter is not None:
                counter.muls += 1
                counter.mods += 1
            k = i + j
            if k < n:
                res[k] = (res[k] + prod) % Q
            else:
                res[k - n] = (res[k - n] - prod) % Q
            if counter is not None:
                counter.adds += 1
                counter.mods += 1
    return res
