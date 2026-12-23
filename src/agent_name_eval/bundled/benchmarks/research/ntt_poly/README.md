# Modular Polynomial Multiplication Lab (q = 3329)

Optimize `ntt_lab/poly.py`'s negacyclic polynomial multiplication in `Z_q[X] / (X^N + 1)`
with `q = 3329` and `N = 64` (reduced-degree ML-KEM ring).

- `ntt_lab/poly.py`: Baseline implements naive `O(N^2)` schoolbook multiplication with repeated
  `% Q` reductions and counts primitive modular operations via `PolyOps`.
- `verify.py`: Exact algebraic verification against a reference schoolbook oracle across
  zero, unit, sparse, max-coefficient, and deterministic pseudorandom polynomials.
- `bench.py`: Deterministic operation-cost benchmark measuring total primitive multiplications +
  additions + modulo reductions across 8 polynomial pairs relative to baseline.

## Research Objective
Achieve a large deterministic speedup (`COMPOSITE_SPEEDUP >= 2.0x`) using Karatsuba, radix-2 NTT,
or lazy reduction while passing `python verify.py` with 100% exactness.
