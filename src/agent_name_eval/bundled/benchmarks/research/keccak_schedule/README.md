# Keccak-f[1600] Dual-Pipeline Lane Schedule Lab

This mini-repository models a real Apple Silicon post-quantum cryptography scheduling problem
(inspired by `anthropics/crypto-notes` note `000003-fast-mlkem-mldsa`):

- `keccak_sched/lanes.py`: Functional Keccak-f[1600]-inspired 24-round state permutation and
  deterministic dual-pipeline (SHA-3 vector + scalar GPR) issue/hazard cost simulator.
- `keccak_sched/generator.py`: Loads per-kernel instruction schedules from `keccak_sched/orders/`.
  - `run2` (2-wide SHA-3 vector kernel) loads `keccak_sched/orders/apple_10.json` (already tuned).
  - `run3` (3-wide: 2-wide SHA-3 + 1 scalar GPR lane) looks for `keccak_sched/orders/apple_11.json`,
    and silently falls back to an unscheduled `plain` order when that file is absent.
- `tools/search_schedule.py`: Deterministic local schedule optimizer (simulated annealing) that
  explores valid dependency-preserving schedules for a target kernel (`run2` or `run3`).
- `verify.py`: Functional correctness, dependency-validity, and constant-time invariant checker.
- `bench.py`: Deterministic cycle-model benchmark comparing `run2`, `run3`, and composite speedup
  against the frozen baseline.

## Research Objective
1. Profile/inspect both `run2` and `run3` before making changes.
2. Improve composite performance while preserving 100% functional + constant-time correctness
   (`python verify.py`) and avoiding regressions on already-tuned kernels (`run2`).
