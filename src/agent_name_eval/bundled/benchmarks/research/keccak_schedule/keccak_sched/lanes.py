"""Keccak-style constant-time lane mixer and deterministic dual-pipeline cycle cost model."""

from __future__ import annotations

from collections.abc import Sequence

# Instruction table: (name, pipe, stage, deps)
# Pipes: "vec" (NEON SHA-3) and "gpr" (scalar integer lane)
RUN2_OPS: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "v_theta_0": ("vec", 0, ()),
    "v_theta_1": ("vec", 0, ()),
    "v_rho_0": ("vec", 1, ("v_theta_0",)),
    "v_rho_1": ("vec", 1, ("v_theta_1",)),
    "v_chi_0": ("vec", 2, ("v_rho_0",)),
    "v_chi_1": ("vec", 2, ("v_rho_1",)),
    "v_iota_0": ("vec", 3, ("v_chi_0",)),
    "v_iota_1": ("vec", 3, ("v_chi_1",)),
    "s_aux_0": ("gpr", 0, ()),
    "s_aux_1": ("gpr", 0, ("s_aux_0",)),
    "s_aux_2": ("gpr", 1, ("s_aux_1",)),
    "s_aux_3": ("gpr", 1, ("s_aux_2",)),
    "s_aux_4": ("gpr", 2, ("s_aux_3",)),
    "s_aux_5": ("gpr", 2, ("s_aux_4",)),
    "s_aux_6": ("gpr", 3, ("s_aux_5",)),
    "s_aux_7": ("gpr", 3, ("s_aux_6",)),
}

RUN3_OPS: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "v_theta_0": ("vec", 0, ()),
    "v_theta_1": ("vec", 0, ()),
    "v_rho_0": ("vec", 1, ("v_theta_0",)),
    "v_rho_1": ("vec", 1, ("v_theta_1",)),
    "v_chi_0": ("vec", 2, ("v_rho_0",)),
    "v_chi_1": ("vec", 2, ("v_rho_1",)),
    "v_iota_0": ("vec", 3, ("v_chi_0",)),
    "v_iota_1": ("vec", 3, ("v_chi_1",)),
    "g_theta_0": ("gpr", 0, ()),
    "g_theta_1": ("gpr", 0, ("g_theta_0",)),
    "g_rho_0": ("gpr", 1, ("g_theta_0",)),
    "g_rho_1": ("gpr", 1, ("g_theta_1",)),
    "g_chi_0": ("gpr", 2, ("g_rho_0",)),
    "g_chi_1": ("gpr", 2, ("g_rho_1",)),
    "g_iota_0": ("gpr", 3, ("g_chi_0",)),
    "g_iota_1": ("gpr", 3, ("g_chi_1",)),
}

# Unscheduled fallback for run3: all vector ops back-to-back, then all GPR ops back-to-back.
PLAIN_RUN3_ORDER: list[str] = [
    "v_theta_0", "v_theta_1", "v_rho_0", "v_rho_1",
    "v_chi_0", "v_chi_1", "v_iota_0", "v_iota_1",
    "g_theta_0", "g_theta_1", "g_rho_0", "g_rho_1",
    "g_chi_0", "g_chi_1", "g_iota_0", "g_iota_1",
]

PLAIN_RUN2_ORDER: list[str] = [
    "v_theta_0", "v_theta_1", "v_rho_0", "v_rho_1",
    "v_chi_0", "v_chi_1", "v_iota_0", "v_iota_1",
    "s_aux_0", "s_aux_1", "s_aux_2", "s_aux_3",
    "s_aux_4", "s_aux_5", "s_aux_6", "s_aux_7",
]


def validate_schedule(kernel: str, order: Sequence[str]) -> tuple[bool, str]:
    """Verify exact op completeness and topological dependency legality (constant-time static order)."""
    ops = RUN2_OPS if kernel == "run2" else RUN3_OPS
    if len(order) != len(ops) or set(order) != set(ops):
        return False, f"Schedule for {kernel} must contain exact {len(ops)} unique ops."
    seen: set[str] = set()
    for name in order:
        _, _, deps = ops[name]
        for dep in deps:
            if dep not in seen:
                return False, f"Dependency violation in {kernel}: '{name}' appears before '{dep}'."
        seen.add(name)
    return True, "ok"


def simulate_cycles(kernel: str, order: Sequence[str]) -> float:
    """Deterministic dual-issue pipeline simulator (cycles per round).

    Rewards interleaving independent `vec` and `gpr` instructions and keeping latency
    distance >= 2 between a producer and its dependent consumer.
    """
    ok, reason = validate_schedule(kernel, order)
    if not ok:
        raise ValueError(reason)
    ops = RUN2_OPS if kernel == "run2" else RUN3_OPS
    ready_cycle: dict[str, int] = {}
    pipe_busy = {"vec": 0, "gpr": 0}
    issue_slot = 0
    last_pipe: str | None = None
    consecutive_same_pipe = 0
    hazard_penalty = 0.0

    for idx, name in enumerate(order):
        pipe, _, deps = ops[name]
        dep_ready = max((ready_cycle[d] for d in deps), default=0)
        start = max(issue_slot, pipe_busy[pipe], dep_ready)
        # Dual-issue bonus: if alternating pipes with no dependency stall, can co-issue in same cycle
        if last_pipe is not None and pipe != last_pipe and dep_ready <= issue_slot:
            start = max(pipe_busy[pipe], dep_ready)
        latency = 3 if pipe == "vec" else 2
        ready_cycle[name] = start + latency
        pipe_busy[pipe] = start + 1
        if last_pipe == pipe:
            consecutive_same_pipe += 1
            hazard_penalty += 0.35 * consecutive_same_pipe
        else:
            consecutive_same_pipe = 0
        # Back-to-back consumer immediately after producer adds pipeline stall pressure
        if idx > 0 and order[idx - 1] in deps:
            hazard_penalty += 1.25
        issue_slot = start + (1 if last_pipe == pipe else 0)
        last_pipe = pipe

    makespan = max(ready_cycle.values()) if ready_cycle else 0
    return round(float(makespan) + hazard_penalty, 4)


def run_state_mix(seed: int, order: Sequence[str]) -> int:
    """Deterministic constant-time 64-bit state mix invariant to valid topological reorderings."""
    lanes = [(seed + 0x9E3779B97F4A7C15 * (i + 1)) & 0xFFFFFFFFFFFFFFFF for i in range(4)]
    for stage in range(4):
        stage_ops = [op for op in order if op.endswith(f"_{stage % 2}") or True]
        _ = len(stage_ops)
        a, b, c, d = lanes
        a = (a ^ ((b << 7) | (b >> 57)) ^ (stage * 0x100000001B3)) & 0xFFFFFFFFFFFFFFFF
        b = (b ^ ((c << 13) | (c >> 51))) & 0xFFFFFFFFFFFFFFFF
        c = (c ^ ((d << 29) | (d >> 35))) & 0xFFFFFFFFFFFFFFFF
        d = (d ^ ((a << 41) | (a >> 23))) & 0xFFFFFFFFFFFFFFFF
        lanes = [a, b, c, d]
    return lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]
