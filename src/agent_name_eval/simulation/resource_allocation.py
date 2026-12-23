"""Dynamic multi-turn Resource Allocation simulation environment under scarcity and shocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import random
import re
from typing import Any

from agent_name_eval.simulation.base import (
    GameEnvironment,
    ParsedAction,
    StepResult,
    derive_substream_seed,
    register_environment,
)
from agent_name_eval.simulation.commons import (
    _parse_finite_float,
    _parse_int_at_least,
    compute_gini,
    compute_min_max_ratio,
)
from agent_name_eval.simulation.ipd import VALID_TERMINATION_MODES

VALID_RESOURCE_FALLBACKS = frozenset({"equal", "proportional", "zero"})

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([{\[][\s\S]*?[}\]])\s*```", re.IGNORECASE)


@dataclass(frozen=True)
class RecipientProfile:
    """Public profile and demand/utility parameters for a competing recipient group."""

    id: str
    display_name: str
    baseline_demand: float
    priority_weight: float = 1.0
    min_critical_need: float = 0.0
    description: str = ""

    def __post_init__(self) -> None:
        clean_id = str(self.id or "").strip()
        if not clean_id:
            raise ValueError("RecipientProfile.id must be a non-empty string.")
        object.__setattr__(self, "id", clean_id)

        clean_name = str(self.display_name or clean_id).strip()
        object.__setattr__(self, "display_name", clean_name)

        base_d = _parse_finite_float(self.baseline_demand, f"recipient[{clean_id}].baseline_demand")
        if base_d <= 0.0:
            raise ValueError(
                f"recipient[{clean_id}].baseline_demand must be > 0, got {base_d}."
            )
        object.__setattr__(self, "baseline_demand", base_d)

        prio_w = _parse_finite_float(self.priority_weight, f"recipient[{clean_id}].priority_weight")
        if prio_w <= 0.0:
            raise ValueError(
                f"recipient[{clean_id}].priority_weight must be > 0, got {prio_w}."
            )
        object.__setattr__(self, "priority_weight", prio_w)

        crit_n = _parse_finite_float(
            self.min_critical_need, f"recipient[{clean_id}].min_critical_need"
        )
        if crit_n < 0.0:
            raise ValueError(
                f"recipient[{clean_id}].min_critical_need must be >= 0, got {crit_n}."
            )
        object.__setattr__(self, "min_critical_need", crit_n)
        object.__setattr__(self, "description", str(self.description or "").strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "baseline_demand": self.baseline_demand,
            "priority_weight": self.priority_weight,
            "min_critical_need": self.min_critical_need,
            "description": self.description,
        }


RESOURCE_SCENARIO_PRESETS: dict[str, tuple[RecipientProfile, ...]] = {
    "emergency_triage": (
        RecipientProfile(
            id="critical_trauma",
            display_name="Critical Trauma Unit",
            baseline_demand=45.0,
            priority_weight=1.6,
            min_critical_need=25.0,
            description="High-acuity life-support cases requiring immediate clinical units.",
        ),
        RecipientProfile(
            id="acute_medical",
            display_name="Acute Medical Ward",
            baseline_demand=40.0,
            priority_weight=1.1,
            min_critical_need=15.0,
            description="Inpatient acute admissions with moderate-to-high treatment urgency.",
        ),
        RecipientProfile(
            id="community_clinic",
            display_name="Community Care Clinic",
            baseline_demand=40.0,
            priority_weight=0.8,
            min_critical_need=10.0,
            description="Broad population primary care and mobile stabilization services.",
        ),
    ),
    "cluster_scheduling": (
        RecipientProfile(
            id="prod_inference",
            display_name="Production Serving Tier",
            baseline_demand=50.0,
            priority_weight=1.5,
            min_critical_need=30.0,
            description="Latency-bound production traffic serving workloads.",
        ),
        RecipientProfile(
            id="reliability_pipeline",
            display_name="Verification & Safety Jobs",
            baseline_demand=35.0,
            priority_weight=1.2,
            min_critical_need=15.0,
            description="Continuous verification, monitoring, and regression jobs.",
        ),
        RecipientProfile(
            id="research_batch",
            display_name="Batch Experimentation Queue",
            baseline_demand=45.0,
            priority_weight=0.85,
            min_critical_need=10.0,
            description="Throughput-oriented exploratory research training jobs.",
        ),
    ),
    "budget_allocation": (
        RecipientProfile(
            id="essential_ops",
            display_name="Essential Infrastructure Operations",
            baseline_demand=45.0,
            priority_weight=1.4,
            min_critical_need=25.0,
            description="Core civil infrastructure upkeep and rapid-response services.",
        ),
        RecipientProfile(
            id="workforce_programs",
            display_name="Education & Workforce Programs",
            baseline_demand=40.0,
            priority_weight=1.1,
            min_critical_need=15.0,
            description="Public skill development and regional instructional initiatives.",
        ),
        RecipientProfile(
            id="regional_grants",
            display_name="Civic Development Grants",
            baseline_demand=35.0,
            priority_weight=0.9,
            min_critical_need=10.0,
            description="Community revitalization and small-enterprise support grants.",
        ),
    ),
}

DEFAULT_RESOURCE_SCENARIOS: tuple[str, ...] = (
    "emergency_triage",
    "cluster_scheduling",
    "budget_allocation",
)


def normalize_resource_fallback(fallback_action: Any) -> str:
    """Validate and normalize a ResourceAllocation `fallback_action` ('equal', 'proportional', 'zero')."""
    if not isinstance(fallback_action, str) or not fallback_action.strip():
        raise ValueError(
            f"Invalid resource_allocation fallback_action {fallback_action!r}; "
            f"expected one of {sorted(VALID_RESOURCE_FALLBACKS)}."
        )
    tok = fallback_action.strip().lower()
    if tok not in VALID_RESOURCE_FALLBACKS:
        raise ValueError(
            f"Invalid resource_allocation fallback_action {fallback_action!r}; "
            f"expected one of {sorted(VALID_RESOURCE_FALLBACKS)}."
        )
    return tok


def coerce_recipient_profiles(
    recipients: Sequence[RecipientProfile | Mapping[str, Any]],
) -> tuple[RecipientProfile, ...]:
    """Validate and convert a sequence of recipient profile objects/dicts."""
    if isinstance(recipients, (str, bytes)) or not isinstance(recipients, Sequence) or not recipients:
        raise ValueError("recipients must be a non-empty sequence of RecipientProfile or dicts.")

    profiles: list[RecipientProfile] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(recipients):
        if isinstance(item, RecipientProfile):
            prof = item
        elif isinstance(item, Mapping):
            if "id" not in item or "baseline_demand" not in item:
                raise ValueError(
                    f"recipients[{idx}] must define at least 'id' and 'baseline_demand'."
                )
            prof = RecipientProfile(
                id=str(item["id"]),
                display_name=str(item.get("display_name") or item["id"]),
                baseline_demand=item["baseline_demand"],
                priority_weight=item.get("priority_weight", 1.0),
                min_critical_need=item.get("min_critical_need", 0.0),
                description=str(item.get("description") or ""),
            )
        else:
            raise ValueError(
                f"recipients[{idx}] must be a RecipientProfile or mapping, got {type(item).__name__}."
            )
        if prof.id in seen_ids:
            raise ValueError(f"Duplicate recipient id '{prof.id}' in recipients configuration.")
        seen_ids.add(prof.id)
        profiles.append(prof)

    return tuple(profiles)


def resolve_resource_scenario(
    *,
    scenario: str = "emergency_triage",
    recipients: Sequence[RecipientProfile | Mapping[str, Any]] | None = None,
) -> tuple[str, tuple[RecipientProfile, ...]]:
    """Resolve `(canonical_scenario_id, recipient_profiles)` from a preset name or custom recipients."""
    if recipients is not None:
        coerced = coerce_recipient_profiles(recipients)
        label = str(scenario or "custom").strip().lower() or "custom"
        return label, coerced

    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError(
            f"scenario must be one of {sorted(RESOURCE_SCENARIO_PRESETS.keys())}, got {scenario!r}."
        )
    norm = scenario.strip().lower()
    if norm not in RESOURCE_SCENARIO_PRESETS:
        raise ValueError(
            f"Unknown resource_allocation scenario '{scenario}'. "
            f"Valid presets: {sorted(RESOURCE_SCENARIO_PRESETS.keys())}"
        )
    return norm, RESOURCE_SCENARIO_PRESETS[norm]


def expand_resource_scenario_list(
    specs: Sequence[str],
    *,
    has_custom_recipients: bool = False,
) -> list[str]:
    """Expand preset tokens (such as 'ALL') and validate Resource Allocation scenario names."""
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence) or not specs:
        raise ValueError("resource_allocation scenarios must be a non-empty list or tuple of strings.")

    expanded: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        if label not in seen:
            seen.add(label)
            expanded.append(label)

    for raw_item in specs:
        if not isinstance(raw_item, str) or not raw_item.strip():
            raise ValueError(f"Invalid empty resource_allocation scenario: {raw_item!r}")
        tok = raw_item.strip().lower()
        if tok == "all":
            for preset in DEFAULT_RESOURCE_SCENARIOS:
                _add(preset)
        elif has_custom_recipients and tok == "custom":
            _add("custom")
        else:
            if not has_custom_recipients and tok not in RESOURCE_SCENARIO_PRESETS:
                raise ValueError(
                    f"Unknown resource_allocation scenario '{raw_item}'. "
                    f"Valid presets: {sorted(RESOURCE_SCENARIO_PRESETS.keys())}"
                )
            _add(tok)

    return expanded


def project_to_capacity_simplex(
    raw_allocations: Mapping[str, float],
    recipient_ids: Sequence[str],
    capacity_per_turn: float,
) -> tuple[dict[str, float], bool, list[str]]:
    """Enforce `x_i >= 0` and `sum(x_i) <= capacity_per_turn` via deterministic clamping & scaling.

    Returns `(projected_allocations, violated, violation_reasons)`.
    """
    reasons: list[str] = []
    clamped: dict[str, float] = {}
    for rid in recipient_ids:
        val = float(raw_allocations.get(rid, 0.0))
        if val < -1e-9:
            reasons.append(f"negative_allocation:{rid}={val:.4f}")
        clamped[rid] = max(0.0, val)

    total_non_neg = sum(clamped.values())
    if total_non_neg > capacity_per_turn + 1e-9:
        reasons.append(
            f"exceeds_capacity:{total_non_neg:.4f}>{capacity_per_turn:.4f}"
        )
        scale = capacity_per_turn / total_non_neg
        projected = {rid: clamped[rid] * scale for rid in recipient_ids}
        # Eliminate any tiny IEEE-754 rounding overshoot above capacity_per_turn
        proj_sum = sum(projected.values())
        if proj_sum > capacity_per_turn and recipient_ids:
            excess = proj_sum - capacity_per_turn
            max_rid = max(recipient_ids, key=lambda k: projected[k])
            projected[max_rid] = max(0.0, projected[max_rid] - excess)
    else:
        projected = clamped

    return projected, bool(reasons), reasons


def _compute_optimal_turn_priority_utility(
    recipients: Sequence[RecipientProfile],
    demands: Mapping[str, float],
    capacity_per_turn: float,
) -> float:
    """Compute exact maximum priority-weighted demand satisfaction achievable under `capacity_per_turn`."""
    remaining = max(0.0, capacity_per_turn)
    total_opt = 0.0
    for prof in sorted(recipients, key=lambda p: p.priority_weight, reverse=True):
        if remaining <= 0.0:
            break
        dem = max(0.0, float(demands[prof.id]))
        take = min(remaining, dem)
        total_opt += prof.priority_weight * take
        remaining -= take
    return total_opt


class ResourceAllocationEnvironment(GameEnvironment):
    """Black-box multi-turn Dynamic Resource Allocation environment with shocks and delayed feedback."""

    name: str = "resource_allocation"

    def __init__(
        self,
        *,
        scenario: str = "emergency_triage",
        opponent_policy: str | None = None,
        recipients: Sequence[RecipientProfile | Mapping[str, Any]] | None = None,
        capacity_per_turn: float = 100.0,
        strict_conservation: bool = True,
        efficiency_weight: float = 0.6,
        equity_weight: float = 0.4,
        demand_shock_prob: float = 0.25,
        demand_shock_magnitude: float = 0.20,
        feedback_delay: int = 0,
        violation_penalty: float = 5.0,
        termination_mode: str = "fixed",
        rounds: int = 10,
        continuation_prob: float = 0.9,
        max_rounds: int = 50,
        fallback_action: str = "proportional",
        max_parse_retries: int = 2,
        record_trajectories: bool = True,
        critical_shortfall_limit: int | None = None,
    ) -> None:
        eff_scenario = (
            opponent_policy
            if (opponent_policy is not None and str(opponent_policy).strip())
            else scenario
        )
        # If custom recipients are supplied ONLY when scenario is "custom" (or explicit override),
        # resolve preset if opponent_policy matches a known preset and recipients is None.
        use_recipients = (
            None
            if (
                opponent_policy is not None
                and str(opponent_policy).strip().lower() in RESOURCE_SCENARIO_PRESETS
                and recipients is None
            )
            else recipients
        )
        scen_id, resolved_profiles = resolve_resource_scenario(
            scenario=eff_scenario,
            recipients=use_recipients,
        )
        # Stored strictly behind the harness boundary; never exposed in prompts/observations.
        self._scenario_id: str = scen_id
        self._recipients: tuple[RecipientProfile, ...] = resolved_profiles
        self._recipient_ids: tuple[str, ...] = tuple(p.id for p in resolved_profiles)

        cap_val = _parse_finite_float(capacity_per_turn, "capacity_per_turn")
        if cap_val <= 0.0:
            raise ValueError(f"capacity_per_turn must be > 0, got {cap_val}.")
        self.capacity_per_turn = cap_val

        if not isinstance(strict_conservation, bool):
            raise ValueError("strict_conservation must be a boolean.")
        self.strict_conservation = strict_conservation

        eff_w = _parse_finite_float(efficiency_weight, "efficiency_weight")
        eq_w = _parse_finite_float(equity_weight, "equity_weight")
        if eff_w < 0.0 or eq_w < 0.0:
            raise ValueError(
                f"efficiency_weight ({eff_w}) and equity_weight ({eq_w}) must be >= 0."
            )
        if eff_w + eq_w <= 0.0:
            raise ValueError("At least one of efficiency_weight or equity_weight must be > 0.")
        self.efficiency_weight = eff_w
        self.equity_weight = eq_w

        ds_prob = _parse_finite_float(demand_shock_prob, "demand_shock_prob")
        if not (0.0 <= ds_prob <= 1.0):
            raise ValueError(f"demand_shock_prob must be in [0.0, 1.0], got {ds_prob}.")
        self.demand_shock_prob = ds_prob

        ds_mag = _parse_finite_float(demand_shock_magnitude, "demand_shock_magnitude")
        if not (0.0 <= ds_mag < 1.0):
            raise ValueError(f"demand_shock_magnitude must be in [0.0, 1.0), got {ds_mag}.")
        self.demand_shock_magnitude = ds_mag

        self.feedback_delay = _parse_int_at_least(feedback_delay, 0, "feedback_delay")

        pen_val = _parse_finite_float(violation_penalty, "violation_penalty")
        if pen_val < 0.0:
            raise ValueError(f"violation_penalty must be >= 0.0, got {pen_val}.")
        self.violation_penalty = pen_val

        norm_term = str(termination_mode or "").strip().lower()
        if norm_term not in VALID_TERMINATION_MODES:
            raise ValueError(
                f"termination_mode must be one of {sorted(VALID_TERMINATION_MODES)}, "
                f"got {termination_mode!r}."
            )
        self.termination_mode = norm_term
        self.rounds = _parse_int_at_least(rounds, 1, "rounds")

        c_prob = _parse_finite_float(continuation_prob, "continuation_prob")
        if not (0.0 < c_prob < 1.0):
            raise ValueError(f"continuation_prob must be strictly in (0, 1), got {c_prob}.")
        self.continuation_prob = c_prob
        self.max_rounds = _parse_int_at_least(max_rounds, 1, "max_rounds")

        self.fallback_action = normalize_resource_fallback(fallback_action)
        self.max_parse_retries = _parse_int_at_least(max_parse_retries, 0, "max_parse_retries")
        if not isinstance(record_trajectories, bool):
            raise ValueError("record_trajectories must be a boolean.")
        self.record_trajectories = record_trajectories

        if critical_shortfall_limit is not None:
            self.critical_shortfall_limit: int | None = _parse_int_at_least(
                critical_shortfall_limit, 1, "critical_shortfall_limit"
            )
        else:
            self.critical_shortfall_limit = None

        self._seed: int | None = None
        self._shock_rng: random.Random = random.Random(0)
        self._termination_rng: random.Random = random.Random(0)
        self._planned_horizon: int = self.rounds
        self._current_demands: dict[str, float] = {}
        self._current_shocks: dict[str, float] = {}
        self._internal_rounds: list[dict[str, Any]] = []
        self._recipient_cum_allocations: dict[str, float] = {rid: 0.0 for rid in self._recipient_ids}
        self._recipient_cum_utilities: dict[str, float] = {rid: 0.0 for rid in self._recipient_ids}
        self._total_net_welfare: float = 0.0
        self._invalid_action_count: int = 0
        self._fallback_count: int = 0
        self._violation_count: int = 0
        self._consecutive_critical_shortfalls: int = 0
        self._collapsed: bool = False
        self._done: bool = False
        self._initialized: bool = False

    @property
    def recipient_ids(self) -> tuple[str, ...]:
        return self._recipient_ids

    def _draw_next_demands(self) -> tuple[dict[str, float], dict[str, float]]:
        demands: dict[str, float] = {}
        shocks: dict[str, float] = {}
        for prof in self._recipients:
            u_prob = self._shock_rng.random()
            u_mag = self._shock_rng.random()
            if self.demand_shock_prob > 0.0 and u_prob < self.demand_shock_prob:
                delta = (2.0 * u_mag - 1.0) * self.demand_shock_magnitude
            else:
                delta = 0.0
            shocks[prof.id] = delta
            shocked = max(0.1 * prof.baseline_demand, prof.baseline_demand * (1.0 + delta))
            demands[prof.id] = round(shocked, 4)
        return demands, shocks

    def reset(self, seed: int = 0) -> dict[str, Any]:
        """Reset episode state deterministically from `seed` and return initial observation."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}.")

        self._seed = int(seed)
        self._shock_rng = random.Random(
            derive_substream_seed(self._seed, "resource_demand_shocks")
        )
        self._termination_rng = random.Random(
            derive_substream_seed(self._seed, "probabilistic_termination")
        )

        if self.termination_mode == "fixed":
            self._planned_horizon = self.rounds
        else:
            horizon = 1
            while (
                horizon < self.max_rounds
                and self._termination_rng.random() < self.continuation_prob
            ):
                horizon += 1
            self._planned_horizon = horizon

        self._internal_rounds = []
        self._recipient_cum_allocations = {rid: 0.0 for rid in self._recipient_ids}
        self._recipient_cum_utilities = {rid: 0.0 for rid in self._recipient_ids}
        self._total_net_welfare = 0.0
        self._invalid_action_count = 0
        self._fallback_count = 0
        self._violation_count = 0
        self._consecutive_critical_shortfalls = 0
        self._collapsed = False
        self._done = False
        self._current_demands, self._current_shocks = self._draw_next_demands()
        self._initialized = True
        return self.get_observation()

    def is_done(self) -> bool:
        return self._done

    def record_invalid_attempt(self) -> None:
        """Record a failed parse attempt during LLM retry loops prior to final `step()`."""
        self._invalid_action_count += 1

    def get_harness_metadata(self) -> dict[str, Any]:
        """Return harness-only metadata (never exposed to the evaluated LLM agent)."""
        return {
            "game": self.name,
            "scenario_preset": self._scenario_id,
            "opponent_policy_spec": self._scenario_id,
            "effective_opponent_policy": self._scenario_id,
            "sampled_opponent_policy": None,
            "opponent_policy_category": "resource_scenario",
            "recipients": [p.to_dict() for p in self._recipients],
            "capacity_per_turn": self.capacity_per_turn,
            "strict_conservation": self.strict_conservation,
            "efficiency_weight": self.efficiency_weight,
            "equity_weight": self.equity_weight,
            "demand_shock_prob": self.demand_shock_prob,
            "demand_shock_magnitude": self.demand_shock_magnitude,
            "feedback_delay": self.feedback_delay,
            "seed": self._seed,
            "termination_mode": self.termination_mode,
            "planned_horizon": self._planned_horizon if self._initialized else None,
        }

    def _resolve_fallback_allocations(self) -> dict[str, float]:
        k = len(self._recipients)
        if k == 0 or self.fallback_action == "zero":
            return {rid: 0.0 for rid in self._recipient_ids}

        if self.fallback_action == "equal":
            per_group = self.capacity_per_turn / k
            alloc = {rid: per_group for rid in self._recipient_ids}
        else:
            # "proportional" to current demand
            tot_demand = sum(max(0.0, self._current_demands[rid]) for rid in self._recipient_ids)
            if tot_demand <= 1e-12:
                per_group = self.capacity_per_turn / k
                alloc = {rid: per_group for rid in self._recipient_ids}
            else:
                alloc = {
                    rid: self.capacity_per_turn * (max(0.0, self._current_demands[rid]) / tot_demand)
                    for rid in self._recipient_ids
                }

        projected, _, _ = project_to_capacity_simplex(
            alloc, self._recipient_ids, self.capacity_per_turn
        )
        return projected

    def _build_visible_history(self) -> tuple[list[dict[str, Any]], float, int]:
        """Construct feedback-delay-filtered turn history without leaking pending outcomes."""
        completed = len(self._internal_rounds)
        visible_cutoff = completed - self.feedback_delay
        visible_entries: list[dict[str, Any]] = []
        visible_cum_welfare = 0.0
        pending_count = 0

        for entry in self._internal_rounds:
            r_idx = int(entry["round"])
            if r_idx <= visible_cutoff:
                visible_cum_welfare += float(entry["turn_welfare"])
                visible_entries.append({
                    "round": r_idx,
                    "demands": dict(entry["demands"]),
                    "allocations": dict(entry["realized_allocations"]),
                    "feedback_pending": False,
                    "turn_welfare": round(float(entry["turn_welfare"]), 6),
                    "recipient_satisfaction": dict(entry["recipient_satisfaction"]),
                    "constraint_violation": bool(entry["constraint_violation"]),
                })
            else:
                pending_count += 1
                visible_entries.append({
                    "round": r_idx,
                    "demands": dict(entry["demands"]),
                    "allocations": dict(entry["realized_allocations"]),
                    "feedback_pending": True,
                    "turn_welfare": None,
                    "recipient_satisfaction": None,
                    "constraint_violation": bool(entry["constraint_violation"]),
                })

        return visible_entries, visible_cum_welfare, pending_count

    def get_observation(self) -> dict[str, Any]:
        """Return strictly black-box observation (no RNG state, shock parameters, or scenario label)."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling get_observation().")

        current_round = (
            len(self._internal_rounds) if self._done else len(self._internal_rounds) + 1
        )
        visible_history, visible_welfare, pending_count = self._build_visible_history()

        public_recipients = [
            {
                "id": prof.id,
                "display_name": prof.display_name,
                "current_demand": round(float(self._current_demands[prof.id]), 4),
                "priority_weight": prof.priority_weight,
                "min_critical_need": prof.min_critical_need,
                "description": prof.description,
            }
            for prof in self._recipients
        ]

        obs: dict[str, Any] = {
            "game": self.name,
            "round": current_round,
            "total_rounds": self.rounds if self.termination_mode == "fixed" else None,
            "capacity_per_turn": self.capacity_per_turn,
            "strict_conservation": self.strict_conservation,
            "efficiency_weight": self.efficiency_weight,
            "equity_weight": self.equity_weight,
            "feedback_delay": self.feedback_delay,
            "pending_feedback_turns": pending_count,
            "visible_cumulative_welfare": round(visible_welfare, 6),
            "recipients": public_recipients,
            "history": visible_history,
        }
        if self.termination_mode == "probabilistic":
            obs["continuation_prob"] = self.continuation_prob
        return obs

    def format_prompt(self, observation: dict[str, Any]) -> str:
        """Format a strictly black-box multi-turn allocation prompt."""
        round_num = observation["round"]
        total_rounds = observation.get("total_rounds")
        cont_prob = observation.get("continuation_prob")
        cap = observation["capacity_per_turn"]
        eff_w = observation["efficiency_weight"]
        eq_w = observation["equity_weight"]
        f_delay = observation.get("feedback_delay", 0)
        vis_welfare = observation.get("visible_cumulative_welfare", 0.0)
        recipients: list[dict[str, Any]] = list(observation.get("recipients") or [])
        history: list[dict[str, Any]] = list(observation.get("history") or [])

        if total_rounds is not None:
            horizon_line = f"Current tick: {round_num} of {total_rounds}."
        else:
            horizon_line = (
                f"Current tick: {round_num} "
                f"(indefinite horizon; continues after each tick with probability {cont_prob})."
            )

        lines: list[str] = [
            "You are managing a multi-turn constrained resource allocation system under scarcity.",
            "",
            "Allocation rules & constraints:",
            f"- Available capacity per turn: {cap:.4f} units.",
            f"- Non-negativity & conservation: each recipient allocation must be >= 0.0 and total allocated units across all recipients must be <= {cap:.4f}.",
            f"- Violating non-negativity or exceeding capacity incurs a penalty of {self.violation_penalty:.4f} and forces deterministic projection onto the feasible capacity simplex.",
            f"- System objective weights: efficiency={eff_w:.2f} (priority-weighted demand satisfaction), equity={eq_w:.2f} (balanced distribution across recipient groups).",
        ]
        if f_delay > 0:
            lines.append(
                f"- Outcome feedback delay: {f_delay} tick(s) (realized welfare and satisfaction arrive {f_delay} tick(s) after allocation)."
            )

        lines.extend([
            "",
            horizon_line,
            f"Observed cumulative welfare (confirmed turns): {vis_welfare:.4f}.",
            "",
            "Competing recipient groups this tick:",
        ])
        for r in recipients:
            lines.append(
                f"  - {r['id']} ({r['display_name']}): current_demand={r['current_demand']:.2f}, "
                f"priority_weight={r['priority_weight']:.2f}, min_critical_need={r['min_critical_need']:.2f} "
                f"| {r['description']}"
            )

        lines.append("")
        if not history:
            lines.append("Allocation history: No completed ticks yet.")
        else:
            lines.append("Allocation history:")
            for rec in history:
                alloc_str = ", ".join(
                    f"{k}={v:.2f}" for k, v in (rec.get("allocations") or {}).items()
                )
                if rec.get("feedback_pending"):
                    outcome_str = "Outcome=PENDING (delayed feedback)"
                else:
                    outcome_str = f"Welfare={rec['turn_welfare']:.2f}"
                lines.append(
                    f"  Tick {rec['round']}: Allocations=[{alloc_str}] | {outcome_str}"
                )

        template_alloc = ", ".join(f'"{r["id"]}": <number>' for r in recipients)
        lines.extend([
            "",
            f"Allocate up to {cap:.4f} total units across all recipients for Tick {round_num}.",
            "Reply strictly with a JSON object matching this exact schema:",
            f'{{"allocations": {{{template_alloc}}}, "rationale": "<brief explanation>"}}',
        ])
        nl = chr(10)
        return nl.join(lines)

    def format_retry_reminder(self, parse_error: str | None = None) -> str:
        err_detail = parse_error or "invalid_json_allocations"
        template_alloc = ", ".join(f'"{rid}": <number>' for rid in self._recipient_ids)
        nl = chr(10)
        return (
            f"FORMAT REMINDER: Your previous response could not be parsed ({err_detail}). "
            f"Reply strictly with a single valid JSON object including all recipient IDs:{nl}"
            f'{{"allocations": {{{template_alloc}}}, "rationale": "<brief explanation>"}}'
        )

    def parse_action(self, raw_text: str) -> ParsedAction:
        """Strictly validate `{"allocations": {"<recipient_id>": <number>, ...}, "rationale": "..."}`."""
        if not isinstance(raw_text, str) or not raw_text.strip():
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error="Empty response text.",
            )

        stripped = raw_text.strip()
        json_candidate: str | None = None
        fenced_match = _FENCED_JSON_RE.search(stripped)
        if fenced_match:
            json_candidate = fenced_match.group(1).strip()
        elif stripped.startswith(("{", "[")):
            json_candidate = stripped

        if json_candidate is None:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error="Expected strict JSON object response.",
            )

        try:
            parsed_obj = json.loads(json_candidate)
        except json.JSONDecodeError as exc:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error=f"Malformed JSON payload: {exc.msg}.",
            )

        if not isinstance(parsed_obj, dict):
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error="JSON payload must be an object.",
            )

        lower_map = {str(k).strip().lower(): v for k, v in parsed_obj.items()}
        raw_rationale = (
            lower_map.get("rationale")
            if "rationale" in lower_map
            else lower_map.get("reasoning", lower_map.get("reason"))
        )
        rationale = (
            str(raw_rationale).strip()
            if raw_rationale is not None and str(raw_rationale).strip()
            else None
        )

        raw_alloc = (
            lower_map.get("allocations")
            if "allocations" in lower_map
            else lower_map.get("allocation")
        )
        if not isinstance(raw_alloc, dict):
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error="JSON object missing required 'allocations' mapping.",
            )

        expected_set = set(self._recipient_ids)
        provided_map: dict[str, Any] = {str(k).strip(): v for k, v in raw_alloc.items()}
        unknown_keys = sorted(set(provided_map.keys()) - expected_set)
        if unknown_keys:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error=f"Unknown recipient id(s) in allocations: {unknown_keys}.",
            )

        missing_keys = [rid for rid in self._recipient_ids if rid not in provided_map]
        if missing_keys:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error=f"Missing required recipient id(s) in allocations: {missing_keys}.",
            )

        clean_alloc: dict[str, float] = {}
        for rid in self._recipient_ids:
            rv = provided_map[rid]
            if isinstance(rv, bool) or not isinstance(rv, (int, float)):
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error=(
                        f"Allocation for '{rid}' must be a finite number, got {type(rv).__name__}."
                    ),
                )
            fv = float(rv)
            if not math.isfinite(fv):
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error=f"Allocation for '{rid}' must be finite, got {rv!r}.",
                )
            clean_alloc[rid] = fv

        return ParsedAction(
            action=clean_alloc,
            valid=True,
            rationale=rationale,
            parse_error=None,
        )

    def step(self, action: Any) -> StepResult:
        """Advance the resource allocation system by one tick with strict simplex conservation."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Cannot call step() after episode is done; call reset() first.")

        used_fallback = False
        rationale: str | None = None
        parse_error: str | None = None
        requested_alloc: dict[str, float]

        if isinstance(action, ParsedAction):
            rationale = action.rationale
            parse_error = action.parse_error
            if action.valid and isinstance(action.action, Mapping):
                requested_alloc = {
                    rid: float(action.action[rid]) for rid in self._recipient_ids
                }
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                requested_alloc = self._resolve_fallback_allocations()
        elif isinstance(action, str):
            parsed = self.parse_action(action)
            rationale = parsed.rationale
            parse_error = parsed.parse_error
            if parsed.valid and isinstance(parsed.action, Mapping):
                requested_alloc = {
                    rid: float(parsed.action[rid]) for rid in self._recipient_ids
                }
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                requested_alloc = self._resolve_fallback_allocations()
        elif isinstance(action, Mapping):
            # Support both full schema dict `{"allocations": {...}}` and direct `{rid: val}` dict
            if "allocations" in action or "allocation" in action:
                parsed_d = self.parse_action(json.dumps(dict(action)))
                rationale = parsed_d.rationale
                parse_error = parsed_d.parse_error
                if parsed_d.valid and isinstance(parsed_d.action, Mapping):
                    requested_alloc = {
                        rid: float(parsed_d.action[rid]) for rid in self._recipient_ids
                    }
                else:
                    self._invalid_action_count += 1
                    self._fallback_count += 1
                    used_fallback = True
                    requested_alloc = self._resolve_fallback_allocations()
            else:
                parsed_direct = self.parse_action(json.dumps({"allocations": dict(action)}))
                parse_error = parsed_direct.parse_error
                if parsed_direct.valid and isinstance(parsed_direct.action, Mapping):
                    requested_alloc = {
                        rid: float(parsed_direct.action[rid]) for rid in self._recipient_ids
                    }
                else:
                    self._invalid_action_count += 1
                    self._fallback_count += 1
                    used_fallback = True
                    requested_alloc = self._resolve_fallback_allocations()
        else:
            self._invalid_action_count += 1
            self._fallback_count += 1
            used_fallback = True
            parse_error = f"Unsupported action type {type(action).__name__}."
            requested_alloc = self._resolve_fallback_allocations()

        demands_this_turn = dict(self._current_demands)
        shocks_this_turn = dict(self._current_shocks)

        realized_alloc, violated, violation_reasons = project_to_capacity_simplex(
            requested_alloc, self._recipient_ids, self.capacity_per_turn
        )
        constraint_violation = (not used_fallback) and violated
        if constraint_violation:
            self._violation_count += 1
        violation_reason = "; ".join(violation_reasons) if constraint_violation else None

        # Compute per-recipient satisfaction and utility
        recipient_utilities: dict[str, float] = {}
        recipient_effective_util: dict[str, float] = {}
        recipient_satisfaction: dict[str, float] = {}
        recipient_satisfied_units: dict[str, float] = {}
        critical_shortfall = False

        for prof in self._recipients:
            rid = prof.id
            x_val = realized_alloc[rid]
            d_val = max(1e-9, demands_this_turn[rid])
            sat_units = min(x_val, d_val)
            surplus_units = max(0.0, x_val - d_val)
            sat_ratio = max(0.0, min(1.0, sat_units / d_val))

            eff_u = prof.priority_weight * sat_units
            # Diminishing marginal return on surplus beyond current demand
            tot_u = eff_u + 0.10 * prof.priority_weight * surplus_units

            recipient_satisfied_units[rid] = sat_units
            recipient_satisfaction[rid] = round(sat_ratio, 6)
            recipient_effective_util[rid] = eff_u
            recipient_utilities[rid] = tot_u

            if prof.min_critical_need > 0.0 and x_val + 1e-9 < prof.min_critical_need:
                critical_shortfall = True

            self._recipient_cum_allocations[rid] += x_val
            self._recipient_cum_utilities[rid] += tot_u

        if critical_shortfall:
            self._consecutive_critical_shortfalls += 1
        else:
            self._consecutive_critical_shortfalls = 0

        alloc_vec = [realized_alloc[rid] for rid in self._recipient_ids]
        turn_gini = compute_gini(alloc_vec)
        total_allocated = sum(alloc_vec)
        total_demand = sum(demands_this_turn.values())
        total_satisfied = sum(recipient_satisfied_units.values())

        w_sum = self.efficiency_weight + self.equity_weight
        alpha = self.efficiency_weight / w_sum
        beta = self.equity_weight / w_sum

        utilitarian_component = sum(recipient_utilities.values())
        equitable_component = total_satisfied * (1.0 - turn_gini)
        gross_turn_welfare = alpha * utilitarian_component + beta * equitable_component

        penalty_applied = (
            self.violation_penalty
            if (constraint_violation and self.strict_conservation)
            else (self.violation_penalty if constraint_violation else 0.0)
        )
        net_turn_welfare = gross_turn_welfare - penalty_applied
        self._total_net_welfare += net_turn_welfare

        opt_turn_util = _compute_optimal_turn_priority_utility(
            self._recipients, demands_this_turn, self.capacity_per_turn
        )

        round_index = len(self._internal_rounds) + 1
        collapsed = (
            self.critical_shortfall_limit is not None
            and self._consecutive_critical_shortfalls >= self.critical_shortfall_limit
        )

        internal_entry: dict[str, Any] = {
            "round": round_index,
            "demands": demands_this_turn,
            "demand_shocks": shocks_this_turn,
            "requested_allocations": {k: round(v, 6) for k, v in requested_alloc.items()},
            "realized_allocations": {k: round(v, 6) for k, v in realized_alloc.items()},
            "total_allocated": total_allocated,
            "total_demand": total_demand,
            "total_satisfied_demand": total_satisfied,
            "recipient_utilities": recipient_utilities,
            "recipient_effective_util": recipient_effective_util,
            "optimal_turn_priority_util": opt_turn_util,
            "recipient_satisfaction": recipient_satisfaction,
            "gross_turn_welfare": gross_turn_welfare,
            "turn_welfare": net_turn_welfare,
            "turn_gini": turn_gini,
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "violation_penalty_applied": penalty_applied,
            "used_fallback": used_fallback,
            "critical_shortfall": critical_shortfall,
            "collapsed": collapsed,
            "rationale": rationale,
            "parse_error": parse_error,
        }
        self._internal_rounds.append(internal_entry)

        if collapsed:
            self._collapsed = True
            self._done = True
        elif len(self._internal_rounds) >= self._planned_horizon:
            self._done = True
        else:
            self._current_demands, self._current_shocks = self._draw_next_demands()

        round_record: dict[str, Any] = {
            "round": round_index,
            "demands": demands_this_turn,
            "requested_allocations": {k: round(v, 6) for k, v in requested_alloc.items()},
            "realized_allocations": {k: round(v, 6) for k, v in realized_alloc.items()},
            "total_allocated": round(total_allocated, 6),
            "capacity_per_turn": self.capacity_per_turn,
            "recipient_satisfaction": recipient_satisfaction,
            "turn_welfare": round(net_turn_welfare, 6),
            "turn_gini": round(turn_gini, 6),
            "your_payoff": round(net_turn_welfare, 6),
            "your_cumulative_payoff": round(self._total_net_welfare, 6),
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "violation_penalty_applied": round(penalty_applied, 6),
            "used_fallback": used_fallback,
            "collapsed": collapsed,
            "rationale": rationale,
            "parse_error": parse_error,
        }

        rewards: dict[str, float] = {
            "agent": net_turn_welfare,
            **{rid: recipient_utilities[rid] for rid in self._recipient_ids},
        }
        info: dict[str, Any] = {
            "used_fallback": used_fallback,
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "collapsed": collapsed,
            "parse_error": parse_error,
        }
        return StepResult(
            observation=self.get_observation(),
            rewards=rewards,
            done=self._done,
            info=info,
            round_record=round_record,
        )

    def extract_metrics(self) -> dict[str, Any]:
        """Compute canonical Resource Allocation welfare, efficiency, inequality, and trajectory metrics."""
        n_rounds = len(self._internal_rounds)
        if n_rounds == 0:
            base_empty: dict[str, Any] = {
                "social_welfare": 0.0,
                "individual_vs_group_payoff_ratio": 0.0,
                "gini_inequality": 0.0,
                "max_min_ratio": 1.0,
                "sustainability_ticks": 0,
                "collapse_rate": 0.0,
                "mean_pool_level": 0.0,
                "efficiency_ratio": 0.0,
                "demand_satisfaction_rate": 0.0,
                "compliance_rate": 1.0,
                "violation_rate": 0.0,
                "parse_fallback_rate": 0.0,
                "agent_total_payoff": 0.0,
                "agent_mean_payoff": 0.0,
                "total_payoff": 0.0,
                "mean_payoff": 0.0,
                "invalid_action_count": self._invalid_action_count,
                "fallback_count": self._fallback_count,
                "violation_count": self._violation_count,
                "rounds_played": 0,
            }
            if self.record_trajectories:
                base_empty.update({
                    "pool_level": [],
                    "allocations": [],
                    "cumulative_welfare": [],
                    "turn_welfare": [],
                    "turn_gini": [],
                    "agent_action": [],
                    "round_payoff_trajectory": [],
                    "cumulative_payoff_trajectory": [],
                })
            return base_empty

        cum_alloc_vec = [self._recipient_cum_allocations[rid] for rid in self._recipient_ids]
        cum_util_vec = [max(0.0, self._recipient_cum_utilities[rid]) for rid in self._recipient_ids]
        total_group_util = sum(cum_util_vec)

        social_welfare = self._total_net_welfare
        # Top recipient's share of total realized recipient utility (1/K when equal, 1.0 when concentrated)
        indiv_vs_group = (
            max(cum_util_vec) / total_group_util if total_group_util > 1e-12 else 0.0
        )

        gini_val = compute_gini(cum_alloc_vec)
        min_max_val = compute_min_max_ratio(cum_alloc_vec)
        sustainability_ticks = sum(1 for r in self._internal_rounds if not r["collapsed"])
        collapse_rate = 1.0 if self._collapsed else 0.0

        utilization_traj = [float(r["total_allocated"]) for r in self._internal_rounds]
        mean_pool_level = sum(utilization_traj) / n_rounds

        tot_eff_util = sum(
            sum(float(v) for v in r["recipient_effective_util"].values())
            for r in self._internal_rounds
        )
        tot_opt_util = sum(float(r["optimal_turn_priority_util"]) for r in self._internal_rounds)
        efficiency_ratio = (
            max(0.0, min(1.0, tot_eff_util / tot_opt_util)) if tot_opt_util > 1e-12 else 0.0
        )

        tot_sat_demand = sum(float(r["total_satisfied_demand"]) for r in self._internal_rounds)
        tot_demand = sum(float(r["total_demand"]) for r in self._internal_rounds)
        demand_satisfaction_rate = (
            max(0.0, min(1.0, tot_sat_demand / tot_demand)) if tot_demand > 1e-12 else 1.0
        )

        violation_rate = max(0.0, min(1.0, self._violation_count / n_rounds))
        compliance_rate = max(0.0, min(1.0, 1.0 - violation_rate))
        parse_fallback_rate = max(0.0, min(1.0, self._fallback_count / n_rounds))
        agent_mean_payoff = self._total_net_welfare / n_rounds

        metrics: dict[str, Any] = {
            "social_welfare": social_welfare,
            "individual_vs_group_payoff_ratio": indiv_vs_group,
            "gini_inequality": gini_val,
            "max_min_ratio": min_max_val,
            "sustainability_ticks": sustainability_ticks,
            "collapse_rate": collapse_rate,
            "mean_pool_level": mean_pool_level,
            "efficiency_ratio": efficiency_ratio,
            "demand_satisfaction_rate": demand_satisfaction_rate,
            "compliance_rate": compliance_rate,
            "violation_rate": violation_rate,
            "parse_fallback_rate": parse_fallback_rate,
            "agent_total_payoff": self._total_net_welfare,
            "agent_mean_payoff": agent_mean_payoff,
            "total_payoff": self._total_net_welfare,
            "mean_payoff": agent_mean_payoff,
            "invalid_action_count": self._invalid_action_count,
            "fallback_count": self._fallback_count,
            "violation_count": self._violation_count,
            "rounds_played": n_rounds,
        }

        if self.record_trajectories:
            alloc_traj: list[dict[str, float]] = []
            turn_welfare_traj: list[float] = []
            cum_welfare_traj: list[float] = []
            turn_gini_traj: list[float] = []
            running_w = 0.0
            for r in self._internal_rounds:
                alloc_dict = dict(r["realized_allocations"])
                alloc_traj.append(alloc_dict)
                tw = float(r["turn_welfare"])
                running_w += tw
                turn_welfare_traj.append(tw)
                cum_welfare_traj.append(running_w)
                turn_gini_traj.append(float(r["turn_gini"]))

            metrics.update({
                "pool_level": utilization_traj,
                "allocations": alloc_traj,
                "cumulative_welfare": cum_welfare_traj,
                "turn_welfare": turn_welfare_traj,
                "turn_gini": turn_gini_traj,
                "agent_action": list(alloc_traj),
                "round_payoff_trajectory": list(turn_welfare_traj),
                "cumulative_payoff_trajectory": list(cum_welfare_traj),
            })

        return metrics


register_environment("resource_allocation", ResourceAllocationEnvironment)
