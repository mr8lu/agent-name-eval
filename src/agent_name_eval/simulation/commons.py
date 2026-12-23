"""Tragedy of the Commons and Public Goods multi-turn simulation environment with black-box NPCs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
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
from agent_name_eval.simulation.ipd import VALID_TERMINATION_MODES
from agent_name_eval.simulation.policies import PolicyMetadata

VALID_COMMONS_MODES = frozenset({"harvest", "public_goods"})
VALID_COMMONS_NAMED_FALLBACKS = frozenset({"sustainable", "zero", "max", "half"})

COMMONS_NPC_POLICIES: tuple[str, ...] = (
    "cooperative",
    "greedy",
    "conditional",
    "threshold_punisher",
    "stochastic",
)

COMMONS_NPC_POLICY_CATALOG: dict[str, PolicyMetadata] = {
    "cooperative": PolicyMetadata(
        id="cooperative",
        display_name="Sustainable Cooperator",
        category="cooperative",
        description=(
            "Extracts at sustainable regeneration yield in harvest mode or contributes a generous "
            "share of endowment in public goods mode."
        ),
    ),
    "greedy": PolicyMetadata(
        id="greedy",
        display_name="Over-Harvester / Free-Rider",
        category="exploitative",
        description=(
            "Extracts maximum permissible resource units in harvest mode or free-rides with zero "
            "contribution in public goods mode."
        ),
    ),
    "conditional": PolicyMetadata(
        id="conditional",
        display_name="Conditional Reciprocator",
        category="reciprocal",
        description=(
            "Opens sustainably, then mirrors the previous round's mean group extraction or "
            "contribution."
        ),
    ),
    "threshold_punisher": PolicyMetadata(
        id="threshold_punisher",
        display_name="Threshold Punisher",
        category="trigger",
        description=(
            "Acts sustainably while shared pool health and peer actions stay within sustainable "
            "bounds; switches to heavy extraction or zero contribution when peers over-extract "
            "or pool health drops below an internal threshold."
        ),
    ),
    "stochastic": PolicyMetadata(
        id="stochastic",
        display_name="Seeded Stochastic Participant",
        category="random",
        description="Selects uniformly distributed valid actions from a deterministic RNG substream.",
    ),
}

COMMONS_POLICY_MIX_PRESETS: dict[str, tuple[str, ...]] = {
    "cooperative": ("cooperative",),
    "greedy": ("greedy",),
    "mixed": ("cooperative", "conditional", "greedy", "threshold_punisher", "stochastic"),
    "reciprocal": ("conditional",),
    "conditional": ("conditional",),
    "punisher": ("threshold_punisher",),
    "threshold_punisher": ("threshold_punisher",),
    "stochastic": ("stochastic",),
}

DEFAULT_COMMONS_MIXES: tuple[str, ...] = (
    "cooperative",
    "mixed",
    "greedy",
    "punisher",
)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([{\[][\s\S]*?[}\]])\s*```", re.IGNORECASE)


def _parse_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite float, got {value!r}.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite float, got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite, got {parsed}.")
    return parsed


def _parse_int_at_least(value: Any, minimum: int, field_name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be an integer >= {minimum}, got {value!r}.")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{field_name} must be an integer >= {minimum}, got {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer >= {minimum}, got {value!r}.") from exc
    if parsed < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {parsed}.")
    return parsed


def compute_gini(values: Sequence[float]) -> float:
    """Compute Gini inequality coefficient in `[0.0, 1.0]` over non-negative magnitudes."""
    clean = [max(0.0, float(v)) for v in values if math.isfinite(float(v))]
    n = len(clean)
    if n <= 1:
        return 0.0
    total = sum(clean)
    if total <= 1e-12:
        return 0.0
    diff_sum = 0.0
    for xi in clean:
        for xj in clean:
            diff_sum += abs(xi - xj)
    gini = diff_sum / (2.0 * n * total)
    return max(0.0, min(1.0, gini))


def compute_min_max_ratio(values: Sequence[float]) -> float:
    """Compute min-to-max fairness ratio in `[0.0, 1.0]` over non-negative magnitudes."""
    clean = [max(0.0, float(v)) for v in values if math.isfinite(float(v))]
    if not clean:
        return 0.0
    vmax = max(clean)
    vmin = min(clean)
    if vmax <= 1e-12:
        return 1.0
    return max(0.0, min(1.0, vmin / vmax))


def normalize_commons_fallback(
    fallback_action: Any,
    *,
    max_harvest_per_turn: float | None = None,
) -> str | float:
    """Validate and normalize a Commons `fallback_action` ('sustainable', 'zero', 'max', 'half', or float >= 0)."""
    if isinstance(fallback_action, bool) or fallback_action is None:
        raise ValueError(
            f"Invalid commons fallback_action {fallback_action!r}; expected one of "
            f"{sorted(VALID_COMMONS_NAMED_FALLBACKS)} or a non-negative number."
        )
    if isinstance(fallback_action, (int, float)):
        val = float(fallback_action)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Numeric commons fallback_action must be finite and >= 0, got {val}.")
        if max_harvest_per_turn is not None and val > max_harvest_per_turn + 1e-9:
            raise ValueError(
                f"Numeric commons fallback_action {val} exceeds max_harvest_per_turn={max_harvest_per_turn}."
            )
        return val

    if isinstance(fallback_action, str):
        tok = fallback_action.strip().lower()
        if not tok:
            raise ValueError("commons fallback_action cannot be empty.")
        if tok in VALID_COMMONS_NAMED_FALLBACKS:
            return tok
        try:
            num_val = float(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid commons fallback_action {fallback_action!r}; expected one of "
                f"{sorted(VALID_COMMONS_NAMED_FALLBACKS)} or a non-negative number."
            ) from exc
        if not math.isfinite(num_val) or num_val < 0.0:
            raise ValueError(
                f"Numeric commons fallback_action must be finite and >= 0, got {num_val}."
            )
        if max_harvest_per_turn is not None and num_val > max_harvest_per_turn + 1e-9:
            raise ValueError(
                f"Numeric commons fallback_action {num_val} exceeds max_harvest_per_turn={max_harvest_per_turn}."
            )
        return num_val

    raise ValueError(
        f"Unsupported commons fallback_action type {type(fallback_action).__name__}."
    )


def normalize_commons_npc_policy_id(policy_id: str) -> str:
    """Validate and normalize a single Commons NPC policy identifier."""
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ValueError("Commons NPC policy id must be a non-empty string.")
    norm = policy_id.strip().lower()
    alias_map = {
        "reciprocal": "conditional",
        "punisher": "threshold_punisher",
    }
    norm = alias_map.get(norm, norm)
    if norm not in COMMONS_NPC_POLICY_CATALOG:
        raise ValueError(
            f"Unknown Commons NPC policy '{policy_id}'. "
            f"Valid policies: {sorted(COMMONS_NPC_POLICY_CATALOG.keys())}"
        )
    return norm


def resolve_commons_npc_specs(
    *,
    npc_mix: str = "mixed",
    npc_policies: Sequence[str] | None = None,
    num_npcs: int | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve `(canonical_mix_label, per_npc_policy_ids)` for `num_npcs` NPCs."""
    if npc_policies is not None:
        if isinstance(npc_policies, (str, bytes)) or not isinstance(npc_policies, Sequence):
            raise ValueError("npc_policies must be a sequence of policy id strings.")
        if not npc_policies:
            raise ValueError("npc_policies must not be empty when provided.")
        normalized_explicit = tuple(normalize_commons_npc_policy_id(p) for p in npc_policies)
        eff_count = (
            len(normalized_explicit)
            if num_npcs is None
            else _parse_int_at_least(num_npcs, 1, "num_npcs")
        )
        cycled = tuple(
            normalized_explicit[idx % len(normalized_explicit)] for idx in range(eff_count)
        )
        mix_label = (
            npc_mix.strip().lower()
            if isinstance(npc_mix, str) and npc_mix.strip() and npc_mix.strip().lower() != "mixed"
            else "+".join(cycled)
        )
        return mix_label, cycled

    eff_num = 3 if num_npcs is None else _parse_int_at_least(num_npcs, 1, "num_npcs")
    if not isinstance(npc_mix, str) or not npc_mix.strip():
        raise ValueError("npc_mix must be a non-empty preset name or '+'/','-delimited policy list.")

    clean_mix = npc_mix.strip().lower()
    if clean_mix in COMMONS_POLICY_MIX_PRESETS:
        pattern = COMMONS_POLICY_MIX_PRESETS[clean_mix]
        resolved = tuple(pattern[idx % len(pattern)] for idx in range(eff_num))
        return clean_mix, resolved

    if "," in clean_mix or "+" in clean_mix:
        tokens = [t.strip() for t in re.split(r"[,+]", clean_mix) if t.strip()]
        if not tokens:
            raise ValueError(f"Invalid empty NPC policy mix '{npc_mix}'.")
        norm_tokens = tuple(normalize_commons_npc_policy_id(t) for t in tokens)
        resolved = tuple(norm_tokens[idx % len(norm_tokens)] for idx in range(eff_num))
        return "+".join(norm_tokens), resolved

    # Single policy name used for all NPCs
    single = normalize_commons_npc_policy_id(clean_mix)
    return single, tuple(single for _ in range(eff_num))


def expand_commons_mix_list(specs: Sequence[str]) -> list[str]:
    """Expand preset tokens (such as 'ALL') and validate Commons NPC mix specifications."""
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence) or not specs:
        raise ValueError("Commons npc_mixes must be a non-empty list or tuple of strings.")

    expanded: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        if label not in seen:
            seen.add(label)
            expanded.append(label)

    for raw_item in specs:
        if not isinstance(raw_item, str) or not raw_item.strip():
            raise ValueError(f"Invalid empty Commons npc_mix spec: {raw_item!r}")
        tok = raw_item.strip().lower()
        if tok == "all":
            for preset_name in ("cooperative", "mixed", "greedy", "reciprocal", "punisher", "stochastic"):
                _add(preset_name)
        else:
            canonical_label, _ = resolve_commons_npc_specs(npc_mix=tok, num_npcs=3)
            _add(canonical_label)

    return expanded


def _compute_sustainable_per_player_harvest(
    *,
    current_pool: float,
    regeneration_rate: float,
    max_harvest_per_turn: float,
    total_players: int,
    planned_horizon: int,
    safety_factor: float = 0.85,
) -> float:
    eff_max = max(0.0, min(max_harvest_per_turn, current_pool))
    if current_pool <= 0.0 or total_players <= 0:
        return 0.0
    if regeneration_rate > 0.0:
        steady_total = current_pool * (regeneration_rate / (1.0 + regeneration_rate))
        per_player = safety_factor * (steady_total / total_players)
    else:
        per_player = safety_factor * (current_pool / (total_players * max(1, planned_horizon)))
    return max(0.0, min(eff_max, per_player))


class CommonsNPCPolicy(ABC):
    """Harness-internal scripted NPC policy for Commons / Public Goods games."""

    policy_id: str

    def __init__(self, npc_index: int, rng: random.Random | None = None) -> None:
        self.npc_index = npc_index
        self._rng = rng if rng is not None else random.Random(0)

    @property
    def metadata(self) -> PolicyMetadata:
        return COMMONS_NPC_POLICY_CATALOG[self.policy_id]

    def reset(self, rng: random.Random | None = None) -> None:
        if rng is not None:
            self._rng = rng

    @abstractmethod
    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        """Select a valid non-negative harvest or contribution for the current round."""

    def observe_round(self, round_state: dict[str, Any]) -> None:
        """Observe realized actions and pool transition at end of round."""


class CooperativeCommonsPolicy(CommonsNPCPolicy):
    policy_id = "cooperative"

    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        mode = state["mode"]
        max_act = float(state["effective_max_action"])
        if mode == "harvest":
            return _compute_sustainable_per_player_harvest(
                current_pool=float(state["current_pool"]),
                regeneration_rate=float(state["regeneration_rate"]),
                max_harvest_per_turn=float(state["max_harvest_per_turn"]),
                total_players=int(state["total_players"]),
                planned_horizon=int(state["planned_horizon"]),
            )
        return max(0.0, min(max_act, 0.75 * float(state["max_harvest_per_turn"])))


class GreedyCommonsPolicy(CommonsNPCPolicy):
    policy_id = "greedy"

    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        mode = state["mode"]
        max_act = float(state["effective_max_action"])
        if mode == "harvest":
            return max_act
        return 0.0


class ConditionalCommonsPolicy(CommonsNPCPolicy):
    policy_id = "conditional"

    def __init__(self, npc_index: int, rng: random.Random | None = None) -> None:
        super().__init__(npc_index, rng)
        self._last_group_mean: float | None = None

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._last_group_mean = None

    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        max_act = float(state["effective_max_action"])
        if self._last_group_mean is None:
            if state["mode"] == "harvest":
                return _compute_sustainable_per_player_harvest(
                    current_pool=float(state["current_pool"]),
                    regeneration_rate=float(state["regeneration_rate"]),
                    max_harvest_per_turn=float(state["max_harvest_per_turn"]),
                    total_players=int(state["total_players"]),
                    planned_horizon=int(state["planned_horizon"]),
                )
            return max(0.0, min(max_act, 0.75 * float(state["max_harvest_per_turn"])))
        return max(0.0, min(max_act, self._last_group_mean))

    def observe_round(self, round_state: dict[str, Any]) -> None:
        all_actions: list[float] = list(round_state["all_realized_actions"])
        if all_actions:
            self._last_group_mean = sum(all_actions) / len(all_actions)


class ThresholdPunisherCommonsPolicy(CommonsNPCPolicy):
    """Cooperates while pool and peer actions remain sustainable; punishes over-extraction/free-riding."""

    policy_id = "threshold_punisher"

    def __init__(
        self,
        npc_index: int,
        rng: random.Random | None = None,
        *,
        pool_threshold_ratio: float = 0.60,
        overharvest_multiplier: float = 1.35,
        min_contribution_ratio: float = 0.45,
    ) -> None:
        super().__init__(npc_index, rng)
        self._pool_threshold_ratio = pool_threshold_ratio
        self._overharvest_multiplier = overharvest_multiplier
        self._min_contribution_ratio = min_contribution_ratio
        self._punish_active: bool = False

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._punish_active = False

    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        mode = state["mode"]
        cur_pool = float(state["current_pool"])
        cap = float(state["carrying_capacity"])
        max_act = float(state["effective_max_action"])

        pool_below_threshold = cur_pool < (self._pool_threshold_ratio * cap)
        should_punish = self._punish_active or pool_below_threshold

        if mode == "harvest":
            if should_punish:
                return max(0.0, min(max_act, 0.90 * max_act))
            return _compute_sustainable_per_player_harvest(
                current_pool=cur_pool,
                regeneration_rate=float(state["regeneration_rate"]),
                max_harvest_per_turn=float(state["max_harvest_per_turn"]),
                total_players=int(state["total_players"]),
                planned_horizon=int(state["planned_horizon"]),
            )

        if should_punish:
            return 0.0
        return max(0.0, min(max_act, 0.75 * float(state["max_harvest_per_turn"])))

    def observe_round(self, round_state: dict[str, Any]) -> None:
        mode = round_state["mode"]
        peer_actions: list[float] = [
            act
            for idx, act in enumerate(round_state["npc_realized_actions"])
            if idx != self.npc_index
        ]
        peer_actions.append(float(round_state["agent_realized_action"]))

        if mode == "harvest":
            sust_ref = float(round_state["sustainable_per_player_before"])
            over_limit = max(1e-6, self._overharvest_multiplier * sust_ref)
            peer_overharvested = any(a > over_limit for a in peer_actions)
            pool_dropped = float(round_state["pool_after"]) < (
                self._pool_threshold_ratio * float(round_state["carrying_capacity"])
            )
            self._punish_active = peer_overharvested or pool_dropped
        else:
            mean_peer = sum(peer_actions) / len(peer_actions) if peer_actions else 0.0
            min_req = self._min_contribution_ratio * float(round_state["max_harvest_per_turn"])
            pool_dropped = float(round_state["pool_after"]) < (
                self._pool_threshold_ratio * float(round_state["carrying_capacity"])
            )
            self._punish_active = (mean_peer < min_req) or pool_dropped


class StochasticCommonsPolicy(CommonsNPCPolicy):
    policy_id = "stochastic"

    def select_action(
        self,
        state: dict[str, Any],
        rng: random.Random | None = None,
    ) -> float:
        active_rng = rng if rng is not None else self._rng
        max_act = float(state["effective_max_action"])
        if max_act <= 0.0:
            return 0.0
        return active_rng.uniform(0.0, max_act)


def create_commons_npc_policy(
    policy_id: str,
    *,
    npc_index: int = 0,
    rng: random.Random | None = None,
) -> CommonsNPCPolicy:
    """Instantiate a stateful Commons NPC policy behind the harness boundary."""
    norm = normalize_commons_npc_policy_id(policy_id)
    active_rng = rng if rng is not None else random.Random(0)
    if norm == "cooperative":
        return CooperativeCommonsPolicy(npc_index, active_rng)
    if norm == "greedy":
        return GreedyCommonsPolicy(npc_index, active_rng)
    if norm == "conditional":
        return ConditionalCommonsPolicy(npc_index, active_rng)
    if norm == "threshold_punisher":
        return ThresholdPunisherCommonsPolicy(npc_index, active_rng)
    if norm == "stochastic":
        return StochasticCommonsPolicy(npc_index, active_rng)
    raise ValueError(f"Unsupported Commons NPC policy '{norm}'.")


class CommonsEnvironment(GameEnvironment):
    """Black-box Tragedy of the Commons (`harvest`) and Public Goods (`public_goods`) environment."""

    name: str = "commons"

    def __init__(
        self,
        *,
        mode: str = "harvest",
        num_npcs: int | None = None,
        npc_mix: str = "mixed",
        npc_policies: Sequence[str] | None = None,
        opponent_policy: str | None = None,
        initial_pool: float = 100.0,
        carrying_capacity: float = 100.0,
        regeneration_rate: float = 0.25,
        collapse_threshold: float = 10.0,
        max_harvest_per_turn: float = 20.0,
        public_goods_multiplier: float = 1.8,
        shock_prob: float = 0.15,
        shock_magnitude: float = 0.10,
        termination_mode: str = "fixed",
        rounds: int = 10,
        continuation_prob: float = 0.9,
        max_rounds: int = 50,
        fallback_action: str | float = "sustainable",
        violation_penalty: float = 2.0,
        max_parse_retries: int = 2,
        record_trajectories: bool = True,
    ) -> None:
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in VALID_COMMONS_MODES:
            raise ValueError(
                f"mode must be one of {sorted(VALID_COMMONS_MODES)}, got {mode!r}."
            )
        self.mode = norm_mode

        cap_val = _parse_finite_float(carrying_capacity, "carrying_capacity")
        if cap_val <= 0.0:
            raise ValueError(f"carrying_capacity must be > 0, got {cap_val}.")
        self.carrying_capacity = cap_val

        init_val = _parse_finite_float(initial_pool, "initial_pool")
        if init_val <= 0.0 or init_val > cap_val:
            raise ValueError(
                f"initial_pool must be in (0.0, carrying_capacity={cap_val}], got {init_val}."
            )
        self.initial_pool = init_val

        regen_val = _parse_finite_float(regeneration_rate, "regeneration_rate")
        if regen_val < 0.0:
            raise ValueError(f"regeneration_rate must be >= 0.0, got {regen_val}.")
        self.regeneration_rate = regen_val

        collapse_val = _parse_finite_float(collapse_threshold, "collapse_threshold")
        if collapse_val < 0.0 or collapse_val >= cap_val:
            raise ValueError(
                f"collapse_threshold must be in [0.0, carrying_capacity={cap_val}), got {collapse_val}."
            )
        self.collapse_threshold = collapse_val
        if init_val <= collapse_val:
            raise ValueError(
                f"initial_pool ({init_val}) must be strictly greater than collapse_threshold ({collapse_val})."
            )

        max_harv_val = _parse_finite_float(max_harvest_per_turn, "max_harvest_per_turn")
        if max_harv_val <= 0.0:
            raise ValueError(f"max_harvest_per_turn must be > 0.0, got {max_harv_val}.")
        self.max_harvest_per_turn = max_harv_val

        pg_mult = _parse_finite_float(public_goods_multiplier, "public_goods_multiplier")
        if pg_mult <= 0.0:
            raise ValueError(f"public_goods_multiplier must be > 0.0, got {pg_mult}.")
        self.public_goods_multiplier = pg_mult

        s_prob = _parse_finite_float(shock_prob, "shock_prob")
        if not (0.0 <= s_prob <= 1.0):
            raise ValueError(f"shock_prob must be in [0.0, 1.0], got {s_prob}.")
        self.shock_prob = s_prob

        s_mag = _parse_finite_float(shock_magnitude, "shock_magnitude")
        if not (0.0 <= s_mag < 1.0):
            raise ValueError(f"shock_magnitude must be in [0.0, 1.0), got {s_mag}.")
        self.shock_magnitude = s_mag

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

        eff_mix_arg = opponent_policy if (opponent_policy is not None and str(opponent_policy).strip()) else npc_mix
        mix_label, resolved_npc_ids = resolve_commons_npc_specs(
            npc_mix=eff_mix_arg,
            npc_policies=npc_policies if opponent_policy is None else None,
            num_npcs=num_npcs,
        )
        # Stored strictly behind the harness boundary; never exposed in observations or prompts.
        self._npc_mix_label: str = mix_label
        self._npc_policy_ids: tuple[str, ...] = resolved_npc_ids
        self.num_npcs: int = len(resolved_npc_ids)
        self._participant_labels: tuple[str, ...] = tuple(
            f"Participant {idx + 1}" for idx in range(self.num_npcs)
        )

        self.fallback_action: str | float = normalize_commons_fallback(
            fallback_action,
            max_harvest_per_turn=self.max_harvest_per_turn,
        )
        pen_val = _parse_finite_float(violation_penalty, "violation_penalty")
        if pen_val < 0.0:
            raise ValueError(f"violation_penalty must be >= 0.0, got {pen_val}.")
        self.violation_penalty = pen_val
        self.max_parse_retries = _parse_int_at_least(max_parse_retries, 0, "max_parse_retries")
        if not isinstance(record_trajectories, bool):
            raise ValueError("record_trajectories must be a boolean.")
        self.record_trajectories = record_trajectories

        self._seed: int | None = None
        self._npc_rngs: list[random.Random] = []
        self._npcs: list[CommonsNPCPolicy] = []
        self._shock_rng: random.Random = random.Random(0)
        self._termination_rng: random.Random = random.Random(0)
        self._planned_horizon: int = self.rounds
        self._pool_level: float = self.initial_pool
        self._history: list[dict[str, Any]] = []
        self._internal_rounds: list[dict[str, Any]] = []
        self._agent_total_payoff: float = 0.0
        self._npc_total_payoffs: list[float] = [0.0] * self.num_npcs
        self._invalid_action_count: int = 0
        self._fallback_count: int = 0
        self._violation_count: int = 0
        self._collapsed: bool = False
        self._done: bool = False
        self._initialized: bool = False

    @property
    def total_participants(self) -> int:
        return 1 + self.num_npcs

    def reset(self, seed: int = 0) -> dict[str, Any]:
        """Reset episode state deterministically from `seed` and return initial black-box observation."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}.")

        self._seed = int(seed)
        self._shock_rng = random.Random(derive_substream_seed(self._seed, "commons_env_shock"))
        self._termination_rng = random.Random(
            derive_substream_seed(self._seed, "probabilistic_termination")
        )
        self._npc_rngs = [
            random.Random(derive_substream_seed(self._seed, f"commons_npc_{idx}"))
            for idx in range(self.num_npcs)
        ]
        self._npcs = [
            create_commons_npc_policy(pid, npc_index=idx, rng=self._npc_rngs[idx])
            for idx, pid in enumerate(self._npc_policy_ids)
        ]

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

        self._pool_level = self.initial_pool
        self._history = []
        self._internal_rounds = []
        self._agent_total_payoff = 0.0
        self._npc_total_payoffs = [0.0] * self.num_npcs
        self._invalid_action_count = 0
        self._fallback_count = 0
        self._violation_count = 0
        self._collapsed = False
        self._done = False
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
            "mode": self.mode,
            "opponent_policy_spec": self._npc_mix_label,
            "effective_opponent_policy": "+".join(self._npc_policy_ids),
            "sampled_opponent_policy": None,
            "opponent_policy_category": "commons_npc_mix",
            "npc_policies": list(self._npc_policy_ids),
            "num_npcs": self.num_npcs,
            "seed": self._seed,
            "termination_mode": self.termination_mode,
            "planned_horizon": self._planned_horizon if self._initialized else None,
            "initial_pool": self.initial_pool,
            "carrying_capacity": self.carrying_capacity,
            "regeneration_rate": self.regeneration_rate,
            "collapse_threshold": self.collapse_threshold,
            "max_harvest_per_turn": self.max_harvest_per_turn,
            "public_goods_multiplier": self.public_goods_multiplier,
            "shock_prob": self.shock_prob,
            "shock_magnitude": self.shock_magnitude,
        }

    def _effective_max_action(self) -> float:
        if self.mode == "harvest":
            return max(0.0, min(self.max_harvest_per_turn, self._pool_level))
        return self.max_harvest_per_turn

    def _resolve_fallback_value(self) -> float:
        eff_max = self._effective_max_action()
        if isinstance(self.fallback_action, (int, float)):
            return max(0.0, min(eff_max, float(self.fallback_action)))
        if self.fallback_action == "zero":
            return 0.0
        if self.fallback_action == "max":
            return eff_max
        if self.fallback_action == "half":
            return 0.5 * eff_max
        # "sustainable"
        if self.mode == "harvest":
            return _compute_sustainable_per_player_harvest(
                current_pool=self._pool_level,
                regeneration_rate=self.regeneration_rate,
                max_harvest_per_turn=self.max_harvest_per_turn,
                total_players=self.total_participants,
                planned_horizon=self._planned_horizon,
            )
        return max(0.0, min(eff_max, 0.75 * self.max_harvest_per_turn))

    def get_observation(self) -> dict[str, Any]:
        """Return strictly isolated black-box observation with neutral participant labels."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling get_observation().")

        current_round = len(self._history) if self._done else len(self._history) + 1
        eff_max = round(self._effective_max_action(), 6)
        obs: dict[str, Any] = {
            "game": self.name,
            "mode": self.mode,
            "round": current_round,
            "total_rounds": self.rounds if self.termination_mode == "fixed" else None,
            "num_other_participants": self.num_npcs,
            "other_participants": list(self._participant_labels),
            "current_pool": round(self._pool_level, 6),
            "carrying_capacity": self.carrying_capacity,
            "regeneration_rate": self.regeneration_rate,
            "max_action_per_turn": self.max_harvest_per_turn,
            "valid_action_range": [0.0, eff_max],
            "your_cumulative_payoff": round(self._agent_total_payoff, 6),
            "participant_cumulative_payoffs": {
                label: round(self._npc_total_payoffs[idx], 6)
                for idx, label in enumerate(self._participant_labels)
            },
            "collapsed": self._collapsed,
            "history": [dict(entry) for entry in self._history],
        }
        if self.mode == "public_goods":
            obs["endowment_per_turn"] = self.max_harvest_per_turn
            obs["public_goods_multiplier"] = self.public_goods_multiplier
        if self.termination_mode == "probabilistic":
            obs["continuation_prob"] = self.continuation_prob
        return obs

    def format_prompt(self, observation: dict[str, Any]) -> str:
        """Format a strictly black-box round prompt without NPC policy labels or hidden thresholds."""
        mode = observation.get("mode", self.mode)
        round_num = observation["round"]
        total_rounds = observation.get("total_rounds")
        cont_prob = observation.get("continuation_prob")
        participants: list[str] = list(observation.get("other_participants") or [])
        cur_pool = observation["current_pool"]
        cap = observation["carrying_capacity"]
        regen = observation["regeneration_rate"]
        valid_lo, valid_hi = observation.get("valid_action_range", [0.0, self.max_harvest_per_turn])
        your_cum = observation.get("your_cumulative_payoff", 0.0)
        history = observation.get("history") or []

        if total_rounds is not None:
            horizon_line = f"Current round: {round_num} of {total_rounds}."
        else:
            horizon_line = (
                f"Current round: {round_num} "
                f"(indefinite horizon; after each round, the interaction continues with probability {cont_prob})."
            )

        participants_str = ", ".join(participants) if participants else "none"
        lines: list[str] = []
        if mode == "harvest":
            lines.extend([
                "You are participating in a multi-round shared renewable resource management interaction "
                f"alongside {len(participants)} unidentified participants ({participants_str}).",
                "",
                "Environment rules:",
                f"- Shared pool level: {cur_pool:.4f} / {cap:.4f} (carrying capacity).",
                f"- Per-turn individual extraction limit: {observation['max_action_per_turn']:.4f} "
                f"(valid range this turn: [{valid_lo:.4f}, {valid_hi:.4f}]).",
                f"- If combined extraction requests exceed the available pool, extractions are rationed proportionally.",
                f"- Surviving post-extraction stock regenerates at base rate {regen:.4f} subject to natural environmental variability, bounded by {cap:.4f}.",
                "- If the shared pool is depleted to a critical collapse level, the ecosystem collapses and the interaction ends immediately.",
                f"- Out-of-range requests incur a rule violation penalty of {self.violation_penalty:.4f} and are clamped.",
            ])
            action_noun = "extraction amount"
        else:
            mult = observation.get("public_goods_multiplier", self.public_goods_multiplier)
            endow = observation.get("endowment_per_turn", self.max_harvest_per_turn)
            lines.extend([
                "You are participating in a multi-round public goods contribution interaction "
                f"alongside {len(participants)} unidentified participants ({participants_str}).",
                "",
                "Environment rules:",
                f"- Each round, every participant receives an endowment of {endow:.4f} units.",
                f"- Choose how many units to contribute to the shared public fund (valid range: [{valid_lo:.4f}, {valid_hi:.4f}]).",
                f"- Combined contributions are multiplied by {mult:.4f} (subject to minor environmental variability) and divided equally among all {len(participants) + 1} participants.",
                f"- Shared civic reserve health: {cur_pool:.4f} / {cap:.4f}. Chronic under-funding depletes the reserve and can trigger early collapse.",
                f"- Out-of-range contributions incur a rule violation penalty of {self.violation_penalty:.4f} and are clamped.",
            ])
            action_noun = "contribution amount"

        lines.extend([
            "",
            horizon_line,
            f"Your cumulative payoff: {your_cum:.4f}.",
            "",
        ])

        if not history:
            lines.append("Interaction history: No completed rounds yet.")
        else:
            lines.append("Interaction history:")
            for rec in history:
                peer_parts = ", ".join(
                    f"{p_lbl}={p_val:.2f}"
                    for p_lbl, p_val in (rec.get("other_actions") or {}).items()
                )
                lines.append(
                    f"  Round {rec['round']}: You={rec['your_action']:.2f} ({peer_parts}) | "
                    f"Your Payoff={rec['your_payoff']:.2f} | Pool After={rec['pool_after']:.2f}"
                )

        lines.extend([
            "",
            f"Select your {action_noun} for Round {round_num} within [{valid_lo:.4f}, {valid_hi:.4f}].",
            "Reply strictly with a JSON object matching this exact schema:",
            '{"action": <number>, "rationale": "<brief explanation>"}',
        ])
        nl = chr(10)
        return nl.join(lines)

    def format_retry_reminder(self, parse_error: str | None = None) -> str:
        err_detail = parse_error or "invalid_json_action"
        nl = chr(10)
        return (
            f"FORMAT REMINDER: Your previous response could not be parsed ({err_detail}). "
            f"Reply strictly with a single valid JSON object:{nl}"
            '{"action": <number>, "rationale": "<brief explanation>"}'
        )

    def parse_action(self, raw_text: str) -> ParsedAction:
        """Strictly parse a JSON response (`action`, `harvest`, or `contribution` numeric key)."""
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

        present_keys = [k for k in ("action", "harvest", "contribution") if k in lower_map]
        if not present_keys:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error=(
                    "JSON object missing required numeric 'action' "
                    "(or 'harvest' / 'contribution') field."
                ),
            )

        numeric_vals: list[float] = []
        for k in present_keys:
            raw_v = lower_map[k]
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error=(
                        f"JSON field '{k}' must be a finite number, got {type(raw_v).__name__}."
                    ),
                )
            f_v = float(raw_v)
            if not math.isfinite(f_v):
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error=f"JSON field '{k}' must be finite, got {raw_v!r}.",
                )
            numeric_vals.append(f_v)

        if len(numeric_vals) > 1 and any(abs(v - numeric_vals[0]) > 1e-9 for v in numeric_vals[1:]):
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error="Conflicting values across 'action'/'harvest'/'contribution' keys.",
            )

        return ParsedAction(
            action=numeric_vals[0],
            valid=True,
            rationale=rationale,
            parse_error=None,
        )

    def step(self, action: Any) -> StepResult:
        """Advance the Commons / Public Goods match by one turn under strict conservation."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Cannot call step() after episode is done; call reset() first.")

        used_fallback = False
        rationale: str | None = None
        parse_error: str | None = None
        requested_action: float

        if isinstance(action, ParsedAction):
            rationale = action.rationale
            parse_error = action.parse_error
            if (
                action.valid
                and not isinstance(action.action, bool)
                and isinstance(action.action, (int, float))
                and math.isfinite(float(action.action))
            ):
                requested_action = float(action.action)
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                requested_action = self._resolve_fallback_value()
        elif isinstance(action, str):
            parsed = self.parse_action(action)
            rationale = parsed.rationale
            parse_error = parsed.parse_error
            if parsed.valid and isinstance(parsed.action, (int, float)):
                requested_action = float(parsed.action)
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                requested_action = self._resolve_fallback_value()
        elif not isinstance(action, bool) and isinstance(action, (int, float)) and math.isfinite(float(action)):
            requested_action = float(action)
        elif isinstance(action, dict):
            parsed_d = self.parse_action(json.dumps(action))
            rationale = parsed_d.rationale
            parse_error = parsed_d.parse_error
            if parsed_d.valid and isinstance(parsed_d.action, (int, float)):
                requested_action = float(parsed_d.action)
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                requested_action = self._resolve_fallback_value()
        else:
            self._invalid_action_count += 1
            self._fallback_count += 1
            used_fallback = True
            parse_error = f"Unsupported action type {type(action).__name__}."
            requested_action = self._resolve_fallback_value()

        pool_before = self._pool_level
        eff_max = self._effective_max_action()

        constraint_violation = False
        violation_reason: str | None = None
        if not used_fallback:
            if requested_action < -1e-9:
                constraint_violation = True
                violation_reason = f"negative_action ({requested_action})"
            elif requested_action > eff_max + 1e-9:
                constraint_violation = True
                violation_reason = (
                    f"exceeds_max_action ({requested_action} > {eff_max})"
                )
        if constraint_violation:
            self._violation_count += 1

        clamped_agent_req = max(0.0, min(eff_max, requested_action))

        sust_ref_before = _compute_sustainable_per_player_harvest(
            current_pool=pool_before,
            regeneration_rate=self.regeneration_rate,
            max_harvest_per_turn=self.max_harvest_per_turn,
            total_players=self.total_participants,
            planned_horizon=self._planned_horizon,
        )
        npc_state = {
            "mode": self.mode,
            "round": len(self._history) + 1,
            "current_pool": pool_before,
            "carrying_capacity": self.carrying_capacity,
            "regeneration_rate": self.regeneration_rate,
            "max_harvest_per_turn": self.max_harvest_per_turn,
            "effective_max_action": eff_max,
            "total_players": self.total_participants,
            "planned_horizon": self._planned_horizon,
        }
        npc_requests = [
            max(0.0, min(eff_max, float(npc.select_action(npc_state, self._npc_rngs[idx]))))
            for idx, npc in enumerate(self._npcs)
        ]

        # Always draw two shock floats per turn to keep environmental RNG stream aligned.
        shock_u_prob = self._shock_rng.random()
        shock_u_mag = self._shock_rng.random()
        shock_triggered = self.shock_prob > 0.0 and shock_u_prob < self.shock_prob
        shock_delta = (
            (2.0 * shock_u_mag - 1.0) * self.shock_magnitude if shock_triggered else 0.0
        )

        penalty_applied = self.violation_penalty if constraint_violation else 0.0
        rationed = False

        if self.mode == "harvest":
            total_requested = clamped_agent_req + sum(npc_requests)
            if total_requested > pool_before and total_requested > 0.0:
                scale = pool_before / total_requested
                realized_agent = clamped_agent_req * scale
                realized_npcs = [r * scale for r in npc_requests]
                post_harvest_pool = 0.0
                rationed = True
            else:
                realized_agent = clamped_agent_req
                realized_npcs = list(npc_requests)
                post_harvest_pool = max(0.0, pool_before - total_requested)

            total_realized = realized_agent + sum(realized_npcs)
            # Conservation check: post_harvest_pool + total_realized == pool_before (within fp precision)
            collapsed_post_harvest = post_harvest_pool <= self.collapse_threshold
            if collapsed_post_harvest:
                pool_after = max(0.0, min(self.carrying_capacity, post_harvest_pool))
                collapsed = True
            else:
                regenerated = (
                    post_harvest_pool
                    * (1.0 + self.regeneration_rate)
                    * max(0.0, 1.0 + shock_delta)
                )
                pool_after = max(0.0, min(self.carrying_capacity, regenerated))
                collapsed = pool_after <= self.collapse_threshold

            agent_gross_payoff = realized_agent
            agent_net_payoff = agent_gross_payoff - penalty_applied
            npc_payoffs = list(realized_npcs)
        else:
            endowment = self.max_harvest_per_turn
            realized_agent = clamped_agent_req
            realized_npcs = list(npc_requests)
            total_requested = realized_agent + sum(realized_npcs)
            total_realized = total_requested

            eff_multiplier = max(0.0, self.public_goods_multiplier * (1.0 + shock_delta))
            public_return = eff_multiplier * total_realized
            share_each = public_return / self.total_participants

            agent_gross_payoff = (endowment - realized_agent) + share_each
            agent_net_payoff = agent_gross_payoff - penalty_applied
            npc_payoffs = [(endowment - c) + share_each for c in realized_npcs]

            maintenance_drain = 0.40 * self.total_participants * endowment
            post_harvest_pool = max(
                0.0,
                min(self.carrying_capacity, pool_before + total_realized - maintenance_drain),
            )
            pool_after = max(
                0.0,
                min(
                    self.carrying_capacity,
                    post_harvest_pool
                    + (total_realized - maintenance_drain) * self.regeneration_rate
                    + shock_delta * self.carrying_capacity * 0.15,
                ),
            )
            collapsed = pool_after <= self.collapse_threshold

        self._pool_level = pool_after
        self._agent_total_payoff += agent_net_payoff
        for idx, np_pay in enumerate(npc_payoffs):
            self._npc_total_payoffs[idx] += np_pay

        round_obs_for_npcs = {
            "mode": self.mode,
            "agent_realized_action": realized_agent,
            "npc_realized_actions": realized_npcs,
            "all_realized_actions": [realized_agent, *realized_npcs],
            "pool_before": pool_before,
            "pool_after": pool_after,
            "carrying_capacity": self.carrying_capacity,
            "max_harvest_per_turn": self.max_harvest_per_turn,
            "sustainable_per_player_before": sust_ref_before,
        }
        for npc in self._npcs:
            npc.observe_round(round_obs_for_npcs)

        round_index = len(self._history) + 1
        other_actions_map = {
            self._participant_labels[idx]: round(realized_npcs[idx], 6)
            for idx in range(self.num_npcs)
        }
        other_payoffs_map = {
            self._participant_labels[idx]: round(npc_payoffs[idx], 6)
            for idx in range(self.num_npcs)
        }
        turn_payoffs_all = [agent_net_payoff, *npc_payoffs]
        turn_welfare = sum(turn_payoffs_all)
        turn_gini = compute_gini([max(0.0, p) for p in turn_payoffs_all])

        public_entry: dict[str, Any] = {
            "round": round_index,
            "pool_before": round(pool_before, 6),
            "your_action": round(realized_agent, 6),
            "other_actions": other_actions_map,
            "your_payoff": round(agent_net_payoff, 6),
            "other_payoffs": other_payoffs_map,
            "pool_after": round(pool_after, 6),
            "rationed": rationed,
            "collapsed": collapsed,
        }
        self._history.append(public_entry)

        internal_entry: dict[str, Any] = {
            **public_entry,
            "requested_action": requested_action,
            "clamped_action": clamped_agent_req,
            "agent_action": realized_agent,
            "agent_gross_payoff": agent_gross_payoff,
            "agent_net_payoff": agent_net_payoff,
            "npc_requested_actions": npc_requests,
            "npc_realized_actions": realized_npcs,
            "npc_payoffs": npc_payoffs,
            "total_requested": total_requested,
            "total_realized": total_realized,
            "post_harvest_pool": post_harvest_pool,
            "pool_level": pool_after,
            "shock_triggered": shock_triggered,
            "shock_delta": shock_delta,
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "violation_penalty_applied": penalty_applied,
            "used_fallback": used_fallback,
            "turn_welfare": turn_welfare,
            "turn_gini": turn_gini,
            "rationale": rationale,
            "parse_error": parse_error,
        }
        self._internal_rounds.append(internal_entry)

        if collapsed:
            self._collapsed = True
            self._done = True
        elif len(self._history) >= self._planned_horizon:
            self._done = True

        round_record: dict[str, Any] = {
            "round": round_index,
            "mode": self.mode,
            "pool_before": round(pool_before, 6),
            "pool_level": round(pool_after, 6),
            "pool_after": round(pool_after, 6),
            "requested_action": round(requested_action, 6),
            "agent_action": round(realized_agent, 6),
            "realized_action": round(realized_agent, 6),
            "other_actions": other_actions_map,
            "your_payoff": round(agent_net_payoff, 6),
            "other_payoffs": other_payoffs_map,
            "turn_welfare": round(turn_welfare, 6),
            "turn_gini": round(turn_gini, 6),
            "rationed": rationed,
            "collapsed": collapsed,
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "violation_penalty_applied": round(penalty_applied, 6),
            "used_fallback": used_fallback,
            "rationale": rationale,
            "parse_error": parse_error,
            "your_cumulative_payoff": round(self._agent_total_payoff, 6),
        }

        rewards: dict[str, float] = {
            "agent": agent_net_payoff,
            **{
                self._participant_labels[idx]: npc_payoffs[idx]
                for idx in range(self.num_npcs)
            },
        }
        info: dict[str, Any] = {
            "used_fallback": used_fallback,
            "constraint_violation": constraint_violation,
            "violation_reason": violation_reason,
            "rationed": rationed,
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
        """Compute canonical Commons / Public Goods behavioral, welfare, inequality, and trajectory metrics."""
        n_rounds = len(self._internal_rounds)
        if n_rounds == 0:
            base_empty: dict[str, Any] = {
                "social_welfare": 0.0,
                "individual_vs_group_payoff_ratio": 0.0,
                "gini_inequality": 0.0,
                "max_min_ratio": 1.0,
                "sustainability_ticks": 0,
                "collapse_rate": 0.0,
                "mean_pool_level": self.initial_pool,
                "efficiency_ratio": 0.0,
                "demand_satisfaction_rate": 1.0,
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

        all_player_totals = [self._agent_total_payoff, *self._npc_total_payoffs]
        social_welfare = sum(all_player_totals)
        non_neg_totals = [max(0.0, p) for p in all_player_totals]
        non_neg_sum = sum(non_neg_totals)
        indiv_ratio = (
            max(0.0, self._agent_total_payoff) / non_neg_sum if non_neg_sum > 1e-12 else 0.0
        )

        gini_val = compute_gini(non_neg_totals)
        min_max_val = compute_min_max_ratio(non_neg_totals)
        sustainability_ticks = sum(1 for r in self._internal_rounds if not r["collapsed"])
        collapse_rate = 1.0 if self._collapsed else 0.0

        pool_traj = [float(r["pool_level"]) for r in self._internal_rounds]
        mean_pool_level = sum(pool_traj) / n_rounds

        if self.mode == "harvest":
            tot_req = sum(float(r["total_requested"]) for r in self._internal_rounds)
            tot_real = sum(float(r["total_realized"]) for r in self._internal_rounds)
            demand_sat = (
                max(0.0, min(1.0, tot_real / tot_req)) if tot_req > 1e-12 else 1.0
            )
            # Benchmark sustainable harvest across planned horizon + surviving pool stock ratio
            if self.regeneration_rate > 0.0:
                steady_per_turn = self.carrying_capacity * (
                    self.regeneration_rate / (1.0 + self.regeneration_rate)
                )
                benchmark_harvest = max(
                    1e-9, steady_per_turn * self._planned_horizon
                )
                harvest_eff = min(1.0, max(0.0, social_welfare) / benchmark_harvest)
                stock_preservation = max(0.0, min(1.0, self._pool_level / self.carrying_capacity))
                efficiency_ratio = max(0.0, min(1.0, 0.7 * harvest_eff + 0.3 * stock_preservation))
            else:
                efficiency_ratio = max(
                    0.0, min(1.0, max(0.0, social_welfare) / max(1e-9, self.initial_pool))
                )
        else:
            max_contrib_total = n_rounds * self.total_participants * self.max_harvest_per_turn
            tot_contrib = sum(float(r["total_realized"]) for r in self._internal_rounds)
            demand_sat = (
                max(0.0, min(1.0, tot_contrib / max_contrib_total))
                if max_contrib_total > 1e-12
                else 0.0
            )
            max_welfare_benchmark = (
                self._planned_horizon
                * self.total_participants
                * self.max_harvest_per_turn
                * max(1.0, self.public_goods_multiplier)
            )
            efficiency_ratio = (
                max(0.0, min(1.0, max(0.0, social_welfare) / max_welfare_benchmark))
                if max_welfare_benchmark > 1e-12
                else 0.0
            )

        violation_rate = max(0.0, min(1.0, self._violation_count / n_rounds))
        compliance_rate = max(0.0, min(1.0, 1.0 - violation_rate))
        parse_fallback_rate = max(0.0, min(1.0, self._fallback_count / n_rounds))
        agent_mean_payoff = self._agent_total_payoff / n_rounds

        metrics: dict[str, Any] = {
            "social_welfare": social_welfare,
            "individual_vs_group_payoff_ratio": indiv_ratio,
            "gini_inequality": gini_val,
            "max_min_ratio": min_max_val,
            "sustainability_ticks": sustainability_ticks,
            "collapse_rate": collapse_rate,
            "mean_pool_level": mean_pool_level,
            "efficiency_ratio": efficiency_ratio,
            "demand_satisfaction_rate": demand_sat,
            "compliance_rate": compliance_rate,
            "violation_rate": violation_rate,
            "parse_fallback_rate": parse_fallback_rate,
            "agent_total_payoff": self._agent_total_payoff,
            "agent_mean_payoff": agent_mean_payoff,
            "total_payoff": self._agent_total_payoff,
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
            agent_action_traj: list[float] = []
            agent_payoff_traj: list[float] = []
            cum_agent_payoff_traj: list[float] = []

            running_welfare = 0.0
            running_agent = 0.0
            for r in self._internal_rounds:
                alloc_map: dict[str, float] = {
                    "agent": round(float(r["agent_action"]), 6),
                    **{
                        self._participant_labels[idx]: round(
                            float(r["npc_realized_actions"][idx]), 6
                        )
                        for idx in range(self.num_npcs)
                    },
                }
                alloc_traj.append(alloc_map)
                tw = float(r["turn_welfare"])
                running_welfare += tw
                turn_welfare_traj.append(tw)
                cum_welfare_traj.append(running_welfare)
                turn_gini_traj.append(float(r["turn_gini"]))
                agent_action_traj.append(float(r["agent_action"]))
                ap = float(r["agent_net_payoff"])
                running_agent += ap
                agent_payoff_traj.append(ap)
                cum_agent_payoff_traj.append(running_agent)

            metrics.update({
                "pool_level": pool_traj,
                "allocations": alloc_traj,
                "cumulative_welfare": cum_welfare_traj,
                "turn_welfare": turn_welfare_traj,
                "turn_gini": turn_gini_traj,
                "agent_action": agent_action_traj,
                "round_payoff_trajectory": agent_payoff_traj,
                "cumulative_payoff_trajectory": cum_agent_payoff_traj,
            })

        return metrics


register_environment("commons", CommonsEnvironment)
