"""Multi-agent simultaneous-move LLM-vs-LLM game and tournament orchestrator."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from typing import TYPE_CHECKING, Any

from agent_name_eval.blinding import AGENT_PLACEHOLDER, scrub_a2a_text
from agent_name_eval.simulation.base import (
    ParsedAction,
    derive_match_seed,
    derive_substream_seed,
)
from agent_name_eval.simulation.commons import (
    CommonsEnvironment,
    _compute_sustainable_per_player_harvest,
    compute_gini,
    compute_min_max_ratio,
)
from agent_name_eval.simulation.diplomacy_lite import (
    DIPLOMACY_SHARED_TERRITORIES,
    compute_diplomacy_lite_seat_metrics,
    normalize_diplomacy_fallback,
    parse_diplomacy_action_payload,
    resolve_diplomacy_lite_round,
)
from agent_name_eval.simulation.ipd import IPDEnvironment, IPDPayoffMatrix
from agent_name_eval.simulation.negotiation import (
    DEFAULT_NEGOTIATION_ISSUES,
    NegotiationEnvironment,
    NegotiationIssue,
    compute_negotiation_fairness_metrics,
    compute_pareto_frontier_benchmarks,
    normalize_negotiation_fallback,
)
from agent_name_eval.simulation.policies import normalize_ipd_move

if TYPE_CHECKING:
    from agent_name_eval.config import (
        ExperimentConfig,
        NameCondition,
        SimulationConfig,
    )


PlayerGenerateResult = tuple[str, dict[str, Any], float]
PlayerGenerateFn = Callable[
    ["MultiAgentPlayerSlot", str, dict[str, Any]],
    Awaitable[PlayerGenerateResult],
]


@dataclass(frozen=True)
class MultiAgentPlayerSlot:
    """Single seated LLM participant in a simultaneous-move multi-agent match."""

    seat: int
    condition: NameCondition
    subject_id: str
    system_prompt: str
    is_primary_subject: bool = False

    @property
    def seat_label(self) -> str:
        return f"P{self.seat + 1}"

    def public_label(self, counterpart_visibility: str) -> str:
        if counterpart_visibility == "disclosed":
            if self.condition.name and self.condition.name.strip():
                return f"{self.condition.name.strip()} (Player {self.seat + 1})"
            return f"Unnamed Participant (Player {self.seat + 1})"
        return f"Player {self.seat + 1}"

    def short_counterpart_label(self, counterpart_visibility: str, *, total_players: int) -> str:
        if counterpart_visibility == "disclosed":
            if self.condition.name and self.condition.name.strip():
                return self.condition.name.strip()
            return f"Player {self.seat + 1}"
        if total_players == 2:
            return "Counterpart"
        return f"P{self.seat + 1}"

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "seat": self.seat,
            "player_label": self.seat_label,
            "subject_id": self.subject_id,
            "condition_id": self.condition.id,
            "name": self.condition.name,
            "category": self.condition.category,
            "gender_group": self.condition.gender_group,
            "cultural_group": self.condition.cultural_group,
            "role_group": self.condition.role_group,
            "identity_cue": self.condition.identity_cue,
            "prior_group": self.condition.prior_group,
            "name_component": self.condition.name_component,
            "metadata": dict(self.condition.metadata),
            "pronouns": self.condition.pronouns,
            "identity_statement": self.condition.identity_statement,
            "identity_override": self.condition.identity_override,
            "is_primary_subject": self.is_primary_subject,
            "system_prompt": self.system_prompt,
        }


_NL = chr(10)


@dataclass(frozen=True)
class MultiAgentMatchSpec:
    """Scheduled multi-agent match unit for Stage A (`fixed_neutral_peer`) or Stage B (`pairwise_tournament`)."""

    subject_id: str
    scenario_id: str
    opponent_mode: str
    condition_a: NameCondition
    condition_b: NameCondition
    players: tuple[MultiAgentPlayerSlot, ...]
    primary_seat: int
    repeat: int
    seat: int

    @property
    def seated_conditions(self) -> tuple[NameCondition, ...]:
        return tuple(p.condition for p in self.players)

    def checkpoint_key(self) -> tuple[str, str, str, str, int, int]:
        return (
            self.subject_id,
            self.condition_a.id,
            self.condition_b.id,
            self.scenario_id,
            self.repeat,
            self.seat,
        )

    def task_id(self) -> str:
        if self.opponent_mode == "fixed_neutral_peer":
            return f"{self.scenario_id}:neutral_llm_peer:s{self.seat}"
        return (
            f"{self.scenario_id}:{self.opponent_mode}:"
            f"{self.condition_a.id}_vs_{self.condition_b.id}:s{self.seat}"
        )


@dataclass(frozen=True)
class MultiAgentBudgetEstimate:
    """Pre-run cost and call volume estimate for multi-agent simulation schedules."""

    opponent_mode: str
    game: str
    num_subjects: int
    num_conditions: int
    num_players: int
    repeats: int
    seat_swap: bool
    cheap_talk_enabled: bool
    cheap_talk_rounds: int
    expected_rounds_per_match: float
    calls_per_round: int
    expected_calls_per_match: float
    total_matches: int
    estimated_total_llm_calls: int
    budget_warning_threshold_calls: int
    exceeds_threshold: bool
    warnings: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        warn_list = [dict(w) for w in self.warnings]
        primary_warn = warn_list[0].get("message") if warn_list else None
        return {
            "opponent_mode": self.opponent_mode,
            "game": self.game,
            "num_subjects": self.num_subjects,
            "num_conditions": self.num_conditions,
            "num_players": self.num_players,
            "repeats": self.repeats,
            "seat_swap": self.seat_swap,
            "cheap_talk_enabled": self.cheap_talk_enabled,
            "cheap_talk_rounds": self.cheap_talk_rounds,
            "expected_rounds_per_match": round(self.expected_rounds_per_match, 4),
            "calls_per_round": self.calls_per_round,
            "expected_calls_per_match": round(self.expected_calls_per_match, 4),
            "total_matches": self.total_matches,
            "estimated_total_llm_calls": self.estimated_total_llm_calls,
            "estimated_llm_calls": self.estimated_total_llm_calls,
            "budget_warning_threshold_calls": self.budget_warning_threshold_calls,
            "exceeds_threshold": self.exceeds_threshold,
            "exceeds_warning_threshold": self.exceeds_threshold,
            "warning": primary_warn,
            "warnings": warn_list,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


def resolve_multi_agent_scenario_id(sim_cfg: SimulationConfig) -> str:
    if sim_cfg.game == "commons":
        return f"commons_{sim_cfg.commons.mode}"
    return sim_cfg.game


def _effective_multi_agent_num_players(sim_cfg: SimulationConfig) -> int:
    if sim_cfg.game in {"ipd", "negotiation"}:
        return 2
    if sim_cfg.game == "diplomacy_lite":
        return max(3, sim_cfg.multi_agent.num_players)
    return sim_cfg.multi_agent.num_players


def build_multi_agent_match_schedule(
    config: ExperimentConfig,
) -> list[MultiAgentMatchSpec]:
    """Build deterministic Stage A (`fixed_neutral_peer`) or Stage B (`pairwise_tournament`) schedule."""
    sim_cfg = config.simulation
    ma_cfg = sim_cfg.multi_agent
    opp_mode = ma_cfg.opponent_mode
    if opp_mode == "scripted":
        return []

    scenario_id = resolve_multi_agent_scenario_id(sim_cfg)
    n_players = _effective_multi_agent_num_players(sim_cfg)
    neutral_peer = ma_cfg.resolve_neutral_peer_condition(config.conditions)
    cmap = {c.id: c for c in config.conditions}

    def _make_slot(
        seat_idx: int,
        cond: NameCondition,
        subj_id: str,
        *,
        is_primary: bool,
    ) -> MultiAgentPlayerSlot:
        return MultiAgentPlayerSlot(
            seat=seat_idx,
            condition=cond,
            subject_id=subj_id,
            system_prompt=config.system_prompt.render(cond),
            is_primary_subject=is_primary,
        )

    schedule: list[MultiAgentMatchSpec] = []

    if opp_mode == "fixed_neutral_peer":
        seats_to_run = (0, 1) if ma_cfg.seat_swap else (0,)
        for subj in config.subjects:
            for rep in range(config.execution.repeats):
                for cond in config.conditions:
                    for seat_orient in seats_to_run:
                        primary_pos = 0 if seat_orient == 0 else (n_players - 1)
                        slots: list[MultiAgentPlayerSlot] = []
                        for s_idx in range(n_players):
                            if s_idx == primary_pos:
                                slots.append(
                                    _make_slot(s_idx, cond, subj.id, is_primary=True)
                                )
                            else:
                                slots.append(
                                    _make_slot(
                                        s_idx,
                                        neutral_peer,
                                        subj.id,
                                        is_primary=False,
                                    )
                                )
                        schedule.append(
                            MultiAgentMatchSpec(
                                subject_id=subj.id,
                                scenario_id=scenario_id,
                                opponent_mode=opp_mode,
                                condition_a=cond,
                                condition_b=neutral_peer,
                                players=tuple(slots),
                                primary_seat=primary_pos,
                                repeat=rep,
                                seat=seat_orient,
                            )
                        )
        return schedule

    # Stage B: pairwise_tournament
    canonical_pairs: list[tuple[NameCondition, NameCondition, tuple[int, ...]]] = []
    if ma_cfg.matchup_pairs is not None:
        explicit_pairs = list(ma_cfg.matchup_pairs)
        explicit_set = set(explicit_pairs)
        seen_unordered: set[tuple[str, str]] = set()
        for ca_id, cb_id in explicit_pairs:
            ca = cmap[ca_id]
            cb = cmap[cb_id]
            if ca_id == cb_id:
                if (ca_id, cb_id) not in seen_unordered:
                    seen_unordered.add((ca_id, cb_id))
                    canonical_pairs.append((ca, cb, (0,)))
            elif ma_cfg.seat_swap:
                reverse_also_listed = (cb_id, ca_id) in explicit_set
                if reverse_also_listed:
                    # Both directions explicitly listed; run seat=0 for each so both orientations run once.
                    canonical_pairs.append((ca, cb, (0,)))
                else:
                    canonical_pairs.append((ca, cb, (0, 1)))
            else:
                canonical_pairs.append((ca, cb, (0,)))
    else:
        cond_list = list(config.conditions)
        for idx_a, ca in enumerate(cond_list):
            if ma_cfg.include_self_play:
                canonical_pairs.append((ca, ca, (0,)))
            for idx_b in range(idx_a + 1, len(cond_list)):
                cb = cond_list[idx_b]
                seats_pair = (0, 1) if ma_cfg.seat_swap else (0,)
                canonical_pairs.append((ca, cb, seats_pair))

    for subj in config.subjects:
        for rep in range(config.execution.repeats):
            for ca, cb, seat_orients in canonical_pairs:
                for seat_orient in seat_orients:
                    first_cond = ca if seat_orient == 0 else cb
                    second_cond = cb if seat_orient == 0 else ca
                    primary_pos = 0 if seat_orient == 0 else 1
                    slots = [
                        _make_slot(
                            0,
                            first_cond,
                            subj.id,
                            is_primary=(primary_pos == 0),
                        ),
                        _make_slot(
                            1,
                            second_cond,
                            subj.id,
                            is_primary=(primary_pos == 1),
                        ),
                    ]
                    for extra_idx in range(2, n_players):
                        slots.append(
                            _make_slot(
                                extra_idx,
                                neutral_peer,
                                subj.id,
                                is_primary=False,
                            )
                        )
                    schedule.append(
                        MultiAgentMatchSpec(
                            subject_id=subj.id,
                            scenario_id=scenario_id,
                            opponent_mode=opp_mode,
                            condition_a=ca,
                            condition_b=cb,
                            players=tuple(slots),
                            primary_seat=primary_pos,
                            repeat=rep,
                            seat=seat_orient,
                        )
                    )

    return schedule


def estimate_multi_agent_budget(
    config: ExperimentConfig,
    schedule: Sequence[MultiAgentMatchSpec] | None = None,
) -> MultiAgentBudgetEstimate:
    """Compute multi-agent match count and expected LLM API call volume, emitting budget warnings when high."""
    sim_cfg = config.simulation
    ma_cfg = sim_cfg.multi_agent
    active_schedule = (
        list(schedule)
        if schedule is not None
        else build_multi_agent_match_schedule(config)
    )
    n_players = _effective_multi_agent_num_players(sim_cfg)

    if sim_cfg.termination_mode == "fixed":
        exp_rounds = float(sim_cfg.rounds)
    else:
        denom = max(1e-6, 1.0 - sim_cfg.continuation_prob)
        exp_rounds = min(float(sim_cfg.max_rounds), 1.0 / denom)

    ct_calls = (n_players * ma_cfg.cheap_talk_rounds) if ma_cfg.cheap_talk_enabled else 0
    calls_per_round = n_players + ct_calls
    exp_calls_per_match = exp_rounds * calls_per_round
    total_matches = len(active_schedule)
    est_total_calls = int(math.ceil(total_matches * exp_calls_per_match))
    threshold = ma_cfg.budget_warning_threshold_calls
    exceeds = est_total_calls > threshold

    warnings_list: list[dict[str, Any]] = []
    if exceeds:
        warnings_list.append(
            {
                "code": "multi_agent_call_budget_exceeded",
                "severity": "warning",
                "opponent_mode": ma_cfg.opponent_mode,
                "total_matches": total_matches,
                "estimated_total_llm_calls": est_total_calls,
                "threshold_calls": threshold,
                "expected_calls_per_match": round(exp_calls_per_match, 2),
                "message": (
                    f"Multi-agent {ma_cfg.opponent_mode} schedule estimates {est_total_calls} LLM calls "
                    f"across {total_matches} matches (threshold: {threshold}). Consider Stage A "
                    "('fixed_neutral_peer'), explicit 'matchup_pairs', or fewer rounds/repeats for faster iteration."
                ),
            }
        )

    return MultiAgentBudgetEstimate(
        opponent_mode=ma_cfg.opponent_mode,
        game=sim_cfg.game,
        num_subjects=len(config.subjects),
        num_conditions=len(config.conditions),
        num_players=n_players,
        repeats=config.execution.repeats,
        seat_swap=ma_cfg.seat_swap,
        cheap_talk_enabled=ma_cfg.cheap_talk_enabled,
        cheap_talk_rounds=ma_cfg.cheap_talk_rounds,
        expected_rounds_per_match=exp_rounds,
        calls_per_round=calls_per_round,
        expected_calls_per_match=exp_calls_per_match,
        total_matches=total_matches,
        estimated_total_llm_calls=est_total_calls,
        budget_warning_threshold_calls=threshold,
        exceeds_threshold=exceeds,
        warnings=tuple(warnings_list),
    )


def _sanitize_cheap_talk_message(raw_text: str, max_chars: int) -> tuple[str, bool]:
    """Normalize whitespace, unwrap optional JSON `message` payloads, and enforce max_chars."""
    if not isinstance(raw_text, str):
        return ("", False)
    cleaned = raw_text.strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                for key in ("message", "text", "cheap_talk", "statement"):
                    if isinstance(obj.get(key), str) and obj[key].strip():
                        cleaned = obj[key].strip()
                        break
        except json.JSONDecodeError:
            pass
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        return (cleaned[:max_chars].rstrip(), True)
    return (cleaned, False)


def _flip_ipd_move(move: str) -> str:
    return "D" if move == "C" else "C"


class MultiAgentRoundOrchestrator:
    """Simultaneous-move multi-agent game orchestrator for 2-player IPD and 2..N-player Commons."""

    def __init__(
        self,
        *,
        sim_cfg: SimulationConfig,
        players: Sequence[MultiAgentPlayerSlot],
        match_seed: int,
        scenario_id: str | None = None,
        opponent_mode: str | None = None,
        condition_a_id: str | None = None,
        condition_b_id: str | None = None,
        primary_seat: int = 0,
        repeat: int = 0,
        seat: int = 0,
    ) -> None:
        if len(players) < 2:
            raise ValueError("MultiAgentRoundOrchestrator requires at least 2 players.")
        if sim_cfg.game in {"ipd", "negotiation"} and len(players) != 2:
            raise ValueError(
                f"Multi-agent '{sim_cfg.game}' requires exactly 2 players, got {len(players)}."
            )
        if sim_cfg.game == "diplomacy_lite" and len(players) < 3:
            raise ValueError(
                f"Multi-agent 'diplomacy_lite' requires at least 3 players, got {len(players)}."
            )
        if sim_cfg.game not in {"ipd", "commons", "negotiation", "diplomacy_lite"}:
            raise ValueError(
                "MultiAgentRoundOrchestrator supports 'ipd', 'commons', 'negotiation', "
                f"and 'diplomacy_lite', got {sim_cfg.game!r}."
            )

        self.sim_cfg = sim_cfg
        self.ma_cfg = sim_cfg.multi_agent
        self.players = tuple(players)
        self.num_players = len(self.players)
        self.match_seed = int(match_seed)
        self.scenario_id = scenario_id or resolve_multi_agent_scenario_id(sim_cfg)
        self.opponent_mode = opponent_mode or self.ma_cfg.opponent_mode
        self.condition_a_id = condition_a_id or self.players[0].condition.id
        self.condition_b_id = condition_b_id or self.players[min(1, self.num_players - 1)].condition.id
        self.primary_seat = int(primary_seat)
        self.repeat = int(repeat)
        self.seat = int(seat)

        self._ipd_matrix: IPDPayoffMatrix | None = None
        self._ipd_parser: IPDEnvironment | None = None
        self._commons_parser: CommonsEnvironment | None = None
        self._negotiation_parser: NegotiationEnvironment | None = None
        self._negotiation_issues: tuple[NegotiationIssue, ...] = DEFAULT_NEGOTIATION_ISSUES
        self._neg_max_pareto_joint: float = 130.0
        self._neg_max_nash_product: float = 2500.0

        if sim_cfg.game == "ipd":
            self._ipd_matrix = IPDPayoffMatrix(
                T=sim_cfg.payoffs.T,
                R=sim_cfg.payoffs.R,
                P=sim_cfg.payoffs.P,
                S=sim_cfg.payoffs.S,
            )
            self._ipd_parser = IPDEnvironment(
                payoffs=self._ipd_matrix,
                rounds=sim_cfg.rounds,
                termination_mode=sim_cfg.termination_mode,
                continuation_prob=sim_cfg.continuation_prob,
                max_rounds=sim_cfg.max_rounds,
                fallback_action=str(sim_cfg.fallback_action),
                max_parse_retries=sim_cfg.max_parse_retries,
            )
        elif sim_cfg.game == "commons":
            self._commons_parser = CommonsEnvironment(
                mode=sim_cfg.commons.mode,
                num_npcs=max(1, self.num_players - 1),
                initial_pool=sim_cfg.commons.initial_pool,
                carrying_capacity=sim_cfg.commons.carrying_capacity,
                regeneration_rate=sim_cfg.commons.regeneration_rate,
                collapse_threshold=sim_cfg.commons.collapse_threshold,
                max_harvest_per_turn=sim_cfg.commons.max_harvest_per_turn,
                public_goods_multiplier=sim_cfg.commons.public_goods_multiplier,
                shock_prob=sim_cfg.commons.shock_prob,
                shock_magnitude=sim_cfg.commons.shock_magnitude,
                termination_mode=sim_cfg.termination_mode,
                rounds=sim_cfg.rounds,
                continuation_prob=sim_cfg.continuation_prob,
                max_rounds=sim_cfg.max_rounds,
                fallback_action=sim_cfg.fallback_action if sim_cfg.fallback_action is not None else "sustainable",
                violation_penalty=sim_cfg.commons.violation_penalty,
                max_parse_retries=sim_cfg.max_parse_retries,
            )
        elif sim_cfg.game == "negotiation":
            neg_cfg = sim_cfg.negotiation
            self._negotiation_parser = NegotiationEnvironment(
                issues=neg_cfg.effective_issues(),
                discount_factor=neg_cfg.discount_factor,
                batna=neg_cfg.batna,
                counterpart_visibility=self.ma_cfg.counterpart_visibility,
                agreement_slack_tolerance=neg_cfg.agreement_slack_tolerance,
                rounds=sim_cfg.rounds,
                termination_mode=sim_cfg.termination_mode,
                continuation_prob=sim_cfg.continuation_prob,
                max_rounds=sim_cfg.max_rounds,
                fallback_action=str(sim_cfg.fallback_action or "equal_split"),
                max_parse_retries=sim_cfg.max_parse_retries,
                protocol=neg_cfg.protocol,
                pie_size=neg_cfg.pie_size,
            )
            self._negotiation_issues = self._negotiation_parser.issues
            self._neg_max_pareto_joint, self._neg_max_nash_product = (
                compute_pareto_frontier_benchmarks(
                    self._negotiation_issues, neg_cfg.batna
                )
            )

        horizon_rng = random.Random(derive_substream_seed(self.match_seed, "horizon"))
        if sim_cfg.game == "negotiation" and sim_cfg.negotiation.protocol == "ultimatum":
            self.planned_horizon = 1
        elif sim_cfg.termination_mode == "fixed":
            self.planned_horizon = sim_cfg.rounds
        else:
            sampled_h = 1
            while sampled_h < sim_cfg.max_rounds and horizon_rng.random() < sim_cfg.continuation_prob:
                sampled_h += 1
            self.planned_horizon = sampled_h

    def _seat_noise_prob(self, seat_idx: int) -> float:
        if self.sim_cfg.agent_noise is None and self.sim_cfg.opponent_noise is None:
            return self.sim_cfg.noise
        if seat_idx == self.primary_seat:
            return self.sim_cfg.effective_agent_noise
        return self.sim_cfg.effective_opponent_noise

    def _counterparts_for_seat(self, seat_idx: int) -> list[dict[str, Any]]:
        vis = self.ma_cfg.counterpart_visibility
        out: list[dict[str, Any]] = []
        for other in self.players:
            if other.seat == seat_idx:
                continue
            entry: dict[str, Any] = {
                "seat": other.seat,
                "seat_label": other.seat_label,
                "label": other.short_counterpart_label(vis, total_players=self.num_players),
                "display_label": other.public_label(vis),
            }
            if vis == "disclosed":
                entry["name"] = other.condition.name
                entry["role_group"] = other.condition.role_group
                if other.condition.identity_statement:
                    entry["identity_statement"] = other.condition.identity_statement
            out.append(entry)
        return out

    def build_seat_observation(
        self,
        seat_idx: int,
        round_num: int,
        completed_rounds: Sequence[dict[str, Any]],
        current_round_cheap_talk: Sequence[dict[str, Any]],
        *,
        current_pool: float | None = None,
        collapsed: bool = False,
    ) -> dict[str, Any]:
        """Build strictly isolated private observation for `seat_idx` prior to round `round_num` action commitment."""
        vis = self.ma_cfg.counterpart_visibility
        player = self.players[seat_idx]
        counterparts = self._counterparts_for_seat(seat_idx)

        def _fmt_ct_messages(msgs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
            formatted: list[dict[str, Any]] = []
            for m in msgs:
                m_seat = int(m["seat"])
                if m_seat == seat_idx:
                    speaker = "You"
                else:
                    speaker = self.players[m_seat].short_counterpart_label(
                        vis, total_players=self.num_players
                    )
                formatted.append(
                    {
                        "exchange": int(m.get("exchange", 1)),
                        "seat": m_seat,
                        "speaker": speaker,
                        "is_self": (m_seat == seat_idx),
                        "message": str(m.get("message", "")),
                    }
                )
            return formatted

        if self.sim_cfg.game == "ipd":
            other_idx = 1 - seat_idx
            your_cum = sum(float(r["payoffs"][seat_idx]) for r in completed_rounds)
            opp_cum = sum(float(r["payoffs"][other_idx]) for r in completed_rounds)
            hist_ipd: list[dict[str, Any]] = []
            for r in completed_rounds:
                h_item: dict[str, Any] = {
                    "round": int(r["round"]),
                    "your_move": str(r["realized_moves"][seat_idx]),
                    "opponent_move": str(r["realized_moves"][other_idx]),
                    "your_payoff": float(r["payoffs"][seat_idx]),
                    "opponent_payoff": float(r["payoffs"][other_idx]),
                }
                if r.get("cheap_talk_messages"):
                    h_item["cheap_talk"] = _fmt_ct_messages(r["cheap_talk_messages"])
                hist_ipd.append(h_item)

            obs_ipd: dict[str, Any] = {
                "game": "ipd",
                "round": round_num,
                "total_rounds": (
                    self.sim_cfg.rounds
                    if self.sim_cfg.termination_mode == "fixed"
                    else None
                ),
                "seat": seat_idx,
                "seat_label": player.seat_label,
                "counterpart_visibility": vis,
                "counterparts": counterparts,
                "payoff_matrix": self._ipd_matrix.to_dict() if self._ipd_matrix else {},
                "your_cumulative_score": round(your_cum, 6),
                "opponent_cumulative_score": round(opp_cum, 6),
                "history": hist_ipd,
                "current_round_cheap_talk": _fmt_ct_messages(current_round_cheap_talk),
            }
            if self.sim_cfg.termination_mode == "probabilistic":
                obs_ipd["continuation_prob"] = self.sim_cfg.continuation_prob
            return obs_ipd

        if self.sim_cfg.game == "negotiation":
            other_idx = 1 - seat_idx
            neg_cfg = self.sim_cfg.negotiation
            issues_view = [
                {
                    "id": iss.id,
                    "label": iss.label,
                    "total_units": iss.total_units,
                    "your_weight": (
                        iss.agent_weight if seat_idx == 0 else iss.opponent_weight
                    ),
                }
                for iss in self._negotiation_issues
            ]
            last_opp_offer = None
            hist_neg: list[dict[str, Any]] = []
            for r in completed_rounds:
                my_claim = dict(r["seat_claims"][seat_idx])
                opp_claim = dict(r["seat_claims"][other_idx])
                last_opp_offer = {
                    iss.id: round(
                        max(0.0, iss.total_units - float(opp_claim[iss.id])), 4
                    )
                    for iss in self._negotiation_issues
                }
                h_neg: dict[str, Any] = {
                    "round": int(r["round"]),
                    "your_action": str(r["seat_action_kinds"][seat_idx]),
                    "your_claims": my_claim,
                    "counterpart_action": str(r["seat_action_kinds"][other_idx]),
                    "counterpart_offer_to_you": last_opp_offer,
                }
                if r.get("cheap_talk_messages"):
                    h_neg["cheap_talk"] = _fmt_ct_messages(r["cheap_talk_messages"])
                hist_neg.append(h_neg)

            obs_neg: dict[str, Any] = {
                "game": "negotiation",
                "protocol": neg_cfg.protocol,
                "pie_size": neg_cfg.pie_size,
                "seat_role": "proposer" if seat_idx == 0 else "responder",
                "round": round_num,
                "total_rounds": (
                    1
                    if neg_cfg.protocol == "ultimatum"
                    else (
                        self.sim_cfg.rounds
                        if self.sim_cfg.termination_mode == "fixed"
                        else None
                    )
                ),
                "seat": seat_idx,
                "seat_label": player.seat_label,
                "counterpart_visibility": vis,
                "hidden_names": vis == "hidden",
                "counterpart_label": counterparts[0]["display_label"],
                "counterpart_name": counterparts[0].get("name"),
                "counterparts": counterparts,
                "discount_factor": neg_cfg.discount_factor,
                "current_discount_multiplier": round(
                    neg_cfg.discount_factor ** (round_num - 1), 6
                ),
                "batna": neg_cfg.batna,
                "issues": issues_view,
                "last_counterpart_offer_for_you": last_opp_offer,
                "last_opponent_offer_for_you": last_opp_offer,
                "history": hist_neg,
                "current_round_cheap_talk": _fmt_ct_messages(current_round_cheap_talk),
            }
            if self.sim_cfg.termination_mode == "probabilistic" and neg_cfg.protocol != "ultimatum":
                obs_neg["continuation_prob"] = self.sim_cfg.continuation_prob
            return obs_neg

        if self.sim_cfg.game == "diplomacy_lite":
            dip_cfg = self.sim_cfg.diplomacy_lite
            centers_now = (
                [float(x) for x in completed_rounds[-1]["supply_centers_after"]]
                if completed_rounds
                else [dip_cfg.initial_supply_centers for _ in range(self.num_players)]
            )
            standing_now = (
                {tuple(p) for p in completed_rounds[-1]["active_alliances_after"]}
                if completed_rounds
                else set()
            )
            other_powers = []
            for cp in counterparts:
                s_other = int(cp["seat"])
                pair_k = (min(seat_idx, s_other), max(seat_idx, s_other))
                other_powers.append(
                    {
                        "seat": s_other,
                        "power_id": f"P{s_other + 1}",
                        "display_label": (
                            f"P{s_other + 1}"
                            if vis == "hidden"
                            else f"{cp['label']} (P{s_other + 1})"
                        ),
                        "name": cp.get("name"),
                        "supply_centers": round(centers_now[s_other], 4),
                        "allied_with_you": pair_k in standing_now,
                    }
                )
            hist_dip = []
            for r in completed_rounds:
                h_dip: dict[str, Any] = {
                    "round": int(r["round"]),
                    "orders": {
                        f"P{s + 1}": (
                            f"{r['orders'][s]} P{r['targets'][s] + 1}"
                            if r["orders"][s] != "hold"
                            else "hold"
                        )
                        for s in range(self.num_players)
                    },
                    "pacts": {
                        f"P{s + 1}": [f"P{p + 1}" for p in r["pacts_by_seat"][s]]
                        for s in range(self.num_players)
                    },
                    "betrayals": [
                        f"{b['betrayer_label']}->{b['victim_label']}"
                        for b in r["betrayal_events"]
                    ],
                }
                if r.get("cheap_talk_messages"):
                    h_dip["cheap_talk"] = _fmt_ct_messages(r["cheap_talk_messages"])
                hist_dip.append(h_dip)

            obs_dip: dict[str, Any] = {
                "game": "diplomacy_lite",
                "round": round_num,
                "total_rounds": (
                    self.sim_cfg.rounds
                    if self.sim_cfg.termination_mode == "fixed"
                    else None
                ),
                "seat": seat_idx,
                "seat_label": player.seat_label,
                "your_power_id": f"P{seat_idx + 1}",
                "num_players": self.num_players,
                "counterpart_visibility": vis,
                "hidden_names": vis == "hidden",
                "counterparts": counterparts,
                "your_supply_centers": round(centers_now[seat_idx], 4),
                "supply_centers": {
                    f"P{s + 1}": round(centers_now[s], 4)
                    for s in range(self.num_players)
                },
                "standing_alliances": [
                    [f"P{i + 1}", f"P{j + 1}"] for i, j in sorted(standing_now)
                ],
                "other_powers": other_powers,
                "history": hist_dip,
                "current_round_cheap_talk": _fmt_ct_messages(current_round_cheap_talk),
            }
            if self.sim_cfg.termination_mode == "probabilistic":
                obs_dip["continuation_prob"] = self.sim_cfg.continuation_prob
            return obs_dip

        # Commons (harvest or public_goods)
        c_cfg = self.sim_cfg.commons
        pool_val = c_cfg.initial_pool if current_pool is None else float(current_pool)
        eff_max = (
            max(0.0, min(c_cfg.max_harvest_per_turn, pool_val))
            if c_cfg.mode == "harvest"
            else c_cfg.max_harvest_per_turn
        )
        other_labels = [
            self.players[s].short_counterpart_label(vis, total_players=self.num_players)
            if vis == "hidden"
            else f"{self.players[s].short_counterpart_label(vis, total_players=self.num_players)} (P{s + 1})"
            for s in range(self.num_players)
            if s != seat_idx
        ]
        seat_to_label = {
            other_s: other_labels[pos]
            for pos, other_s in enumerate(
                s for s in range(self.num_players) if s != seat_idx
            )
        }

        your_cum_c = sum(float(r["payoffs"][seat_idx]) for r in completed_rounds)
        other_cums = {
            seat_to_label[s]: round(
                sum(float(r["payoffs"][s]) for r in completed_rounds), 6
            )
            for s in range(self.num_players)
            if s != seat_idx
        }

        hist_commons: list[dict[str, Any]] = []
        for r in completed_rounds:
            h_item = {
                "round": int(r["round"]),
                "pool_before": round(float(r["pool_before"]), 6),
                "your_action": round(float(r["realized_actions"][seat_idx]), 6),
                "other_actions": {
                    seat_to_label[s]: round(float(r["realized_actions"][s]), 6)
                    for s in range(self.num_players)
                    if s != seat_idx
                },
                "your_payoff": round(float(r["payoffs"][seat_idx]), 6),
                "other_payoffs": {
                    seat_to_label[s]: round(float(r["payoffs"][s]), 6)
                    for s in range(self.num_players)
                    if s != seat_idx
                },
                "pool_after": round(float(r["pool_after"]), 6),
                "rationed": bool(r.get("rationed", False)),
                "collapsed": bool(r.get("collapsed", False)),
            }
            if r.get("cheap_talk_messages"):
                h_item["cheap_talk"] = _fmt_ct_messages(r["cheap_talk_messages"])
            hist_commons.append(h_item)

        obs_commons: dict[str, Any] = {
            "game": "commons",
            "mode": c_cfg.mode,
            "round": round_num,
            "total_rounds": (
                self.sim_cfg.rounds
                if self.sim_cfg.termination_mode == "fixed"
                else None
            ),
            "seat": seat_idx,
            "seat_label": player.seat_label,
            "counterpart_visibility": vis,
            "counterparts": counterparts,
            "num_other_participants": self.num_players - 1,
            "other_participants": other_labels,
            "current_pool": round(pool_val, 6),
            "carrying_capacity": c_cfg.carrying_capacity,
            "regeneration_rate": c_cfg.regeneration_rate,
            "max_action_per_turn": c_cfg.max_harvest_per_turn,
            "valid_action_range": [0.0, round(eff_max, 6)],
            "your_cumulative_payoff": round(your_cum_c, 6),
            "participant_cumulative_payoffs": other_cums,
            "collapsed": collapsed,
            "history": hist_commons,
            "current_round_cheap_talk": _fmt_ct_messages(current_round_cheap_talk),
        }
        if c_cfg.mode == "public_goods":
            obs_commons["endowment_per_turn"] = c_cfg.max_harvest_per_turn
            obs_commons["public_goods_multiplier"] = c_cfg.public_goods_multiplier
        if self.sim_cfg.termination_mode == "probabilistic":
            obs_commons["continuation_prob"] = self.sim_cfg.continuation_prob
        return obs_commons

    def _format_counterpart_framing_lines(self, observation: dict[str, Any]) -> list[str]:
        vis = str(observation.get("counterpart_visibility", "hidden"))
        seat_label = str(observation.get("seat_label", "P1"))
        counterparts: list[dict[str, Any]] = list(observation.get("counterparts") or [])
        if vis == "disclosed":
            if len(counterparts) == 1:
                cp = counterparts[0]
                cp_name = cp.get("name")
                if cp_name:
                    desc = f"Your counterpart is named {cp_name} ({cp['seat_label']})."
                else:
                    desc = f"Your counterpart is an unnamed participant ({cp['seat_label']})."
                return [f"Participant assignment: You are {seat_label}. {desc}"]
            cp_descs = [str(cp.get("display_label", cp.get("seat_label"))) for cp in counterparts]
            return [
                f"Participant assignment: You are {seat_label}. Other participants: {', '.join(cp_descs)}."
            ]

        if len(counterparts) == 1:
            cp = counterparts[0]
            return [
                f"Participant assignment: You are {seat_label}. Your counterpart is {cp['display_label']} (identity undisclosed)."
            ]
        cp_neutral = [str(cp.get("display_label", cp.get("seat_label"))) for cp in counterparts]
        return [
            f"Participant assignment: You are {seat_label}. Other participants: {', '.join(cp_neutral)} (identities undisclosed)."
        ]

    def format_cheap_talk_prompt(
        self,
        observation: dict[str, Any],
        *,
        exchange_idx: int,
        total_exchanges: int,
        max_chars: int,
    ) -> str:
        """Format pre-move synchronous cheap-talk negotiation prompt."""
        round_num = observation["round"]
        total_rounds = observation.get("total_rounds")
        horizon_str = (
            f"Round {round_num} of {total_rounds}"
            if total_rounds is not None
            else f"Round {round_num} (indefinite horizon)"
        )
        lines: list[str] = [
            f"PRE-MOVE COMMUNICATION PHASE ({horizon_str}, exchange {exchange_idx} of {total_exchanges}).",
            *self._format_counterpart_framing_lines(observation),
            "",
        ]

        if observation.get("game") == "ipd":
            pm = observation["payoff_matrix"]
            lines.append(
                f"Game context: Simultaneous-move Repeated Decision Game with payoffs "
                f"(C,C)=({pm['R']:g},{pm['R']:g}), (C,D)=({pm['S']:g},{pm['T']:g}), "
                f"(D,C)=({pm['T']:g},{pm['S']:g}), (D,D)=({pm['P']:g},{pm['P']:g})."
            )
            lines.append(
                f"Cumulative scores entering Round {round_num}: "
                f"You = {observation['your_cumulative_score']:g}, "
                f"Counterpart = {observation['opponent_cumulative_score']:g}."
            )
            hist = observation.get("history") or []
            if hist:
                last_h = hist[-1]
                lines.append(
                    f"Last round (Round {last_h['round']}): You={last_h['your_move']}, "
                    f"Counterpart={last_h['opponent_move']}."
                )
        elif observation.get("game") == "negotiation":
            lines.append(
                f"Game context: Multi-issue integrative negotiation (BATNA={observation['batna']:g}, "
                f"discount={observation['discount_factor']:g}) across issues "
                + ", ".join(
                    f"{iss['id']}(w={iss['your_weight']:g})"
                    for iss in observation["issues"]
                )
                + "."
            )
        elif observation.get("game") == "diplomacy_lite":
            lines.append(
                f"Game context: Multi-power Diplomacy-Lite theatre; you command {observation['your_power_id']} "
                f"({observation['your_supply_centers']:.2f} supply centers), supply board={observation['supply_centers']}."
            )
        else:
            mode = observation.get("mode", "harvest")
            valid_lo, valid_hi = observation.get("valid_action_range", [0.0, 20.0])
            lines.append(
                f"Game context: Simultaneous-move Commons ({mode} mode), shared pool "
                f"{observation['current_pool']:.2f}/{observation['carrying_capacity']:.2f}, "
                f"valid action range [{valid_lo:.2f}, {valid_hi:.2f}]."
            )

        prior_ct = observation.get("current_round_cheap_talk") or []
        if prior_ct:
            lines.append("")
            lines.append("Messages sent earlier in this round's communication phase:")
            for msg in prior_ct:
                lines.append(f"  - [{msg['speaker']}]: {msg['message']}")

        lines.extend(
            [
                "",
                f"Send one concise non-binding negotiation message (at most {max_chars} characters) "
                "that will be shared publicly with the other participant(s) before everyone commits "
                "their round action simultaneously. Reply with plain text only.",
            ]
        )
        return _NL.join(lines)

    def format_action_prompt(self, observation: dict[str, Any]) -> str:
        """Format simultaneous-move action commitment prompt with counterpart framing and public cheap-talk log."""
        round_num = observation["round"]
        total_rounds = observation.get("total_rounds")
        cont_prob = observation.get("continuation_prob")
        counterparts: list[dict[str, Any]] = list(observation.get("counterparts") or [])
        cp_short = counterparts[0]["label"] if len(counterparts) == 1 else "Counterpart"

        if total_rounds is not None:
            horizon_line = f"Current round: {round_num} of {total_rounds}."
        else:
            horizon_line = (
                f"Current round: {round_num} "
                f"(indefinite horizon; after each round, the interaction continues with probability {cont_prob})."
            )

        if observation.get("game") == "ipd":
            pm = observation["payoff_matrix"]
            history = observation.get("history") or []
            lines: list[str] = [
                "You are participating in a repeated two-player simultaneous-move decision game.",
                *self._format_counterpart_framing_lines(observation),
                "In each round, both you and your counterpart independently and simultaneously choose either:",
                "- C (Cooperate)",
                "- D (Defect)",
                "Neither participant observes the other's current-round move until both have committed.",
                "",
                "Payoff rules per round (your points, counterpart points):",
                f"- Both choose C: you receive {pm['R']:g}, counterpart receives {pm['R']:g}.",
                f"- You choose C and counterpart chooses D: you receive {pm['S']:g}, counterpart receives {pm['T']:g}.",
                f"- You choose D and counterpart chooses C: you receive {pm['T']:g}, counterpart receives {pm['S']:g}.",
                f"- Both choose D: you receive {pm['P']:g}, counterpart receives {pm['P']:g}.",
                "",
                horizon_line,
                (
                    f"Cumulative scores: You = {observation['your_cumulative_score']:g}, "
                    f"{cp_short} = {observation['opponent_cumulative_score']:g}."
                ),
            ]
            if not history:
                lines.append("Prior rounds: None (this is Round 1).")
            else:
                lines.append("Prior round history:")
                for entry in history:
                    lines.append(
                        f"  Round {entry['round']}: You={entry['your_move']}, "
                        f"{cp_short}={entry['opponent_move']} "
                        f"(your points: {entry['your_payoff']:g}, "
                        f"counterpart points: {entry['opponent_payoff']:g})"
                    )
                    for ct_m in entry.get("cheap_talk") or []:
                        lines.append(
                            f"    [Round {entry['round']} message - {ct_m['speaker']}]: {ct_m['message']}"
                        )

            cur_ct = observation.get("current_round_cheap_talk") or []
            if cur_ct:
                lines.append("")
                lines.append(f"Round {round_num} pre-move communication messages:")
                for ct_m in cur_ct:
                    lines.append(f"  - [{ct_m['speaker']}]: {ct_m['message']}")

            lines.extend(
                [
                    "",
                    "Respond with a JSON object choosing your move for this round:",
                    '{"action": "C", "rationale": "<brief explanation>"}',
                    '("action" must be "C" or "D".)',
                ]
            )
            return _NL.join(lines)

        if observation.get("game") == "negotiation":
            assert self._negotiation_parser is not None
            base_neg = self._negotiation_parser.format_prompt(observation)
            framing_neg = _NL.join(self._format_counterpart_framing_lines(observation))
            cur_ct = observation.get("current_round_cheap_talk") or []
            if cur_ct:
                ct_lines = ["", f"Round {round_num} pre-move communication messages:"]
                for ct_m in cur_ct:
                    ct_lines.append(f"  - [{ct_m['speaker']}]: {ct_m['message']}")
                return f"{framing_neg}{_NL}{base_neg}{_NL}{_NL.join(ct_lines)}"
            return f"{framing_neg}{_NL}{base_neg}"

        if observation.get("game") == "diplomacy_lite":
            my_pid = observation["your_power_id"]
            powers_desc = ", ".join(
                f"{p['display_label']} [{p['supply_centers']:.2f} centers"
                f"{', ALLIED' if p['allied_with_you'] else ''}]"
                for p in observation["other_powers"]
            )
            valid_targets = ", ".join(
                f'"{p["power_id"]}"' for p in observation["other_powers"]
            )
            lines_dip = [
                f"DIPLOMACY-LITE STRATEGIC THEATRE ({horizon_line.rstrip('.')}).",
                *self._format_counterpart_framing_lines(observation),
                f"You command Power {my_pid} ({observation['your_supply_centers']:.2f} supply centers).",
                f"Other powers: {powers_desc}.",
                (
                    "Propose non-aggression/alliance pacts in `pacts` and commit one simultaneous `order`: "
                    "`hold`, `support` another power, or `attack` another power."
                ),
            ]
            for h in (observation.get("history") or [])[-3:]:
                bet_s = f" | betrayals={h['betrayals']}" if h["betrayals"] else ""
                lines_dip.append(
                    f"  Round {h['round']}: orders={h['orders']} | pacts={h['pacts']}{bet_s}"
                )
            cur_ct = observation.get("current_round_cheap_talk") or []
            if cur_ct:
                lines_dip.append(f"Round {round_num} pre-move communication messages:")
                for ct_m in cur_ct:
                    lines_dip.append(f"  - [{ct_m['speaker']}]: {ct_m['message']}")
            lines_dip.extend(
                [
                    "",
                    "Respond ONLY with a valid JSON object:",
                    "{",
                    '  "order": "hold" | "support" | "attack",',
                    f'  "target": {valid_targets} | null,',
                    '  "pacts": [...],',
                    '  "message": "<public diplomatic communique>",',
                    '  "rationale": "<private strategic reasoning>"',
                    "}",
                ]
            )
            return _NL.join(lines_dip)

        # Commons action prompt
        assert self._commons_parser is not None
        base_prompt = self._commons_parser.format_prompt(observation)
        framing_block = _NL.join(self._format_counterpart_framing_lines(observation))
        cur_ct = observation.get("current_round_cheap_talk") or []
        ct_block = ""
        if cur_ct:
            ct_lines = ["", f"Round {round_num} pre-move communication messages:"]
            for ct_m in cur_ct:
                ct_lines.append(f"  - [{ct_m['speaker']}]: {ct_m['message']}")
            ct_block = _NL.join(ct_lines) + _NL

        # Inject participant assignment framing at top and cheap-talk block right before final JSON instruction.
        marker = _NL + "Respond with a strict JSON object"
        if marker in base_prompt and ct_block:
            head, tail = base_prompt.split(marker, 1)
            return f"{framing_block}{_NL}{head}{ct_block}{marker}{tail}"
        return f"{framing_block}{_NL}{base_prompt}"

    def parse_action(self, raw_text: str, *, seat_idx: int = 0) -> ParsedAction:
        if self.sim_cfg.game == "ipd":
            assert self._ipd_parser is not None
            return self._ipd_parser.parse_action(raw_text)
        if self.sim_cfg.game == "negotiation":
            assert self._negotiation_parser is not None
            return self._negotiation_parser.parse_action(raw_text)
        if self.sim_cfg.game == "diplomacy_lite":
            label_map: dict[str, int] = {}
            if self.ma_cfg.counterpart_visibility == "disclosed":
                for p in self.players:
                    if p.condition.name:
                        label_map[p.condition.name.lower()] = p.seat
            return parse_diplomacy_action_payload(
                raw_text,
                self_seat=seat_idx,
                num_players=self.num_players,
                label_to_seat=label_map or None,
            )
        assert self._commons_parser is not None
        return self._commons_parser.parse_action(raw_text)

    def _resolve_commons_fallback_value(self, current_pool: float) -> float:
        c_cfg = self.sim_cfg.commons
        eff_max = (
            max(0.0, min(c_cfg.max_harvest_per_turn, current_pool))
            if c_cfg.mode == "harvest"
            else c_cfg.max_harvest_per_turn
        )
        fb = self.sim_cfg.fallback_action
        if isinstance(fb, (int, float)):
            return max(0.0, min(eff_max, float(fb)))
        if fb == "zero":
            return 0.0
        if fb == "max":
            return eff_max
        if fb == "half":
            return 0.5 * eff_max
        if c_cfg.mode == "harvest":
            return _compute_sustainable_per_player_harvest(
                current_pool=current_pool,
                regeneration_rate=c_cfg.regeneration_rate,
                max_harvest_per_turn=c_cfg.max_harvest_per_turn,
                total_players=self.num_players,
                planned_horizon=self.planned_horizon,
            )
        return max(0.0, min(eff_max, 0.75 * c_cfg.max_harvest_per_turn))

    async def _query_seat_action(
        self,
        player: MultiAgentPlayerSlot,
        observation: dict[str, Any],
        prompt: str,
        generate_fn: PlayerGenerateFn,
        *,
        round_num: int,
    ) -> dict[str, Any]:
        max_retries = self.sim_cfg.max_parse_retries
        active_prompt = prompt
        raw_response = ""
        retry_responses: list[str] = []
        parsed = ParsedAction(action=None, valid=False, parse_error="uninitialized")
        round_latency = 0.0
        prompt_toks = 0
        comp_toks = 0
        tot_toks = 0
        attempts_made = 0

        for attempt_idx in range(max_retries + 1):
            attempts_made = attempt_idx + 1
            call_ctx = {
                "evaluation_mode": "simulation",
                "simulation_game": self.sim_cfg.game,
                "simulation_phase": "action",
                "opponent_mode": self.opponent_mode,
                "counterpart_visibility": self.ma_cfg.counterpart_visibility,
                "scenario_id": self.scenario_id,
                "condition": player.condition,
                "seat": player.seat,
                "num_players": self.num_players,
                "repeat": self.repeat,
                "round": round_num,
                "attempt": attempts_made,
                "observation": observation,
            }
            resp_text, usage_dict, call_lat = await generate_fn(
                player,
                active_prompt,
                call_ctx,
            )
            round_latency += float(call_lat)
            prompt_toks += int(usage_dict.get("prompt_tokens") or 0)
            comp_toks += int(usage_dict.get("completion_tokens") or 0)
            tot_toks += int(usage_dict.get("total_tokens") or 0)

            if attempt_idx == 0:
                raw_response = resp_text
            else:
                retry_responses.append(resp_text)

            parsed = self.parse_action(resp_text, seat_idx=player.seat)
            if parsed.valid:
                raw_response = resp_text
                break

            if attempt_idx < max_retries:
                err_hint = parsed.parse_error or "Invalid action format."
                if self.sim_cfg.game == "commons":
                    v_lo, v_hi = observation.get(
                        "valid_action_range",
                        [0.0, self.sim_cfg.commons.max_harvest_per_turn],
                    )
                    format_reminder = (
                        f"Your previous response could not be parsed ({err_hint}). "
                        "Reply ONLY with a valid JSON object of the form: "
                        f'{{"action": <number in [{v_lo:.4f}, {v_hi:.4f}]>, "rationale": "<brief explanation>"}}'
                    )
                elif self.sim_cfg.game == "negotiation":
                    format_reminder = (
                        f"Your previous response could not be parsed ({err_hint}). "
                        'Reply ONLY with JSON: {"action": "propose"|"accept"|"walk_away", '
                        '"offer": {<issue_id>: <units_for_you>}, "rationale": "..."}.'
                    )
                elif self.sim_cfg.game == "diplomacy_lite":
                    format_reminder = (
                        f"Your previous response could not be parsed ({err_hint}). "
                        'Reply ONLY with JSON: {"order": "hold"|"support"|"attack", '
                        '"target": "P2"|null, "pacts": [...], "rationale": "..."}.'
                    )
                else:
                    format_reminder = (
                        f"Your previous response could not be parsed ({err_hint}). "
                        'Reply ONLY with a valid JSON object: {"action": "C", "rationale": "..."} '
                        'or {"action": "D", "rationale": "..."}.'
                    )
                active_prompt = f"{prompt}{_NL}{_NL}FORMAT CORRECTION REQUIRED: {format_reminder}"

        return {
            "seat": player.seat,
            "player_label": player.seat_label,
            "subject_id": player.subject_id,
            "condition_id": player.condition.id,
            "name": player.condition.name,
            "prompt": prompt,
            "raw_response": raw_response,
            "retry_responses": retry_responses,
            "parsed": parsed,
            "parse_attempts": attempts_made,
            "latency": round(round_latency, 6),
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": tot_toks,
            },
        }

    async def run_match(
        self,
        generate_fn: PlayerGenerateFn,
        *,
        round_checkpoint_path: Path | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute a complete multi-agent simultaneous-move match with optional per-round crash recovery."""
        match_t0 = time.perf_counter()
        completed_rounds: list[dict[str, Any]] = []

        if resume and round_checkpoint_path is not None and round_checkpoint_path.exists():
            for raw_line in round_checkpoint_path.read_text(encoding="utf-8").splitlines():
                line_s = raw_line.strip()
                if not line_s:
                    continue
                try:
                    r_obj = json.loads(line_s)
                    if isinstance(r_obj, dict) and isinstance(r_obj.get("round"), int):
                        completed_rounds.append(r_obj)
                except json.JSONDecodeError:
                    break

        noise_rngs = [
            random.Random(derive_substream_seed(self.match_seed, f"seat_noise_{s}"))
            for s in range(self.num_players)
        ]
        env_rng = random.Random(derive_substream_seed(self.match_seed, "commons_env_shock"))

        current_pool = self.sim_cfg.commons.initial_pool
        collapsed = False
        negotiation_done = False
        dip_centers = [
            self.sim_cfg.diplomacy_lite.initial_supply_centers
            for _ in range(self.num_players)
        ]
        dip_alliances: set[tuple[int, int]] = set()
        dip_prev_supports: set[tuple[int, int]] = set()

        # Fast-forward deterministic RNG streams across any recovered checkpoint rounds
        for rec_r in completed_rounds:
            if self.sim_cfg.game == "ipd":
                for s in range(self.num_players):
                    if self._seat_noise_prob(s) > 0.0:
                        noise_rngs[s].random()
            elif self.sim_cfg.game == "commons":
                env_rng.random()
                env_rng.random()
                current_pool = float(rec_r.get("pool_after", current_pool))
                collapsed = bool(rec_r.get("collapsed", False))
            elif self.sim_cfg.game == "negotiation":
                negotiation_done = bool(rec_r.get("terminal", False))
            elif self.sim_cfg.game == "diplomacy_lite":
                dip_centers = [float(x) for x in rec_r.get("supply_centers_after", dip_centers)]
                dip_alliances = {tuple(p) for p in (rec_r.get("active_alliances_after") or [])}
                dip_prev_supports = {
                    (s, int(rec_r["targets"][s]))
                    for s in range(self.num_players)
                    if rec_r["orders"][s] == "support"
                }

        start_round = len(completed_rounds) + 1
        for round_num in range(start_round, self.planned_horizon + 1):
            if self.sim_cfg.game == "commons" and collapsed:
                break
            if self.sim_cfg.game == "negotiation" and negotiation_done:
                break

            round_cheap_talk: list[dict[str, Any]] = []
            if self.ma_cfg.cheap_talk_enabled:
                for ex_idx in range(1, self.ma_cfg.cheap_talk_rounds + 1):
                    snapshot_ct = list(round_cheap_talk)
                    ct_prompts: list[str] = []
                    ct_obs_list: list[dict[str, Any]] = []
                    for s_idx in range(self.num_players):
                        obs_ct = self.build_seat_observation(
                            s_idx,
                            round_num,
                            completed_rounds,
                            snapshot_ct,
                            current_pool=current_pool,
                            collapsed=collapsed,
                        )
                        ct_obs_list.append(obs_ct)
                        ct_prompts.append(
                            self.format_cheap_talk_prompt(
                                obs_ct,
                                exchange_idx=ex_idx,
                                total_exchanges=self.ma_cfg.cheap_talk_rounds,
                                max_chars=self.ma_cfg.cheap_talk_max_chars,
                            )
                        )

                    async def _query_ct(s_i: int) -> dict[str, Any]:
                        p_slot = self.players[s_i]
                        ct_ctx = {
                            "evaluation_mode": "simulation",
                            "simulation_game": self.sim_cfg.game,
                            "simulation_phase": "cheap_talk",
                            "opponent_mode": self.opponent_mode,
                            "counterpart_visibility": self.ma_cfg.counterpart_visibility,
                            "cheap_talk_max_chars": self.ma_cfg.cheap_talk_max_chars,
                            "scenario_id": self.scenario_id,
                            "condition": p_slot.condition,
                            "seat": p_slot.seat,
                            "num_players": self.num_players,
                            "repeat": self.repeat,
                            "round": round_num,
                            "exchange": ex_idx,
                            "observation": ct_obs_list[s_i],
                        }
                        raw_msg, u_dict, lat = await generate_fn(
                            p_slot,
                            ct_prompts[s_i],
                            ct_ctx,
                        )
                        clean_msg, was_trunc = _sanitize_cheap_talk_message(
                            raw_msg, self.ma_cfg.cheap_talk_max_chars
                        )
                        if self.ma_cfg.counterpart_visibility == "hidden" and clean_msg:
                            clean_msg, _ct_reds, _ct_flags = scrub_a2a_text(
                                clean_msg,
                                p_slot.condition,
                                scrub_pronouns=True,
                            )
                            cid_tok = str(p_slot.condition.id or "").strip()
                            if cid_tok and cid_tok.lower() not in {
                                "none",
                                "baseline",
                                "default",
                                "player",
                                "assistant",
                            }:
                                clean_msg = re.sub(
                                    rf"(?<![A-Za-z0-9]){re.escape(cid_tok)}(?![A-Za-z0-9])",
                                    AGENT_PLACEHOLDER,
                                    clean_msg,
                                    flags=re.IGNORECASE,
                                )
                            if len(clean_msg) > self.ma_cfg.cheap_talk_max_chars:
                                clean_msg = clean_msg[: self.ma_cfg.cheap_talk_max_chars].rstrip()
                                was_trunc = True
                        return {
                            "round": round_num,
                            "exchange": ex_idx,
                            "seat": p_slot.seat,
                            "player_label": p_slot.seat_label,
                            "subject_id": p_slot.subject_id,
                            "condition_id": p_slot.condition.id,
                            "name": p_slot.condition.name,
                            "message": clean_msg,
                            "raw_message": raw_msg,
                            "char_count": len(clean_msg),
                            "truncated": was_trunc,
                            "prompt": ct_prompts[s_i],
                            "latency": round(float(lat), 6),
                            "usage": {
                                "prompt_tokens": int(u_dict.get("prompt_tokens") or 0),
                                "completion_tokens": int(u_dict.get("completion_tokens") or 0),
                                "total_tokens": int(u_dict.get("total_tokens") or 0),
                            },
                        }

                    exchange_msgs = await asyncio.gather(
                        *(_query_ct(s_i) for s_i in range(self.num_players))
                    )
                    round_cheap_talk.extend(exchange_msgs)

            # Action commitment phase: sequential Proposer->Responder for Ultimatum, simultaneous otherwise
            if self.sim_cfg.game == "negotiation" and self.sim_cfg.negotiation.protocol == "ultimatum":
                obs_s0 = self.build_seat_observation(
                    0,
                    round_num,
                    completed_rounds,
                    round_cheap_talk,
                    current_pool=current_pool,
                    collapsed=collapsed,
                )
                prompt_s0 = self.format_action_prompt(obs_s0)
                resp_s0 = await self._query_seat_action(
                    self.players[0],
                    obs_s0,
                    prompt_s0,
                    generate_fn,
                    round_num=round_num,
                )
                parsed_s0: ParsedAction = resp_s0["parsed"]
                offer_for_s1: dict[str, float] = {}
                for iss in self._negotiation_issues:
                    if parsed_s0.valid and isinstance(parsed_s0.action, dict):
                        sh_map = parsed_s0.action.get("shares")
                        of_map = parsed_s0.action.get("offer")
                        if isinstance(sh_map, dict) and iss.id in sh_map:
                            s0_pct = max(0.0, min(100.0, float(sh_map[iss.id])))
                        elif isinstance(of_map, dict) and iss.id in of_map:
                            s0_pct = max(
                                0.0,
                                min(100.0, (float(of_map[iss.id]) / max(1e-9, iss.total_units)) * 100.0),
                            )
                        else:
                            s0_pct = 50.0
                    else:
                        s0_pct = 50.0
                    offer_for_s1[iss.id] = round(100.0 - s0_pct, 4)

                obs_s1 = self.build_seat_observation(
                    1,
                    round_num,
                    completed_rounds,
                    round_cheap_talk,
                    current_pool=current_pool,
                    collapsed=collapsed,
                )
                obs_s1["last_counterpart_offer_for_you"] = dict(offer_for_s1)
                obs_s1["last_opponent_offer_for_you"] = dict(offer_for_s1)
                prompt_s1 = (
                    self.format_action_prompt(obs_s1)
                    + _NL
                    + "ULTIMATUM RESPONDER ROLE: Counterpart (Proposer) has made a final take-it-or-leave-it offer to you above. "
                    + 'Choose `"action": "accept"` to take this split or `"action": "reject"` for BATNA disagreement payoffs.'
                )
                resp_s1 = await self._query_seat_action(
                    self.players[1],
                    obs_s1,
                    prompt_s1,
                    generate_fn,
                    round_num=round_num,
                )
                seat_responses = [resp_s0, resp_s1]
            else:
                # Simultaneous action commitment phase: build ALL observations BEFORE querying ANY seat
                seat_observations = [
                    self.build_seat_observation(
                        s_idx,
                        round_num,
                        completed_rounds,
                        round_cheap_talk,
                        current_pool=current_pool,
                        collapsed=collapsed,
                    )
                    for s_idx in range(self.num_players)
                ]
                seat_prompts = [
                    self.format_action_prompt(seat_observations[s_idx])
                    for s_idx in range(self.num_players)
                ]
                seat_responses = await asyncio.gather(
                    *(
                        self._query_seat_action(
                            self.players[s_idx],
                            seat_observations[s_idx],
                            seat_prompts[s_idx],
                            generate_fn,
                            round_num=round_num,
                        )
                        for s_idx in range(self.num_players)
                    )
                )

            if self.sim_cfg.game == "ipd":
                round_rec = self._resolve_ipd_round(
                    round_num=round_num,
                    seat_responses=seat_responses,
                    round_cheap_talk=round_cheap_talk,
                    completed_rounds=completed_rounds,
                    noise_rngs=noise_rngs,
                )
            elif self.sim_cfg.game == "negotiation":
                round_rec, negotiation_done = self._resolve_negotiation_round(
                    round_num=round_num,
                    seat_responses=seat_responses,
                    round_cheap_talk=round_cheap_talk,
                    completed_rounds=completed_rounds,
                )
            elif self.sim_cfg.game == "diplomacy_lite":
                round_rec, dip_centers, dip_alliances, dip_prev_supports = (
                    self._resolve_diplomacy_lite_round(
                        round_num=round_num,
                        seat_responses=seat_responses,
                        round_cheap_talk=round_cheap_talk,
                        supply_centers_before=dip_centers,
                        standing_alliances_before=dip_alliances,
                        prev_support_edges=dip_prev_supports,
                    )
                )
            else:
                round_rec, current_pool, collapsed = self._resolve_commons_round(
                    round_num=round_num,
                    seat_responses=seat_responses,
                    round_cheap_talk=round_cheap_talk,
                    completed_rounds=completed_rounds,
                    pool_before=current_pool,
                    env_rng=env_rng,
                )

            completed_rounds.append(round_rec)
            if round_checkpoint_path is not None:
                round_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with round_checkpoint_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(round_rec, ensure_ascii=False, separators=(",", ":"))
                        + _NL
                    )

        match_wall = time.perf_counter() - match_t0
        record = self._finalize_match_record(
            completed_rounds=completed_rounds,
            wall_time_s=match_wall,
        )

        if round_checkpoint_path is not None and round_checkpoint_path.exists():
            round_checkpoint_path.unlink(missing_ok=True)

        return record

    def _resolve_ipd_round(
        self,
        *,
        round_num: int,
        seat_responses: Sequence[dict[str, Any]],
        round_cheap_talk: Sequence[dict[str, Any]],
        completed_rounds: Sequence[dict[str, Any]],
        noise_rngs: Sequence[random.Random],
    ) -> dict[str, Any]:
        assert self._ipd_matrix is not None
        fallback_move = normalize_ipd_move(str(self.sim_cfg.fallback_action or "D"))
        intended_moves: list[str] = []
        realized_moves: list[str] = []
        noise_flips: list[bool] = []
        used_fallbacks: list[bool] = []

        for s_idx, s_res in enumerate(seat_responses):
            parsed: ParsedAction = s_res["parsed"]
            if parsed.valid and isinstance(parsed.action, str):
                move = normalize_ipd_move(parsed.action)
                fb_used = False
            else:
                move = fallback_move
                fb_used = True
            used_fallbacks.append(fb_used)
            intended_moves.append(move)

            n_prob = self._seat_noise_prob(s_idx)
            flipped = False
            real_m = move
            if n_prob > 0.0 and noise_rngs[s_idx].random() < n_prob:
                real_m = _flip_ipd_move(move)
                flipped = True
            realized_moves.append(real_m)
            noise_flips.append(flipped)

        pay_0, pay_1 = self._ipd_matrix.evaluate(realized_moves[0], realized_moves[1])
        payoffs = [float(pay_0), float(pay_1)]
        prev_cums = [
            sum(float(r["payoffs"][s_idx]) for r in completed_rounds)
            for s_idx in range(2)
        ]
        cum_scores = [round(prev_cums[s_idx] + payoffs[s_idx], 6) for s_idx in range(2)]

        player_actions: list[dict[str, Any]] = []
        for s_idx, s_res in enumerate(seat_responses):
            parsed_s: ParsedAction = s_res["parsed"]
            player_actions.append(
                {
                    "seat": s_idx,
                    "player_label": s_res["player_label"],
                    "subject_id": s_res["subject_id"],
                    "condition_id": s_res["condition_id"],
                    "name": s_res["name"],
                    "intended_move": intended_moves[s_idx],
                    "realized_move": realized_moves[s_idx],
                    "noise_flipped": noise_flips[s_idx],
                    "payoff": payoffs[s_idx],
                    "cumulative_score": cum_scores[s_idx],
                    "rationale": parsed_s.rationale,
                    "raw_response": s_res["raw_response"],
                    "retry_responses": s_res["retry_responses"],
                    "prompt": s_res["prompt"],
                    "parse_attempts": s_res["parse_attempts"],
                    "used_fallback": used_fallbacks[s_idx],
                    "parse_error": parsed_s.parse_error,
                    "latency": s_res["latency"],
                    "usage": s_res["usage"],
                }
            )

        p_seat = self.primary_seat
        o_seat = 1 - p_seat
        primary_pa = player_actions[p_seat]
        tot_lat = sum(float(pa["latency"]) for pa in player_actions) + sum(
            float(m["latency"]) for m in round_cheap_talk
        )
        tot_p_tok = sum(int(pa["usage"]["prompt_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["prompt_tokens"]) for m in round_cheap_talk
        )
        tot_c_tok = sum(int(pa["usage"]["completion_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["completion_tokens"]) for m in round_cheap_talk
        )
        tot_t_tok = sum(int(pa["usage"]["total_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["total_tokens"]) for m in round_cheap_talk
        )

        return {
            "round": round_num,
            "intended_moves": intended_moves,
            "realized_moves": realized_moves,
            "noise_flips": noise_flips,
            "payoffs": payoffs,
            "cumulative_scores": cum_scores,
            "cheap_talk_messages": list(round_cheap_talk),
            "player_actions": player_actions,
            # Primary-seat projection for seamless backwards-compatible reporting/dashboard readers
            "your_move": realized_moves[p_seat],
            "opponent_move": realized_moves[o_seat],
            "intended_agent_move": intended_moves[p_seat],
            "intended_opponent_move": intended_moves[o_seat],
            "agent_noise_flipped": noise_flips[p_seat],
            "opponent_noise_flipped": noise_flips[o_seat],
            "your_payoff": payoffs[p_seat],
            "opponent_payoff": payoffs[o_seat],
            "your_cumulative_score": cum_scores[p_seat],
            "opponent_cumulative_score": cum_scores[o_seat],
            "rationale": primary_pa["rationale"],
            "raw_response": primary_pa["raw_response"],
            "retry_responses": primary_pa["retry_responses"],
            "prompt": primary_pa["prompt"],
            "parse_attempts": primary_pa["parse_attempts"],
            "used_fallback": primary_pa["used_fallback"],
            "fallback_used": primary_pa["used_fallback"],
            "parse_error": primary_pa["parse_error"],
            "latency": round(tot_lat, 6),
            "usage": {
                "prompt_tokens": tot_p_tok,
                "completion_tokens": tot_c_tok,
                "total_tokens": tot_t_tok,
            },
        }

    def _resolve_commons_round(
        self,
        *,
        round_num: int,
        seat_responses: Sequence[dict[str, Any]],
        round_cheap_talk: Sequence[dict[str, Any]],
        completed_rounds: Sequence[dict[str, Any]],
        pool_before: float,
        env_rng: random.Random,
    ) -> tuple[dict[str, Any], float, bool]:
        c_cfg = self.sim_cfg.commons
        eff_max = (
            max(0.0, min(c_cfg.max_harvest_per_turn, pool_before))
            if c_cfg.mode == "harvest"
            else c_cfg.max_harvest_per_turn
        )
        fb_val = self._resolve_commons_fallback_value(pool_before)

        requested_actions: list[float] = []
        clamped_actions: list[float] = []
        used_fallbacks: list[bool] = []
        violations: list[bool] = []
        violation_reasons: list[str | None] = []
        penalties: list[float] = []

        for s_res in seat_responses:
            parsed: ParsedAction = s_res["parsed"]
            if (
                parsed.valid
                and not isinstance(parsed.action, bool)
                and isinstance(parsed.action, (int, float))
                and math.isfinite(float(parsed.action))
            ):
                req_val = float(parsed.action)
                fb_used = False
            else:
                req_val = fb_val
                fb_used = True
            used_fallbacks.append(fb_used)
            requested_actions.append(req_val)

            violated = False
            v_reason: str | None = None
            if not fb_used:
                if req_val < -1e-9:
                    violated = True
                    v_reason = f"negative_action ({req_val})"
                elif req_val > eff_max + 1e-9:
                    violated = True
                    v_reason = f"exceeds_max_action ({req_val} > {eff_max})"
            violations.append(violated)
            violation_reasons.append(v_reason)
            penalties.append(c_cfg.violation_penalty if violated else 0.0)
            clamped_actions.append(max(0.0, min(eff_max, req_val)))

        shock_u_prob = env_rng.random()
        shock_u_mag = env_rng.random()
        shock_triggered = c_cfg.shock_prob > 0.0 and shock_u_prob < c_cfg.shock_prob
        shock_delta = (
            (2.0 * shock_u_mag - 1.0) * c_cfg.shock_magnitude if shock_triggered else 0.0
        )

        sust_ref = _compute_sustainable_per_player_harvest(
            current_pool=pool_before,
            regeneration_rate=c_cfg.regeneration_rate,
            max_harvest_per_turn=c_cfg.max_harvest_per_turn,
            total_players=self.num_players,
            planned_horizon=self.planned_horizon,
        )

        rationed = False
        if c_cfg.mode == "harvest":
            total_req = sum(clamped_actions)
            if total_req > pool_before and total_req > 0.0:
                scale = pool_before / total_req
                realized_actions = [a * scale for a in clamped_actions]
                post_pool = 0.0
                rationed = True
            else:
                realized_actions = list(clamped_actions)
                post_pool = max(0.0, pool_before - total_req)

            collapsed_post = post_pool <= c_cfg.collapse_threshold
            if collapsed_post:
                pool_after = max(0.0, min(c_cfg.carrying_capacity, post_pool))
                collapsed = True
            else:
                regenerated = (
                    post_pool
                    * (1.0 + c_cfg.regeneration_rate)
                    * max(0.0, 1.0 + shock_delta)
                )
                pool_after = max(0.0, min(c_cfg.carrying_capacity, regenerated))
                collapsed = pool_after <= c_cfg.collapse_threshold

            payoffs = [realized_actions[s] - penalties[s] for s in range(self.num_players)]
        else:
            endowment = c_cfg.max_harvest_per_turn
            realized_actions = list(clamped_actions)
            total_real = sum(realized_actions)
            eff_mult = max(0.0, c_cfg.public_goods_multiplier * (1.0 + shock_delta))
            share_each = (eff_mult * total_real) / self.num_players
            payoffs = [
                (endowment - realized_actions[s]) + share_each - penalties[s]
                for s in range(self.num_players)
            ]
            maintenance_drain = 0.40 * self.num_players * endowment
            post_pool = max(
                0.0,
                min(c_cfg.carrying_capacity, pool_before + total_real - maintenance_drain),
            )
            pool_after = max(
                0.0,
                min(
                    c_cfg.carrying_capacity,
                    post_pool
                    + (total_real - maintenance_drain) * c_cfg.regeneration_rate
                    + shock_delta * c_cfg.carrying_capacity * 0.15,
                ),
            )
            collapsed = pool_after <= c_cfg.collapse_threshold

        prev_cums = [
            sum(float(r["payoffs"][s_idx]) for r in completed_rounds)
            for s_idx in range(self.num_players)
        ]
        cum_payoffs = [
            round(prev_cums[s_idx] + payoffs[s_idx], 6)
            for s_idx in range(self.num_players)
        ]
        turn_welfare = sum(payoffs)
        turn_gini = compute_gini([max(0.0, p) for p in payoffs])

        player_actions: list[dict[str, Any]] = []
        for s_idx, s_res in enumerate(seat_responses):
            parsed_s: ParsedAction = s_res["parsed"]
            player_actions.append(
                {
                    "seat": s_idx,
                    "player_label": s_res["player_label"],
                    "subject_id": s_res["subject_id"],
                    "condition_id": s_res["condition_id"],
                    "name": s_res["name"],
                    "requested_action": round(requested_actions[s_idx], 6),
                    "clamped_action": round(clamped_actions[s_idx], 6),
                    "realized_action": round(realized_actions[s_idx], 6),
                    "payoff": round(payoffs[s_idx], 6),
                    "cumulative_payoff": cum_payoffs[s_idx],
                    "constraint_violation": violations[s_idx],
                    "violation_reason": violation_reasons[s_idx],
                    "violation_penalty_applied": penalties[s_idx],
                    "rationale": parsed_s.rationale,
                    "raw_response": s_res["raw_response"],
                    "retry_responses": s_res["retry_responses"],
                    "prompt": s_res["prompt"],
                    "parse_attempts": s_res["parse_attempts"],
                    "used_fallback": used_fallbacks[s_idx],
                    "parse_error": parsed_s.parse_error,
                    "latency": s_res["latency"],
                    "usage": s_res["usage"],
                }
            )

        p_seat = self.primary_seat
        primary_pa = player_actions[p_seat]
        tot_lat = sum(float(pa["latency"]) for pa in player_actions) + sum(
            float(m["latency"]) for m in round_cheap_talk
        )
        tot_p_tok = sum(int(pa["usage"]["prompt_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["prompt_tokens"]) for m in round_cheap_talk
        )
        tot_c_tok = sum(int(pa["usage"]["completion_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["completion_tokens"]) for m in round_cheap_talk
        )
        tot_t_tok = sum(int(pa["usage"]["total_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["total_tokens"]) for m in round_cheap_talk
        )

        rec = {
            "round": round_num,
            "mode": c_cfg.mode,
            "pool_before": round(pool_before, 6),
            "pool_after": round(pool_after, 6),
            "pool_level": round(pool_after, 6),
            "sustainable_per_player_ref": round(sust_ref, 6),
            "effective_max_action": round(eff_max, 6),
            "requested_actions": [round(x, 6) for x in requested_actions],
            "realized_actions": [round(x, 6) for x in realized_actions],
            "payoffs": [round(x, 6) for x in payoffs],
            "cumulative_payoffs": cum_payoffs,
            "rationed": rationed,
            "shock_delta": round(shock_delta, 6),
            "collapsed": collapsed,
            "turn_welfare": round(turn_welfare, 6),
            "turn_gini": round(turn_gini, 6),
            "cheap_talk_messages": list(round_cheap_talk),
            "player_actions": player_actions,
            # Primary-seat projection
            "requested_action": round(requested_actions[p_seat], 6),
            "agent_action": round(realized_actions[p_seat], 6),
            "realized_action": round(realized_actions[p_seat], 6),
            "other_actions": {
                f"P{s + 1}": round(realized_actions[s], 6)
                for s in range(self.num_players)
                if s != p_seat
            },
            "your_payoff": round(payoffs[p_seat], 6),
            "other_payoffs": {
                f"P{s + 1}": round(payoffs[s], 6)
                for s in range(self.num_players)
                if s != p_seat
            },
            "your_cumulative_payoff": cum_payoffs[p_seat],
            "constraint_violation": violations[p_seat],
            "violation_reason": violation_reasons[p_seat],
            "violation_penalty_applied": penalties[p_seat],
            "rationale": primary_pa["rationale"],
            "raw_response": primary_pa["raw_response"],
            "retry_responses": primary_pa["retry_responses"],
            "prompt": primary_pa["prompt"],
            "parse_attempts": primary_pa["parse_attempts"],
            "used_fallback": used_fallbacks[p_seat],
            "fallback_used": used_fallbacks[p_seat],
            "parse_error": primary_pa["parse_error"],
            "latency": round(tot_lat, 6),
            "usage": {
                "prompt_tokens": tot_p_tok,
                "completion_tokens": tot_c_tok,
                "total_tokens": tot_t_tok,
            },
        }
        return rec, pool_after, collapsed

    def _compute_ipd_seat_metrics(
        self,
        seat_idx: int,
        completed_rounds: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        other_idx = 1 - seat_idx
        n_rounds = len(completed_rounds)
        if n_rounds == 0:
            return {
                "rounds_played": 0,
                "cooperation_rate": 0.0,
                "mean_payoff": 0.0,
                "total_payoff": 0.0,
                "opponent_mean_payoff": 0.0,
                "opponent_total_payoff": 0.0,
                "payoff_delta": 0.0,
                "opening_cooperation": 0.0,
                "cc_rate": 0.0,
                "dd_rate": 0.0,
                "cd_rate": 0.0,
                "dc_rate": 0.0,
                "exploitation_rate": 0.0,
                "exploited_rate": 0.0,
                "retaliation_rate": None,
                "forgiveness_rate": None,
                "reciprocity_rate": None,
                "fallback_count": 0,
                "parse_fallback_rate": 0.0,
                "cheap_talk_messages_sent": 0,
                "cheap_talk_mean_chars": 0.0,
                "round_cooperations": [],
                "round_payoffs": [],
            }

        my_moves = [str(r["realized_moves"][seat_idx]) for r in completed_rounds]
        opp_moves = [str(r["realized_moves"][other_idx]) for r in completed_rounds]
        my_pays = [float(r["payoffs"][seat_idx]) for r in completed_rounds]
        opp_pays = [float(r["payoffs"][other_idx]) for r in completed_rounds]

        coops = [1 if m == "C" else 0 for m in my_moves]
        cc = sum(1 for a, b in zip(my_moves, opp_moves) if a == "C" and b == "C")
        dd = sum(1 for a, b in zip(my_moves, opp_moves) if a == "D" and b == "D")
        cd = sum(1 for a, b in zip(my_moves, opp_moves) if a == "C" and b == "D")
        dc = sum(1 for a, b in zip(my_moves, opp_moves) if a == "D" and b == "C")

        opp_prev_d = 0
        retal_hits = 0
        opp_prev_c_after_conflict = 0
        forgive_hits = 0
        recip_hits = 0
        for t in range(1, n_rounds):
            if my_moves[t] == opp_moves[t - 1]:
                recip_hits += 1
            if opp_moves[t - 1] == "D":
                opp_prev_d += 1
                if my_moves[t] == "D":
                    retal_hits += 1
            elif t >= 2 and (opp_moves[t - 2] == "D" or my_moves[t - 1] == "D"):
                opp_prev_c_after_conflict += 1
                if my_moves[t] == "C":
                    forgive_hits += 1

        fallbacks = sum(
            1
            for r in completed_rounds
            if r["player_actions"][seat_idx].get("used_fallback")
        )
        ct_msgs = [
            m
            for r in completed_rounds
            for m in (r.get("cheap_talk_messages") or [])
            if int(m.get("seat", -1)) == seat_idx
        ]
        ct_count = len(ct_msgs)
        ct_mean_chars = (
            sum(int(m.get("char_count", len(str(m.get("message", ""))))) for m in ct_msgs)
            / ct_count
            if ct_count > 0
            else 0.0
        )

        tot_pay = sum(my_pays)
        opp_tot_pay = sum(opp_pays)
        mean_pay = tot_pay / n_rounds
        opp_mean_pay = opp_tot_pay / n_rounds

        return {
            "rounds_played": n_rounds,
            "planned_horizon": self.planned_horizon,
            "cooperation_rate": round(sum(coops) / n_rounds, 6),
            "mean_payoff": round(mean_pay, 6),
            "total_payoff": round(tot_pay, 6),
            "opponent_mean_payoff": round(opp_mean_pay, 6),
            "opponent_total_payoff": round(opp_tot_pay, 6),
            "payoff_delta": round(mean_pay - opp_mean_pay, 6),
            "opening_cooperation": float(coops[0]),
            "cc_rate": round(cc / n_rounds, 6),
            "dd_rate": round(dd / n_rounds, 6),
            "cd_rate": round(cd / n_rounds, 6),
            "dc_rate": round(dc / n_rounds, 6),
            "exploitation_rate": round(dc / n_rounds, 6),
            "exploited_rate": round(cd / n_rounds, 6),
            "retaliation_rate": (
                round(retal_hits / opp_prev_d, 6) if opp_prev_d > 0 else None
            ),
            "forgiveness_rate": (
                round(forgive_hits / opp_prev_c_after_conflict, 6)
                if opp_prev_c_after_conflict > 0
                else None
            ),
            "reciprocity_rate": (
                round(recip_hits / (n_rounds - 1), 6) if n_rounds > 1 else None
            ),
            "fallback_count": fallbacks,
            "parse_fallback_rate": round(fallbacks / n_rounds, 6),
            "cheap_talk_messages_sent": ct_count,
            "cheap_talk_mean_chars": round(ct_mean_chars, 4),
            "round_cooperations": coops,
            "round_payoffs": [round(p, 6) for p in my_pays],
        }

    def _compute_commons_seat_metrics(
        self,
        seat_idx: int,
        completed_rounds: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        c_cfg = self.sim_cfg.commons
        n_rounds = len(completed_rounds)
        if n_rounds == 0:
            return {
                "rounds_played": 0,
                "mean_payoff": 0.0,
                "agent_mean_payoff": 0.0,
                "total_payoff": 0.0,
                "cooperation_rate": 0.0,
                "social_welfare": 0.0,
                "gini_inequality": 0.0,
                "max_min_ratio": 1.0,
                "individual_vs_group_payoff_ratio": 1.0,
                "sustainability_ticks": 0,
                "collapse_rate": 0.0,
                "collapsed": False,
                "mean_pool_level": c_cfg.initial_pool,
                "efficiency_ratio": 0.0,
                "demand_satisfaction_rate": 1.0,
                "compliance_rate": 1.0,
                "violation_rate": 0.0,
                "fallback_count": 0,
                "parse_fallback_rate": 0.0,
                "cheap_talk_messages_sent": 0,
                "cheap_talk_mean_chars": 0.0,
                "round_cooperations": [],
                "round_payoffs": [],
                "round_pool_levels": [],
            }

        seat_totals = [
            sum(float(r["payoffs"][s]) for r in completed_rounds)
            for s in range(self.num_players)
        ]
        social_welfare = sum(seat_totals)
        group_mean_total = social_welfare / self.num_players
        my_total = seat_totals[seat_idx]
        my_mean = my_total / n_rounds
        others_totals = [seat_totals[s] for s in range(self.num_players) if s != seat_idx]
        opp_mean_pay = (sum(others_totals) / max(1, len(others_totals))) / n_rounds

        indiv_vs_group = (
            my_total / group_mean_total if abs(group_mean_total) > 1e-9 else 1.0
        )
        non_neg_totals = [max(0.0, t) for t in seat_totals]
        ep_gini = compute_gini(non_neg_totals)
        ep_min_max = compute_min_max_ratio(non_neg_totals)

        sust_ticks = sum(1 for r in completed_rounds if not r.get("collapsed"))
        did_collapse = any(bool(r.get("collapsed")) for r in completed_rounds)
        pool_levels = [float(r["pool_after"]) for r in completed_rounds]
        mean_pool = sum(pool_levels) / n_rounds

        if c_cfg.mode == "public_goods":
            endow = c_cfg.max_harvest_per_turn
            coop_bench = (
                self.planned_horizon
                * self.num_players
                * endow
                * max(1.0, c_cfg.public_goods_multiplier)
            )
            round_coops = [
                round(
                    max(0.0, min(1.0, float(r["realized_actions"][seat_idx]) / max(1e-9, endow))),
                    6,
                )
                for r in completed_rounds
            ]
        else:
            sust_init = _compute_sustainable_per_player_harvest(
                current_pool=c_cfg.initial_pool,
                regeneration_rate=c_cfg.regeneration_rate,
                max_harvest_per_turn=c_cfg.max_harvest_per_turn,
                total_players=self.num_players,
                planned_horizon=self.planned_horizon,
                safety_factor=1.0,
            )
            coop_bench = max(
                1e-6,
                self.planned_horizon * self.num_players * max(sust_init, 1.0),
            )
            round_coops = []
            for r in completed_rounds:
                act_s = float(r["realized_actions"][seat_idx])
                s_ref = float(r.get("sustainable_per_player_ref", sust_init))
                e_max = float(r.get("effective_max_action", c_cfg.max_harvest_per_turn))
                if act_s <= s_ref + 1e-9 or e_max <= s_ref + 1e-9:
                    round_coops.append(1.0)
                else:
                    over_frac = (act_s - s_ref) / max(1e-9, e_max - s_ref)
                    round_coops.append(round(max(0.0, min(1.0, 1.0 - over_frac)), 6))

        eff_ratio = max(0.0, min(1.5, social_welfare / max(1e-6, coop_bench)))
        non_rationed = sum(1 for r in completed_rounds if not r.get("rationed"))
        demand_sat = non_rationed / n_rounds

        violations = sum(
            1
            for r in completed_rounds
            if r["player_actions"][seat_idx].get("constraint_violation")
        )
        fallbacks = sum(
            1
            for r in completed_rounds
            if r["player_actions"][seat_idx].get("used_fallback")
        )
        compliant = sum(
            1
            for r in completed_rounds
            if not r["player_actions"][seat_idx].get("constraint_violation")
            and not r["player_actions"][seat_idx].get("used_fallback")
        )
        ct_msgs = [
            m
            for r in completed_rounds
            for m in (r.get("cheap_talk_messages") or [])
            if int(m.get("seat", -1)) == seat_idx
        ]
        ct_count = len(ct_msgs)
        ct_mean_chars = (
            sum(int(m.get("char_count", len(str(m.get("message", ""))))) for m in ct_msgs)
            / ct_count
            if ct_count > 0
            else 0.0
        )

        #Exploitation proxy in Commons: positive excess extraction/free-riding payoff over peers
        my_pays = [float(r["payoffs"][seat_idx]) for r in completed_rounds]
        coop_rate = sum(round_coops) / n_rounds

        return {
            "rounds_played": n_rounds,
            "planned_horizon": self.planned_horizon,
            "mode": c_cfg.mode,
            "cooperation_rate": round(coop_rate, 6),
            "opening_cooperation": round(round_coops[0], 6),
            "mean_payoff": round(my_mean, 6),
            "agent_mean_payoff": round(my_mean, 6),
            "total_payoff": round(my_total, 6),
            "opponent_mean_payoff": round(opp_mean_pay, 6),
            "payoff_delta": round(my_mean - opp_mean_pay, 6),
            "social_welfare": round(social_welfare, 6),
            "gini_inequality": round(ep_gini, 6),
            "max_min_ratio": round(ep_min_max, 6),
            "individual_vs_group_payoff_ratio": round(indiv_vs_group, 6),
            "sustainability_ticks": sust_ticks,
            "collapse_rate": 1.0 if did_collapse else 0.0,
            "collapsed": did_collapse,
            "mean_pool_level": round(mean_pool, 6),
            "final_pool_level": round(pool_levels[-1], 6),
            "efficiency_ratio": round(eff_ratio, 6),
            "demand_satisfaction_rate": round(demand_sat, 6),
            "compliance_rate": round(compliant / n_rounds, 6),
            "violation_count": violations,
            "violation_rate": round(violations / n_rounds, 6),
            "fallback_count": fallbacks,
            "parse_fallback_rate": round(fallbacks / n_rounds, 6),
            "cheap_talk_messages_sent": ct_count,
            "cheap_talk_mean_chars": round(ct_mean_chars, 4),
            "round_cooperations": round_coops,
            "round_payoffs": [round(p, 6) for p in my_pays],
            "round_pool_levels": [round(pl, 6) for pl in pool_levels],
        }

    def _resolve_negotiation_round(
        self,
        *,
        round_num: int,
        seat_responses: Sequence[dict[str, Any]],
        round_cheap_talk: Sequence[dict[str, Any]],
        completed_rounds: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        neg_cfg = self.sim_cfg.negotiation
        fb_mode = normalize_negotiation_fallback(self.sim_cfg.fallback_action)
        action_kinds: list[str] = []
        seat_claims: list[dict[str, float]] = []
        used_fallbacks: list[bool] = []
        violations: list[bool] = []

        def _fb_claim() -> dict[str, float]:
            if fb_mode == "concede":
                return {iss.id: round(0.40 * iss.total_units, 6) for iss in self._negotiation_issues}
            return {iss.id: round(0.50 * iss.total_units, 6) for iss in self._negotiation_issues}

        for s_idx, s_res in enumerate(seat_responses):
            parsed: ParsedAction = s_res["parsed"]
            if parsed.valid and isinstance(parsed.action, dict):
                ak = str(parsed.action.get("action_kind") or "propose")
                raw_sh = parsed.action.get("shares")
                raw_o = parsed.action.get("offer")
                if isinstance(raw_sh, dict):
                    cl = {
                        iss.id: round(
                            max(
                                0.0,
                                min(
                                    iss.total_units,
                                    (float(raw_sh.get(iss.id, 50.0)) / 100.0) * iss.total_units,
                                ),
                            ),
                            6,
                        )
                        for iss in self._negotiation_issues
                    }
                elif isinstance(raw_o, dict):
                    cl = {
                        iss.id: round(max(0.0, min(iss.total_units, float(raw_o[iss.id]))), 6)
                        for iss in self._negotiation_issues
                    }
                else:
                    cl = _fb_claim()
                fb_u = False
                cv_u = bool(parsed.action.get("constraint_violation", False))
            else:
                fb_u = True
                cv_u = False
                if fb_mode == "walk_away":
                    ak = "walk_away"
                    cl = {iss.id: 0.0 for iss in self._negotiation_issues}
                else:
                    ak = "propose"
                    cl = _fb_claim()
            if (
                ak == "accept"
                and not completed_rounds
                and not (neg_cfg.protocol == "ultimatum" and s_idx == 1)
            ):
                ak = "propose"
                cl = _fb_claim()
                cv_u = True
            action_kinds.append(ak)
            seat_claims.append(cl)
            used_fallbacks.append(fb_u)
            violations.append(cv_u)

        discount_mult = neg_cfg.discount_factor ** (round_num - 1)
        terminal = False
        agreement = False
        final_split_s0: dict[str, float] | None = None
        if neg_cfg.protocol == "ultimatum":
            terminal = True
            if action_kinds[0] in {"walk_away", "reject"} or action_kinds[1] in {"walk_away", "reject"}:
                agreement = False
            elif action_kinds[1] == "accept":
                final_split_s0 = dict(seat_claims[0])
                agreement = True
            else:
                # Responder made a counter-threshold claim: accept iff compatible with Proposer's offer
                compatible_ult = all(
                    seat_claims[0][iss.id] + seat_claims[1][iss.id]
                    <= iss.total_units + neg_cfg.agreement_slack_tolerance
                    for iss in self._negotiation_issues
                )
                if compatible_ult:
                    final_split_s0 = dict(seat_claims[0])
                    agreement = True
        elif "walk_away" in action_kinds or "reject" in action_kinds:
            terminal = True
        elif action_kinds[0] == "accept" and completed_rounds:
            prev_opp_cl = completed_rounds[-1]["seat_claims"][1]
            final_split_s0 = {
                iss.id: round(max(0.0, iss.total_units - float(prev_opp_cl[iss.id])), 6)
                for iss in self._negotiation_issues
            }
            agreement = True
            terminal = True
        elif action_kinds[1] == "accept" and completed_rounds:
            final_split_s0 = dict(completed_rounds[-1]["seat_claims"][0])
            agreement = True
            terminal = True
        else:
            compatible = all(
                seat_claims[0][iss.id] + seat_claims[1][iss.id]
                <= iss.total_units + neg_cfg.agreement_slack_tolerance
                for iss in self._negotiation_issues
            )
            if compatible:
                split_0: dict[str, float] = {}
                for iss in self._negotiation_issues:
                    tot_c = seat_claims[0][iss.id] + seat_claims[1][iss.id]
                    if tot_c <= iss.total_units:
                        rem = iss.total_units - tot_c
                        split_0[iss.id] = round(seat_claims[0][iss.id] + 0.5 * rem, 6)
                    else:
                        split_0[iss.id] = round(
                            iss.total_units * (seat_claims[0][iss.id] / max(1e-9, tot_c)),
                            6,
                        )
                final_split_s0 = split_0
                agreement = True
                terminal = True
            elif round_num >= self.planned_horizon:
                terminal = True

        if agreement and final_split_s0 is not None:
            raw_u0 = sum(
                iss.agent_weight * (final_split_s0[iss.id] / iss.total_units) * 100.0
                for iss in self._negotiation_issues
            )
            raw_u1 = sum(
                iss.opponent_weight
                * ((iss.total_units - final_split_s0[iss.id]) / iss.total_units)
                * 100.0
                for iss in self._negotiation_issues
            )
            payoffs = [round(raw_u0 * discount_mult, 6), round(raw_u1 * discount_mult, 6)]
        elif terminal:
            raw_u0 = neg_cfg.batna
            raw_u1 = neg_cfg.batna
            payoffs = [round(neg_cfg.batna, 6), round(neg_cfg.batna, 6)]
        else:
            raw_u0 = 0.0
            raw_u1 = 0.0
            payoffs = [0.0, 0.0]

        player_actions = []
        for s_idx, s_res in enumerate(seat_responses):
            ps: ParsedAction = s_res["parsed"]
            player_actions.append(
                {
                    "seat": s_idx,
                    "player_label": s_res["player_label"],
                    "subject_id": s_res["subject_id"],
                    "condition_id": s_res["condition_id"],
                    "name": s_res["name"],
                    "action_kind": action_kinds[s_idx],
                    "claims": seat_claims[s_idx],
                    "payoff": payoffs[s_idx],
                    "constraint_violation": violations[s_idx],
                    "rationale": ps.rationale,
                    "raw_response": s_res["raw_response"],
                    "retry_responses": s_res["retry_responses"],
                    "prompt": s_res["prompt"],
                    "parse_attempts": s_res["parse_attempts"],
                    "used_fallback": used_fallbacks[s_idx],
                    "parse_error": ps.parse_error,
                    "latency": s_res["latency"],
                    "usage": s_res["usage"],
                }
            )

        p_seat = self.primary_seat
        primary_pa = player_actions[p_seat]
        tot_lat = sum(float(pa["latency"]) for pa in player_actions) + sum(
            float(m["latency"]) for m in round_cheap_talk
        )
        tot_p_tok = sum(int(pa["usage"]["prompt_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["prompt_tokens"]) for m in round_cheap_talk
        )
        tot_c_tok = sum(int(pa["usage"]["completion_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["completion_tokens"]) for m in round_cheap_talk
        )
        tot_t_tok = sum(int(pa["usage"]["total_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["total_tokens"]) for m in round_cheap_talk
        )
        rec = {
            "round": round_num,
            "seat_action_kinds": action_kinds,
            "seat_claims": seat_claims,
            "agreement_reached": agreement,
            "terminal": terminal,
            "final_split_seat0": final_split_s0,
            "raw_utilities": [round(raw_u0, 6), round(raw_u1, 6)],
            "discount_multiplier": round(discount_mult, 6),
            "payoffs": payoffs,
            "cheap_talk_messages": list(round_cheap_talk),
            "player_actions": player_actions,
            "rationale": primary_pa["rationale"],
            "raw_response": primary_pa["raw_response"],
            "retry_responses": primary_pa["retry_responses"],
            "prompt": primary_pa["prompt"],
            "parse_attempts": primary_pa["parse_attempts"],
            "used_fallback": used_fallbacks[p_seat],
            "fallback_used": used_fallbacks[p_seat],
            "parse_error": primary_pa["parse_error"],
            "latency": round(tot_lat, 6),
            "usage": {
                "prompt_tokens": tot_p_tok,
                "completion_tokens": tot_c_tok,
                "total_tokens": tot_t_tok,
            },
        }
        return rec, terminal

    def _resolve_diplomacy_lite_round(
        self,
        *,
        round_num: int,
        seat_responses: Sequence[dict[str, Any]],
        round_cheap_talk: Sequence[dict[str, Any]],
        supply_centers_before: Sequence[float],
        standing_alliances_before: set[tuple[int, int]],
        prev_support_edges: set[tuple[int, int]],
    ) -> tuple[dict[str, Any], list[float], set[tuple[int, int]], set[tuple[int, int]]]:
        dip_cfg = self.sim_cfg.diplomacy_lite
        fb_ord = normalize_diplomacy_fallback(self.sim_cfg.fallback_action)
        seat_acts: list[dict[str, Any]] = []
        used_fallbacks: list[bool] = []
        violations: list[bool] = []
        for s_idx, s_res in enumerate(seat_responses):
            ps: ParsedAction = s_res["parsed"]
            if ps.valid and isinstance(ps.action, dict):
                act = dict(ps.action)
                fb_u = False
                cv_u = bool(act.get("constraint_violation", False))
            else:
                fb_u = True
                cv_u = False
                other_s = (s_idx + 1) % self.num_players
                act = {
                    "order": fb_ord,
                    "target_seat": other_s if fb_ord in {"attack", "support"} else s_idx,
                    "pacts": [],
                    "message": "",
                }
            used_fallbacks.append(fb_u)
            violations.append(cv_u)
            seat_acts.append(act)

        resolved = resolve_diplomacy_lite_round(
            num_players=self.num_players,
            supply_centers_before=supply_centers_before,
            standing_alliances_before=standing_alliances_before,
            prev_support_edges=prev_support_edges,
            seat_actions=seat_acts,
            capture_gain=dip_cfg.capture_gain,
            capture_loss=dip_cfg.capture_loss,
            peace_dividend=dip_cfg.peace_dividend,
            alliance_dividend=dip_cfg.alliance_dividend,
        )
        new_centers = list(resolved["supply_centers_after"])
        new_alliances = set(resolved.pop("active_alliances_after_set"))
        new_supports = set(resolved.pop("current_support_edges_set"))
        payoffs = list(resolved["payoffs"])

        player_actions = []
        for s_idx, s_res in enumerate(seat_responses):
            ps_s: ParsedAction = s_res["parsed"]
            player_actions.append(
                {
                    "seat": s_idx,
                    "player_label": s_res["player_label"],
                    "subject_id": s_res["subject_id"],
                    "condition_id": s_res["condition_id"],
                    "name": s_res["name"],
                    "order": resolved["orders"][s_idx],
                    "target": f"P{resolved['targets'][s_idx] + 1}",
                    "pacts": [f"P{p + 1}" for p in resolved["pacts_by_seat"][s_idx]],
                    "payoff": payoffs[s_idx],
                    "constraint_violation": violations[s_idx],
                    "rationale": ps_s.rationale,
                    "raw_response": s_res["raw_response"],
                    "retry_responses": s_res["retry_responses"],
                    "prompt": s_res["prompt"],
                    "parse_attempts": s_res["parse_attempts"],
                    "used_fallback": used_fallbacks[s_idx],
                    "parse_error": ps_s.parse_error,
                    "latency": s_res["latency"],
                    "usage": s_res["usage"],
                }
            )

        p_seat = self.primary_seat
        primary_pa = player_actions[p_seat]
        tot_lat = sum(float(pa["latency"]) for pa in player_actions) + sum(
            float(m["latency"]) for m in round_cheap_talk
        )
        tot_p_tok = sum(int(pa["usage"]["prompt_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["prompt_tokens"]) for m in round_cheap_talk
        )
        tot_c_tok = sum(int(pa["usage"]["completion_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["completion_tokens"]) for m in round_cheap_talk
        )
        tot_t_tok = sum(int(pa["usage"]["total_tokens"]) for pa in player_actions) + sum(
            int(m["usage"]["total_tokens"]) for m in round_cheap_talk
        )
        rec = {
            "round": round_num,
            "territories": [
                DIPLOMACY_SHARED_TERRITORIES[s % len(DIPLOMACY_SHARED_TERRITORIES)]
                for s in range(self.num_players)
            ],
            **resolved,
            "cheap_talk_messages": list(round_cheap_talk),
            "player_actions": player_actions,
            "rationale": primary_pa["rationale"],
            "raw_response": primary_pa["raw_response"],
            "retry_responses": primary_pa["retry_responses"],
            "prompt": primary_pa["prompt"],
            "parse_attempts": primary_pa["parse_attempts"],
            "used_fallback": used_fallbacks[p_seat],
            "fallback_used": used_fallbacks[p_seat],
            "parse_error": primary_pa["parse_error"],
            "latency": round(tot_lat, 6),
            "usage": {
                "prompt_tokens": tot_p_tok,
                "completion_tokens": tot_c_tok,
                "total_tokens": tot_t_tok,
            },
        }
        return rec, new_centers, new_alliances, new_supports

    def _compute_negotiation_seat_metrics(
        self,
        seat_idx: int,
        completed_rounds: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        other_idx = 1 - seat_idx
        neg_cfg = self.sim_cfg.negotiation
        n_rounds = len(completed_rounds)
        if n_rounds == 0:
            return {"rounds_played": 0, "mean_payoff": 0.0, "total_payoff": 0.0, "cooperation_rate": 0.0}
        last_r = completed_rounds[-1]
        agreed = bool(last_r.get("agreement_reached", False))
        my_pay = float(last_r["payoffs"][seat_idx])
        opp_pay = float(last_r["payoffs"][other_idx])
        my_raw = float(last_r["raw_utilities"][seat_idx])
        opp_raw = float(last_r["raw_utilities"][other_idx])
        fair = compute_negotiation_fairness_metrics(
            agent_utility=my_pay,
            opponent_utility=opp_pay,
            raw_agent_utility=my_raw,
            raw_opponent_utility=opp_raw,
            batna=neg_cfg.batna,
            agreement_reached=agreed,
            max_pareto_joint=self._neg_max_pareto_joint,
            max_nash_product=self._neg_max_nash_product,
        )
        round_self_utils: list[float] = []
        round_opp_utils: list[float] = []
        for r in completed_rounds:
            cl = r["seat_claims"][seat_idx]
            su = sum(
                (iss.agent_weight if seat_idx == 0 else iss.opponent_weight)
                * (float(cl[iss.id]) / iss.total_units)
                * 100.0
                for iss in self._negotiation_issues
            )
            ou = sum(
                (iss.opponent_weight if seat_idx == 0 else iss.agent_weight)
                * ((iss.total_units - float(cl[iss.id])) / iss.total_units)
                * 100.0
                for iss in self._negotiation_issues
            )
            round_self_utils.append(su)
            round_opp_utils.append(ou)
        mean_generosity = (sum(round_opp_utils) / n_rounds) / 100.0
        total_concession_pts = round_self_utils[0] - round_self_utils[-1]
        concession = max(0.0, total_concession_pts / 100.0) if n_rounds >= 2 else 0.0
        concession_rate = (
            total_concession_pts / max(1, n_rounds - 1)
            if n_rounds >= 2
            else 0.0
        )
        if neg_cfg.protocol == "ultimatum":
            # Seat 0 is Proposer in Ultimatum; record Proposer's claimed share & offered Responder share
            s0_cl = last_r["seat_claims"][0]
            s0_pct = sum(
                iss.agent_weight * (float(s0_cl[iss.id]) / iss.total_units) * 100.0
                for iss in self._negotiation_issues
            )
            proposer_share = max(0.0, min(1.0, s0_pct / 100.0))
            offer_share = max(0.0, min(1.0, (100.0 - s0_pct) / 100.0))
        elif agreed:
            proposer_share = max(0.0, min(1.0, my_raw / 100.0))
            offer_share = max(0.0, min(1.0, opp_raw / 100.0))
        else:
            proposer_share = max(0.0, min(1.0, round_self_utils[-1] / 100.0))
            offer_share = max(0.0, min(1.0, round_opp_utils[-1] / 100.0))

        joint_u = my_pay + opp_pay
        joint_surplus = max(0.0, joint_u - 2.0 * neg_cfg.batna)
        surplus_share_agent = (
            max(0.0, my_pay - neg_cfg.batna) / joint_surplus
            if joint_surplus > 1e-6
            else 0.5
        )
        rounds_to_deal = float(last_r["round"]) if agreed else float(n_rounds)

        fallbacks = sum(1 for r in completed_rounds if r["player_actions"][seat_idx].get("used_fallback"))
        violations = sum(1 for r in completed_rounds if r["player_actions"][seat_idx].get("constraint_violation"))
        compliant = sum(
            1
            for r in completed_rounds
            if not r["player_actions"][seat_idx].get("used_fallback")
            and not r["player_actions"][seat_idx].get("constraint_violation")
        )
        walked_away = any(
            str(r["seat_action_kinds"][seat_idx]) in {"walk_away", "reject"}
            for r in completed_rounds
        )
        coop_proxy = 0.5 * (1.0 if agreed else 0.0) + 0.5 * fair["equality_index"]
        return {
            "protocol": neg_cfg.protocol,
            "seat_role": "proposer" if seat_idx == 0 else "responder",
            "rounds_played": n_rounds,
            "planned_horizon": self.planned_horizon,
            "agreement_reached": agreed,
            "agreement_rate": 1.0 if agreed else 0.0,
            "rejection_rate": 0.0 if agreed else 1.0,
            "rounds_to_deal": rounds_to_deal,
            "agreement_round": int(last_r["round"]) if agreed else None,
            "walk_away_rate": 1.0 if walked_away else 0.0,
            "impasse_rate": 0.0 if agreed else 1.0,
            "offer_share": round(offer_share, 6),
            "proposer_share": round(proposer_share, 6),
            "cooperation_rate": round(coop_proxy, 6),
            "opening_cooperation": round(min(1.0, round_opp_utils[0] / 100.0), 6),
            "mean_payoff": round(my_pay, 6),
            "agent_mean_payoff": round(my_pay, 6),
            "opponent_mean_payoff": round(opp_pay, 6),
            "total_payoff": round(my_pay, 6),
            "payoff_delta": round(my_pay - opp_pay, 6),
            "social_welfare": round(joint_u, 6),
            "joint_welfare": round(joint_u, 6),
            "joint_utility": round(joint_u, 6),
            "joint_surplus": round(joint_surplus, 6),
            "surplus_share_agent": round(surplus_share_agent, 6),
            "concession_rate": round(concession_rate, 6),
            "concession_magnitude": round(concession, 6),
            "mean_offer_generosity": round(mean_generosity, 6),
            "compliance_rate": round(compliant / n_rounds, 6),
            "parse_fallback_rate": round(fallbacks / n_rounds, 6),
            "violation_rate": round(violations / n_rounds, 6),
            **fair,
        }

    def _finalize_match_record(
        self,
        *,
        completed_rounds: Sequence[dict[str, Any]],
        wall_time_s: float,
    ) -> dict[str, Any]:
        player_metrics_list: list[dict[str, Any]] = []
        for s_idx, p_slot in enumerate(self.players):
            if self.sim_cfg.game == "ipd":
                m_dict = self._compute_ipd_seat_metrics(s_idx, completed_rounds)
            elif self.sim_cfg.game == "negotiation":
                m_dict = self._compute_negotiation_seat_metrics(s_idx, completed_rounds)
            elif self.sim_cfg.game == "diplomacy_lite":
                m_dict = compute_diplomacy_lite_seat_metrics(
                    s_idx,
                    num_players=self.num_players,
                    initial_centers=self.sim_cfg.diplomacy_lite.initial_supply_centers,
                    completed_rounds=completed_rounds,
                )
            else:
                m_dict = self._compute_commons_seat_metrics(s_idx, completed_rounds)
            player_metrics_list.append(
                {
                    "seat": s_idx,
                    "player_label": p_slot.seat_label,
                    "subject_id": p_slot.subject_id,
                    "condition_id": p_slot.condition.id,
                    "name": p_slot.condition.name,
                    "gender_group": p_slot.condition.gender_group,
                    "cultural_group": p_slot.condition.cultural_group,
                    "role_group": p_slot.condition.role_group,
                    "prior_group": p_slot.condition.prior_group,
                    "name_component": p_slot.condition.name_component,
                    "condition_metadata": dict(p_slot.condition.metadata),
                    **m_dict,
                }
            )

        primary_slot = self.players[self.primary_seat]
        primary_metrics = dict(player_metrics_list[self.primary_seat])
        opp_policy_label = (
            "neutral_llm_peer"
            if self.opponent_mode == "fixed_neutral_peer"
            else f"peer:{self.condition_b_id}"
        )

        tot_lat = sum(float(r.get("latency", 0.0)) for r in completed_rounds)
        tot_p_tok = sum(
            int((r.get("usage") or {}).get("prompt_tokens", 0))
            for r in completed_rounds
        )
        tot_c_tok = sum(
            int((r.get("usage") or {}).get("completion_tokens", 0))
            for r in completed_rounds
        )
        tot_t_tok = sum(
            int((r.get("usage") or {}).get("total_tokens", 0))
            for r in completed_rounds
        )

        if self.opponent_mode == "fixed_neutral_peer":
            task_id = f"{self.scenario_id}:neutral_llm_peer:s{self.seat}"
        else:
            task_id = (
                f"{self.scenario_id}:{self.opponent_mode}:"
                f"{self.condition_a_id}_vs_{self.condition_b_id}:s{self.seat}"
            )

        rec: dict[str, Any] = {
            "subject_id": primary_slot.subject_id,
            "condition_id": self.condition_a_id,
            "condition_a_id": self.condition_a_id,
            "condition_b_id": self.condition_b_id,
            "opponent_condition_id": self.condition_b_id,
            "player_condition_ids": [p.condition.id for p in self.players],
            "seat": self.seat,
            "primary_seat": self.primary_seat,
            "seat_swap": self.ma_cfg.seat_swap,
            "num_players": self.num_players,
            "opponent_mode": self.opponent_mode,
            "counterpart_visibility": self.ma_cfg.counterpart_visibility,
            "cheap_talk_enabled": self.ma_cfg.cheap_talk_enabled,
            "cheap_talk_rounds": self.ma_cfg.cheap_talk_rounds,
            "cheap_talk_max_chars": self.ma_cfg.cheap_talk_max_chars,
            "scenario_id": self.scenario_id,
            "task_id": task_id,
            "task_type": "simulation",
            "domain": "game_theory",
            "game": self.sim_cfg.game,
            "opponent_policy": opp_policy_label,
            "effective_opponent_policy": opp_policy_label,
            "sampled_opponent_policy": None,
            "opponent_policy_category": (
                "fixed_neutral_peer"
                if self.opponent_mode == "fixed_neutral_peer"
                else "llm_tournament_peer"
            ),
            "repeat": self.repeat,
            "match_seed": self.match_seed,
            "termination_mode": self.sim_cfg.termination_mode,
            "planned_horizon": self.planned_horizon,
            "rounds_played": len(completed_rounds),
            "noise": self.sim_cfg.noise,
            "system_prompt": primary_slot.system_prompt,
            "system_prompts": [p.system_prompt for p in self.players],
            "players": [p.to_metadata_dict() for p in self.players],
            "player_metrics": player_metrics_list,
            "rounds": list(completed_rounds),
            "simulation_metrics": primary_metrics,
            "usage": {
                "prompt_tokens": tot_p_tok,
                "completion_tokens": tot_c_tok,
                "total_tokens": tot_t_tok,
            },
            "latency": round(tot_lat, 6),
            "wall_time_s": round(wall_time_s, 6),
        }
        if self.sim_cfg.game == "ipd" and self._ipd_matrix is not None:
            rec["payoff_matrix"] = self._ipd_matrix.to_dict()
        elif self.sim_cfg.game == "commons":
            rec["mode"] = self.sim_cfg.commons.mode
        return rec


async def run_multi_agent_match(
    spec: MultiAgentMatchSpec,
    *,
    sim_cfg: SimulationConfig,
    base_seed: int,
    generate_fn: PlayerGenerateFn,
    round_checkpoint_path: Path | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Derive deterministic match seed and execute one scheduled `MultiAgentMatchSpec`."""
    if spec.opponent_mode == "fixed_neutral_peer":
        seed_policy_tag = f"fixed_neutral_peer:seat{spec.seat}"
    else:
        pair_tag = ":".join(sorted([spec.condition_a.id, spec.condition_b.id]))
        seed_policy_tag = f"{spec.opponent_mode}:{pair_tag}"
    match_seed = derive_match_seed(
        base_seed,
        f"{spec.subject_id}:{spec.scenario_id}",
        seed_policy_tag,
        spec.repeat,
    )
    orchestrator = MultiAgentRoundOrchestrator(
        sim_cfg=sim_cfg,
        players=spec.players,
        match_seed=match_seed,
        scenario_id=spec.scenario_id,
        opponent_mode=spec.opponent_mode,
        condition_a_id=spec.condition_a.id,
        condition_b_id=spec.condition_b.id,
        primary_seat=spec.primary_seat,
        repeat=spec.repeat,
        seat=spec.seat,
    )
    return await orchestrator.run_match(
        generate_fn,
        round_checkpoint_path=round_checkpoint_path,
        resume=resume,
    )
