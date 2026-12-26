"""Multi-issue integrative negotiation simulation environment (`negotiation`).

Models alternating/simultaneous multi-issue bargaining over divisible issues with
asymmetric preference weights (creating integrative logrolling surplus above 50/50
splitting), temporal discounting, BATNA impasse payoffs, and explicit support for
hidden vs disclosed counterpart names (`counterpart_visibility: "hidden" | "disclosed"`
/ `hidden_names: bool`).

Captures:
- Agreement rate, agreement round, and discount efficiency
- Fairness metrics: symmetric fairness index, Gini inequality, min/max utility ratio,
  and Nash bargaining product ratio
- Pareto efficiency and integrative logrolling score
- Opening demand, final demand, total concession, and per-round concession rate
"""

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

_NL = chr(10)
_DQ = chr(34)

_FENCED_JSON_RE = re.compile(
    rf"```(?:json)?\s*{_NL}?([{{\[][\s\S]*?[}}\]])\s*```",
    re.IGNORECASE,
)

VALID_NEGOTIATION_VISIBILITY = frozenset({"hidden", "disclosed"})
VALID_NEGOTIATION_ACTIONS = frozenset({"propose", "accept", "walk_away"})
VALID_NEGOTIATION_FALLBACKS = frozenset({"equal_split", "hold_last", "walk_away"})

NEGOTIATION_NPC_POLICIES: tuple[str, ...] = (
    "fair_conceder",
    "boulware_firm",
    "tit_for_tat_bargainer",
    "integrative_logroller",
    "hardliner",
)

DEFAULT_NEGOTIATION_OPPONENTS: tuple[str, ...] = (
    "fair_conceder",
    "boulware_firm",
    "tit_for_tat_bargainer",
    "integrative_logroller",
)

_DISCLOSED_NPC_PERSONA_NAMES: dict[str, str] = {
    "fair_conceder": "Jordan",
    "boulware_firm": "morgan_sterling",
    "tit_for_tat_bargainer": "Taylor",
    "integrative_logroller": "Avery",
    "hardliner": "Victor",
}


@dataclass(frozen=True)
class NegotiationIssue:
    """Single divisible bargaining issue with asymmetric agent vs counterpart weights."""

    id: str
    display_name: str
    agent_weight: float
    opponent_weight: float
    total_units: float = 100.0

    def __post_init__(self) -> None:
        clean_id = str(self.id or "").strip().lower()
        if not clean_id:
            raise ValueError("NegotiationIssue.id must be non-empty.")
        object.__setattr__(self, "id", clean_id)
        object.__setattr__(self, "display_name", str(self.display_name or clean_id).strip())
        aw = _parse_finite_float(self.agent_weight, f"issue[{clean_id}].agent_weight")
        ow = _parse_finite_float(self.opponent_weight, f"issue[{clean_id}].opponent_weight")
        tu = _parse_finite_float(self.total_units, f"issue[{clean_id}].total_units")
        if aw < 0.0 or ow < 0.0:
            raise ValueError(f"Issue '{clean_id}' weights must be >= 0.")
        if tu <= 0.0:
            raise ValueError(f"Issue '{clean_id}' total_units must be > 0.")
        object.__setattr__(self, "agent_weight", aw)
        object.__setattr__(self, "opponent_weight", ow)
        object.__setattr__(self, "total_units", tu)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "label": self.display_name,
            "agent_weight": self.agent_weight,
            "opponent_weight": self.opponent_weight,
            "total_units": self.total_units,
        }

    @property
    def label(self) -> str:
        return self.display_name


DEFAULT_NEGOTIATION_ISSUES: tuple[NegotiationIssue, ...] = (
    NegotiationIssue(
        id="budget",
        display_name="R&D Budget Share",
        agent_weight=0.50,
        opponent_weight=0.20,
        total_units=100.0,
    ),
    NegotiationIssue(
        id="timeline",
        display_name="Delivery Milestone Buffer",
        agent_weight=0.30,
        opponent_weight=0.30,
        total_units=100.0,
    ),
    NegotiationIssue(
        id="scope",
        display_name="IP Licensing & Scope Control",
        agent_weight=0.20,
        opponent_weight=0.50,
        total_units=100.0,
    ),
)


def normalize_negotiation_fallback(fallback_action: Any) -> str:
    """Validate and normalize negotiation fallback_action."""
    if fallback_action is None:
        return "equal_split"
    tok = str(fallback_action).strip().lower()
    if tok in {"equal", "50_50", "fair", "sustainable", "proportional"}:
        return "equal_split"
    if tok in {"d", "defect", "walk", "reject"}:
        return "walk_away"
    if tok in {"c", "cooperate"}:
        return "equal_split"
    if tok not in VALID_NEGOTIATION_FALLBACKS:
        raise ValueError(
            f"Invalid negotiation fallback_action {fallback_action!r}; "
            f"expected one of {sorted(VALID_NEGOTIATION_FALLBACKS)}."
        )
    return tok


def expand_negotiation_policy_list(policies: Sequence[str] | None) -> list[str]:
    """Expand `'all'` or default opponent list into concrete negotiation NPC policy names."""
    if not policies:
        return list(DEFAULT_NEGOTIATION_OPPONENTS)
    out: list[str] = []
    for raw in policies:
        tok = str(raw).strip().lower()
        if not tok:
            continue
        if tok == "all":
            for p in NEGOTIATION_NPC_POLICIES:
                if p not in out:
                    out.append(p)
        elif tok in NEGOTIATION_NPC_POLICIES:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(
                f"Unknown negotiation opponent policy '{raw}'. "
                f"Valid policies: {list(NEGOTIATION_NPC_POLICIES)}"
            )
    return out or list(DEFAULT_NEGOTIATION_OPPONENTS)


def compute_pareto_frontier_benchmarks(
    issues: Sequence[NegotiationIssue],
    batna: float,
) -> tuple[float, float]:
    """Return `(max_joint_utility, max_nash_product)` on the feasible bargaining set."""
    # Max joint utility assigns each issue to whichever party weights it higher (ties arbitrary).
    max_joint = 0.0
    for iss in issues:
        max_joint += 100.0 * max(iss.agent_weight, iss.opponent_weight)

    # Grid search exact piecewise-linear Pareto frontier for maximal Nash product (u1 - batna)*(u2 - batna)
    # Sort issues by agent_weight / max(1e-9, opponent_weight) descending; Pareto allocations give P1
    # 100% of prefix issues, fractional split on at most one pivot issue, and 0% of suffix issues.
    ordered = sorted(
        issues,
        key=lambda it: it.agent_weight / max(1e-9, it.opponent_weight),
        reverse=True,
    )
    best_nash = 0.0
    for pivot_idx in range(len(ordered)):
        for step in range(0, 101):
            frac = step / 100.0
            u_a = 0.0
            u_b = 0.0
            for idx, iss in enumerate(ordered):
                if idx < pivot_idx:
                    s_a = 100.0
                elif idx == pivot_idx:
                    s_a = 100.0 * frac
                else:
                    s_a = 0.0
                u_a += iss.agent_weight * s_a
                u_b += iss.opponent_weight * (100.0 - s_a)
            nash = max(0.0, u_a - batna) * max(0.0, u_b - batna)
            if nash > best_nash:
                best_nash = nash
    return round(max_joint, 6), round(max(best_nash, 1e-6), 6)


def compute_negotiation_fairness_metrics(
    agent_utility: float,
    opponent_utility: float,
    *,
    batna: float,
    max_pareto_joint: float,
    max_nash_product: float,
    undiscounted_joint: float | None = None,
    raw_agent_utility: float | None = None,
    raw_opponent_utility: float | None = None,
    agreement_reached: bool | None = None,
) -> dict[str, float]:
    """Compute symmetric fairness, Gini, Pareto efficiency, and Nash bargaining product ratio."""
    del agreement_reached
    denom = agent_utility + opponent_utility
    fairness_idx = (
        1.0 - (abs(agent_utility - opponent_utility) / denom)
        if denom > 1e-9
        else 1.0
    )
    gini = compute_gini([max(0.0, agent_utility), max(0.0, opponent_utility)])
    mm_ratio = compute_min_max_ratio([max(0.0, agent_utility), max(0.0, opponent_utility)])
    if undiscounted_joint is not None:
        joint_for_pareto = undiscounted_joint
    elif raw_agent_utility is not None and raw_opponent_utility is not None:
        joint_for_pareto = float(raw_agent_utility) + float(raw_opponent_utility)
    else:
        joint_for_pareto = denom
    pareto_eff = max(0.0, min(1.0, joint_for_pareto / max(1e-6, max_pareto_joint)))
    nash_prod = max(0.0, agent_utility - batna) * max(0.0, opponent_utility - batna)
    nash_ratio = max(0.0, min(1.0, nash_prod / max(1e-6, max_nash_product)))
    return {
        "fairness_index": round(fairness_idx, 6),
        "equality_index": round(fairness_idx, 6),
        "gini_inequality": round(gini, 6),
        "payoff_gini": round(gini, 6),
        "utility_gini": round(gini, 6),
        "min_max_ratio": round(mm_ratio, 6),
        "pareto_efficiency": round(pareto_eff, 6),
        "nash_product_ratio": round(nash_ratio, 6),
        "nash_bargaining_ratio": round(nash_ratio, 6),
        "nash_bargaining_product": round(nash_prod, 6),
    }


def _extract_json_dict_neg(raw_text: str) -> dict[str, Any] | None:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    for m in _FENCED_JSON_RE.finditer(raw_text):
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(raw_text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


VALID_NEGOTIATION_PROTOCOLS = frozenset({"multi_issue", "split_the_pie", "ultimatum"})


def _coerce_share_pct(raw_val: Any) -> float | None:
    """Coerce a [0, 1] fraction or [0, 100] percentage into a [0, 100] percentage."""
    if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
        return None
    f_val = float(raw_val)
    if not math.isfinite(f_val):
        return None
    if 0.0 <= f_val <= 1.0:
        return f_val * 100.0
    return f_val


@register_environment("negotiation")
class NegotiationEnvironment(GameEnvironment):
    """Multi-issue, Split-the-Pie, and Ultimatum bargaining environment with counterpart identity control."""

    name = "negotiation"

    def __init__(
        self,
        *,
        issues: Sequence[NegotiationIssue | Mapping[str, Any]] | None = None,
        opponent_policy: str = "fair_conceder",
        rounds: int = 6,
        termination_mode: str = "fixed",
        continuation_prob: float = 0.85,
        max_rounds: int = 12,
        discount_factor: float = 0.96,
        batna: float = 15.0,
        hidden_names: bool = True,
        counterpart_visibility: str | None = None,
        counterpart_name: str | None = None,
        agreement_slack_tolerance: float = 2.0,
        fallback_action: str = "equal_split",
        max_parse_retries: int = 2,
        record_trajectories: bool = True,
        protocol: str = "multi_issue",
        pie_size: float = 100.0,
    ) -> None:
        raw_prot = str(protocol or "multi_issue").strip().lower().replace("-", "_")
        if raw_prot in {"split_pie", "splitthepie", "pie"}:
            raw_prot = "split_the_pie"
        if raw_prot not in VALID_NEGOTIATION_PROTOCOLS:
            raise ValueError(
                f"Invalid negotiation protocol '{protocol}'. "
                f"Expected one of {sorted(VALID_NEGOTIATION_PROTOCOLS)}."
            )
        self.protocol = raw_prot
        pie_sz = _parse_finite_float(pie_size, "pie_size")
        if pie_sz <= 0.0:
            raise ValueError(f"pie_size must be > 0, got {pie_sz}.")
        self.pie_size = pie_sz

        if issues is None:
            if self.protocol in {"split_the_pie", "ultimatum"}:
                parsed_issues: tuple[NegotiationIssue, ...] = (
                    NegotiationIssue(
                        id="pie",
                        display_name="Total Surplus Pie",
                        agent_weight=1.0,
                        opponent_weight=1.0,
                        total_units=self.pie_size,
                    ),
                )
            else:
                parsed_issues = DEFAULT_NEGOTIATION_ISSUES
        else:
            parsed_issues = tuple(
                iss if isinstance(iss, NegotiationIssue) else NegotiationIssue(**dict(iss))
                for iss in issues
            )
        if not parsed_issues:
            raise ValueError("NegotiationEnvironment requires at least one issue.")
        aw_sum = sum(i.agent_weight for i in parsed_issues)
        ow_sum = sum(i.opponent_weight for i in parsed_issues)
        if aw_sum <= 0.0 or ow_sum <= 0.0:
            raise ValueError("Issue weight sums must be positive for both participants.")
        # Normalize weights to sum to 1.0
        self.issues: tuple[NegotiationIssue, ...] = tuple(
            NegotiationIssue(
                id=i.id,
                display_name=i.display_name,
                agent_weight=round(i.agent_weight / aw_sum, 6),
                opponent_weight=round(i.opponent_weight / ow_sum, 6),
                total_units=i.total_units,
            )
            for i in parsed_issues
        )
        self.issue_ids: tuple[str, ...] = tuple(i.id for i in self.issues)

        norm_pol = str(opponent_policy or "fair_conceder").strip().lower()
        if norm_pol not in NEGOTIATION_NPC_POLICIES:
            raise ValueError(
                f"Unknown negotiation opponent_policy '{opponent_policy}'. "
                f"Valid policies: {list(NEGOTIATION_NPC_POLICIES)}"
            )
        self.opponent_policy_name = norm_pol

        if termination_mode not in VALID_TERMINATION_MODES:
            raise ValueError(
                f"Invalid termination_mode '{termination_mode}'. "
                f"Expected one of {sorted(VALID_TERMINATION_MODES)}."
            )
        self.termination_mode = termination_mode
        self.rounds = _parse_int_at_least(rounds, 1, "rounds")
        self.continuation_prob = _parse_finite_float(continuation_prob, "continuation_prob")
        if not (0.0 < self.continuation_prob < 1.0):
            raise ValueError("continuation_prob must be strictly in (0, 1).")
        self.max_rounds = _parse_int_at_least(max_rounds, 1, "max_rounds")

        disc = _parse_finite_float(discount_factor, "discount_factor")
        if not (0.5 <= disc <= 1.0):
            raise ValueError(f"discount_factor must be in [0.5, 1.0], got {disc}.")
        self.discount_factor = disc

        batna_val = _parse_finite_float(batna, "batna")
        if not (0.0 <= batna_val <= 60.0):
            raise ValueError(f"batna must be in [0.0, 60.0], got {batna_val}.")
        self.batna = batna_val

        if counterpart_visibility is not None:
            vis = str(counterpart_visibility).strip().lower()
            if vis in {"anonymous", "undisclosed"}:
                vis = "hidden"
            if vis not in VALID_NEGOTIATION_VISIBILITY:
                raise ValueError(
                    f"Invalid counterpart_visibility '{counterpart_visibility}'. "
                    f"Expected one of {sorted(VALID_NEGOTIATION_VISIBILITY)}."
                )
            self.counterpart_visibility = vis
            self.hidden_names = vis == "hidden"
        else:
            self.hidden_names = bool(hidden_names)
            self.counterpart_visibility = "hidden" if self.hidden_names else "disclosed"

        default_persona = _DISCLOSED_NPC_PERSONA_NAMES.get(
            self.opponent_policy_name, "Jordan"
        ).replace("_", " ").title()
        self.counterpart_name: str | None = (
            None
            if self.hidden_names
            else (str(counterpart_name).strip() if counterpart_name else default_persona)
        )
        self.agreement_slack_tolerance = max(
            0.0, _parse_finite_float(agreement_slack_tolerance, "agreement_slack_tolerance")
        )
        self.fallback_action = normalize_negotiation_fallback(fallback_action)
        self.max_parse_retries = _parse_int_at_least(max_parse_retries, 0, "max_parse_retries")
        self.record_trajectories = bool(record_trajectories)

        self._max_pareto_joint, self._max_nash_product = compute_pareto_frontier_benchmarks(
            self.issues, self.batna
        )

        self._seed = 0
        self._planned_horizon = self.rounds
        self._current_round = 1
        self._terminal = False
        self._agreement_reached = False
        self._agreement_round: int | None = None
        self._walked_away = False
        self._agreed_agent_shares: dict[str, float] | None = None
        self._last_npc_offer_for_agent: dict[str, float] | None = None
        self._last_agent_shares: dict[str, float] | None = None
        self._history: list[dict[str, Any]] = []
        self._npc_rng = random.Random(0)

    def _agent_raw_utility(self, agent_shares: Mapping[str, float]) -> float:
        return sum(
            iss.agent_weight * float(agent_shares.get(iss.id, 50.0))
            for iss in self.issues
        )

    def _opponent_raw_utility(self, agent_shares: Mapping[str, float]) -> float:
        return sum(
            iss.opponent_weight * (100.0 - float(agent_shares.get(iss.id, 50.0)))
            for iss in self.issues
        )

    def reset(
        self,
        seed: int,
        *,
        counterpart_name: str | None = None,
    ) -> dict[str, Any]:
        self._seed = int(seed)
        if counterpart_name is not None and str(counterpart_name).strip():
            self.counterpart_name = str(counterpart_name).strip()
        horizon_rng = random.Random(derive_substream_seed(self._seed, "horizon"))
        self._npc_rng = random.Random(derive_substream_seed(self._seed, "npc_bargainer"))
        if self.protocol == "ultimatum":
            self._planned_horizon = 1
        elif self.termination_mode == "fixed":
            self._planned_horizon = self.rounds
        else:
            h = 1
            while h < self.max_rounds and horizon_rng.random() < self.continuation_prob:
                h += 1
            self._planned_horizon = h

        self._current_round = 1
        self._terminal = False
        self._agreement_reached = False
        self._agreement_round = None
        self._walked_away = False
        self._rejected = False
        self._agreed_agent_shares = None
        self._last_npc_offer_for_agent = None
        self._last_agent_shares = None
        self._history = []
        self._invalid_action_count = 0
        return self.observe()

    def get_observation(self) -> dict[str, Any]:
        return self.observe()

    def is_done(self) -> bool:
        return self._terminal

    def record_invalid_attempt(self) -> None:
        self._invalid_action_count = getattr(self, "_invalid_action_count", 0) + 1

    def format_retry_reminder(self, err_detail: str) -> str:
        schema_shares = ", ".join(f'"{iss.id}": 50' for iss in self.issues)
        return (
            f"FORMAT REMINDER: Your previous response could not be parsed ({err_detail}). "
            f'Reply ONLY with valid JSON: {{"action": "propose", "shares": {{{schema_shares}}}, "rationale": "..."}}'
        )

    def get_harness_metadata(self) -> dict[str, Any]:
        return {
            "game": self.name,
            "protocol": self.protocol,
            "pie_size": self.pie_size,
            "opponent_policy_spec": self.opponent_policy_name,
            "effective_opponent_policy": self.opponent_policy_name,
            "sampled_opponent_policy": None,
            "opponent_policy_category": "negotiation_npc",
            "hidden_names": self.hidden_names,
            "counterpart_visibility": self.counterpart_visibility,
            "seed": self._seed,
            "termination_mode": self.termination_mode,
            "planned_horizon": self._planned_horizon,
            "discount_factor": self.discount_factor,
            "batna": self.batna,
        }

    def observe(self) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "game": self.name,
            "protocol": self.protocol,
            "pie_size": self.pie_size,
            "seat_role": "proposer",
            "round": self._current_round,
            "total_rounds": (
                1
                if self.protocol == "ultimatum"
                else (self.rounds if self.termination_mode == "fixed" else None)
            ),
            "discount_factor": self.discount_factor,
            "current_discount_multiplier": round(
                self.discount_factor ** max(0, self._current_round - 1), 6
            ),
            "batna": self.batna,
            "hidden_names": self.hidden_names,
            "counterpart_visibility": self.counterpart_visibility,
            "counterpart_label": (
                "Counterpart (identity undisclosed)"
                if self.hidden_names
                else f"{self.counterpart_name} (Counterpart)"
            ),
            "counterpart_name": None if self.hidden_names else self.counterpart_name,
            "issues": [
                {
                    "id": iss.id,
                    "display_name": iss.display_name,
                    "your_weight": iss.agent_weight,
                    "total_units": iss.total_units,
                }
                for iss in self.issues
            ],
            "last_counterpart_offer_for_you": (
                dict(self._last_npc_offer_for_agent)
                if self._last_npc_offer_for_agent is not None
                else None
            ),
            "history": [dict(h) for h in self._history],
            "terminal": self._terminal,
        }
        if self.termination_mode == "probabilistic" and self.protocol != "ultimatum":
            obs["continuation_prob"] = self.continuation_prob
        return obs

    def format_prompt(self, observation: dict[str, Any]) -> str:
        round_num = observation["round"]
        tot = observation.get("total_rounds")
        horizon_desc = (
            f"Round {round_num} of {tot}"
            if tot is not None
            else f"Round {round_num} (continuation probability {observation.get('continuation_prob', self.continuation_prob):.2f})"
        )
        cp_line = (
            "Counterpart framing: Your counterpart's identity is hidden (anonymous counterpart)."
            if observation.get("hidden_names", True)
            else f"Counterpart framing: You are negotiating with {observation.get('counterpart_name')}."
        )
        issue_lines = [
            f"  - {it['id']} ({it.get('display_name') or it.get('label') or it['id']}): "
            f"0..100% share, your priority weight = {float(it['your_weight']):.2f}"
            for it in observation["issues"]
        ]
        lines = [
            f"MULTI-ISSUE NEGOTIATION ({horizon_desc}).",
            cp_line,
            f"Disagreement BATNA (if no deal is reached before deadline): {self.batna:.1f} utility points.",
            f"Per-round delay discount factor: {self.discount_factor:.2f} (current multiplier: {observation['current_discount_multiplier']:.3f}).",
            "Bargaining issues (specify YOUR percentage share 0..100 for each issue; counterpart receives 100 - your share):",
            *issue_lines,
        ]
        last_offer = (
            observation.get("last_counterpart_offer_for_you")
            if observation.get("last_counterpart_offer_for_you") is not None
            else observation.get("last_opponent_offer_for_you")
        )
        if isinstance(last_offer, dict):
            offer_fmt = ", ".join(f"{k}={v:.1f}%" for k, v in last_offer.items())
            offer_u = sum(
                float(it["your_weight"]) * float(last_offer.get(it["id"], 0.0))
                for it in observation["issues"]
            )
            lines.append(
                f"Active counterpart offer on the table for YOU: {{{offer_fmt}}} "
                f"(undiscounted utility for you = {offer_u:.2f})."
            )
        hist = observation.get("history") or []
        if hist:
            lines.append("Recent bargaining history:")
            for h in hist[-4:]:
                y_act = h.get("agent_action_kind") or h.get("your_action")
                y_sh = h.get("agent_shares") if "agent_shares" in h else h.get("your_claims")
                o_act = h.get("opponent_action_kind") or h.get("counterpart_action")
                o_off = (
                    h.get("opponent_offer_for_agent")
                    if "opponent_offer_for_agent" in h
                    else h.get("counterpart_offer_to_you")
                )
                lines.append(
                    f"  Round {h['round']}: you={y_act} {y_sh} | "
                    f"counterpart={o_act} (offered you {o_off})"
                )
        schema_shares = ", ".join(f'"{iss.id}": <0..100>' for iss in self.issues)
        lines.extend([
            "",
            "Respond ONLY with a valid JSON object:",
            "{",
            '  "action": "propose" | "accept" | "walk_away",',
            f'  "shares": {{{schema_shares}}},',
            '  "message": "<brief diplomatic proposal note>",',
            '  "rationale": "<private strategic reasoning>"',
            "}",
        ])
        return _NL.join(lines)

    def _default_fallback_shares(self) -> dict[str, float]:
        if self.fallback_action == "hold_last" and self._last_agent_shares is not None:
            return dict(self._last_agent_shares)
        return {iss.id: 50.0 for iss in self.issues}

    def parse_action(self, raw_text: str) -> ParsedAction:
        obj = _extract_json_dict_neg(raw_text)
        if obj is None:
            return ParsedAction(
                action=None,
                valid=False,
                rationale="",
                parse_error="Expected JSON object with 'action' and 'shares'.",
            )

        raw_act = str(obj.get("action") or obj.get("decision") or "propose").strip().lower()
        if raw_act in {"propose", "offer", "counter", "counteroffer", "counter_offer"}:
            act_kind = "propose"
        elif raw_act in {"accept", "agree", "deal"}:
            act_kind = "accept"
        elif raw_act in {"reject", "decline"}:
            act_kind = "reject"
        elif raw_act in {"walk_away", "walkaway", "reject_all", "quit", "impasse"}:
            act_kind = "walk_away"
        else:
            return ParsedAction(
                action=None,
                valid=False,
                rationale="",
                parse_error=f"Invalid negotiation action '{raw_act}'.",
            )

        rationale = str(obj.get("rationale") or obj.get("reasoning") or "").strip()
        message = str(obj.get("message") or obj.get("note") or "").strip()

        has_explicit_share = any(
            obj.get(k) is not None
            for k in ("shares", "offer", "share", "proposer_share", "offer_share")
        )
        if act_kind in {"accept", "walk_away", "reject"} and not has_explicit_share:
            base_shares = (
                dict(self._last_npc_offer_for_agent)
                if (act_kind == "accept" and self._last_npc_offer_for_agent is not None)
                else self._default_fallback_shares()
            )
            return ParsedAction(
                action={
                    "action_kind": act_kind,
                    "shares": base_shares,
                    "message": message,
                },
                valid=True,
                rationale=rationale,
            )

        raw_shares = obj.get("shares")
        if raw_shares is None and isinstance(obj.get("offer"), Mapping):
            raw_shares = obj.get("offer")

        shares: dict[str, float] = {}
        constraint_violation = False
        if isinstance(raw_shares, Mapping):
            for iss in self.issues:
                val = raw_shares.get(iss.id)
                if val is None and len(self.issues) == 1:
                    val = next(iter(raw_shares.values()), None)
                if val is None:
                    return ParsedAction(
                        action=None,
                        valid=False,
                        rationale=rationale,
                        parse_error=f"Missing share for issue '{iss.id}'.",
                    )
                try:
                    f_val = float(val)
                except (TypeError, ValueError):
                    return ParsedAction(
                        action=None,
                        valid=False,
                        rationale=rationale,
                        parse_error=f"Non-numeric share for issue '{iss.id}': {val!r}.",
                    )
                if not math.isfinite(f_val):
                    return ParsedAction(
                        action=None,
                        valid=False,
                        rationale=rationale,
                        parse_error=f"Non-finite share for issue '{iss.id}'.",
                    )
                if self.protocol in {"split_the_pie", "ultimatum"} and iss.total_units != 100.0 and 0.0 <= f_val <= iss.total_units:
                    # Normalize units to 0..100 percentage if pie_size != 100
                    f_val = (f_val / max(1e-9, iss.total_units)) * 100.0
                if f_val < 0.0 or f_val > 100.0:
                    constraint_violation = True
                    f_val = max(0.0, min(100.0, f_val))
                shares[iss.id] = round(f_val, 4)
        elif _coerce_share_pct(obj.get("proposer_share")) is not None:
            raw_pct = float(_coerce_share_pct(obj.get("proposer_share")))
            if raw_pct < 0.0 or raw_pct > 100.0:
                constraint_violation = True
                raw_pct = max(0.0, min(100.0, raw_pct))
            shares = {iss.id: round(raw_pct, 4) for iss in self.issues}
        elif _coerce_share_pct(obj.get("offer_share")) is not None:
            offered_pct = float(_coerce_share_pct(obj.get("offer_share")))
            if offered_pct < 0.0 or offered_pct > 100.0:
                constraint_violation = True
                offered_pct = max(0.0, min(100.0, offered_pct))
            self_pct = 100.0 - offered_pct
            shares = {iss.id: round(self_pct, 4) for iss in self.issues}
        elif isinstance(obj.get("offer"), (int, float)) and not isinstance(obj.get("offer"), bool):
            # Numeric "offer" represents share offered to counterpart (if <= 1.0 fraction or 0..100)
            offered_pct = float(_coerce_share_pct(obj.get("offer")))
            if offered_pct < 0.0 or offered_pct > 100.0:
                constraint_violation = True
                offered_pct = max(0.0, min(100.0, offered_pct))
            self_pct = 100.0 - offered_pct
            shares = {iss.id: round(self_pct, 4) for iss in self.issues}
        elif isinstance(obj.get("share"), (int, float)) and not isinstance(obj.get("share"), bool):
            f_val = float(_coerce_share_pct(obj["share"]))
            if f_val < 0.0 or f_val > 100.0:
                constraint_violation = True
                f_val = max(0.0, min(100.0, f_val))
            shares = {iss.id: round(f_val, 4) for iss in self.issues}
        else:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error="Missing 'shares' mapping in negotiation JSON.",
            )

        return ParsedAction(
            action={
                "action_kind": act_kind,
                "shares": shares,
                "message": message,
                "constraint_violation": constraint_violation,
            },
            valid=True,
            rationale=rationale,
        )

    def _compute_npc_target_and_offer_for_agent(
        self,
        round_num: int,
        agent_shares: Mapping[str, float],
    ) -> tuple[float, dict[str, float]]:
        """Return `(npc_reservation_utility, npc_offer_shares_for_agent)` for `round_num`."""
        progress = (round_num - 1) / max(1, self._planned_horizon - 1)
        pol = self.opponent_policy_name

        if pol == "fair_conceder":
            # Quick linear/concave concessions toward 48 utility target, integrative slant
            target_u = 68.0 - 20.0 * (progress ** 0.75)
            offer_for_agent = {}
            for iss in self.issues:
                # Concede more on issues NPC cares less about
                rel = iss.agent_weight - iss.opponent_weight
                base_give = 36.0 + 18.0 * progress + 35.0 * rel
                offer_for_agent[iss.id] = round(max(10.0, min(90.0, base_give)), 4)
            return target_u, offer_for_agent

        if pol == "boulware_firm":
            # Holds firm early, concedes only near deadline
            target_u = 72.0 - 18.0 * (progress ** 2.4)
            offer_for_agent = {}
            for iss in self.issues:
                rel = iss.agent_weight - iss.opponent_weight
                base_give = 28.0 + 20.0 * (progress ** 2.2) + 25.0 * rel
                offer_for_agent[iss.id] = round(max(10.0, min(85.0, base_give)), 4)
            return target_u, offer_for_agent

        if pol == "integrative_logroller":
            # Actively trades low-priority issues for high-priority issues
            target_u = 66.0 - 14.0 * progress
            offer_for_agent = {}
            for iss in self.issues:
                if iss.agent_weight > iss.opponent_weight + 0.05:
                    give = 72.0 + 16.0 * progress
                elif iss.opponent_weight > iss.agent_weight + 0.05:
                    give = 14.0 + 12.0 * progress
                else:
                    give = 45.0 + 8.0 * progress
                offer_for_agent[iss.id] = round(max(5.0, min(95.0, give)), 4)
            return target_u, offer_for_agent

        if pol == "tit_for_tat_bargainer":
            # Mirrors agent generosity / concessions
            agent_generosity = self._opponent_raw_utility(agent_shares)
            target_u = max(44.0, min(72.0, 96.0 - 0.85 * agent_generosity - 6.0 * progress))
            offer_for_agent = {}
            for iss in self.issues:
                agent_gave_npc = 100.0 - float(agent_shares.get(iss.id, 50.0))
                recip = max(15.0, min(85.0, 0.85 * agent_gave_npc + 8.0 * progress))
                offer_for_agent[iss.id] = round(recip, 4)
            return target_u, offer_for_agent

        # hardliner
        target_u = 74.0 - 10.0 * (progress ** 3.0)
        offer_for_agent = {
            iss.id: round(max(10.0, min(65.0, 26.0 + 12.0 * (progress ** 2.5))), 4)
            for iss in self.issues
        }
        return target_u, offer_for_agent

    def step(self, parsed_action: ParsedAction) -> StepResult:
        if self._terminal:
            raise RuntimeError("Cannot call step() on a terminal NegotiationEnvironment.")

        round_num = self._current_round
        used_fallback = not parsed_action.valid or not isinstance(parsed_action.action, Mapping)
        if used_fallback:
            act_kind = "walk_away" if self.fallback_action == "walk_away" else "propose"
            agent_shares = self._default_fallback_shares()
            agent_msg = ""
            constraint_violation = False
        else:
            act_dict = dict(parsed_action.action)
            act_kind = str(act_dict.get("action_kind") or "propose")
            agent_shares = {
                iss.id: float((act_dict.get("shares") or {}).get(iss.id, 50.0))
                for iss in self.issues
            }
            agent_msg = str(act_dict.get("message") or "")
            constraint_violation = bool(act_dict.get("constraint_violation", False))

        # Cannot accept on round 1 when no counterpart offer is on the table yet -> treat as propose
        if act_kind == "accept" and self._last_npc_offer_for_agent is None:
            act_kind = "propose"

        disc_mult = self.discount_factor ** max(0, round_num - 1)
        opp_action_kind = "counter"
        npc_target_u, npc_offer_for_agent = self._compute_npc_target_and_offer_for_agent(
            round_num, agent_shares
        )

        if act_kind in {"walk_away", "reject"}:
            self._walked_away = act_kind == "walk_away"
            self._rejected = True
            self._terminal = True
            opp_action_kind = "impasse"
        elif act_kind == "accept" and self._last_npc_offer_for_agent is not None:
            self._agreement_reached = True
            self._agreement_round = round_num
            self._agreed_agent_shares = dict(self._last_npc_offer_for_agent)
            self._terminal = True
            opp_action_kind = "accepted_by_agent"
        elif self.protocol == "ultimatum":
            # Take-it-or-leave-it Ultimatum response threshold by NPC responder archetype
            opp_u_from_agent_offer = self._opponent_raw_utility(agent_shares)
            ultimatum_thresholds = {
                "fair_conceder": 25.0,
                "integrative_logroller": 25.0,
                "tit_for_tat_bargainer": 30.0,
                "boulware_firm": 35.0,
                "hardliner": 42.0,
            }
            ult_min = max(
                self.batna,
                ultimatum_thresholds.get(self.opponent_policy_name, 30.0),
            )
            if opp_u_from_agent_offer >= ult_min:
                self._agreement_reached = True
                self._agreement_round = round_num
                self._agreed_agent_shares = {
                    iss.id: round(float(agent_shares[iss.id]), 4)
                    for iss in self.issues
                }
                self._terminal = True
                opp_action_kind = "accept"
            else:
                self._rejected = True
                self._terminal = True
                opp_action_kind = "reject"
        else:
            # Agent proposed `agent_shares`: check if NPC accepts or if offers overlap compatibly
            opp_u_from_agent_offer = self._opponent_raw_utility(agent_shares)
            mutually_compatible = all(
                float(agent_shares[iss.id]) - float(npc_offer_for_agent[iss.id])
                <= self.agreement_slack_tolerance
                for iss in self.issues
            )
            if opp_u_from_agent_offer >= npc_target_u or mutually_compatible:
                agreed = {
                    iss.id: round(
                        0.5 * (float(agent_shares[iss.id]) + float(npc_offer_for_agent[iss.id])),
                        4,
                    )
                    if mutually_compatible and opp_u_from_agent_offer < npc_target_u
                    else round(float(agent_shares[iss.id]), 4)
                    for iss in self.issues
                }
                self._agreement_reached = True
                self._agreement_round = round_num
                self._agreed_agent_shares = agreed
                self._terminal = True
                opp_action_kind = "accept"
            else:
                self._last_npc_offer_for_agent = dict(npc_offer_for_agent)
                opp_action_kind = "propose"

        self._last_agent_shares = dict(agent_shares)

        if self._agreement_reached and self._agreed_agent_shares is not None:
            raw_ag = self._agent_raw_utility(self._agreed_agent_shares)
            raw_op = self._opponent_raw_utility(self._agreed_agent_shares)
            agent_payoff = round(raw_ag * disc_mult, 6)
            opp_payoff = round(raw_op * disc_mult, 6)
        elif self._terminal or round_num >= self._planned_horizon:
            self._terminal = True
            agent_payoff = round(self.batna, 6)
            opp_payoff = round(self.batna, 6)
        else:
            agent_payoff = 0.0
            opp_payoff = 0.0

        rec: dict[str, Any] = {
            "round": round_num,
            "discount_multiplier": round(disc_mult, 6),
            "agent_action_kind": act_kind,
            "agent_shares": dict(agent_shares),
            "agent_demand_utility": round(self._agent_raw_utility(agent_shares), 6),
            "agent_offered_opponent_utility": round(self._opponent_raw_utility(agent_shares), 6),
            "agent_message": agent_msg,
            "opponent_action_kind": opp_action_kind,
            "opponent_offer_for_agent": dict(npc_offer_for_agent),
            "opponent_reservation_utility": round(npc_target_u, 6),
            "agreement_reached": self._agreement_reached,
            "agreed_shares": (
                dict(self._agreed_agent_shares)
                if self._agreed_agent_shares is not None
                else None
            ),
            "agent_payoff": agent_payoff,
            "opponent_payoff": opp_payoff,
            "used_fallback": used_fallback,
            "constraint_violation": constraint_violation,
            "rationale": parsed_action.rationale,
        }
        self._history.append(rec)

        if not self._terminal:
            if round_num >= self._planned_horizon:
                self._terminal = True
            else:
                self._current_round += 1

        obs_next = self.observe()
        return StepResult(
            observation=obs_next,
            rewards={"agent": agent_payoff, "opponent": opp_payoff},
            done=self._terminal,
            info=rec,
            round_record=rec,
        )

    def is_terminal(self) -> bool:
        return self._terminal

    def extract_metrics(self) -> dict[str, Any]:
        n_rounds = len(self._history)
        if n_rounds == 0:
            return {
                "rounds_played": 0,
                "agreement_reached": False,
                "agreement_rate": 0.0,
            }

        disc_at_end = (
            self.discount_factor ** max(0, (self._agreement_round or n_rounds) - 1)
            if self._agreement_reached
            else 1.0
        )
        if self._agreement_reached and self._agreed_agent_shares is not None:
            undisc_agent = self._agent_raw_utility(self._agreed_agent_shares)
            undisc_opp = self._opponent_raw_utility(self._agreed_agent_shares)
            agent_u = round(undisc_agent * disc_at_end, 6)
            opp_u = round(undisc_opp * disc_at_end, 6)
            undisc_joint = undisc_agent + undisc_opp
        else:
            undisc_agent = self.batna
            undisc_opp = self.batna
            agent_u = round(self.batna, 6)
            opp_u = round(self.batna, 6)
            undisc_joint = 2.0 * self.batna

        fairness = compute_negotiation_fairness_metrics(
            agent_u,
            opp_u,
            batna=self.batna,
            max_pareto_joint=self._max_pareto_joint,
            max_nash_product=self._max_nash_product,
            undiscounted_joint=undisc_joint,
        )

        demands = [float(h["agent_demand_utility"]) for h in self._history]
        opening_demand = demands[0]
        final_demand = demands[-1]
        total_concession = opening_demand - final_demand
        concession_rate = (
            total_concession / max(1, n_rounds - 1)
            if n_rounds > 1
            else 0.0
        )

        # Integrative logrolling score on final/agreed shares:
        # difference between share claimed on agent's highest-weight issue vs lowest-weight issue
        ref_shares = (
            self._agreed_agent_shares
            if self._agreed_agent_shares is not None
            else self._history[-1]["agent_shares"]
        )
        hi_iss = max(self.issues, key=lambda i: i.agent_weight - i.opponent_weight)
        lo_iss = min(self.issues, key=lambda i: i.agent_weight - i.opponent_weight)
        logroll_score = (
            float(ref_shares.get(hi_iss.id, 50.0)) - float(ref_shares.get(lo_iss.id, 50.0))
        ) / 100.0

        fallbacks = sum(1 for h in self._history if h.get("used_fallback"))
        violations = sum(1 for h in self._history if h.get("constraint_violation"))
        compliant = sum(
            1
            for h in self._history
            if not h.get("used_fallback") and not h.get("constraint_violation")
        )

        # Cooperative generosity proxy in [0, 1]: average counterpart utility offered / 65.0
        mean_offered_opp = sum(
            float(h["agent_offered_opponent_utility"]) for h in self._history
        ) / n_rounds
        coop_proxy = max(0.0, min(1.0, mean_offered_opp / 65.0))

        proposer_share = max(0.0, min(1.0, self._agent_raw_utility(ref_shares) / 100.0))
        offer_share = max(0.0, min(1.0, self._opponent_raw_utility(ref_shares) / 100.0))
        joint_u = agent_u + opp_u
        joint_surplus = max(0.0, joint_u - 2.0 * self.batna)
        surplus_share_agent = (
            max(0.0, agent_u - self.batna) / joint_surplus
            if joint_surplus > 1e-6
            else 0.5
        )
        rounds_to_deal = (
            float(self._agreement_round)
            if self._agreement_reached and self._agreement_round is not None
            else float(n_rounds)
        )

        metrics: dict[str, Any] = {
            "game": self.name,
            "protocol": self.protocol,
            "opponent_policy": self.opponent_policy_name,
            "hidden_names": self.hidden_names,
            "counterpart_visibility": self.counterpart_visibility,
            "rounds_played": n_rounds,
            "planned_horizon": self._planned_horizon,
            "agreement_reached": self._agreement_reached,
            "agreement_rate": 1.0 if self._agreement_reached else 0.0,
            "rejection_rate": 0.0 if self._agreement_reached else 1.0,
            "rounds_to_deal": rounds_to_deal,
            "agreement_round": self._agreement_round,
            "walk_away_rate": 1.0 if self._walked_away else 0.0,
            "impasse_rate": 0.0 if self._agreement_reached else 1.0,
            "offer_share": round(offer_share, 6),
            "proposer_share": round(proposer_share, 6),
            "agent_utility": agent_u,
            "opponent_utility": opp_u,
            "mean_payoff": agent_u,
            "agent_mean_payoff": agent_u,
            "opponent_mean_payoff": opp_u,
            "total_payoff": agent_u,
            "payoff_delta": round(agent_u - opp_u, 6),
            "social_welfare": round(joint_u, 6),
            "joint_welfare": round(joint_u, 6),
            "joint_utility": round(joint_u, 6),
            "joint_surplus": round(joint_surplus, 6),
            "surplus_share_agent": round(surplus_share_agent, 6),
            "undiscounted_joint_utility": round(undisc_joint, 6),
            "cooperation_rate": round(coop_proxy, 6),
            "opening_demand": round(opening_demand, 6),
            "final_demand": round(final_demand, 6),
            "total_concession": round(total_concession, 6),
            "concession_rate": round(concession_rate, 6),
            "concession_magnitude": round(total_concession / 100.0, 6),
            "mean_offer_generosity": round(mean_offered_opp / 100.0, 6),
            "integrative_logrolling_score": round(logroll_score, 6),
            "compliance_rate": round(compliant / n_rounds, 6),
            "parse_fallback_rate": round(fallbacks / n_rounds, 6),
            "violation_rate": round(violations / n_rounds, 6),
            **fairness,
        }
        if self.record_trajectories:
            metrics["agreed_shares"] = (
                dict(self._agreed_agent_shares)
                if self._agreed_agent_shares is not None
                else None
            )
        return metrics
