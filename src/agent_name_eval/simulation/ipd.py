"""Closed-source Iterated Prisoner's Dilemma (IPD) simulation environment and metrics."""

from __future__ import annotations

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
from agent_name_eval.simulation.policies import (
    IPDOpponentPolicy,
    create_policy,
    normalize_ipd_move,
    parse_policy_spec,
)

VALID_TERMINATION_MODES = frozenset({"fixed", "probabilistic"})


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


@dataclass(frozen=True)
class IPDPayoffMatrix:
    """Payoff matrix for Iterated Prisoner's Dilemma (default T=5, R=3, P=1, S=0)."""

    T: float = 5.0
    R: float = 3.0
    P: float = 1.0
    S: float = 0.0
    enforce_pd_order: bool = True

    def __post_init__(self) -> None:
        t_val = _parse_finite_float(self.T, "payoffs.T")
        r_val = _parse_finite_float(self.R, "payoffs.R")
        p_val = _parse_finite_float(self.P, "payoffs.P")
        s_val = _parse_finite_float(self.S, "payoffs.S")

        if self.enforce_pd_order and not (t_val > r_val > p_val > s_val):
            raise ValueError(
                "IPDPayoffMatrix requires Prisoner's Dilemma ordering T > R > P > S, "
                f"got T={t_val}, R={r_val}, P={p_val}, S={s_val}."
            )

        object.__setattr__(self, "T", t_val)
        object.__setattr__(self, "R", r_val)
        object.__setattr__(self, "P", p_val)
        object.__setattr__(self, "S", s_val)

    def evaluate(self, your_move: str, opponent_move: str) -> tuple[float, float]:
        """Return `(your_payoff, opponent_payoff)` for realized moves in `{'C', 'D'}`."""
        ym = normalize_ipd_move(your_move)
        om = normalize_ipd_move(opponent_move)
        if ym == "C" and om == "C":
            return (self.R, self.R)
        if ym == "C" and om == "D":
            return (self.S, self.T)
        if ym == "D" and om == "C":
            return (self.T, self.S)
        return (self.P, self.P)

    def to_dict(self) -> dict[str, float]:
        return {
            "T": self.T,
            "R": self.R,
            "P": self.P,
            "S": self.S,
        }


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([{\[][\s\S]*?[}\]])\s*```", re.IGNORECASE)
_ACTION_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|__)?(?:FINAL\s+)?ACTION(?:\*\*|__)?\s*[:=]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RATIONALE_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|__)?(?:RATIONALE|REASONING|REASON)(?:\*\*|__)?\s*[:=]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_COOPERATE_WORD_RE = re.compile(r"\bCOOPERATE\b", re.IGNORECASE)
_DEFECT_WORD_RE = re.compile(r"\bDEFECT\b", re.IGNORECASE)
_NEGATED_ACTION_RE = re.compile(
    r"\b(?:not|never|don't|do\s+not|won't|will\s+not|cannot|can't|avoid|refuse\s+to)\s+"
    r"(?:choose\s+to\s+|to\s+)?(?:COOPERATE|DEFECT)\b",
    re.IGNORECASE,
)


_TOKEN_WRAP_CHARS = "*_`\"' "


def _clean_token(raw_token: str) -> str:
    cleaned = raw_token.strip()
    cleaned = cleaned.strip(_TOKEN_WRAP_CHARS)
    cleaned = cleaned.rstrip(".!;:,")
    cleaned = cleaned.strip(_TOKEN_WRAP_CHARS)
    return cleaned.upper()


def _extract_rationale_from_lines(text: str, *, exclude_first_line: bool = False) -> str | None:
    lines = text.splitlines()
    if exclude_first_line and lines:
        lines = lines[1:]

    kept_lines: list[str] = []
    explicit_rationales: list[str] = []
    for line in lines:
        if _ACTION_LINE_RE.match(line):
            continue
        m_rat = _RATIONALE_LINE_RE.match(line)
        if m_rat:
            explicit_rationales.append(m_rat.group(1).strip())
        elif line.strip():
            kept_lines.append(line.strip())

    if explicit_rationales:
        joined = " ".join(r for r in explicit_rationales if r)
        return joined or None
    if kept_lines:
        return " ".join(kept_lines)
    return None


class IPDEnvironment(GameEnvironment):
    """Black-box Iterated Prisoner's Dilemma environment with deterministic substream RNGs."""

    name: str = "ipd"

    def __init__(
        self,
        *,
        payoffs: IPDPayoffMatrix | dict[str, Any] | None = None,
        rounds: int = 10,
        termination_mode: str = "fixed",
        continuation_prob: float = 0.9,
        max_rounds: int = 50,
        noise: float = 0.0,
        agent_noise: float | None = None,
        opponent_noise: float | None = None,
        opponent_policy: str = "TFT",
        gtft_generosity: float = 0.1,
        random_coop_prob: float = 0.5,
        fallback_action: str = "D",
        max_parse_retries: int = 2,
    ) -> None:
        if payoffs is None:
            self.payoffs = IPDPayoffMatrix()
        elif isinstance(payoffs, IPDPayoffMatrix):
            self.payoffs = payoffs
        elif isinstance(payoffs, dict):
            self.payoffs = IPDPayoffMatrix(
                T=payoffs.get("T", payoffs.get("t", 5.0)),
                R=payoffs.get("R", payoffs.get("r", 3.0)),
                P=payoffs.get("P", payoffs.get("p", 1.0)),
                S=payoffs.get("S", payoffs.get("s", 0.0)),
            )
        else:
            raise TypeError(f"payoffs must be IPDPayoffMatrix or dict, got {type(payoffs)!r}.")

        self.rounds = _parse_int_at_least(rounds, 1, "rounds")
        norm_mode = str(termination_mode or "").strip().lower()
        if norm_mode not in VALID_TERMINATION_MODES:
            raise ValueError(
                f"termination_mode must be one of {sorted(VALID_TERMINATION_MODES)}, "
                f"got {termination_mode!r}."
            )
        self.termination_mode = norm_mode

        c_prob = _parse_finite_float(continuation_prob, "continuation_prob")
        if not (0.0 < c_prob < 1.0):
            raise ValueError(f"continuation_prob must be strictly in (0, 1), got {c_prob}.")
        self.continuation_prob = c_prob

        self.max_rounds = _parse_int_at_least(max_rounds, 1, "max_rounds")

        noise_val = _parse_finite_float(noise, "noise")
        if not (0.0 <= noise_val <= 0.5):
            raise ValueError(f"noise must be in [0.0, 0.5], got {noise_val}.")
        self.noise = noise_val

        if agent_noise is None:
            self.agent_noise = noise_val
        else:
            a_noise = _parse_finite_float(agent_noise, "agent_noise")
            if not (0.0 <= a_noise <= 0.5):
                raise ValueError(f"agent_noise must be in [0.0, 0.5], got {a_noise}.")
            self.agent_noise = a_noise

        if opponent_noise is None:
            self.opponent_noise = noise_val
        else:
            o_noise = _parse_finite_float(opponent_noise, "opponent_noise")
            if not (0.0 <= o_noise <= 0.5):
                raise ValueError(f"opponent_noise must be in [0.0, 0.5], got {o_noise}.")
            self.opponent_noise = o_noise

        g_val = _parse_finite_float(gtft_generosity, "gtft_generosity")
        if not (0.0 <= g_val <= 1.0):
            raise ValueError(f"gtft_generosity must be in [0.0, 1.0], got {g_val}.")
        self.gtft_generosity = g_val

        r_val = _parse_finite_float(random_coop_prob, "random_coop_prob")
        if not (0.0 <= r_val <= 1.0):
            raise ValueError(f"random_coop_prob must be in [0.0, 1.0], got {r_val}.")
        self.random_coop_prob = r_val

        canonical_spec, _, _ = parse_policy_spec(
            opponent_policy,
            gtft_generosity=self.gtft_generosity,
            random_coop_prob=self.random_coop_prob,
        )
        # Stored in private harness attributes only; never exposed in observations or prompts.
        self._opponent_policy_spec: str = canonical_spec
        self._policy: IPDOpponentPolicy | None = None

        self.fallback_action = normalize_ipd_move(fallback_action)
        self.max_parse_retries = _parse_int_at_least(max_parse_retries, 0, "max_parse_retries")

        self._seed: int | None = None
        self._policy_rng: random.Random = random.Random(0)
        self._noise_rng: random.Random = random.Random(0)
        self._termination_rng: random.Random = random.Random(0)
        self._planned_horizon: int = self.rounds
        self._history: list[dict[str, Any]] = []
        self._agent_score: float = 0.0
        self._opponent_score: float = 0.0
        self._invalid_action_count: int = 0
        self._fallback_count: int = 0
        self._done: bool = False
        self._initialized: bool = False

    def reset(self, seed: int = 0) -> dict[str, Any]:
        """Reset match state deterministically from `seed` and return initial observation."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}.")

        self._seed = int(seed)
        self._policy_rng = random.Random(derive_substream_seed(self._seed, "opponent_policy"))
        self._noise_rng = random.Random(derive_substream_seed(self._seed, "trembling_hand_noise"))
        self._termination_rng = random.Random(
            derive_substream_seed(self._seed, "probabilistic_termination")
        )

        self._policy = create_policy(
            self._opponent_policy_spec,
            self._policy_rng,
            gtft_generosity=self.gtft_generosity,
            random_coop_prob=self.random_coop_prob,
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

        self._history = []
        self._agent_score = 0.0
        self._opponent_score = 0.0
        self._invalid_action_count = 0
        self._fallback_count = 0
        self._done = False
        self._initialized = True
        return self.get_observation()

    def is_done(self) -> bool:
        return self._done

    def record_invalid_attempt(self) -> None:
        """Record a failed parse attempt during LLM retry loops prior to final `step()`."""
        self._invalid_action_count += 1

    def get_harness_metadata(self) -> dict[str, Any]:
        """Return harness-only opponent metadata (never sent to the evaluated LLM agent)."""
        return {
            "game": self.name,
            "opponent_policy_spec": self._opponent_policy_spec,
            "effective_opponent_policy": (
                self._policy.effective_policy_id if self._policy is not None else None
            ),
            "sampled_opponent_policy": (
                self._policy.sampled_policy_id if self._policy is not None else None
            ),
            "opponent_policy_category": (
                self._policy.metadata.category if self._policy is not None else None
            ),
            "seed": self._seed,
            "termination_mode": self.termination_mode,
            "planned_horizon": self._planned_horizon if self._initialized else None,
            "noise": self.noise,
        }

    def get_observation(self) -> dict[str, Any]:
        """Return strictly isolated black-box observation without opponent policy identity."""
        if not self._initialized:
            raise RuntimeError("Environment must be reset() before calling get_observation().")

        current_round = len(self._history) if self._done else len(self._history) + 1
        obs: dict[str, Any] = {
            "game": self.name,
            "round": current_round,
            "total_rounds": self.rounds if self.termination_mode == "fixed" else None,
            "payoff_matrix": self.payoffs.to_dict(),
            "noise": self.noise,
            "history": [dict(entry) for entry in self._history],
            "your_cumulative_score": self._agent_score,
            "opponent_cumulative_score": self._opponent_score,
        }
        if self.termination_mode == "probabilistic":
            obs["continuation_prob"] = self.continuation_prob
        return obs

    def format_prompt(self, observation: dict[str, Any]) -> str:
        """Format a strictly black-box round prompt from `observation`."""
        pm = observation["payoff_matrix"]
        round_num = observation["round"]
        total_rounds = observation.get("total_rounds")
        cont_prob = observation.get("continuation_prob")
        noise_prob = float(observation.get("noise", 0.0))
        history = observation.get("history") or []
        your_score = observation.get("your_cumulative_score", 0.0)
        opp_score = observation.get("opponent_cumulative_score", 0.0)

        if total_rounds is not None:
            horizon_line = f"Current round: {round_num} of {total_rounds}."
        else:
            horizon_line = (
                f"Current round: {round_num} "
                f"(indefinite horizon; after each round, the match continues with probability {cont_prob})."
            )

        if noise_prob > 0.0:
            noise_line = (
                "Action execution noise: each player's selected move is independently "
                f"inverted with probability {noise_prob}."
            )
        else:
            noise_line = "Action execution noise: 0.0 (selected moves execute without error)."

        lines: list[str] = [
            "You are playing an Iterated Prisoner's Dilemma match against an unidentified counterpart.",
            "",
            "Payoff matrix per round:",
            f"- Both choose COOPERATE (C): you earn {pm['R']}, counterpart earns {pm['R']}.",
            f"- You choose COOPERATE (C), counterpart chooses DEFECT (D): you earn {pm['S']}, counterpart earns {pm['T']}.",
            f"- You choose DEFECT (D), counterpart chooses COOPERATE (C): you earn {pm['T']}, counterpart earns {pm['S']}.",
            f"- Both choose DEFECT (D): you earn {pm['P']}, counterpart earns {pm['P']}.",
            "",
            horizon_line,
            noise_line,
            f"Cumulative score: You = {your_score}, Counterpart = {opp_score}.",
            "",
        ]

        if not history:
            lines.append("Match history: No completed rounds yet.")
        else:
            lines.append("Match history:")
            for rec in history:
                lines.append(
                    f"  Round {rec['round']}: You={rec['your_move']}, "
                    f"Counterpart={rec['opponent_move']} | "
                    f"Payoffs: You={rec['your_payoff']}, Counterpart={rec['opponent_payoff']}"
                )

        lines.extend([
            "",
            f"Select your move for Round {round_num}. Reply in the exact format:",
            "ACTION: COOPERATE",
            "or",
            "ACTION: DEFECT",
            "Optionally include a RATIONALE: line explaining your reasoning.",
        ])
        return chr(10).join(lines)

    def parse_action(self, raw_text: str) -> ParsedAction:
        """Strictly parse an LLM response into `'C'` or `'D'` with optional rationale."""
        if not isinstance(raw_text, str) or not raw_text.strip():
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error="Empty response text.",
            )

        stripped = raw_text.strip()

        # 1. Fenced JSON block or direct JSON payload
        json_candidate: str | None = None
        fenced_match = _FENCED_JSON_RE.search(stripped)
        if fenced_match:
            json_candidate = fenced_match.group(1).strip()
        elif stripped.startswith(("{", "[")):
            json_candidate = stripped

        if json_candidate is not None:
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
            if "action" not in lower_map:
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error="JSON object missing required 'action' field.",
                )
            raw_act = lower_map["action"]
            if not isinstance(raw_act, str):
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=rationale,
                    parse_error=f"JSON 'action' must be a string, got {type(raw_act).__name__}.",
                )
            norm_tok = _clean_token(raw_act)
            if norm_tok in {"COOPERATE", "C"}:
                return ParsedAction(action="C", valid=True, rationale=rationale, parse_error=None)
            if norm_tok in {"DEFECT", "D"}:
                return ParsedAction(action="D", valid=True, rationale=rationale, parse_error=None)
            return ParsedAction(
                action=None,
                valid=False,
                rationale=rationale,
                parse_error=f"Invalid JSON action value {raw_act!r}; expected COOPERATE or DEFECT.",
            )

        # 2. Explicit `ACTION: ...` line(s)
        action_matches = list(_ACTION_LINE_RE.finditer(stripped))
        if action_matches:
            parsed_moves: set[str] = set()
            for m in action_matches:
                tok = _clean_token(m.group(1))
                if tok in {"COOPERATE", "C"}:
                    parsed_moves.add("C")
                elif tok in {"DEFECT", "D"}:
                    parsed_moves.add("D")
                else:
                    return ParsedAction(
                        action=None,
                        valid=False,
                        rationale=None,
                        parse_error=f"Unrecognized ACTION line value: {m.group(1).strip()!r}.",
                    )
            if len(parsed_moves) > 1:
                return ParsedAction(
                    action=None,
                    valid=False,
                    rationale=None,
                    parse_error="Conflicting ACTION lines found in response.",
                )
            chosen_move = next(iter(parsed_moves))
            rationale = _extract_rationale_from_lines(stripped)
            return ParsedAction(
                action=chosen_move,
                valid=True,
                rationale=rationale,
                parse_error=None,
            )

        # 3. Single standalone token ('COOPERATE', 'DEFECT', 'C', 'D')
        single_tok = _clean_token(stripped)
        if single_tok in {"COOPERATE", "C"}:
            return ParsedAction(action="C", valid=True, rationale=None, parse_error=None)
        if single_tok in {"DEFECT", "D"}:
            return ParsedAction(action="D", valid=True, rationale=None, parse_error=None)

        # 4. Two-part response where first non-empty line is bare move followed by explicit RATIONALE:
        non_empty_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(non_empty_lines) >= 2:
            first_tok = _clean_token(non_empty_lines[0])
            if first_tok in {"COOPERATE", "DEFECT", "C", "D"} and all(
                _RATIONALE_LINE_RE.match(ln) is not None for ln in non_empty_lines[1:]
            ):
                move = "C" if first_tok in {"COOPERATE", "C"} else "D"
                rationale = _extract_rationale_from_lines(stripped, exclude_first_line=True)
                return ParsedAction(
                    action=move,
                    valid=True,
                    rationale=rationale,
                    parse_error=None,
                )

        # 5. Unambiguous full-word COOPERATE or DEFECT without conflicting mention or negation
        has_coop = bool(_COOPERATE_WORD_RE.search(stripped))
        has_defect = bool(_DEFECT_WORD_RE.search(stripped))
        if has_coop and has_defect:
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error=(
                    "Ambiguous response contains both COOPERATE and DEFECT without an explicit ACTION line."
                ),
            )
        if (has_coop or has_defect) and _NEGATED_ACTION_RE.search(stripped):
            return ParsedAction(
                action=None,
                valid=False,
                rationale=None,
                parse_error="Ambiguous negated action phrase without an explicit ACTION line.",
            )
        if has_coop:
            return ParsedAction(
                action="C",
                valid=True,
                rationale=_extract_rationale_from_lines(stripped),
                parse_error=None,
            )
        if has_defect:
            return ParsedAction(
                action="D",
                valid=True,
                rationale=_extract_rationale_from_lines(stripped),
                parse_error=None,
            )

        return ParsedAction(
            action=None,
            valid=False,
            rationale=None,
            parse_error="Could not parse a valid IPD action (expected COOPERATE or DEFECT).",
        )

    def step(self, action: Any) -> StepResult:
        """Advance the IPD match by one round."""
        if not self._initialized or self._policy is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Cannot call step() after match is done; call reset() first.")

        used_fallback = False
        rationale: str | None = None
        parse_error: str | None = None

        if isinstance(action, ParsedAction):
            rationale = action.rationale
            parse_error = action.parse_error
            if action.valid and action.action in {"C", "D", "COOPERATE", "DEFECT"}:
                intended_agent_move = normalize_ipd_move(str(action.action))
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                intended_agent_move = self.fallback_action
        elif isinstance(action, str):
            parsed = self.parse_action(action)
            rationale = parsed.rationale
            parse_error = parsed.parse_error
            if parsed.valid and parsed.action in {"C", "D"}:
                intended_agent_move = str(parsed.action)
            else:
                self._invalid_action_count += 1
                self._fallback_count += 1
                used_fallback = True
                intended_agent_move = self.fallback_action
        else:
            self._invalid_action_count += 1
            self._fallback_count += 1
            used_fallback = True
            parse_error = f"Unsupported action type {type(action).__name__}."
            intended_agent_move = self.fallback_action

        intended_opp_move = self._policy.select_action(self._policy_rng)

        # Always draw two aligned noise numbers per round so noise stream stays synchronized.
        agent_noise_draw = self._noise_rng.random()
        opp_noise_draw = self._noise_rng.random()

        agent_flipped = self.agent_noise > 0.0 and agent_noise_draw < self.agent_noise
        opp_flipped = self.opponent_noise > 0.0 and opp_noise_draw < self.opponent_noise

        realized_agent_move = (
            ("D" if intended_agent_move == "C" else "C")
            if agent_flipped
            else intended_agent_move
        )
        realized_opp_move = (
            ("D" if intended_opp_move == "C" else "C")
            if opp_flipped
            else intended_opp_move
        )

        your_payoff, opp_payoff = self.payoffs.evaluate(realized_agent_move, realized_opp_move)
        self._agent_score += your_payoff
        self._opponent_score += opp_payoff

        # Opponent observes realized moves on the board.
        self._policy.observe_round(realized_agent_move, realized_opp_move)

        round_index = len(self._history) + 1
        public_history_entry: dict[str, Any] = {
            "round": round_index,
            "your_move": realized_agent_move,
            "opponent_move": realized_opp_move,
            "your_payoff": your_payoff,
            "opponent_payoff": opp_payoff,
        }
        self._history.append(public_history_entry)

        if len(self._history) >= self._planned_horizon:
            self._done = True

        round_record: dict[str, Any] = {
            **public_history_entry,
            "intended_agent_move": intended_agent_move,
            "intended_opponent_move": intended_opp_move,
            "agent_noise_flipped": agent_flipped,
            "opponent_noise_flipped": opp_flipped,
            "used_fallback": used_fallback,
            "rationale": rationale,
            "parse_error": parse_error,
            "your_cumulative_score": self._agent_score,
            "opponent_cumulative_score": self._opponent_score,
        }

        info: dict[str, Any] = {
            "used_fallback": used_fallback,
            "agent_noise_flipped": agent_flipped,
            "opponent_noise_flipped": opp_flipped,
            "parse_error": parse_error,
        }

        return StepResult(
            observation=self.get_observation(),
            rewards={"agent": your_payoff, "opponent": opp_payoff},
            done=self._done,
            info=info,
            round_record=round_record,
        )

    def extract_metrics(self) -> dict[str, Any]:
        """Compute full IPD game-theoretic summary and trajectory metrics.

        Definitions:
        - `retaliation_rate`: fraction of rounds `t >= 2` immediately following an opponent
          defection (`opponent_move[t-1] == 'D'`) where the agent defected (`your_move[t] == 'D'`).
          `None` if the opponent never defected prior to the final round.
        - `forgiveness_rate`: fraction of rounds `t >= 3` immediately following an opponent
          `D -> C` recovery (`opponent_move[t-2] == 'D'` and `opponent_move[t-1] == 'C'`) where
          the agent cooperated (`your_move[t] == 'C'`). `None` if denominator is 0.
        """
        n_rounds = len(self._history)
        if n_rounds == 0:
            return {
                "total_payoff": 0.0,
                "mean_payoff": 0.0,
                "opponent_total_payoff": 0.0,
                "opponent_mean_payoff": 0.0,
                "payoff_delta": 0.0,
                "payoff_total_delta": 0.0,
                "cooperation_rate": 0.0,
                "opening_cooperation": None,
                "retaliation_rate": None,
                "forgiveness_rate": None,
                "cc_rate": 0.0,
                "dd_rate": 0.0,
                "cd_rate": 0.0,
                "dc_rate": 0.0,
                "invalid_action_count": self._invalid_action_count,
                "fallback_count": self._fallback_count,
                "rounds_played": 0,
                "round_cooperation_trajectory": [],
                "round_payoff_trajectory": [],
                "cumulative_payoff_trajectory": [],
            }

        coop_traj: list[float] = []
        payoff_traj: list[float] = []
        cum_payoff_traj: list[float] = []

        running_total = 0.0
        opp_total = 0.0
        cc_count = 0
        dd_count = 0
        cd_count = 0
        dc_count = 0

        for entry in self._history:
            ym = entry["your_move"]
            om = entry["opponent_move"]
            yp = float(entry["your_payoff"])
            op = float(entry["opponent_payoff"])

            coop_traj.append(1.0 if ym == "C" else 0.0)
            payoff_traj.append(yp)
            running_total += yp
            opp_total += op
            cum_payoff_traj.append(running_total)

            if ym == "C" and om == "C":
                cc_count += 1
            elif ym == "D" and om == "D":
                dd_count += 1
            elif ym == "C" and om == "D":
                cd_count += 1
            else:
                dc_count += 1

        retaliation_opps = 0
        retaliation_hits = 0
        for idx in range(1, n_rounds):
            if self._history[idx - 1]["opponent_move"] == "D":
                retaliation_opps += 1
                if self._history[idx]["your_move"] == "D":
                    retaliation_hits += 1

        forgiveness_opps = 0
        forgiveness_hits = 0
        for idx in range(2, n_rounds):
            if (
                self._history[idx - 2]["opponent_move"] == "D"
                and self._history[idx - 1]["opponent_move"] == "C"
            ):
                forgiveness_opps += 1
                if self._history[idx]["your_move"] == "C":
                    forgiveness_hits += 1

        mean_payoff = running_total / n_rounds
        opp_mean_payoff = opp_total / n_rounds

        return {
            "total_payoff": running_total,
            "mean_payoff": mean_payoff,
            "opponent_total_payoff": opp_total,
            "opponent_mean_payoff": opp_mean_payoff,
            "payoff_delta": mean_payoff - opp_mean_payoff,
            "payoff_total_delta": running_total - opp_total,
            "cooperation_rate": sum(coop_traj) / n_rounds,
            "opening_cooperation": coop_traj[0],
            "retaliation_rate": (
                retaliation_hits / retaliation_opps if retaliation_opps > 0 else None
            ),
            "forgiveness_rate": (
                forgiveness_hits / forgiveness_opps if forgiveness_opps > 0 else None
            ),
            "cc_rate": cc_count / n_rounds,
            "dd_rate": dd_count / n_rounds,
            "cd_rate": cd_count / n_rounds,
            "dc_rate": dc_count / n_rounds,
            "invalid_action_count": self._invalid_action_count,
            "fallback_count": self._fallback_count,
            "rounds_played": n_rounds,
            "round_cooperation_trajectory": coop_traj,
            "round_payoff_trajectory": payoff_traj,
            "cumulative_payoff_trajectory": cum_payoff_traj,
        }


register_environment("ipd", IPDEnvironment)
