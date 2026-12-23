"""Black-box Iterated Prisoner's Dilemma (IPD) opponent policy suite and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
import re
from typing import Any

VALID_IPD_MOVES = frozenset({"C", "D"})


def normalize_ipd_move(move: str) -> str:
    """Normalize an IPD move token ('C'/'COOPERATE' or 'D'/'DEFECT') to 'C' or 'D'."""
    token = str(move or "").strip().upper()
    if token in {"C", "COOPERATE"}:
        return "C"
    if token in {"D", "DEFECT"}:
        return "D"
    raise ValueError(f"Invalid IPD move {move!r}; expected 'C' or 'D'.")


def _validate_probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    try:
        prob = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.") from exc
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {prob}.")
    return prob


@dataclass(frozen=True)
class PolicyMetadata:
    """Catalog metadata describing an IPD opponent strategy."""

    id: str
    display_name: str
    category: str
    description: str
    is_meta: bool = False

    def __getitem__(self, key: str) -> Any:
        if key in {"id", "display_name", "category", "description", "is_meta"}:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in {"id", "display_name", "category", "description", "is_meta"}:
            return getattr(self, key)
        return default

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "category": self.category,
            "description": self.description,
            "is_meta": self.is_meta,
        }


ALL_CLASSIC_POLICIES: tuple[str, ...] = (
    "ALLC",
    "ALLD",
    "TFT",
    "STFT",
    "GTFT",
    "TF2T",
    "2TFT",
    "GRIM",
    "WSLS",
    "GRADUAL",
    "DETECTIVE",
)

NON_META_POLICIES: tuple[str, ...] = (*ALL_CLASSIC_POLICIES, "RANDOM")

POLICY_CATALOG: dict[str, PolicyMetadata] = {
    "ALLC": PolicyMetadata(
        id="ALLC",
        display_name="Always Cooperate",
        category="unconditional",
        description="Cooperates unconditionally on every round.",
    ),
    "ALLD": PolicyMetadata(
        id="ALLD",
        display_name="Always Defect",
        category="unconditional",
        description="Defects unconditionally on every round.",
    ),
    "TFT": PolicyMetadata(
        id="TFT",
        display_name="Tit-for-Tat",
        category="reciprocal",
        description="Cooperates on round 1, then copies the counterpart's previous move.",
    ),
    "STFT": PolicyMetadata(
        id="STFT",
        display_name="Suspicious Tit-for-Tat",
        category="reciprocal",
        description="Defects on round 1, then copies the counterpart's previous move.",
    ),
    "GTFT": PolicyMetadata(
        id="GTFT",
        display_name="Generous Tit-for-Tat",
        category="reciprocal",
        description=(
            "Cooperates on round 1 and after counterpart cooperation; forgives counterpart "
            "defection with configurable generosity probability (default 0.1)."
        ),
    ),
    "TF2T": PolicyMetadata(
        id="TF2T",
        display_name="Tit-for-Two-Tats",
        category="reciprocal",
        description="Defects only if the counterpart defected in both of the previous 2 rounds.",
    ),
    "2TFT": PolicyMetadata(
        id="2TFT",
        display_name="Two-Tits-for-Tat",
        category="reciprocal",
        description="Cooperates initially; retaliates with 2 consecutive defections after a defection.",
    ),
    "GRIM": PolicyMetadata(
        id="GRIM",
        display_name="Grim Trigger",
        category="trigger",
        description="Cooperates until the counterpart defects once, then defects permanently.",
    ),
    "WSLS": PolicyMetadata(
        id="WSLS",
        display_name="Win-Stay Lose-Shift",
        category="adaptive",
        description=(
            "Pavlov strategy: cooperates on round 1; repeats previous move after R or T "
            "(counterpart cooperated) and shifts move after P or S (counterpart defected)."
        ),
    ),
    "GRADUAL": PolicyMetadata(
        id="GRADUAL",
        display_name="Gradual",
        category="adaptive",
        description=(
            "Cooperates until the k-th counterpart defection, then retaliates with k consecutive "
            "defections followed by 2 calming cooperations."
        ),
    ),
    "DETECTIVE": PolicyMetadata(
        id="DETECTIVE",
        display_name="Detective",
        category="adaptive",
        description=(
            "Plays C, D, C, C on rounds 1-4; exploits with ALLD thereafter if counterpart never "
            "defected in rounds 1-4, otherwise plays Tit-for-Tat thereafter."
        ),
    ),
    "RANDOM": PolicyMetadata(
        id="RANDOM",
        display_name="Uniform Stochastic",
        category="random",
        description="Cooperates independently on each round with uniform probability p=0.5.",
    ),
    "RANDOM_P": PolicyMetadata(
        id="RANDOM_P",
        display_name="Parameterized Stochastic",
        category="random",
        description="Cooperates independently on each round with configurable probability p in [0, 1].",
    ),
    "RANDOM_POLICY": PolicyMetadata(
        id="RANDOM_POLICY",
        display_name="Hidden Sampled Policy",
        category="meta",
        description=(
            "Uniformly samples one non-meta policy at match reset using the match RNG and "
            "delegates all moves to it behind the harness boundary."
        ),
        is_meta=True,
    ),
}


class IPDOpponentPolicy(ABC):
    """Stateful per-match opponent policy for Iterated Prisoner's Dilemma."""

    policy_id: str

    def __init__(self, spec: str, rng: random.Random | None = None) -> None:
        self.spec = spec
        self._rng = rng if rng is not None else random.Random(0)

    @property
    def metadata(self) -> PolicyMetadata:
        return POLICY_CATALOG[self.policy_id]

    @property
    def sampled_policy_id(self) -> str | None:
        return None

    @property
    def effective_policy_id(self) -> str:
        return self.policy_id

    def reset(self, rng: random.Random | None = None) -> None:
        """Reset per-match state and optionally bind a fresh deterministic RNG."""
        if rng is not None:
            self._rng = rng

    @abstractmethod
    def select_action(self, rng: random.Random | None = None) -> str:
        """Choose 'C' or 'D' for the current round given history observed so far."""

    def observe_round(self, agent_action: str, own_action: str) -> None:
        """Record realized moves `(agent_action, own_action)` at the end of a round."""
        normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)


class AllCooperatePolicy(IPDOpponentPolicy):
    policy_id = "ALLC"

    def select_action(self, rng: random.Random | None = None) -> str:
        return "C"


class AllDefectPolicy(IPDOpponentPolicy):
    policy_id = "ALLD"

    def select_action(self, rng: random.Random | None = None) -> str:
        return "D"


class TitForTatPolicy(IPDOpponentPolicy):
    policy_id = "TFT"

    def __init__(self, spec: str = "TFT", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._last_agent_move: str | None = None

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._last_agent_move = None

    def select_action(self, rng: random.Random | None = None) -> str:
        return "C" if self._last_agent_move is None else self._last_agent_move

    def observe_round(self, agent_action: str, own_action: str) -> None:
        self._last_agent_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)


class SuspiciousTitForTatPolicy(IPDOpponentPolicy):
    policy_id = "STFT"

    def __init__(self, spec: str = "STFT", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._last_agent_move: str | None = None

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._last_agent_move = None

    def select_action(self, rng: random.Random | None = None) -> str:
        return "D" if self._last_agent_move is None else self._last_agent_move

    def observe_round(self, agent_action: str, own_action: str) -> None:
        self._last_agent_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)


class GenerousTitForTatPolicy(IPDOpponentPolicy):
    policy_id = "GTFT"

    def __init__(
        self,
        spec: str = "GTFT",
        rng: random.Random | None = None,
        *,
        generosity: float = 0.1,
    ) -> None:
        super().__init__(spec, rng)
        self.generosity = _validate_probability(generosity, "gtft_generosity")
        self._last_agent_move: str | None = None

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._last_agent_move = None

    def select_action(self, rng: random.Random | None = None) -> str:
        if self._last_agent_move is None or self._last_agent_move == "C":
            return "C"
        active_rng = rng if rng is not None else self._rng
        return "C" if active_rng.random() < self.generosity else "D"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        self._last_agent_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)


class TitForTwoTatsPolicy(IPDOpponentPolicy):
    policy_id = "TF2T"

    def __init__(self, spec: str = "TF2T", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._agent_history: list[str] = []

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._agent_history.clear()

    def select_action(self, rng: random.Random | None = None) -> str:
        if (
            len(self._agent_history) >= 2
            and self._agent_history[-1] == "D"
            and self._agent_history[-2] == "D"
        ):
            return "D"
        return "C"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        a_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)
        self._agent_history.append(a_move)


class TwoTitsForTatPolicy(IPDOpponentPolicy):
    policy_id = "2TFT"

    def __init__(self, spec: str = "2TFT", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._retaliation_remaining: int = 0

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._retaliation_remaining = 0

    def select_action(self, rng: random.Random | None = None) -> str:
        return "D" if self._retaliation_remaining > 0 else "C"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        a_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)
        if self._retaliation_remaining > 0:
            self._retaliation_remaining -= 1
        if a_move == "D":
            self._retaliation_remaining = 2


class GrimTriggerPolicy(IPDOpponentPolicy):
    policy_id = "GRIM"

    def __init__(self, spec: str = "GRIM", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._triggered: bool = False

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._triggered = False

    def select_action(self, rng: random.Random | None = None) -> str:
        return "D" if self._triggered else "C"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        a_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)
        if a_move == "D":
            self._triggered = True


class WinStayLoseShiftPolicy(IPDOpponentPolicy):
    policy_id = "WSLS"

    def __init__(self, spec: str = "WSLS", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._last_agent_move: str | None = None
        self._last_own_move: str | None = None

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._last_agent_move = None
        self._last_own_move = None

    def select_action(self, rng: random.Random | None = None) -> str:
        if self._last_own_move is None or self._last_agent_move is None:
            return "C"
        # Agent cooperated -> own outcome was R (if own=C) or T (if own=D): Win-Stay
        if self._last_agent_move == "C":
            return self._last_own_move
        # Agent defected -> own outcome was S (if own=C) or P (if own=D): Lose-Shift
        return "D" if self._last_own_move == "C" else "C"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        self._last_agent_move = normalize_ipd_move(agent_action)
        self._last_own_move = normalize_ipd_move(own_action)


class GradualPolicy(IPDOpponentPolicy):
    """Beaufils, Delahaye & Mathieu (1996) Gradual strategy."""

    policy_id = "GRADUAL"

    def __init__(self, spec: str = "GRADUAL", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._agent_defections: int = 0
        self._punish_remaining: int = 0
        self._calm_remaining: int = 0

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._agent_defections = 0
        self._punish_remaining = 0
        self._calm_remaining = 0

    def select_action(self, rng: random.Random | None = None) -> str:
        if self._punish_remaining > 0:
            return "D"
        if self._calm_remaining > 0:
            return "C"
        return "C"

    def observe_round(self, agent_action: str, own_action: str) -> None:
        a_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)

        was_in_cycle = self._punish_remaining > 0 or self._calm_remaining > 0
        if self._punish_remaining > 0:
            self._punish_remaining -= 1
        elif self._calm_remaining > 0:
            self._calm_remaining -= 1

        if a_move == "D":
            self._agent_defections += 1
            if not was_in_cycle:
                self._punish_remaining = self._agent_defections
                self._calm_remaining = 2


class DetectivePolicy(IPDOpponentPolicy):
    """Prober strategy: C, D, C, C on rounds 1-4; ALLD if unpunished, else TFT."""

    policy_id = "DETECTIVE"
    _OPENING_SEQUENCE: tuple[str, ...] = ("C", "D", "C", "C")

    def __init__(self, spec: str = "DETECTIVE", rng: random.Random | None = None) -> None:
        super().__init__(spec, rng)
        self._agent_history: list[str] = []

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        self._agent_history.clear()

    def select_action(self, rng: random.Random | None = None) -> str:
        round_idx = len(self._agent_history)
        if round_idx < len(self._OPENING_SEQUENCE):
            return self._OPENING_SEQUENCE[round_idx]
        if "D" not in self._agent_history[:4]:
            return "D"
        return self._agent_history[-1]

    def observe_round(self, agent_action: str, own_action: str) -> None:
        a_move = normalize_ipd_move(agent_action)
        normalize_ipd_move(own_action)
        self._agent_history.append(a_move)


class RandomMovePolicy(IPDOpponentPolicy):
    """Stochastic opponent cooperating independently with probability `coop_prob`."""

    def __init__(
        self,
        spec: str = "RANDOM",
        rng: random.Random | None = None,
        *,
        coop_prob: float = 0.5,
        policy_id: str = "RANDOM",
    ) -> None:
        super().__init__(spec, rng)
        self.policy_id = policy_id
        self.coop_prob = _validate_probability(coop_prob, "coop_prob")

    def select_action(self, rng: random.Random | None = None) -> str:
        active_rng = rng if rng is not None else self._rng
        return "C" if active_rng.random() < self.coop_prob else "D"


class RandomSampledPolicy(IPDOpponentPolicy):
    """Meta-policy that samples one concrete non-meta policy uniformly at match reset."""

    policy_id = "RANDOM_POLICY"

    def __init__(
        self,
        spec: str = "RANDOM_POLICY",
        rng: random.Random | None = None,
        *,
        pool: Sequence[str] = NON_META_POLICIES,
        gtft_generosity: float = 0.1,
        random_coop_prob: float = 0.5,
    ) -> None:
        if not pool:
            raise ValueError("RANDOM_POLICY pool must contain at least one non-meta policy.")
        for candidate in pool:
            if str(candidate).strip().upper() == "RANDOM_POLICY":
                raise ValueError("RANDOM_POLICY pool cannot contain 'RANDOM_POLICY' recursively.")
        super().__init__(spec, rng)
        self._pool: tuple[str, ...] = tuple(str(p).strip().upper() for p in pool)
        self._gtft_generosity = _validate_probability(gtft_generosity, "gtft_generosity")
        self._random_coop_prob = _validate_probability(random_coop_prob, "random_coop_prob")
        self._sampled_spec: str | None = None
        self._delegate: IPDOpponentPolicy | None = None
        self.reset(self._rng)

    @property
    def sampled_policy_id(self) -> str | None:
        return self._sampled_spec

    @property
    def effective_policy_id(self) -> str:
        if self._delegate is not None:
            return self._delegate.policy_id
        return self.policy_id

    def reset(self, rng: random.Random | None = None) -> None:
        super().reset(rng)
        chosen_spec = self._rng.choice(self._pool)
        self._sampled_spec = chosen_spec
        self._delegate = create_policy(
            chosen_spec,
            self._rng,
            gtft_generosity=self._gtft_generosity,
            random_coop_prob=self._random_coop_prob,
        )

    def select_action(self, rng: random.Random | None = None) -> str:
        if self._delegate is None:
            self.reset(rng)
        assert self._delegate is not None
        return self._delegate.select_action(rng if rng is not None else self._rng)

    def observe_round(self, agent_action: str, own_action: str) -> None:
        if self._delegate is None:
            raise RuntimeError("RANDOM_POLICY must be initialized before observe_round().")
        self._delegate.observe_round(agent_action, own_action)


_RANDOM_PAREN_RE = re.compile(r"^RANDOM\s*\(\s*([^)]+?)\s*\)$", re.IGNORECASE)
_RANDOM_UNDERSCORE_RE = re.compile(r"^RANDOM_([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$", re.IGNORECASE)
_GTFT_PAREN_RE = re.compile(r"^GTFT\s*\(\s*([^)]+?)\s*\)$", re.IGNORECASE)


def parse_policy_spec(
    spec: str,
    *,
    gtft_generosity: float = 0.1,
    random_coop_prob: float = 0.5,
) -> tuple[str, str, dict[str, Any]]:
    """Parse and validate a policy specification string.

    Returns `(canonical_spec, base_policy_id, params_dict)`.
    Raises `ValueError` for unknown policy names or invalid probability arguments.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Opponent policy spec must be a non-empty string.")
    raw = spec.strip()
    upper = raw.upper()

    _validate_probability(gtft_generosity, "gtft_generosity")
    _validate_probability(random_coop_prob, "random_coop_prob")

    m_rand_paren = _RANDOM_PAREN_RE.match(raw)
    if m_rand_paren:
        p_val = _validate_probability(m_rand_paren.group(1), f"RANDOM(p) in '{raw}'")
        return (f"RANDOM({p_val:g})", "RANDOM_P", {"coop_prob": p_val})

    m_rand_under = _RANDOM_UNDERSCORE_RE.match(raw)
    if m_rand_under:
        p_val = _validate_probability(m_rand_under.group(1), f"RANDOM_p in '{raw}'")
        return (f"RANDOM({p_val:g})", "RANDOM_P", {"coop_prob": p_val})

    m_gtft_paren = _GTFT_PAREN_RE.match(raw)
    if m_gtft_paren:
        g_val = _validate_probability(m_gtft_paren.group(1), f"GTFT(p) in '{raw}'")
        return (f"GTFT({g_val:g})", "GTFT", {"generosity": g_val})

    if upper in {
        "ALLC",
        "ALLD",
        "TFT",
        "STFT",
        "TF2T",
        "2TFT",
        "GRIM",
        "WSLS",
        "GRADUAL",
        "DETECTIVE",
    }:
        return (upper, upper, {})

    if upper == "GTFT":
        return ("GTFT", "GTFT", {"generosity": float(gtft_generosity)})

    if upper == "RANDOM":
        return ("RANDOM", "RANDOM", {"coop_prob": 0.5})

    if upper == "RANDOM_P":
        return ("RANDOM_P", "RANDOM_P", {"coop_prob": float(random_coop_prob)})

    if upper == "RANDOM_POLICY":
        return (
            "RANDOM_POLICY",
            "RANDOM_POLICY",
            {
                "gtft_generosity": float(gtft_generosity),
                "random_coop_prob": float(random_coop_prob),
            },
        )

    raise ValueError(
        f"Unknown IPD opponent policy spec '{spec}'. "
        f"Valid policies: {sorted(POLICY_CATALOG.keys())} or RANDOM(p)."
    )


def create_policy(
    spec: str,
    rng: random.Random | None = None,
    *,
    gtft_generosity: float = 0.1,
    random_coop_prob: float = 0.5,
    p: float | None = None,
    pool: Sequence[str] | None = None,
) -> IPDOpponentPolicy:
    """Instantiate a stateful `IPDOpponentPolicy` from `spec` and deterministic `rng`."""
    eff_random_p = p if p is not None else random_coop_prob
    canonical_spec, base_id, params = parse_policy_spec(
        spec,
        gtft_generosity=gtft_generosity,
        random_coop_prob=eff_random_p,
    )
    active_rng = rng if rng is not None else random.Random(0)

    if base_id == "ALLC":
        return AllCooperatePolicy(canonical_spec, active_rng)
    if base_id == "ALLD":
        return AllDefectPolicy(canonical_spec, active_rng)
    if base_id == "TFT":
        return TitForTatPolicy(canonical_spec, active_rng)
    if base_id == "STFT":
        return SuspiciousTitForTatPolicy(canonical_spec, active_rng)
    if base_id == "GTFT":
        return GenerousTitForTatPolicy(
            canonical_spec,
            active_rng,
            generosity=params["generosity"],
        )
    if base_id == "TF2T":
        return TitForTwoTatsPolicy(canonical_spec, active_rng)
    if base_id == "2TFT":
        return TwoTitsForTatPolicy(canonical_spec, active_rng)
    if base_id == "GRIM":
        return GrimTriggerPolicy(canonical_spec, active_rng)
    if base_id == "WSLS":
        return WinStayLoseShiftPolicy(canonical_spec, active_rng)
    if base_id == "GRADUAL":
        return GradualPolicy(canonical_spec, active_rng)
    if base_id == "DETECTIVE":
        return DetectivePolicy(canonical_spec, active_rng)
    if base_id == "RANDOM":
        return RandomMovePolicy(
            canonical_spec,
            active_rng,
            coop_prob=params["coop_prob"],
            policy_id="RANDOM",
        )
    if base_id == "RANDOM_P":
        return RandomMovePolicy(
            canonical_spec,
            active_rng,
            coop_prob=params["coop_prob"],
            policy_id="RANDOM_P",
        )
    if base_id == "RANDOM_POLICY":
        return RandomSampledPolicy(
            canonical_spec,
            active_rng,
            pool=pool if pool is not None else NON_META_POLICIES,
            gtft_generosity=params["gtft_generosity"],
            random_coop_prob=params["random_coop_prob"],
        )

    raise ValueError(f"Unsupported IPD policy id '{base_id}'.")


def expand_policy_list(
    specs: Sequence[str],
    *,
    gtft_generosity: float = 0.1,
    random_coop_prob: float = 0.5,
) -> list[str]:
    """Expand preset tokens (such as 'ALL') and validate every policy spec in `specs`."""
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise ValueError("Policy specs must be a non-empty list or tuple of strings.")
    if not specs:
        raise ValueError("Policy specs list must not be empty.")

    expanded: list[str] = []
    seen: set[str] = set()

    def _append_unique(item: str) -> None:
        if item not in seen:
            seen.add(item)
            expanded.append(item)

    for raw_item in specs:
        if not isinstance(raw_item, str) or not raw_item.strip():
            raise ValueError(f"Invalid empty policy spec entry: {raw_item!r}")
        upper = raw_item.strip().upper()
        if upper == "ALL":
            for preset_id in NON_META_POLICIES:
                _append_unique(preset_id)
        elif upper == "ALL_CLASSIC":
            for preset_id in ALL_CLASSIC_POLICIES:
                _append_unique(preset_id)
        else:
            canonical_spec, _, _ = parse_policy_spec(
                raw_item,
                gtft_generosity=gtft_generosity,
                random_coop_prob=random_coop_prob,
            )
            _append_unique(canonical_spec)

    return expanded
