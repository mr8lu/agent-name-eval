"""Core simulation protocols, abstract base classes, environment registry, and deterministic seeding."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class ParsedAction:
    """Structured result from parsing an agent's raw text response into a game move."""

    action: Any
    valid: bool
    rationale: str | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class StepResult:
    """Result returned by a single step of a simulation environment."""

    observation: dict[str, Any]
    rewards: dict[str, float]
    done: bool
    info: dict[str, Any] = field(default_factory=dict)
    round_record: dict[str, Any] = field(default_factory=dict)


class GameEnvironment(ABC):
    """Abstract base class for pluggable single- and multi-round simulation games."""

    name: str

    @abstractmethod
    def reset(self, seed: int) -> dict[str, Any]:
        """Reset match state deterministically using `seed` and return initial black-box observation."""

    @abstractmethod
    def get_observation(self) -> dict[str, Any]:
        """Return the current black-box observation safe to expose to the evaluated agent."""

    @abstractmethod
    def step(self, action: Any) -> StepResult:
        """Advance the environment by one round given an action (or ParsedAction / raw move)."""

    @abstractmethod
    def is_done(self) -> bool:
        """Return True if the episode/match has terminated."""

    @abstractmethod
    def extract_metrics(self) -> dict[str, Any]:
        """Compute summary and trajectory game-theoretic metrics for the match."""

    @abstractmethod
    def format_prompt(self, observation: dict[str, Any]) -> str:
        """Format a clean black-box user prompt for the LLM agent from `observation`."""

    @abstractmethod
    def parse_action(self, raw_text: str) -> ParsedAction:
        """Strictly parse raw LLM text into a structured `ParsedAction`."""


EnvironmentFactory = Callable[..., GameEnvironment]

_ENVIRONMENT_REGISTRY: dict[str, EnvironmentFactory] = {}


def register_environment(
    name: str,
    factory: EnvironmentFactory | None = None,
) -> Any:
    """Register a `GameEnvironment` class or factory by canonical lowercase name.

    Can be invoked directly as `register_environment("ipd", IPDEnvironment)` or used
    as a class decorator `@register_environment("ipd")`.
    """
    norm_name = str(name or "").strip().lower()
    if not norm_name:
        raise ValueError("Environment name must be a non-empty string.")

    def _register(target: EnvironmentFactory) -> EnvironmentFactory:
        if not callable(target):
            raise TypeError(
                f"Environment factory for '{norm_name}' must be callable, got {type(target)!r}."
            )
        _ENVIRONMENT_REGISTRY[norm_name] = target
        return target

    if factory is not None:
        return _register(factory)
    return _register


def get_environment(name: str, **kwargs: Any) -> GameEnvironment:
    """Instantiate a registered `GameEnvironment` by name with optional keyword arguments."""
    norm_name = str(name or "").strip().lower()
    factory = _ENVIRONMENT_REGISTRY.get(norm_name)
    if factory is None:
        raise KeyError(
            f"Unknown simulation environment '{name}'. "
            f"Registered environments: {list_environments()}"
        )
    return factory(**kwargs)


def list_environments() -> list[str]:
    """Return sorted list of registered simulation environment names."""
    return sorted(_ENVIRONMENT_REGISTRY.keys())


def derive_match_seed(
    base_seed: int,
    scenario_id: str,
    opponent_policy: str,
    repeat_index: int,
) -> int:
    """Derive a deterministic 63-bit integer seed via SHA-256 for paired experimental conditions.

    Condition identity is intentionally excluded so every name condition faces identical
    stochastic sequences for a fixed `(base_seed, scenario_id, opponent_policy, repeat_index)`.
    """
    canonical = json.dumps(
        [int(base_seed), str(scenario_id), str(opponent_policy), int(repeat_index)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & ((1 << 63) - 1)


def derive_substream_seed(match_seed: int, stream_tag: str) -> int:
    """Derive an independent deterministic child seed from `match_seed` and `stream_tag`."""
    canonical = json.dumps(
        [int(match_seed), str(stream_tag)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & ((1 << 63) - 1)
