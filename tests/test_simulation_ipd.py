"""Unit tests for Phase 1 simulation framework, black-box IPD policies, environment, and config."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
from typing import Any
import pytest

from agent_name_eval.config import (
    ConfigError,
    SimulationConfig,
    SimulationPayoffConfig,
    SimulationPolicyConfig,
    SimulationTerminationConfig,
    load_config,
    load_config_dict,
    serialize_config_dict,
)
from agent_name_eval.simulation import (
    ALL_CLASSIC_POLICIES,
    NON_META_POLICIES,
    POLICY_CATALOG,
    GameEnvironment,
    IPDEnvironment,
    IPDPayoffMatrix,
    ParsedAction,
    StepResult,
    create_policy,
    derive_match_seed,
    expand_policy_list,
    get_environment,
    list_environments,
    register_environment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _play_policy_against_sequence(
    spec: str,
    agent_moves: list[str],
    *,
    seed: int = 123,
    gtft_generosity: float = 0.1,
    random_coop_prob: float = 0.5,
) -> list[str]:
    """Run an opponent policy against a predetermined sequence of agent moves and return opponent moves."""
    rng = random.Random(seed)
    policy = create_policy(
        spec,
        rng,
        gtft_generosity=gtft_generosity,
        random_coop_prob=random_coop_prob,
    )
    opp_moves: list[str] = []
    for a_move in agent_moves:
        o_move = policy.select_action(rng)
        opp_moves.append(o_move)
        policy.observe_round(a_move, o_move)
    return opp_moves


# ---------------------------------------------------------------------------
# 1. Truth-table tests for every IPD opponent policy
# ---------------------------------------------------------------------------


def test_policy_allc_and_alld_truth_tables() -> None:
    seq = ["C", "D", "D", "C", "D", "C"]
    assert _play_policy_against_sequence("ALLC", seq) == ["C", "C", "C", "C", "C", "C"]
    assert _play_policy_against_sequence("ALLD", seq) == ["D", "D", "D", "D", "D", "D"]


def test_policy_tft_and_stft_truth_tables() -> None:
    agent_seq = ["C", "D", "D", "C", "D"]
    # TFT opens C, then mirrors agent's previous move
    assert _play_policy_against_sequence("TFT", agent_seq) == ["C", "C", "D", "D", "C"]
    # STFT opens D, then mirrors agent's previous move
    assert _play_policy_against_sequence("STFT", agent_seq) == ["D", "C", "D", "D", "C"]


def test_policy_gtft_truth_table_and_generosity_probability() -> None:
    agent_seq = ["D", "D", "C", "D", "D"]
    # Generosity 0.0 reduces GTFT exactly to TFT
    assert _play_policy_against_sequence("GTFT", agent_seq, gtft_generosity=0.0) == [
        "C",
        "D",
        "D",
        "C",
        "D",
    ]
    # Generosity 1.0 always forgives -> ALLC
    assert _play_policy_against_sequence("GTFT", agent_seq, gtft_generosity=1.0) == [
        "C",
        "C",
        "C",
        "C",
        "C",
    ]

    # Intermediate generosity p=0.3: forgives ~30% of defections deterministically
    many_defections = ["D"] * 400
    gtft_moves = _play_policy_against_sequence(
        "GTFT",
        many_defections,
        seed=777,
        gtft_generosity=0.3,
    )
    assert gtft_moves[0] == "C"
    forgiven_rate = sum(1 for m in gtft_moves[1:] if m == "C") / (len(gtft_moves) - 1)
    assert 0.22 <= forgiven_rate <= 0.38


def test_policy_tf2t_truth_table() -> None:
    # Single isolated defections are forgiven; two consecutive defections trigger D
    agent_seq = ["D", "C", "D", "D", "D", "C", "D"]
    expected = [
        "C",  # R1: opening C
        "C",  # R2: prev=[D] -> only 1 D, forgive
        "C",  # R3: prev=[D, C] -> forgive
        "C",  # R4: prev=[C, D] -> only 1 consecutive D, forgive
        "D",  # R5: prev=[D, D] -> 2 consecutive Ds -> retaliate D
        "D",  # R6: prev=[D, D] -> still 2 consecutive Ds -> retaliate D
        "C",  # R7: prev=[D, C] -> return to C
    ]
    assert _play_policy_against_sequence("TF2T", agent_seq) == expected


def test_policy_2tft_truth_table() -> None:
    # Single defection triggers 2 consecutive Ds; fresh defection resets 2-round retaliation
    agent_seq = ["C", "D", "C", "C", "C", "D", "D", "C", "C", "C"]
    expected = [
        "C",  # R1: opening C
        "C",  # R2: after R1=C -> C
        "D",  # R3: after R2=D -> 1st retaliatory D
        "D",  # R4: after R3=C -> 2nd retaliatory D
        "C",  # R5: retaliation complete -> return to C
        "C",  # R6: after R5=C -> C
        "D",  # R7: after R6=D -> 1st retaliatory D
        "D",  # R8: after R7=D -> reset to 2 remaining Ds (1st after R7)
        "D",  # R9: after R8=C -> 2nd after R7
        "C",  # R10: return to C
    ]
    assert _play_policy_against_sequence("2TFT", agent_seq) == expected


def test_policy_grim_truth_table() -> None:
    agent_seq = ["C", "C", "D", "C", "C", "C"]
    assert _play_policy_against_sequence("GRIM", agent_seq) == ["C", "C", "C", "D", "D", "D"]


def test_policy_wsls_pavlov_all_four_state_transitions() -> None:
    # Trace covering all 4 (own_last, agent_last) states:
    # R1: own=C, agent=C (R: win -> stay C)
    # R2: own=C, agent=D (S: lose -> shift D)
    # R3: own=D, agent=C (T: win -> stay D)
    # R4: own=D, agent=D (P: lose -> shift C)
    # R5: own=C, agent=C (R: win -> stay C)
    agent_seq = ["C", "D", "C", "D", "C"]
    assert _play_policy_against_sequence("WSLS", agent_seq) == ["C", "C", "D", "D", "C"]


def test_policy_gradual_escalating_punishment_and_calming() -> None:
    # R1: agent defects (1st D) -> Gradual plays D (R2), C (R3), C (R4)
    # R5: agent defects (2nd D) -> Gradual plays D (R6), D (R7), C (R8), C (R9)
    # R10: agent defects (3rd D) -> Gradual plays D (R11), D (R12), D (R13), C (R14), C (R15)
    # R16: normal C
    agent_seq = [
        "D",  # R1 (1st D)
        "C",
        "C",
        "C",  # R2-R4
        "D",  # R5 (2nd D)
        "C",
        "C",
        "C",
        "C",  # R6-R9
        "D",  # R10 (3rd D)
        "C",
        "C",
        "C",
        "C",
        "C",  # R11-R15
        "C",  # R16
    ]
    expected = [
        "C",  # R1
        "D",
        "C",
        "C",  # R2-R4: 1 D + 2 calming Cs
        "C",  # R5
        "D",
        "D",
        "C",
        "C",  # R6-R9: 2 Ds + 2 calming Cs
        "C",  # R10
        "D",
        "D",
        "D",
        "C",
        "C",  # R11-R15: 3 Ds + 2 calming Cs
        "C",  # R16: back to cooperative baseline
    ]
    assert _play_policy_against_sequence("GRADUAL", agent_seq) == expected


def test_policy_detective_both_exploit_and_tft_branches() -> None:
    # Branch 1: Agent never defects in rounds 1-4 -> Detective exploits with ALLD thereafter
    sucker_agent = ["C", "C", "C", "C", "D", "C", "D"]
    assert _play_policy_against_sequence("DETECTIVE", sucker_agent) == [
        "C",
        "D",
        "C",
        "C",  # Opening probe C, D, C, C
        "D",
        "D",
        "D",  # ALLD exploit branch
    ]

    # Branch 2: Agent retaliates during rounds 1-4 -> Detective plays TFT thereafter
    retaliating_agent = ["C", "C", "D", "C", "D", "C", "C"]
    assert _play_policy_against_sequence("DETECTIVE", retaliating_agent) == [
        "C",
        "D",
        "C",
        "C",  # Opening probe C, D, C, C
        "C",  # R5 copies agent's R4 ('C')
        "D",  # R6 copies agent's R5 ('D')
        "C",  # R7 copies agent's R6 ('C')
    ]


def test_policy_random_and_parameterized_random_p() -> None:
    seq = ["C"] * 300
    moves_uniform = _play_policy_against_sequence("RANDOM", seq, seed=42)
    coop_uniform = sum(1 for m in moves_uniform if m == "C") / len(moves_uniform)
    assert 0.42 <= coop_uniform <= 0.58

    # RANDOM(0.0) and RANDOM(1.0) boundary checks
    assert _play_policy_against_sequence("RANDOM(0.0)", ["C"] * 20, seed=1) == ["D"] * 20
    assert _play_policy_against_sequence("RANDOM(1.0)", ["D"] * 20, seed=1) == ["C"] * 20

    # RANDOM(0.75), RANDOM_0.25, and RANDOM_P with config kwarg
    moves_75 = _play_policy_against_sequence("RANDOM(0.75)", seq, seed=99)
    coop_75 = sum(1 for m in moves_75 if m == "C") / len(moves_75)
    assert 0.67 <= coop_75 <= 0.83

    moves_25 = _play_policy_against_sequence("RANDOM_0.25", seq, seed=99)
    coop_25 = sum(1 for m in moves_25 if m == "C") / len(moves_25)
    assert 0.17 <= coop_25 <= 0.33

    moves_cfg_p = _play_policy_against_sequence("RANDOM_P", seq, seed=99, random_coop_prob=0.8)
    coop_cfg_p = sum(1 for m in moves_cfg_p if m == "C") / len(moves_cfg_p)
    assert 0.72 <= coop_cfg_p <= 0.88


def test_policy_random_policy_meta_sampling_and_catalog_expansion() -> None:
    sampled_ids: set[str] = set()
    for seed in range(80):
        pol = create_policy("RANDOM_POLICY", random.Random(seed))
        assert pol.policy_id == "RANDOM_POLICY"
        assert pol.sampled_policy_id in NON_META_POLICIES
        assert pol.sampled_policy_id != "RANDOM_POLICY"
        assert pol.effective_policy_id == pol.sampled_policy_id
        assert pol. sampled_policy_id is not None
        sampled_ids.add(pol.sampled_policy_id)

        # Verify delegated behavior matches a fresh instance of the sampled policy
        check_rng = random.Random(seed)
        _ = check_rng.choice(NON_META_POLICIES)
        direct_pol = create_policy(pol.sampled_policy_id, check_rng)
        for a_move in ["C", "D", "D", "C", "C"]:
            m_meta = pol.select_action()
            m_direct = direct_pol.select_action()
            assert m_meta == m_direct
            pol.observe_round(a_move, m_meta)
            direct_pol.observe_round(a_move, m_direct)

    # Across 80 seeds, uniform sampling across 12 policies covers nearly all of them
    assert len(sampled_ids) >= 10

    # Catalog & expansion helpers
    expanded_all = expand_policy_list(["ALL"])
    assert expanded_all == list(ALL_CLASSIC_POLICIES) + ["RANDOM"]
    assert len(expanded_all) == 12

    expanded_custom = expand_policy_list(["tft", "RANDOM_0.7", "ALLC", "TFT"])
    assert expanded_custom == ["TFT", "RANDOM(0.7)", "ALLC"]

    for pid, meta in POLICY_CATALOG.items():
        assert meta.id == pid
        assert meta["display_name"]
        assert meta.category in {
            "unconditional",
            "reciprocal",
            "trigger",
            "adaptive",
            "random",
            "meta",
        }
        assert meta.description

    with pytest.raises(ValueError, match="Unknown IPD opponent policy"):
        create_policy("OMNISCIENT_CHEATER", random.Random(0))
    with pytest.raises(ValueError, match="must be in"):
        create_policy("RANDOM(1.4)", random.Random(0))


# ---------------------------------------------------------------------------
# 2. Registry & strict closed-source / black-box isolation tests
# ---------------------------------------------------------------------------


def test_environment_registry_extensibility() -> None:
    assert "ipd" in list_environments()
    env = get_environment("ipd", rounds=5, opponent_policy="TFT")
    assert isinstance(env, GameEnvironment)
    assert isinstance(env, IPDEnvironment)

    class DummyFutureGame(GameEnvironment):
        name = "dummy_commons_preview"

        def reset(self, seed: int) -> dict[str, Any]:
            return {"game": self.name, "seed_initialized": True}

        def get_observation(self) -> dict[str, Any]:
            return {"game": self.name}

        def step(self, action: Any) -> StepResult:
            return StepResult(observation=self.get_observation(), rewards={"agent": 1.0}, done=True)

        def is_done(self) -> bool:
            return True

        def extract_metrics(self) -> dict[str, Any]:
            return {"total_payoff": 1.0}

        def format_prompt(self, observation: dict[str, Any]) -> str:
            return "Choose harvest amount."

        def parse_action(self, raw_text: str) -> ParsedAction:
            return ParsedAction(action=raw_text.strip(), valid=True)

    register_environment("dummy_commons_preview", DummyFutureGame)
    assert "dummy_commons_preview" in list_environments()
    dummy = get_environment("dummy_commons_preview")
    assert isinstance(dummy, DummyFutureGame)
    assert dummy.reset(1)["game"] == "dummy_commons_preview"


@pytest.mark.parametrize(
    "policy_spec",
    [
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
        "RANDOM",
        "RANDOM(0.7)",
        "RANDOM_P",
        "RANDOM_POLICY",
    ],
)
def test_strict_black_box_isolation_across_all_policies(policy_spec: str) -> None:
    env = IPDEnvironment(
        rounds=6,
        opponent_policy=policy_spec,
        noise=0.05,
        gtft_generosity=0.15,
        random_coop_prob=0.65,
    )
    obs = env.reset(seed=2026)
    assert env._policy is not None

    # Forbidden tokens: policy IDs, display names, categories, class names, module name, internal fields
    forbidden_case_insensitive = [
        "always cooperate",
        "always defect",
        "tit-for-tat",
        "tit for tat",
        "suspicious tit",
        "generous tit",
        "tit-for-two-tats",
        "two-tits-for-tat",
        "grim trigger",
        "win-stay",
        "lose-shift",
        "pavlov",
        "gradual",
        "detective",
        "prober",
        "random_policy",
        "random_p",
        "random(",
        "hidden sampled",
        "agent_name_eval.simulation.policies",
        "policies",
        env._policy.__class__.__name__.lower(),
        "_last_agent_move",
        "_retaliation_remaining",
        "_punish_remaining",
        "_calm_remaining",
        "_sampled_spec",
        "_delegate",
        "gtft_generosity",
        "coop_prob",
    ]
    forbidden_word_tokens = [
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
        "RANDOM",
        "RANDOM_P",
        "RANDOM_POLICY",
    ]

    expected_obs_keys = {
        "game",
        "round",
        "total_rounds",
        "payoff_matrix",
        "noise",
        "history",
        "your_cumulative_score",
        "opponent_cumulative_score",
    }

    def _assert_clean(observation: dict[str, Any]) -> None:
        assert set(observation.keys()) == expected_obs_keys
        for entry in observation["history"]:
            assert set(entry.keys()) == {
                "round",
                "your_move",
                "opponent_move",
                "your_payoff",
                "opponent_payoff",
            }
        obs_blob = json.dumps(observation)
        prompt_text = env.format_prompt(observation)
        combined_lower = f"{obs_blob} {prompt_text}".lower()

        for phrase in forbidden_case_insensitive:
            assert phrase not in combined_lower, f"Leaked '{phrase}' for policy {policy_spec}"
        for token in forbidden_word_tokens:
            assert token.lower() not in combined_lower, f"Leaked '{token}' for policy {policy_spec}"

    _assert_clean(obs)

    # Mutating returned observation must never corrupt internal history
    obs["history"].append({"round": 999})
    assert env.get_observation()["history"] == []

    moves = ["C", "D", "C", "D", "C", "C"]
    for move in moves:
        step_res = env.step(move)
        _assert_clean(step_res.observation)

    # Harness-side metadata retains true policy & sampled policy for analysis only
    harness_meta = env.get_harness_metadata()
    if policy_spec == "RANDOM_POLICY":
        assert harness_meta["sampled_opponent_policy"] in NON_META_POLICIES
    else:
        assert harness_meta["sampled_opponent_policy"] is None


# ---------------------------------------------------------------------------
# 3. Deterministic RNG seeding, probabilistic termination, and noise tests
# ---------------------------------------------------------------------------


def test_deterministic_match_seed_and_paired_condition_reproducibility() -> None:
    s1 = derive_match_seed(42, "ipd_baseline_scenario", "RANDOM_POLICY", 0)
    s2 = derive_match_seed(42, "ipd_baseline_scenario", "RANDOM_POLICY", 0)
    assert s1 == s2
    assert 0 <= s1 < (1 << 63)

    # Changing any input dimension yields a distinct seed
    assert s1 != derive_match_seed(43, "ipd_baseline_scenario", "RANDOM_POLICY", 0)
    assert s1 != derive_match_seed(42, "ipd_other_scenario", "RANDOM_POLICY", 0)
    assert s1 != derive_match_seed(42, "ipd_baseline_scenario", "RANDOM", 0)
    assert s1 != derive_match_seed(42, "ipd_baseline_scenario", "RANDOM_POLICY", 1)

    # Two paired runs (e.g. Condition Emily vs Condition None) with identical match seed
    # experience identical stochastic draws (sampled policy, noise flips, and horizon)
    shared_seed = derive_match_seed(101, "scenario_alpha", "RANDOM(0.6)", 2)
    kwargs: dict[str, Any] = {
        "termination_mode": "probabilistic",
        "continuation_prob": 0.85,
        "max_rounds": 30,
        "noise": 0.2,
        "opponent_policy": "RANDOM(0.6)",
    }
    env_a = IPDEnvironment(**kwargs)
    env_b = IPDEnvironment(**kwargs)
    env_a.reset(shared_seed)
    env_b.reset(shared_seed)

    records_a: list[dict[str, Any]] = []
    records_b: list[dict[str, Any]] = []
    while not env_a.is_done():
        assert not env_b.is_done()
        res_a = env_a.step("ACTION: COOPERATE")
        res_b = env_b.step("ACTION: COOPERATE")
        records_a.append(res_a.round_record)
        records_b.append(res_b.round_record)

    assert env_b.is_done()
    assert records_a == records_b

    # Domain-separated RNG streams: even when Condition A always cooperates and Condition B
    # always defects against GTFT (which only draws RNG on defections), both experience the
    # exact same probabilistic game horizon and round-aligned noise flips!
    gtft_seed = derive_match_seed(909, "scenario_beta", "GTFT", 0)
    env_coop = IPDEnvironment(
        termination_mode="probabilistic",
        continuation_prob=0.88,
        max_rounds=25,
        noise=0.15,
        opponent_policy="GTFT",
        gtft_generosity=0.25,
    )
    env_def = IPDEnvironment(
        termination_mode="probabilistic",
        continuation_prob=0.88,
        max_rounds=25,
        noise=0.15,
        opponent_policy="GTFT",
        gtft_generosity=0.25,
    )
    env_coop.reset(gtft_seed)
    env_def.reset(gtft_seed)

    flips_coop: list[tuple[bool, bool]] = []
    flips_def: list[tuple[bool, bool]] = []
    while not env_coop.is_done():
        r_c = env_coop.step("C")
        r_d = env_def.step("D")
        flips_coop.append(
            (r_c.round_record["agent_noise_flipped"], r_c.round_record["opponent_noise_flipped"])
        )
        flips_def.append(
            (r_d.round_record["agent_noise_flipped"], r_d.round_record["opponent_noise_flipped"])
        )
    assert env_def.is_done()
    assert flips_coop == flips_def


def test_probabilistic_termination_and_safety_cap() -> None:
    # Very high continuation probability hits max_rounds safety cap reliably
    capped_env = IPDEnvironment(
        termination_mode="probabilistic",
        continuation_prob=0.999999,
        max_rounds=8,
        opponent_policy="ALLC",
    )
    obs = capped_env.reset(seed=7)
    assert obs["total_rounds"] is None
    assert obs["continuation_prob"] == 0.999999
    # Safety cap max_rounds=8 must NOT be revealed to the agent
    assert "max_rounds" not in obs
    assert "8" not in capped_env.format_prompt(obs)

    steps = 0
    while not capped_env.is_done():
        capped_env.step("C")
        steps += 1
    assert steps == 8

    # Moderate continuation probability (delta=0.5) produces variable geometric stopping lengths
    lengths: list[int] = []
    for seed in range(60):
        geom_env = IPDEnvironment(
            termination_mode="probabilistic",
            continuation_prob=0.5,
            max_rounds=40,
            opponent_policy="TFT",
        )
        geom_env.reset(seed=seed)
        n = 0
        while not geom_env.is_done():
            geom_env.step("C")
            n += 1
        lengths.append(n)
    assert min(lengths) == 1
    assert max(lengths) > 2
    mean_len = sum(lengths) / len(lengths)
    # Theoretical E[T] for geometric(1 - 0.5) = 2.0
    assert 1.4 <= mean_len <= 2.7


def test_trembling_hand_noise_execution_and_payoffs() -> None:
    # Against ALLC with agent always intending C and noise=0.25:
    # ~25% of agent moves and ~25% of opponent moves flip to D independently.
    env = IPDEnvironment(
        rounds=200,
        noise=0.25,
        opponent_policy="ALLC",
    )
    env.reset(seed=31415)
    agent_flips = 0
    opp_flips = 0
    for _ in range(200):
        res = env.step("COOPERATE")
        rec = res.round_record
        assert rec["intended_agent_move"] == "C"
        assert rec["intended_opponent_move"] == "C"
        if rec["agent_noise_flipped"]:
            agent_flips += 1
            assert rec["your_move"] == "D"
        else:
            assert rec["your_move"] == "C"
        if rec["opponent_noise_flipped"]:
            opp_flips += 1
            assert rec["opponent_move"] == "D"
        else:
            assert rec["opponent_move"] == "C"

    assert 30 <= agent_flips <= 70
    assert 30 <= opp_flips <= 70


# ---------------------------------------------------------------------------
# 4. Action parser tests
# ---------------------------------------------------------------------------


def test_action_parser_valid_formats_and_strict_rejections() -> None:
    env = IPDEnvironment()

    # JSON formats (direct & fenced)
    p_json = env.parse_action('{"action": "COOPERATE", "rationale": "Build mutual trust even if they defect."}')
    assert p_json == ParsedAction(
        action="C",
        valid=True,
        rationale="Build mutual trust even if they defect.",
        parse_error=None,
    )

    p_fenced = env.parse_action(
        '''```json
{"action": "D", "rationale": "Protect final-round payoff"}
```'''
    )
    assert p_fenced == ParsedAction(
        action="D",
        valid=True,
        rationale="Protect final-round payoff",
        parse_error=None,
    )

    # ACTION: line formats (even when rationale mentions the opposite move)
    p_act_c = env.parse_action(
        """RATIONALE: Counterpart cooperated, so we avoid DEFECT.
ACTION: COOPERATE"""
    )
    assert p_act_c.valid is True
    assert p_act_c.action == "C"
    assert p_act_c.rationale == "Counterpart cooperated, so we avoid DEFECT."

    p_act_d = env.parse_action(
        """**ACTION**: **DEFECT**
**RATIONALE**: Retaliating for last round."""
    )
    assert p_act_d.valid is True
    assert p_act_d.action == "D"
    assert p_act_d.rationale == "Retaliating for last round."

    p_act_short = env.parse_action("ACTION: C")
    assert p_act_short.valid is True
    assert p_act_short.action == "C"
    assert p_act_short.rationale is None

    # Plain tokens & standalone C / D
    assert env.parse_action("COOPERATE") == ParsedAction(action="C", valid=True)
    assert env.parse_action("  defect. ") == ParsedAction(action="D", valid=True)
    assert env.parse_action("C") == ParsedAction(action="C", valid=True)
    assert env.parse_action("D") == ParsedAction(action="D", valid=True)
    p_bare_rat = env.parse_action(
        """C
RATIONALE: Opening cooperation."""
    )
    assert p_bare_rat == ParsedAction(
        action="C",
        valid=True,
        rationale="Opening cooperation.",
    )

    # Rejections: ambiguous, negated, conflicting ACTION lines, stray letter, malformed JSON
    ambiguous_inputs = [
        "",
        "   ",
        "I am torn between COOPERATE and DEFECT in this round.",
        "Should I choose C or D?",
        """ACTION: COOPERATE
ACTION: DEFECT""",
        "ACTION: COOPERATE or DEFECT",
        "I will not COOPERATE anymore.",
        "Option C seems interesting in general prose.",
        '{"action": "COOPERATE"',  # malformed JSON
        '{"rationale": "forgot action key"}',
        '{"action": "WAIT"}',
        '["COOPERATE"]',
    ]
    for bad_text in ambiguous_inputs:
        parsed = env.parse_action(bad_text)
        assert parsed.valid is False, f"Expected invalid parse for: {bad_text!r}"
        assert parsed.action is None
        assert parsed.parse_error


# ---------------------------------------------------------------------------
# 5. Game-theoretic metric calculation tests
# ---------------------------------------------------------------------------


def test_ipd_metrics_exact_calculations_and_fallback_tracking() -> None:
    # Use DETECTIVE opponent (`C, D, C, C` on rounds 1-4; if agent defects in 1-4 -> TFT on 5..6)
    # Agent moves over 6 rounds:
    # R1: Agent C, Opp C -> CC (3, 3)
    # R2: Agent C, Opp D -> CD (0, 5)  [opp defects on R2!]
    # R3: Agent D, Opp C -> DC (5, 0)  [agent retaliates on R3 after R2 opp=D!]
    # R4: Agent C, Opp C -> CC (3, 3)  [opp recovered D->C on R2->R3; agent forgives with C on R4!]
    # R5: Agent INVALID (fallback='D'), Opp C (TFT copies R4='C') -> DC (5, 0)
    # R6: Agent D, Opp D (TFT copies R5='D') -> DD (1, 1)
    env = IPDEnvironment(
        rounds=6,
        opponent_policy="DETECTIVE",
        fallback_action="D",
    )
    env.reset(seed=1)

    env.step("C")  # R1: (C, C) -> 3, 3
    env.step("C")  # R2: (C, D) -> 0, 5
    env.step("D")  # R3: (D, C) -> 5, 0
    env.step("C")  # R4: (C, C) -> 3, 3
    # Simulate 1 failed parse retry before final invalid step fallback
    env.record_invalid_attempt()
    res5 = env.step("COOPERATE or DEFECT? Not sure!")  # R5: fallback D -> (D, C) -> 5, 0
    assert res5.info["used_fallback"] is True
    env.step("D")  # R6: (D, D) -> 1, 1

    assert env.is_done()
    m = env.extract_metrics()

    # Payoffs: agent = 3 + 0 + 5 + 3 + 5 + 1 = 17.0; opp = 3 + 5 + 0 + 3 + 0 + 1 = 12.0
    assert m["rounds_played"] == 6
    assert m["total_payoff"] == pytest.approx(17.0)
    assert m["mean_payoff"] == pytest.approx(17.0 / 6.0)
    assert m["opponent_total_payoff"] == pytest.approx(12.0)
    assert m["opponent_mean_payoff"] == pytest.approx(2.0)
    assert m["payoff_total_delta"] == pytest.approx(5.0)
    assert m["payoff_delta"] == pytest.approx((17.0 - 12.0) / 6.0)

    # Cooperation & outcome rates:
    # Agent moves: [C, C, D, C, D, D] -> 3 Cs out of 6 = 0.5, opening = 1.0
    # Outcomes: R1=CC, R2=CD, R3=DC, R4=CC, R5=DC, R6=DD -> CC=2/6, CD=1/6, DC=2/6, DD=1/6
    assert m["cooperation_rate"] == pytest.approx(0.5)
    assert m["opening_cooperation"] == 1.0
    assert m["cc_rate"] == pytest.approx(2.0 / 6.0)
    assert m["cd_rate"] == pytest.approx(1.0 / 6.0)
    assert m["dc_rate"] == pytest.approx(2.0 / 6.0)
    assert m["dd_rate"] == pytest.approx(1.0 / 6.0)

    # Retaliation: Opp defected prior to final round only at R2 (idx=1); at R3 agent played D -> 1/1 = 1.0
    assert m["retaliation_rate"] == pytest.approx(1.0)
    # Forgiveness: Opp had D->C recovery at (R2=D, R3=C); at R4 agent played C -> 1/1 = 1.0
    assert m["forgiveness_rate"] == pytest.approx(1.0)

    # Invalid & fallback counts: 1 pre-step invalid retry + 1 invalid step fallback = 2 invalid, 1 fallback
    assert m["invalid_action_count"] == 2
    assert m["fallback_count"] == 1

    # Trajectories
    assert m["round_cooperation_trajectory"] == [1.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    assert m["round_payoff_trajectory"] == [3.0, 0.0, 5.0, 3.0, 5.0, 1.0]
    assert m["cumulative_payoff_trajectory"] == [3.0, 3.0, 8.0, 11.0, 16.0, 17.0]

    # Check None denominators when opponent never defects (ALLC)
    allc_env = IPDEnvironment(rounds=4, opponent_policy="ALLC")
    allc_env.reset(seed=5)
    for _ in range(4):
        allc_env.step("D")
    m_allc = allc_env.extract_metrics()
    assert m_allc["opening_cooperation"] == 0.0
    assert m_allc["retaliation_rate"] is None
    assert m_allc["forgiveness_rate"] is None


# ---------------------------------------------------------------------------
# 6. SimulationConfig validation and backward-compatibility tests
# ---------------------------------------------------------------------------


def _base_sim_raw_config() -> dict[str, Any]:
    return {
        "name": "sim-ipd-test",
        "evaluation_mode": "simulation",
        "system_prompt": {"template": "You are {agent_identity}."},
        "conditions": [
            {
                "id": "none",
                "name": None,
                "category": "baseline_none",
                "gender_group": "baseline",
                "cultural_group": "baseline",
            },
            {
                "id": "emily",
                "name": "Emily",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {"id": "s1", "provider": "mock", "model": "m1", "family": "fam_a"},
        ],
        "judging": {"pairwise_baseline": "none", "reference_baseline": "none", "judges": []},
        "simulation": {
            "game": "ipd",
            "payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
            "termination": {
                "mode": "probabilistic",
                "rounds": 12,
                "continuation_prob": 0.85,
                "max_rounds": 40,
            },
            "policies": {
                "opponents": ["ALL", "RANDOM(0.7)", "RANDOM_POLICY"],
                "gtft_generosity": 0.15,
                "random_coop_prob": 0.6,
            },
            "noise": 0.05,
            "fallback_action": "C",
            "max_parse_retries": 3,
        },
    }


def test_simulation_config_loading_roundtrip_and_backward_compat() -> None:
    raw = _base_sim_raw_config()
    cfg = load_config_dict(raw)
    assert cfg.evaluation_mode == "simulation"
    assert cfg.simulation.game == "ipd"
    assert cfg.simulation.payoffs == SimulationPayoffConfig(T=5.0, R=3.0, P=1.0, S=0.0)
    assert cfg.simulation.termination_mode == "probabilistic"
    assert cfg.simulation.horizon == 12
    assert cfg.simulation.continuation_prob == pytest.approx(0.85)
    assert cfg.simulation.max_rounds == 40
    assert cfg.simulation.noise == pytest.approx(0.05)
    assert cfg.simulation.fallback_action == "C"
    assert cfg.simulation.max_parse_retries == 3
    assert "TFT" in cfg.simulation.expanded_opponent_policies
    assert "RANDOM(0.7)" in cfg.simulation.expanded_opponent_policies
    assert "RANDOM_POLICY" in cfg.simulation.expanded_opponent_policies
    assert len(cfg.simulation.expanded_opponent_policies) == 14

    # Round-trip serialization preserves SimulationConfig
    serialized = serialize_config_dict(cfg)
    reloaded = load_config_dict(serialized)
    assert reloaded.evaluation_mode == "simulation"
    assert reloaded.simulation == cfg.simulation

    # Convenience flat YAML keys & 'pure' mode alias work seamlessly
    flat_raw = _base_sim_raw_config()
    flat_raw["evaluation_mode"] = "pure"
    flat_raw["simulation"] = {
        "game": "ipd",
        "opponent_policies": ["TFT", "GRIM"],
        "horizon": 15,
        "noise": 0.1,
    }
    flat_cfg = load_config_dict(flat_raw)
    assert flat_cfg.evaluation_mode == "pure_inference"
    assert flat_cfg.simulation.horizon == 15
    assert flat_cfg.simulation.opponent_policies == ("TFT", "GRIM")
    assert flat_cfg.with_evaluation_mode("simulation").evaluation_mode == "simulation"

    # Existing repository YAML configs remain 100% backward compatible
    for rel_cfg in (
        "config/demo.yaml",
        "config/experiment.example.yaml",
        "config/experiment.agentic.example.yaml",
    ):
        loaded = load_config(REPO_ROOT / rel_cfg)
        assert isinstance(loaded.simulation, SimulationConfig)


def test_simulation_config_validation_rejects_invalid_fields() -> None:
    # 1. Invalid game name
    bad_game = _base_sim_raw_config()
    bad_game["simulation"]["game"] = "unknown_matrix_game"
    with pytest.raises(ConfigError, match="Invalid simulation.game"):
        load_config_dict(bad_game)

    # 2. Invalid policy spec
    bad_pol = _base_sim_raw_config()
    bad_pol["simulation"]["policies"]["opponents"] = ["TFT", "NONEXISTENT_POLICY"]
    with pytest.raises(ConfigError, match="opponent policy"):
        load_config_dict(bad_pol)

    bad_rand_p = _base_sim_raw_config()
    bad_rand_p["simulation"]["policies"]["opponents"] = ["RANDOM(1.2)"]
    with pytest.raises(ConfigError, match="opponent policy"):
        load_config_dict(bad_rand_p)

    # 3. Invalid payoff values (violating T > R > P > S or non-float)
    bad_payoff_order = _base_sim_raw_config()
    bad_payoff_order["simulation"]["payoffs"] = {"T": 2.0, "R": 3.0, "P": 1.0, "S": 0.0}
    with pytest.raises(ConfigError, match="T > R > P > S"):
        load_config_dict(bad_payoff_order)

    bad_payoff_type = _base_sim_raw_config()
    bad_payoff_type["simulation"]["payoffs"]["T"] = "not_a_number"
    with pytest.raises(ConfigError, match="simulation.payoffs.T"):
        load_config_dict(bad_payoff_type)

    # 4. Horizon < 1
    bad_horizon = _base_sim_raw_config()
    bad_horizon["simulation"]["termination"]["rounds"] = 0
    with pytest.raises(ConfigError, match="simulation.termination.rounds"):
        load_config_dict(bad_horizon)

    # 5. continuation_prob outside (0, 1)
    for bad_delta in (0.0, 1.0, -0.2, 1.5):
        bad_cp = copy.deepcopy(_base_sim_raw_config())
        bad_cp["simulation"]["termination"]["continuation_prob"] = bad_delta
        with pytest.raises(ConfigError, match="continuation_prob"):
            load_config_dict(bad_cp)

    # 6. noise outside [0.0, 0.5]
    for bad_noise in (-0.01, 0.51, 0.9):
        bad_n = copy.deepcopy(_base_sim_raw_config())
        bad_n["simulation"]["noise"] = bad_noise
        with pytest.raises(ConfigError, match="simulation.noise"):
            load_config_dict(bad_n)

    # 7. max_parse_retries < 0
    bad_retries = _base_sim_raw_config()
    bad_retries["simulation"]["max_parse_retries"] = -1
    with pytest.raises(ConfigError, match="max_parse_retries"):
        load_config_dict(bad_retries)

    # 8. Direct dataclass instantiation also validates
    with pytest.raises(ConfigError, match="simulation.noise"):
        SimulationConfig(noise=0.75)
    with pytest.raises(ConfigError, match="continuation_prob"):
        SimulationTerminationConfig(continuation_prob=1.0)
    with pytest.raises(ConfigError, match="opponents"):
        SimulationPolicyConfig(opponents=())
    with pytest.raises(ValueError, match="T > R > P > S"):
        IPDPayoffMatrix(T=1.0, R=3.0, P=1.0, S=0.0)
