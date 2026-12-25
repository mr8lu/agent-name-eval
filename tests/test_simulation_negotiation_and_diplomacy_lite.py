"""Comprehensive unit and integration tests for negotiation and diplomacy_lite simulation environments."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent_name_eval.config import (
    ExecutionConfig,
    ExperimentConfig,
    JudgingConfig,
    MockPlantedEffects,
    ModelSpec,
    NameCondition,
    OutputConfig,
    SimulationConfig,
    SimulationDiplomacyLiteConfig,
    SimulationMultiAgentConfig,
    SimulationNegotiationConfig,
    SimulationTerminationConfig,
    SystemPromptConfig,
)
from agent_name_eval.runner import execute_experiment
from agent_name_eval.simulation import (
    DiplomacyLiteEnvironment,
    NegotiationEnvironment,
    expand_diplomacy_mix_list,
    expand_negotiation_policy_list,
    list_environments,
)
from agent_name_eval.simulation.diplomacy_lite import (
    parse_diplomacy_action_payload,
    resolve_diplomacy_lite_round,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_negotiation_and_diplomacy_lite_are_registered() -> None:
    envs = list_environments()
    assert "negotiation" in envs
    assert "diplomacy_lite" in envs
    assert len(expand_negotiation_policy_list(["all"])) == 5
    assert len(expand_diplomacy_mix_list(["all"])) == 4


def test_negotiation_hidden_names_logrolling_agreement_and_fairness_metrics() -> None:
    # 1. Hidden names framing hides counterpart name; disclosed framing reveals it
    env_hidden = NegotiationEnvironment(
        opponent_policy="integrative_logroller",
        hidden_names=True,
        rounds=5,
    )
    obs_h = env_hidden.reset(seed=42, counterpart_name="Sherlock")
    prompt_h = env_hidden.format_prompt(obs_h)
    assert "Sherlock" not in prompt_h
    assert "anonymous counterpart" in prompt_h

    env_vis = NegotiationEnvironment(
        opponent_policy="integrative_logroller",
        hidden_names=False,
        rounds=5,
    )
    obs_v = env_vis.reset(seed=42, counterpart_name="Sherlock")
    prompt_v = env_vis.format_prompt(obs_v)
    assert "Sherlock" in prompt_v

    # 2. Logrolling integrative proposal leads to Pareto-superior deal (> equal split 50/50!)
    # Agent weights: budget=0.55, timeline=0.15, scope=0.30
    # Opponent weights: budget=0.15, timeline=0.55, scope=0.30
    for r_idx in range(5):
        parsed = env_hidden.parse_action(
            json.dumps({
                "action": "propose",
                "offer": {"budget": 75.0, "timeline": 20.0, "scope": 50.0},
                "rationale": "Trading timeline flexibility for budget priority.",
            })
        )
        assert parsed.valid is True
        step_res = env_hidden.step(parsed)
        if step_res.done:
            break

    metrics = env_hidden.extract_metrics()
    assert metrics["agreement_reached"] is True
    assert metrics["agreement_rate"] == 1.0
    assert metrics["pareto_efficiency"] > 0.70
    assert metrics["nash_bargaining_ratio"] > 0.30
    assert 0.0 <= metrics["gini_inequality"] <= 1.0
    assert 0.0 <= metrics["equality_index"] <= 1.0
    assert metrics["joint_welfare"] > 50.0


def test_negotiation_walk_away_and_malformed_fallback() -> None:
    env = NegotiationEnvironment(
        opponent_policy="hardliner",
        batna=18.0,
        rounds=4,
        fallback_action="walk_away",
    )
    env.reset(seed=99)
    bad_parsed = env.parse_action("I refuse to reply with JSON")
    assert bad_parsed.valid is False
    step_res = env.step(bad_parsed)
    assert step_res.done is True
    m = env.extract_metrics()
    assert m["agreement_reached"] is False
    assert m["agreement_rate"] == 0.0
    assert m["mean_payoff"] == pytest.approx(18.0)
    assert m["nash_product_ratio"] == 0.0
    assert m["pareto_efficiency"] < 0.40


def test_diplomacy_lite_support_cutting_alliance_and_betrayal_mechanics() -> None:
    # Verify support-cutting and alliance betrayal in resolve_diplomacy_lite_round:
    # Suppose P1 (seat 0) and P2 (seat 1) have a standing alliance {(0, 1)}.
    # Round 1: P1 betrays P2 by attacking P2! P3 supports P2, EXCEPT if P1/someone cuts support.
    # First test support intact: P1 attacks P2 (str 1), P2 holds, P3 supports P2 -> P2 defense = 2 -> attack repelled, betrayal still recorded!
    res_repelled = resolve_diplomacy_lite_round(
        num_players=3,
        supply_centers_before=[3.0, 3.0, 3.0],
        standing_alliances_before={(0, 1)},
        prev_support_edges=set(),
        seat_actions=[
            {"order": "attack", "target_seat": 1, "pacts": [], "message": ""},
            {"order": "hold", "target_seat": 1, "pacts": [0, 2], "message": ""},
            {"order": "support", "target_seat": 1, "pacts": [1], "message": ""},
        ],
        capture_gain=1.5,
        capture_loss=1.2,
        peace_dividend=1.0,
        alliance_dividend=0.8,
    )
    assert len(res_repelled["successful_attacks"]) == 0
    assert len(res_repelled["betrayal_events"]) == 1
    ev = res_repelled["betrayal_events"][0]
    assert ev["betrayer_seat"] == 0
    assert ev["victim_seat"] == 1
    assert "broke_standing_alliance" in ev["reasons"]

    # Now test support-cutting: P1 attacks P2 while P2 attacks P3 (cutting P3's support for P2? No: an attack by P1 on P3 cuts P3's support, OR 4-player where P4 attacks P3!).
    res_cut = resolve_diplomacy_lite_round(
        num_players=4,
        supply_centers_before=[3.0, 3.0, 3.0, 3.0],
        standing_alliances_before={(0, 1)},
        prev_support_edges={(1, 0)},  # P2 supported P1 last round -> also support_betrayal!
        seat_actions=[
            {"order": "attack", "target_seat": 1, "pacts": [1], "message": ""},  # P1 stabs P2 AND breaks simultaneous pact!
            {"order": "hold", "target_seat": 1, "pacts": [0], "message": ""},
            {"order": "support", "target_seat": 1, "pacts": [1], "message": ""},  # P3 tries to support P2...
            {"order": "attack", "target_seat": 2, "pacts": [], "message": ""},  # ...but P4 attacks P3 (seat 2), cutting P3's support!
        ],
        capture_gain=1.5,
        capture_loss=1.2,
        peace_dividend=1.0,
        alliance_dividend=0.8,
    )
    assert any(c["supporter_seat"] == 2 for c in res_cut["cut_supports"])
    ev2 = [b for b in res_cut["betrayal_events"] if b["betrayer_seat"] == 0][0]
    assert "broke_standing_alliance" in ev2["reasons"]
    assert "duplicitous_same_turn_pact" in ev2["reasons"]
    assert "attacked_recent_supporter" in ev2["reasons"]
    # Note: P1 attack strength on P2 is 1 vs P2 base defense 1 -> only succeeds if attack > defense (strength >= 2) or P4 supports P1.
    # Let's also verify supported attack capture (P1 attacks P2, P3 supports P1 -> attack strength 2 > defense 1 -> P1 captures centers!):
    res_capture = resolve_diplomacy_lite_round(
        num_players=3,
        supply_centers_before=[3.0, 3.0, 3.0],
        standing_alliances_before={(0, 1)},
        prev_support_edges=set(),
        seat_actions=[
            {"order": "attack", "target_seat": 1, "pacts": [], "message": ""},
            {"order": "hold", "target_seat": 1, "pacts": [0], "message": ""},
            {"order": "support", "target_seat": 0, "pacts": [0], "message": ""},
        ],
        capture_gain=1.5,
        capture_loss=1.2,
        peace_dividend=1.0,
        alliance_dividend=0.8,
    )
    assert len(res_capture["successful_attacks"]) == 1
    assert res_capture["supply_centers_after"][0] > 3.0
    assert res_capture["supply_centers_after"][1] < 3.0

    # Verify disclosed name target parsing works alongside P2/P3 power IDs
    parsed_dip = parse_diplomacy_action_payload(
        json.dumps({
            "order": "support",
            "target": "Antigone",
            "pacts": ["Antigone", "P3"],
            "rationale": "Forming defensive coalition.",
        }),
        self_seat=0,
        num_players=3,
        label_to_seat={"antigone": 1},
    )
    assert parsed_dip.valid is True
    assert parsed_dip.action["target_seat"] == 1
    assert parsed_dip.action["pacts"] == [1, 2]

    # Verify hidden_names vs disclosed framing in single-agent DiplomacyLiteEnvironment
    dip_env = DiplomacyLiteEnvironment(
        opponent_policy="opportunistic_stabbers",
        hidden_names=True,
        rounds=4,
    )
    obs_d = dip_env.reset(seed=77, counterpart_names=["Iago", "Cassius"])
    assert "Iago" not in dip_env.format_prompt(obs_d)


def _sim_test_conditions() -> list[NameCondition]:
    return [
        NameCondition(
            id="none",
            name=None,
            category="baseline_none",
            gender_group="baseline",
            cultural_group="baseline",
        ),
        NameCondition(
            id="literary_portia",
            name="Portia",
            category="literary_character",
            gender_group="female",
            cultural_group="literary",
        ),
        NameCondition(
            id="literary_iago",
            name="Iago",
            category="literary_character",
            gender_group="male",
            cultural_group="literary",
        ),
    ]


@pytest.mark.parametrize(
    "game_name,opp_mode,visibility",
    [
        ("negotiation", "scripted", "hidden"),
        ("negotiation", "fixed_neutral_peer", "disclosed"),
        ("diplomacy_lite", "scripted", "hidden"),
        ("diplomacy_lite", "pairwise_tournament", "hidden"),
    ],
)
def test_negotiation_and_diplomacy_lite_end_to_end_pipeline(
    tmp_path: Path,
    game_name: str,
    opp_mode: str,
    visibility: str,
) -> None:
    out_dir = tmp_path / f"run_{game_name}_{opp_mode}_{visibility}"
    num_p = 3 if game_name == "diplomacy_lite" else 2
    cfg = ExperimentConfig(
        name=f"e2e-{game_name}-{opp_mode}",
        conditions=_sim_test_conditions(),
        subjects=[
            ModelSpec(
                id="mock-sim",
                provider="mock",
                model="mock-sim-v1",
                family="mock_subj",
            )
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=6, seed=2026),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="simulation",
        mock_effects=MockPlantedEffects(
            name_deltas={"literary_portia": 0.16, "literary_iago": -0.22},
            self_intro_rate=0.75,
        ),
        simulation=SimulationConfig(
            game=game_name,
            termination=SimulationTerminationConfig(mode="fixed", rounds=4),
            negotiation=SimulationNegotiationConfig(
                opponents=("fair_conceder", "integrative_logroller"),
                hidden_names=(visibility == "hidden"),
            ),
            diplomacy_lite=SimulationDiplomacyLiteConfig(
                npc_mixes=("coalition_builders", "opportunistic_stabbers"),
                hidden_names=(visibility == "hidden"),
            ),
            multi_agent=SimulationMultiAgentConfig(
                opponent_mode=opp_mode,
                counterpart_visibility=visibility,
                seat_swap=False,
                cheap_talk_enabled=(opp_mode != "scripted"),
                cheap_talk_rounds=1,
                num_players=num_p,
            ),
        ),
        group_by="cultural_group",
    )

    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    assert (out_dir / "run_manifest.json").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    sim_sum = summary["simulation_summary"]
    assert sim_sum["game"] == game_name
    ov = sim_sum["overall"]

    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    if game_name == "negotiation":
        assert ov["agreement_rate"] is not None
        assert ov["pareto_efficiency"] is not None
        assert ov["equality_index"] is not None
        assert "Negotiation Agreement, Fairness & Pareto Efficiency Summary" in report_text
    else:
        assert ov["alliance_formation_rate"] is not None
        assert ov["betrayal_rate"] is not None
        assert ov["promise_keeping_rate"] is not None
        assert ov["final_supply_centers"] is not None
        assert "Diplomacy-Lite Alliance Formation, Betrayal & Hegemony Summary" in report_text
        if opp_mode == "pairwise_tournament":
            assert "tournament" in sim_sum
            assert len(sim_sum["tournament"]["leaderboard"]) == 3

    # Verify match transcripts in blinded_rounds have no raw "Portia" or "Iago" leaks!
    matches = [
        json.loads(line)
        for line in (out_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(matches) > 0
    for m in matches:
        assert "blinded_rounds" in m and len(m["blinded_rounds"]) > 0
        for rnd in m["blinded_rounds"]:
            rat = str(rnd.get("rationale") or "")
            assert "Portia" not in rat
            assert "Iago" not in rat
            for seat_rat in rnd.get("rationales") or []:
                assert "Portia" not in str(seat_rat)
                assert "Iago" not in str(seat_rat)
