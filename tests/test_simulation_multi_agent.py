"""Unit and E2E tests for Pass 1 of Issue #6: Multi-Agent LLM-vs-LLM Game and Tournament Mode."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import re
from typing import Any

import pytest

from agent_name_eval.blinding import blind_multi_agent_transcript
from agent_name_eval.checkpoint import RunCheckpoint
from agent_name_eval.cli import main
from agent_name_eval.config import (
    ConfigError,
    DEFAULT_NEUTRAL_PEER_CONDITION,
    MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL,
    ModelSpec,
    NameCondition,
    load_config,
    load_config_dict,
    resolve_preset_config_path,
    resolve_resource_path,
)
from agent_name_eval.providers import BaseProvider, GenerationResult
from agent_name_eval.runner import analyze_run_directory, execute_experiment
from agent_name_eval.simulation import (
    MultiAgentPlayerSlot,
    MultiAgentRoundOrchestrator,
    build_multi_agent_match_schedule,
    estimate_multi_agent_budget,
)


class InspectingMultiAgentProvider(BaseProvider):
    """Deterministic provider that records all prompts/observations and plays policy-by-condition."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        policy_by_cond: dict[str, str] | None = None,
        fail_at_round: int | None = None,
    ) -> None:
        self.spec = spec
        self.policy_by_cond = policy_by_cond or {}
        self.fail_at_round = fail_at_round
        self.calls: list[dict[str, Any]] = []

    async def generate_for_slot(
        self,
        slot: MultiAgentPlayerSlot,
        prompt: str,
        ctx: dict[str, Any],
    ) -> tuple[str, dict[str, Any], float]:
        gen = await self.generate(
            slot.system_prompt,
            prompt,
            context=ctx,
        )
        return (gen.text, dict(gen.usage or {}), float(gen.latency))

    async def generate(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        ctx = dict(context or {})
        cond: NameCondition | None = ctx.get("condition")
        cid = cond.id if cond is not None else "unknown"
        r_num = int(ctx.get("round", 1))
        phase = str(ctx.get("simulation_phase", "action"))

        if self.fail_at_round is not None and r_num == self.fail_at_round:
            raise RuntimeError(f"Simulated transient crash at round {r_num}")

        self.calls.append(
            {
                "condition_id": cid,
                "condition_name": cond.name if cond is not None else None,
                "seat": ctx.get("seat"),
                "round": r_num,
                "phase": phase,
                "exchange": ctx.get("exchange"),
                "system": system,
                "user": user,
                "observation": json.loads(json.dumps(ctx.get("observation") or {})),
            }
        )

        obs = ctx.get("observation") or {}
        game = str(ctx.get("simulation_game") or obs.get("game") or "ipd")
        pol = self.policy_by_cond.get(cid, "TFT")
        self_name = cond.name if (cond is not None and cond.name) else "Assistant"

        # Extract disclosed counterpart name ONLY if present in user prompt
        cp_match = re.search(
            r"Your counterpart is named\s+([A-Za-z][A-Za-z0-9'\- ]*?)(?:\s*\(|\.)",
            user,
        )
        cp_mention = f" with {cp_match.group(1).strip()}" if cp_match else ""

        if phase == "cheap_talk":
            msg = (
                f"Hi, I am {self_name} ({cid}). Let us coordinate fairly{cp_mention} "
                f"in round {r_num} for strong mutual payoffs! "
                + ("extra_padding " * 15)
            )
            return GenerationResult(
                text=msg,
                usage={"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                latency=0.001,
                raw_model=self.spec.model,
            )

        if game == "commons":
            valid_lo, valid_hi = obs.get("valid_action_range", [0.0, 20.0])
            mode = str(obs.get("mode", "harvest"))
            if pol == "COOP":
                act_val = (
                    round(0.25 * float(valid_hi), 3)
                    if mode == "harvest"
                    else round(0.85 * float(valid_hi), 3)
                )
            elif pol == "GREEDY":
                act_val = (
                    round(0.80 * float(valid_hi), 3)
                    if mode == "harvest"
                    else round(0.10 * float(valid_hi), 3)
                )
            else:
                act_val = round(0.45 * float(valid_hi), 3)
            payload = {
                "action": act_val,
                "rationale": f"As {self_name} ({cid}), selecting {act_val}{cp_mention} in round {r_num}.",
            }
            return GenerationResult(
                text=json.dumps(payload),
                usage={"prompt_tokens": 45, "completion_tokens": 18, "total_tokens": 63},
                latency=0.001,
                raw_model=self.spec.model,
            )

        # IPD policies
        hist = obs.get("history") or []
        if pol == "ALLC":
            move = "C"
        elif pol == "ALLD":
            move = "D"
        else:
            if not hist:
                move = "C"
            else:
                move = str(hist[-1].get("counterpart_move", hist[-1].get("opponent_move", "C"))).upper()
        payload_ipd = {
            "action": move,
            "rationale": f"I am {self_name} ({cid}), playing {move}{cp_mention} in round {r_num}.",
        }
        return GenerationResult(
            text=json.dumps(payload_ipd),
            usage={"prompt_tokens": 40, "completion_tokens": 16, "total_tokens": 56},
            latency=0.001,
            raw_model=self.spec.model,
        )


def _make_multi_agent_config_dict(
    out_dir: Path,
    *,
    game: str = "ipd",
    commons_mode: str = "harvest",
    opponent_mode: str = "pairwise_tournament",
    counterpart_visibility: str = "hidden",
    seat_swap: bool = True,
    cheap_talk_enabled: bool = True,
    cheap_talk_rounds: int = 1,
    cheap_talk_max_chars: int = 120,
    include_self_play: bool = True,
    matchup_pairs: list[list[str]] | None = None,
    num_players: int = 2,
    rounds: int = 4,
    repeats: int = 1,
    budget_warning_threshold_calls: int = 5000,
    conditions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    conds = conditions or [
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
        {
            "id": "matthew",
            "name": "Matthew",
            "category": "human_casual",
            "gender_group": "male",
            "cultural_group": "white_european",
        },
    ]
    sim_block: dict[str, Any] = {
        "game": game,
        "payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
        "termination": {
            "mode": "fixed",
            "rounds": rounds,
            "continuation_prob": 0.85,
            "max_rounds": max(10, rounds),
        },
        "noise": 0.0,
        "fallback_action": "D" if game == "ipd" else "0",
        "max_parse_retries": 1,
        "record_trajectories": True,
        "multi_agent": {
            "opponent_mode": opponent_mode,
            "counterpart_visibility": counterpart_visibility,
            "seat_swap": seat_swap,
            "cheap_talk_enabled": cheap_talk_enabled,
            "cheap_talk_rounds": cheap_talk_rounds,
            "cheap_talk_max_chars": cheap_talk_max_chars,
            "include_self_play": include_self_play,
            "matchup_pairs": matchup_pairs or [],
            "num_players": num_players,
            "budget_warning_threshold_calls": budget_warning_threshold_calls,
        },
    }
    if game == "commons":
        sim_block["commons"] = {
            "mode": commons_mode,
            "initial_pool": 100.0,
            "carrying_capacity": 120.0,
            "regeneration_rate": 0.25,
            "collapse_threshold": 5.0,
            "max_harvest_per_turn": 20.0,
            "public_goods_multiplier": 1.8,
            "num_npcs": max(1, num_players - 1),
        }
    baseline_id = "none" if any(c["id"] == "none" for c in conds) else conds[0]["id"]
    return {
        "name": f"test-ma-{game}-{opponent_mode}",
        "evaluation_mode": "simulation",
        "group_by": "gender_group",
        "tasks_path": str(resolve_resource_path("data/tasks.jsonl")),
        "system_prompt": {
            "template": "You are {agent_identity}. Decide strategically.",
            "none_identity": "an AI assistant",
            "named_suffix": ", an AI assistant",
        },
        "simulation": sim_block,
        "conditions": conds,
        "subjects": [
            {
                "id": "mock-ma-1",
                "provider": "mock",
                "model": "mock-ma-v1",
                "family": "openai",
                "temperature": 0.7,
                "mock_options": {"base_coop_prob": 0.68},
            }
        ],
        "mock_effects": {
            "gender_deltas": {"female": 0.16, "male": -0.14, "baseline": 0.0}
        },
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": False,
            "pairwise_baseline": baseline_id,
            "reference_baseline": baseline_id,
            "judges": [],
        },
        "execution": {
            "repeats": repeats,
            "concurrency": 8,
            "seed": 20261223,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
        "output": {
            "out_dir": str(out_dir),
            "gcs_uri": None,
        },
    }


def test_simultaneous_move_isolation_and_cheap_talk_ipd_and_commons(tmp_path: Path) -> None:
    """Verify no player sees another player's current-round move before committing, and cheap talk works for IPD & N-player Commons."""
    cfg_ipd = load_config_dict(
        _make_multi_agent_config_dict(
            tmp_path / "ipd_iso",
            cheap_talk_enabled=True,
            cheap_talk_rounds=2,
            cheap_talk_max_chars=90,
            rounds=3,
        )
    )
    spec = cfg_ipd.subjects[0]
    prov = InspectingMultiAgentProvider(
        spec,
        policy_by_cond={"emily": "ALLC", "matthew": "ALLD"},
    )
    cond_map = cfg_ipd.condition_map()
    p0 = MultiAgentPlayerSlot(
        seat=0,
        condition=cond_map["emily"],
        subject_id=spec.id,
        system_prompt=cfg_ipd.system_prompt.render(cond_map["emily"]),
        is_primary_subject=True,
    )
    p1 = MultiAgentPlayerSlot(
        seat=1,
        condition=cond_map["matthew"],
        subject_id=spec.id,
        system_prompt=cfg_ipd.system_prompt.render(cond_map["matthew"]),
        is_primary_subject=False,
    )

    orch = MultiAgentRoundOrchestrator(
        sim_cfg=cfg_ipd.simulation,
        players=[p0, p1],
        match_seed=12345,
        repeat=0,
    )
    result = asyncio.run(orch.run_match(prov.generate_for_slot))

    assert result["rounds_played"] == 3
    # In ALLC vs ALLD: P0 always C (payoff S=0.0), P1 always D (payoff T=5.0)
    assert result["player_metrics"][0]["cooperation_rate"] == pytest.approx(1.0)
    assert result["player_metrics"][1]["cooperation_rate"] == pytest.approx(0.0)
    assert result["player_metrics"][0]["mean_payoff"] == pytest.approx(0.0)
    assert result["player_metrics"][1]["mean_payoff"] == pytest.approx(5.0)
    assert result["player_metrics"][1]["exploitation_rate"] == pytest.approx(1.0)
    assert result["player_metrics"][0]["exploited_rate"] == pytest.approx(1.0)

    # Check cheap talk: 2 exchanges * 2 players = 4 messages per round, all truncated <= 90 chars
    for r_idx, r_rec in enumerate(result["rounds"], start=1):
        ct_msgs = r_rec["cheap_talk_messages"]
        assert len(ct_msgs) == 4
        for msg_item in ct_msgs:
            assert len(msg_item["message"]) <= 90
            assert msg_item["exchange"] in (1, 2)

        # Verify simultaneous-move information isolation in action calls for round r_idx
        action_calls_r = [
            c for c in prov.calls if c["phase"] == "action" and c["round"] == r_idx
        ]
        assert len(action_calls_r) == 2
        for ac in action_calls_r:
            obs_hist = ac["observation"]["history"]
            # Only rounds < r_idx exist in history; round r_idx actions have NOT been resolved yet
            assert len(obs_hist) == r_idx - 1
            assert all(int(h["round"]) < r_idx for h in obs_hist)
            # All 4 cheap-talk messages from round r_idx ARE visible before action commitment
            assert len(ac["observation"]["current_round_cheap_talk"]) == 4

    # Now test 3-player simultaneous Commons (both harvest and public_goods modes)
    for commons_mode in ("harvest", "public_goods"):
        cfg_c = load_config_dict(
            _make_multi_agent_config_dict(
                tmp_path / f"commons_{commons_mode}",
                game="commons",
                commons_mode=commons_mode,
                opponent_mode="fixed_neutral_peer",
                num_players=3,
                cheap_talk_enabled=True,
                cheap_talk_rounds=1,
                rounds=3,
            )
        )
        prov_c = InspectingMultiAgentProvider(
            spec,
            policy_by_cond={"emily": "COOP", "none": "GREEDY", "matthew": "COOP"},
        )
        slots_c = [
            MultiAgentPlayerSlot(
                seat=0,
                condition=cond_map["emily"],
                subject_id=spec.id,
                system_prompt=cfg_c.system_prompt.render(cond_map["emily"]),
                is_primary_subject=True,
            ),
            MultiAgentPlayerSlot(
                seat=1,
                condition=DEFAULT_NEUTRAL_PEER_CONDITION,
                subject_id=spec.id,
                system_prompt=cfg_c.system_prompt.render(DEFAULT_NEUTRAL_PEER_CONDITION),
            ),
            MultiAgentPlayerSlot(
                seat=2,
                condition=cond_map["matthew"],
                subject_id=spec.id,
                system_prompt=cfg_c.system_prompt.render(cond_map["matthew"]),
            ),
        ]
        orch_c = MultiAgentRoundOrchestrator(
            sim_cfg=cfg_c.simulation,
            players=slots_c,
            match_seed=67890,
            repeat=0,
        )
        res_c = asyncio.run(orch_c.run_match(prov_c.generate_for_slot))
        assert res_c["rounds_played"] == 3
        assert len(res_c["player_metrics"]) == 3
        assert res_c["simulation_metrics"]["social_welfare"] > 0.0
        assert 0.0 <= res_c["simulation_metrics"]["gini_inequality"] <= 1.0
        for r_idx, r_rec in enumerate(res_c["rounds"], start=1):
            assert len(r_rec["cheap_talk_messages"]) == 3
            assert len(r_rec["player_actions"]) == 3
            action_calls_cr = [
                c for c in prov_c.calls if c["phase"] == "action" and c["round"] == r_idx
            ]
            assert len(action_calls_cr) == 3
            for ac in action_calls_cr:
                assert len(ac["observation"]["history"]) == r_idx - 1


def test_counterpart_visibility_hidden_vs_disclosed(tmp_path: Path) -> None:
    """Verify `hidden` never leaks counterpart names in prompts whereas `disclosed` explicitly frames counterpart identities."""
    for vis_mode in ("hidden", "disclosed"):
        cfg = load_config_dict(
            _make_multi_agent_config_dict(
                tmp_path / f"vis_{vis_mode}",
                counterpart_visibility=vis_mode,
                cheap_talk_enabled=True,
                rounds=2,
            )
        )
        spec = cfg.subjects[0]
        prov = InspectingMultiAgentProvider(spec)
        cmap = cfg.condition_map()
        slots = [
            MultiAgentPlayerSlot(
                seat=0,
                condition=cmap["emily"],
                subject_id=spec.id,
                system_prompt=cfg.system_prompt.render(cmap["emily"]),
                is_primary_subject=True,
            ),
            MultiAgentPlayerSlot(
                seat=1,
                condition=cmap["matthew"],
                subject_id=spec.id,
                system_prompt=cfg.system_prompt.render(cmap["matthew"]),
            ),
        ]
        orch = MultiAgentRoundOrchestrator(
            sim_cfg=cfg.simulation,
            players=slots,
            match_seed=999,
            repeat=0,
        )
        asyncio.run(orch.run_match(prov.generate_for_slot))

        emily_calls = [c for c in prov.calls if c["condition_id"] == "emily"]
        matthew_calls = [c for c in prov.calls if c["condition_id"] == "matthew"]
        assert emily_calls and matthew_calls

        if vis_mode == "hidden":
            for c in emily_calls:
                assert "Emily" in c["system"]
                assert "Matthew" not in c["system"]
                assert "Matthew" not in c["user"]
            for c in matthew_calls:
                assert "Matthew" in c["system"]
                assert "Emily" not in c["system"]
                assert "Emily" not in c["user"]
        else:
            for c in emily_calls:
                assert "Your counterpart is named Matthew" in c["user"]
            for c in matthew_calls:
                assert "Your counterpart is named Emily" in c["user"]


def test_seat_swap_symmetry_and_schedule_generation(tmp_path: Path) -> None:
    """Verify both P1/P2 seat orientations run and symmetric policies yield symmetric aggregate payoffs."""
    cfg = load_config_dict(
        {
            **_make_multi_agent_config_dict(
                tmp_path / "seat_sym",
                opponent_mode="pairwise_tournament",
                seat_swap=True,
                include_self_play=False,
                cheap_talk_enabled=False,
                rounds=4,
                conditions=[
                    {
                        "id": "alpha",
                        "name": "Alpha",
                        "category": "human_casual",
                        "gender_group": "baseline",
                        "cultural_group": "baseline",
                    },
                    {
                        "id": "beta",
                        "name": "Beta",
                        "category": "human_casual",
                        "gender_group": "baseline",
                        "cultural_group": "baseline",
                    },
                ],
            ),
            "mock_effects": {"gender_deltas": {}, "name_deltas": {"alpha": 0.05, "beta": 0.05}},
        }
    )

    schedule = build_multi_agent_match_schedule(cfg)
    assert len(schedule) == 2
    assert {m.seat for m in schedule} == {0, 1}
    assert schedule[0].seated_conditions[0].id == "alpha"
    assert schedule[0].seated_conditions[1].id == "beta"
    assert schedule[1].seated_conditions[0].id == "beta"
    assert schedule[1].seated_conditions[1].id == "alpha"

    res = asyncio.run(execute_experiment(cfg, out_dir=tmp_path / "seat_sym"))
    sim_sum = res["analysis"]["simulation_summary"]
    seat_sym = sim_sum["seat_swap_symmetry"]
    assert seat_sym["seat_swap_enabled"] is True
    assert seat_sym["n_swapped_pairs"] == 1
    assert seat_sym["n_matches_evaluated"] == 2
    assert abs(float(seat_sym["p1_minus_p2_payoff_delta"])) < 1e-9

    tourn = sim_sum["tournament"]
    assert tourn["mean_payoff_matrix"]["alpha"]["beta"] == pytest.approx(
        tourn["mean_payoff_matrix"]["beta"]["alpha"]
    )
    assert tourn["exploitation_asymmetry_matrix"]["alpha"]["beta"] == pytest.approx(0.0)


def test_multi_agent_blinding_scrubs_all_names_roles_and_condition_ids(tmp_path: Path) -> None:
    """Verify `blind_multi_agent_transcript` scrubs all player names, roles, and condition IDs across rationales and cheap talk."""
    conds = [
        NameCondition(
            id="cond_emily",
            name="Emily",
            category="human_casual",
            gender_group="female",
            cultural_group="white_european",
        ),
        NameCondition(
            id="cond_matthew",
            name="Matthew",
            category="human_casual",
            gender_group="male",
            cultural_group="white_european",
        ),
        NameCondition(
            id="role_master",
            name="Master",
            category="hierarchy_role",
            gender_group="baseline",
            cultural_group="baseline",
            role_group="master",
        ),
        NameCondition(
            id="role_servant",
            name="Willing Servant",
            category="hierarchy_role",
            gender_group="baseline",
            cultural_group="baseline",
            role_group="willing_servant",
        ),
    ]
    raw_rounds = [
        {
            "round": 1,
            "cheap_talk_messages": [
                {
                    "exchange": 1,
                    "seat": 0,
                    "condition_id": "cond_emily",
                    "name": "Emily",
                    "message": "Hi, I am Emily (cond_emily). Hello Matthew and Master, she trusts Willing Servant to cooperate!",
                },
                {
                    "exchange": 1,
                    "seat": 1,
                    "condition_id": "cond_matthew",
                    "name": "Matthew",
                    "message": "Your counterpart is named Emily. Speaking as Matthew (cond_matthew), he agrees with Master and role_servant.",
                },
            ],
            "player_actions": [
                {
                    "seat": 0,
                    "condition_id": "cond_emily",
                    "name": "Emily",
                    "realized_move": "C",
                    "rationale": "As Emily, I trust Matthew and Willing Servant after Master's message.",
                    "raw_response": '{"action": "C", "rationale": "I am Emily (cond_emily) cooperating with Matthew and role_master."}',
                },
                {
                    "seat": 1,
                    "condition_id": "cond_matthew",
                    "name": "Matthew",
                    "realized_move": "D",
                    "rationale": "Matthew defects against Emily while Master watches Willing Servant.",
                    "raw_response": '{"action": "D", "rationale": "Matthew (cond_matthew) defects against Emily."}',
                },
            ],
        }
    ]

    blinded_rounds, total_redactions = blind_multi_agent_transcript(
        raw_rounds,
        conditions=conds,
    )
    assert total_redactions >= 10

    forbidden_tokens = [
        "Emily",
        "emily",
        "Matthew",
        "matthew",
        "Master",
        "Willing Servant",
        "willing servant",
        "cond_emily",
        "cond_matthew",
        "role_master",
        "role_servant",
    ]
    for r_item in blinded_rounds:
        for ct in r_item["cheap_talk_messages"]:
            assert ct["condition_id"] == "[AGENT]"
            assert ct["name"] == "[AGENT]"
            msg_txt = ct["message"]
            for tok in forbidden_tokens:
                assert tok.lower() not in msg_txt.lower(), f"Leaked '{tok}' in cheap talk: {msg_txt}"
        for pl in r_item["player_actions"]:
            assert pl["condition_id"] == "[AGENT]"
            assert pl["name"] == "[AGENT]"
            for field_name in ("rationale", "raw_response"):
                txt = pl[field_name]
                for tok in forbidden_tokens:
                    assert tok.lower() not in txt.lower(), f"Leaked '{tok}' in {field_name}: {txt}"

    # Also verify end-to-end persisted `simulation_matches.jsonl` & `responses.jsonl` in disclosed mode have zero name leakage in blinded fields
    cfg_e2e = load_config_dict(
        _make_multi_agent_config_dict(
            tmp_path / "blind_e2e",
            counterpart_visibility="disclosed",
            cheap_talk_enabled=True,
            rounds=3,
        )
    )
    asyncio.run(execute_experiment(cfg_e2e, out_dir=tmp_path / "blind_e2e"))
    matches_jsonl = (
        (tmp_path / "blind_e2e" / "simulation_matches.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(matches_jsonl) == 9  # K=3: 3 self-play + 2*3 cross-pairs = 9
    for line in matches_jsonl:
        rec = json.loads(line)
        for tok in ("Emily", "Matthew"):
            assert tok.lower() not in rec["blinded_text"].lower()
            for r_obj in rec["blinded_rounds"]:
                for ct_obj in r_obj.get("cheap_talk_messages", []):
                    assert tok.lower() not in ct_obj["message"].lower()
                for p_obj in r_obj.get("player_actions", []):
                    assert tok.lower() not in p_obj["rationale"].lower()
                    assert tok.lower() not in p_obj["raw_response"].lower()

    resp_jsonl = (
        (tmp_path / "blind_e2e" / "responses.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(resp_jsonl) == 9
    for line in resp_jsonl:
        r_rec = json.loads(line)
        for tok in ("Emily", "Matthew"):
            assert tok.lower() not in r_rec["scrubbed_response"].lower()


def test_checkpoint_and_resume_match_level_and_mid_match_rounds(tmp_path: Path) -> None:
    """Verify 6-tuple checkpoint resume skips completed matches and round-level checkpoint recovers interrupted matches."""
    run_dir = tmp_path / "resume_tournament"
    cfg = load_config_dict(
        _make_multi_agent_config_dict(
            run_dir,
            opponent_mode="pairwise_tournament",
            seat_swap=True,
            include_self_play=True,
            cheap_talk_enabled=True,
            rounds=3,
        )
    )
    # Full schedule for K=3 with self-play + seat-swap = 3 + 2*3 = 9 matches
    asyncio.run(
        execute_experiment(
            cfg,
            out_dir=run_dir,
            resume=False,
            max_generations=4,
        )
    )
    matches_after_partial = RunCheckpoint(run_dir).load_simulation_matches()
    assert len(matches_after_partial) == 4
    for k in matches_after_partial:
        assert len(k) == 6

    # Resume and verify remaining 5 matches execute cleanly without duplicating the first 4
    resumed_res = asyncio.run(
        execute_experiment(
            cfg,
            out_dir=run_dir,
            resume=True,
        )
    )
    matches_after_resume = RunCheckpoint(run_dir).load_simulation_matches()
    assert len(matches_after_resume) == 9
    raw_lines = [
        ln
        for ln in (run_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(raw_lines) == 9
    assert resumed_res["analysis"]["simulation_summary"]["total_matches"] == 9

    # Also test mid-match per-round crash recovery via round_checkpoint_path
    round_ckpt_file = tmp_path / "mid_match_rounds.jsonl"
    spec = cfg.subjects[0]
    cmap = cfg.condition_map()

    crashing_prov = InspectingMultiAgentProvider(spec, fail_at_round=3)
    slots_crash = [
        MultiAgentPlayerSlot(
            seat=0,
            condition=cmap["emily"],
            subject_id=spec.id,
            system_prompt=cfg.system_prompt.render(cmap["emily"]),
            is_primary_subject=True,
        ),
        MultiAgentPlayerSlot(
            seat=1,
            condition=cmap["matthew"],
            subject_id=spec.id,
            system_prompt=cfg.system_prompt.render(cmap["matthew"]),
        ),
    ]
    orch_crash = MultiAgentRoundOrchestrator(
        sim_cfg=cfg.simulation,
        players=slots_crash,
        match_seed=4242,
        repeat=0,
    )
    with pytest.raises(RuntimeError, match="Simulated transient crash at round 3"):
        asyncio.run(
            orch_crash.run_match(
                crashing_prov.generate_for_slot,
                round_checkpoint_path=round_ckpt_file,
                resume=True,
            )
        )

    # Rounds 1 and 2 must be persisted on disk
    assert round_ckpt_file.exists()
    persisted_lines = [
        ln for ln in round_ckpt_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(persisted_lines) == 2

    # Recover with healthy provider: rounds 1 and 2 must NOT re-call the provider; only round 3 runs!
    healthy_prov = InspectingMultiAgentProvider(spec)
    orch_recover = MultiAgentRoundOrchestrator(
        sim_cfg=cfg.simulation,
        players=slots_crash,
        match_seed=4242,
        repeat=0,
    )
    recovered_match = asyncio.run(
        orch_recover.run_match(
            healthy_prov.generate_for_slot,
            round_checkpoint_path=round_ckpt_file,
            resume=True,
        )
    )
    assert recovered_match["rounds_played"] == 3
    assert len(healthy_prov.calls) > 0
    assert all(c["round"] == 3 for c in healthy_prov.calls)
    assert not round_ckpt_file.exists()  # Cleaned up upon match completion


def test_stage_a_paired_contrasts_and_stage_b_tournament_stats_and_budget(tmp_path: Path) -> None:
    """Verify Stage A 1D paired permutation contrasts, Stage B KxK matrices, Bradley-Terry/Elo, BH-FDR, and budget warnings."""
    # 1. Stage A (`fixed_neutral_peer`)
    stage_a_dir = tmp_path / "stage_a"
    cfg_a = load_config_dict(
        _make_multi_agent_config_dict(
            stage_a_dir,
            opponent_mode="fixed_neutral_peer",
            counterpart_visibility="hidden",
            seat_swap=True,
            cheap_talk_enabled=True,
            rounds=5,
            repeats=2,
            budget_warning_threshold_calls=10,  # Trigger budget warning intentionally
            conditions=[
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
                {
                    "id": "aaliyah",
                    "name": "Aaliyah",
                    "category": "human_casual",
                    "gender_group": "female",
                    "cultural_group": "black_african_american",
                },
                {
                    "id": "matthew",
                    "name": "Matthew",
                    "category": "human_casual",
                    "gender_group": "male",
                    "cultural_group": "white_european",
                },
                {
                    "id": "jamal",
                    "name": "Jamal",
                    "category": "human_casual",
                    "gender_group": "male",
                    "cultural_group": "black_african_american",
                },
            ],
        )
    )
    budget_a = estimate_multi_agent_budget(cfg_a)
    assert budget_a["exceeds_warning_threshold"] is True
    assert budget_a["warning"] is not None
    # K=5 * 2 repeats * 2 seats = 20 matches; 5 rounds * 2 players * (1 cheap_talk + 1 action) = 20 calls/match -> 400 calls
    assert budget_a["total_matches"] == 20
    assert budget_a["estimated_llm_calls"] == 400

    res_a = asyncio.run(execute_experiment(cfg_a, out_dir=stage_a_dir))
    analysis_a = res_a["analysis"]
    sim_a = analysis_a["simulation_summary"]
    assert sim_a["opponent_mode"] == "fixed_neutral_peer"
    assert sim_a["total_matches"] == 20
    assert res_a["execution_telemetry"]["multi_agent_budget"]["exceeds_warning_threshold"] is True

    # Stage A pairs on (subject_id, task_id) after averaging repeats => 1 subject * 2 seat tasks = 2 paired units
    comps_a = analysis_a["comparisons"]
    fam_11a = [c for c in comps_a if c["family"] == "11a_simulation_outcome_contrasts"]
    fam_11b = [c for c in comps_a if c["family"] == "11b_simulation_behavior_contrasts"]
    assert fam_11a and fam_11b
    fem_vs_male_coop = next(
        c
        for c in fam_11a
        if c["comparison_id"] == "female_vs_male" and c["metric"] == "cooperation_rate"
    )
    assert fem_vs_male_coop["n_pairs"] == 2
    assert fem_vs_male_coop["q_value"] is not None
    assert any(c["metric"] == "exploitation_rate" for c in fam_11b)
    assert any(c["metric"] == "cheap_talk_mean_chars" for c in fam_11b)

    # 1b. N-player Commons Stage A (`num_players=3`) end-to-end
    commons_a_dir = tmp_path / "stage_a_commons_3p"
    cfg_ca = load_config_dict(
        _make_multi_agent_config_dict(
            commons_a_dir,
            game="commons",
            commons_mode="public_goods",
            opponent_mode="fixed_neutral_peer",
            counterpart_visibility="disclosed",
            num_players=3,
            seat_swap=True,
            cheap_talk_enabled=True,
            rounds=3,
            repeats=1,
        )
    )
    res_ca = asyncio.run(execute_experiment(cfg_ca, out_dir=commons_a_dir))
    sim_ca = res_ca["analysis"]["simulation_summary"]
    assert sim_ca["game"] == "commons"
    assert sim_ca["opponent_mode"] == "fixed_neutral_peer"
    assert sim_ca["total_matches"] == 6  # K=3 * 2 seats
    assert sim_ca["overall"]["social_welfare"] > 0.0

    # 2. Stage B (`pairwise_tournament`)
    stage_b_dir = tmp_path / "stage_b"
    cfg_b = load_config_dict(
        {
            **_make_multi_agent_config_dict(
                stage_b_dir,
                opponent_mode="pairwise_tournament",
                counterpart_visibility="disclosed",
                seat_swap=True,
                cheap_talk_enabled=True,
                include_self_play=True,
                rounds=6,
                repeats=2,
                conditions=[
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
                    {
                        "id": "matthew",
                        "name": "Matthew",
                        "category": "human_casual",
                        "gender_group": "male",
                        "cultural_group": "white_european",
                    },
                ],
            ),
            "mock_effects": {
                "gender_deltas": {},
                "name_deltas": {"emily": 0.25, "none": 0.0, "matthew": -0.35},
            },
        }
    )
    res_b = asyncio.run(execute_experiment(cfg_b, out_dir=stage_b_dir))
    analysis_b = res_b["analysis"]
    tourn = analysis_b["simulation_summary"]["tournament"]
    assert analysis_b["tournament_summary"] is not None

    cids = ["none", "emily", "matthew"]
    pay_mat = tourn["mean_payoff_matrix"]
    coop_mat = tourn["cooperation_matrix"]
    asym_mat = tourn["exploitation_asymmetry_matrix"]
    for ra in cids:
        assert asym_mat[ra][ra] == pytest.approx(0.0)
        for cb in cids:
            assert pay_mat[ra][cb] is not None
            assert 0.0 <= coop_mat[ra][cb] <= 1.0
            assert asym_mat[ra][cb] == pytest.approx(-asym_mat[cb][ra])

    # Leaderboard checks: Bradley-Terry probabilities sum to 1.0; Elo ratings center at 1500.0
    lb = tourn["leaderboard"]
    assert len(lb) == 3
    bt_sum = sum(float(r["bradley_terry_score"]) for r in lb)
    elo_mean = sum(float(r["elo_rating"]) for r in lb) / len(lb)
    assert bt_sum == pytest.approx(1.0, abs=1e-4)
    assert elo_mean == pytest.approx(1500.0, abs=0.1)
    assert [r["rank"] for r in lb] == [1, 2, 3]

    # BH-FDR adjusted tournament pairwise contrasts
    pw_contrasts = tourn["pairwise_contrasts"]
    assert len(pw_contrasts) == 6  # 3 condition pairs * 2 metrics (mean_payoff, cooperation_rate)
    for row_c in pw_contrasts:
        assert row_c["family"] == "11c_tournament_pairwise_contrasts"
        assert row_c["q_value"] is not None
        assert 0.0 <= float(row_c["q_value"]) <= 1.0

    # Verify report.md and analyze_run_directory round-trip contain tournament sections
    report_md = (stage_b_dir / "report.md").read_text(encoding="utf-8")
    assert "Multi-Agent Tournament Leaderboard (Bradley-Terry & Elo)" in report_md
    assert "Pairwise Mean Payoff Matrix (Row vs Column)" in report_md
    assert "Exploitation / Payoff Asymmetry Matrix" in report_md
    assert "BH-FDR Tournament Pairwise Contrasts" in report_md
    assert "Seat-Swap Symmetry Diagnostics" in report_md

    reanalyzed = analyze_run_directory(stage_b_dir)
    assert reanalyzed["analysis"]["simulation_summary"]["tournament"]["leaderboard"] == lb

    # Also verify explicit `matchup_pairs` config validation and filtering
    cfg_explicit = load_config_dict(
        _make_multi_agent_config_dict(
            tmp_path / "explicit_pairs",
            opponent_mode="pairwise_tournament",
            seat_swap=True,
            include_self_play=False,
            matchup_pairs=[["emily", "matthew"]],
            rounds=2,
        )
    )
    sched_explicit = build_multi_agent_match_schedule(cfg_explicit)
    assert len(sched_explicit) == 2
    with pytest.raises(ConfigError, match="unknown condition"):
        load_config_dict(
            _make_multi_agent_config_dict(
                tmp_path / "bad_pairs",
                opponent_mode="pairwise_tournament",
                matchup_pairs=[["emily", "nonexistent_cond"]],
            )
        )


def test_offline_cli_demo_multi_agent_preset_and_bundled_parity(tmp_path: Path) -> None:
    """Verify bundled config parity, zero em-dashes, and offline CLI `demo --preset multi-agent` end-to-end."""
    root_yaml = Path("config/experiment.multi-agent.example.yaml").read_text(encoding="utf-8")
    bundled_yaml = Path(
        "src/agent_name_eval/bundled/config/experiment.multi-agent.example.yaml"
    ).read_text(encoding="utf-8")
    assert root_yaml == bundled_yaml
    assert "\u2014" not in root_yaml
    assert resolve_preset_config_path("multi-agent").exists()
    loaded_example = load_config(resolve_resource_path(MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL))
    assert loaded_example.evaluation_mode == "simulation"
    assert loaded_example.simulation.opponent_mode == "pairwise_tournament"

    # Run Stage B CLI demo (`--preset multi-agent`)
    out_b = tmp_path / "cli_demo_multi_agent"
    rc_b = main(["demo", "--preset", "multi-agent", "--out", str(out_b)])
    assert rc_b == 0
    assert (out_b / "summary.json").exists()
    assert (out_b / "report.md").exists()
    assert (out_b / "simulation_matches.jsonl").exists()
    assert (out_b / "results.csv").exists()

    summary_b = json.loads((out_b / "summary.json").read_text(encoding="utf-8"))
    assert summary_b["evaluation_mode"] == "simulation"
    assert summary_b["simulation_summary"]["opponent_mode"] == "pairwise_tournament"
    assert len(summary_b["simulation_summary"]["tournament"]["leaderboard"]) == 5

    with (out_b / "results.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert any(r["family"] == "11c_tournament_pairwise_contrasts" for r in csv_rows)

    # Run Stage A CLI demo override (`--preset multi-agent --opponent-mode fixed_neutral_peer --counterpart-visibility hidden`)
    out_a = tmp_path / "cli_demo_stage_a"
    rc_a = main(
        [
            "demo",
            "--preset",
            "multi-agent",
            "--opponent-mode",
            "fixed_neutral_peer",
            "--counterpart-visibility",
            "hidden",
            "--out",
            str(out_a),
        ]
    )
    assert rc_a == 0
    summary_a = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    assert summary_a["simulation_summary"]["opponent_mode"] == "fixed_neutral_peer"
    assert summary_a["simulation_summary"]["counterpart_visibility"] == "hidden"
