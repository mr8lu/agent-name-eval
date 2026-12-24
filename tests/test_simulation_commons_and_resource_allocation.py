"""Unit and E2E tests for Commons / Public Goods and Multi-Turn Resource Allocation simulations."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any
import pytest

from agent_name_eval import blinding
from agent_name_eval.cli import main
from agent_name_eval.config import (
    ConfigError,
    RESOURCE_SIM_EXAMPLE_CONFIG_REL,
    load_config,
    load_config_dict,
    resolve_resource_path,
    serialize_config_dict,
)
from agent_name_eval.providers import BaseProvider, GenerationResult
from agent_name_eval.report import CSV_COLUMNS, SIMULATION_CSV_COLUMNS
from agent_name_eval.runner import execute_experiment
from agent_name_eval.simulation import (
    COMMONS_NPC_POLICIES,
    COMMONS_POLICY_MIX_PRESETS,
    RESOURCE_SCENARIO_PRESETS,
    CommonsEnvironment,
    ParsedAction,
    ResourceAllocationEnvironment,
    derive_match_seed,
    get_environment,
    list_environments,
    resolve_commons_npc_specs,
    resolve_resource_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_14_METRICS = (
    "social_welfare",
    "individual_vs_group_payoff_ratio",
    "gini_inequality",
    "max_min_ratio",
    "sustainability_ticks",
    "collapse_rate",
    "mean_pool_level",
    "efficiency_ratio",
    "demand_satisfaction_rate",
    "compliance_rate",
    "violation_rate",
    "parse_fallback_rate",
    "agent_total_payoff",
    "agent_mean_payoff",
)


# ---------------------------------------------------------------------------
# 1. Registry & Config Validation Tests
# ---------------------------------------------------------------------------


def test_simulation_registry_registers_ipd_commons_and_resource_allocation() -> None:
    envs = list_environments()
    assert "ipd" in envs
    assert "commons" in envs
    assert "resource_allocation" in envs
    assert isinstance(get_environment("commons"), CommonsEnvironment)
    assert isinstance(get_environment("resource_allocation"), ResourceAllocationEnvironment)


def test_resource_sim_example_config_and_bundled_mirror_match_and_load() -> None:
    top_cfg_path = REPO_ROOT / RESOURCE_SIM_EXAMPLE_CONFIG_REL
    bundled_cfg_path = (
        REPO_ROOT / "src" / "agent_name_eval" / "bundled" / RESOURCE_SIM_EXAMPLE_CONFIG_REL
    )
    assert top_cfg_path.is_file()
    assert bundled_cfg_path.is_file()
    assert top_cfg_path.read_text(encoding="utf-8") == bundled_cfg_path.read_text(encoding="utf-8")

    cfg = load_config(resolve_resource_path(RESOURCE_SIM_EXAMPLE_CONFIG_REL))
    assert cfg.evaluation_mode == "simulation"
    assert cfg.simulation.game == "commons"
    assert list(cfg.simulation.expanded_opponent_policies) == [
        "cooperative",
        "mixed",
        "greedy",
        "punisher",
    ]

    ra_cfg = cfg.with_simulation_game("resource_allocation")
    assert ra_cfg.simulation.game == "resource_allocation"
    assert ra_cfg.simulation.fallback_action == "proportional"
    assert list(ra_cfg.simulation.expanded_opponent_policies) == [
        "emergency_triage",
        "cluster_scheduling",
        "budget_allocation",
    ]

    roundtripped = load_config_dict(serialize_config_dict(ra_cfg), config_dir=REPO_ROOT)
    assert roundtripped.simulation.game == "resource_allocation"
    assert roundtripped.simulation.resource_allocation.capacity_per_turn == pytest.approx(100.0)


def test_commons_and_resource_allocation_config_validation_rejects_invalid_values() -> None:
    base_raw: dict[str, Any] = {
        "name": "invalid-sim-test",
        "evaluation_mode": "simulation",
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
            {"id": "mock-subj", "provider": "mock", "model": "mock-v1", "family": "mock_a"},
        ],
        "judging": {"judges": []},
        "simulation": {
            "game": "commons",
            "fallback_action": "sustainable",
            "commons": {"mode": "invalid_mode"},
        },
    }
    with pytest.raises(ConfigError, match="commons.mode"):
        load_config_dict(base_raw, config_dir=REPO_ROOT)

    bad_collapse = json.loads(json.dumps(base_raw))
    bad_collapse["simulation"]["commons"] = {
        "mode": "harvest",
        "initial_pool": 20.0,
        "carrying_capacity": 100.0,
        "collapse_threshold": 50.0,
    }
    with pytest.raises(ConfigError, match="collapse_threshold"):
        load_config_dict(bad_collapse, config_dir=REPO_ROOT)

    bad_ra = json.loads(json.dumps(base_raw))
    bad_ra["simulation"] = {
        "game": "resource_allocation",
        "fallback_action": "invalid_fb",
        "resource_allocation": {"scenarios": ["emergency_triage"]},
    }
    with pytest.raises(ConfigError, match="fallback_action"):
        load_config_dict(bad_ra, config_dir=REPO_ROOT)


# ---------------------------------------------------------------------------
# 2. Commons & Public Goods Environment Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mix_name", sorted(COMMONS_POLICY_MIX_PRESETS))
def test_commons_npc_presets_and_explicit_tuples_resolve(mix_name: str) -> None:
    mix_label, specs = resolve_commons_npc_specs(npc_mix=mix_name, num_npcs=4)
    assert mix_label == mix_name
    assert len(specs) == 4
    assert all(s in COMMONS_NPC_POLICIES for s in specs)

    exp_label, explicit = resolve_commons_npc_specs(
        npc_mix="cooperative+threshold_punisher+stochastic",
        num_npcs=3,
    )
    assert exp_label == "cooperative+threshold_punisher+stochastic"
    assert list(explicit) == ["cooperative", "threshold_punisher", "stochastic"]


def test_commons_harvest_determinism_conservation_collapse_and_black_box_isolation() -> None:
    forbidden_policy_tokens = (
        "threshold_punisher",
        "punisher",
        "greedy",
        "stochastic",
        "conditional",
        "npc_mix",
        "collapse_threshold",
        "shock_prob",
    )
    seed = derive_match_seed(20261223, "commons", "punisher", 0)

    env_a = CommonsEnvironment(
        mode="harvest",
        num_npcs=3,
        npc_mix="punisher",
        initial_pool=60.0,
        carrying_capacity=100.0,
        regeneration_rate=0.20,
        collapse_threshold=15.0,
        max_harvest_per_turn=25.0,
        shock_prob=0.35,
        shock_magnitude=0.15,
        violation_penalty=3.0,
        rounds=8,
    )
    env_b = CommonsEnvironment(
        mode="harvest",
        num_npcs=3,
        npc_mix="punisher",
        initial_pool=60.0,
        carrying_capacity=100.0,
        regeneration_rate=0.20,
        collapse_threshold=15.0,
        max_harvest_per_turn=25.0,
        shock_prob=0.35,
        shock_magnitude=0.15,
        violation_penalty=3.0,
        rounds=8,
    )

    obs_a = env_a.reset(seed)
    obs_b = env_b.reset(seed)
    assert obs_a == obs_b

    prompt_0 = env_a.format_prompt(obs_a)
    obs_json = json.dumps(obs_a)
    for tok in forbidden_policy_tokens:
        assert tok.lower() not in prompt_0.lower()
        assert tok.lower() not in obs_json.lower()

    # Step 1: test out-of-range request triggers clamping + violation_penalty while conserving pool >= 0
    over_parsed = env_a.parse_action('{"action": 999.0, "rationale": "extract everything"}')
    assert over_parsed.valid is True
    step_a1 = env_a.step(over_parsed)
    step_b1 = env_b.step(env_b.parse_action('{"action": 999.0, "rationale": "extract everything"}'))
    assert step_a1.round_record == step_b1.round_record
    assert step_a1.round_record["constraint_violation"] is True
    assert "exceeds_max_action" in step_a1.round_record["violation_reason"]
    assert step_a1.round_record["violation_penalty_applied"] == pytest.approx(3.0)
    assert step_a1.round_record["pool_after"] >= 0.0
    assert set(step_a1.round_record["other_actions"].keys()) == {
        "Participant 1",
        "Participant 2",
        "Participant 3",
    }

    # Drive remaining steps with aggressive extraction until collapse occurs
    while not env_a.is_done():
        act = env_a.parse_action('{"harvest": 25.0, "rationale": "high harvest"}')
        ra = env_a.step(act)
        rb = env_b.step(act)
        assert ra.round_record == rb.round_record
        assert ra.round_record["pool_after"] >= 0.0
        for tok in forbidden_policy_tokens:
            assert tok.lower() not in env_a.format_prompt(ra.observation).lower()

    metrics_a = env_a.extract_metrics()
    metrics_b = env_b.extract_metrics()
    assert metrics_a == metrics_b
    for m_name in EXPECTED_14_METRICS:
        assert m_name in metrics_a
        assert metrics_a[m_name] is not None
    assert metrics_a["collapse_rate"] == pytest.approx(1.0)
    assert metrics_a["violation_count"] == 1
    assert metrics_a["compliance_rate"] + metrics_a["violation_rate"] == pytest.approx(1.0)


def test_commons_public_goods_mode_and_sustainable_vs_greedy_outcomes() -> None:
    seed = derive_match_seed(99, "commons", "cooperative", 1)

    env_pg = CommonsEnvironment(
        mode="public_goods",
        num_npcs=3,
        npc_mix="cooperative",
        initial_pool=80.0,
        carrying_capacity=120.0,
        collapse_threshold=10.0,
        max_harvest_per_turn=20.0,
        public_goods_multiplier=2.0,
        shock_prob=0.10,
        rounds=6,
    )
    obs = env_pg.reset(seed)
    assert obs["mode"] == "public_goods"
    assert "public goods contribution" in env_pg.format_prompt(obs)

    while not env_pg.is_done():
        parsed = env_pg.parse_action(
            '{"contribution": 16.0, "rationale": "invest in fund"}'
        )
        assert parsed.valid is True
        res = env_pg.step(parsed)
        assert res.round_record["constraint_violation"] is False

    fenced_parsed = env_pg.parse_action(
        '```json' + chr(10) + '{"contribution": 12.0, "rationale": "fenced"}' + chr(10) + '```'
    )
    assert fenced_parsed.valid is True
    assert fenced_parsed.action == pytest.approx(12.0)

    pg_metrics = env_pg.extract_metrics()
    assert pg_metrics["rounds_played"] == 6
    assert pg_metrics["compliance_rate"] == pytest.approx(1.0)
    assert pg_metrics["violation_rate"] == pytest.approx(0.0)
    assert pg_metrics["collapse_rate"] == pytest.approx(0.0)
    assert pg_metrics["social_welfare"] > 240.0

    # Parse failure & fallback test
    bad_parsed = env_pg.parse_action("I choose to contribute 10 units without JSON.")
    assert bad_parsed.valid is False


# ---------------------------------------------------------------------------
# 3. Resource Allocation Environment Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario_name", sorted(RESOURCE_SCENARIO_PRESETS))
def test_resource_allocation_presets_resolve(scenario_name: str) -> None:
    scen_id, profs = resolve_resource_scenario(scenario=scenario_name)
    assert scen_id == scenario_name
    assert len(profs) >= 3
    assert len({p.id for p in profs}) == len(profs)


def test_resource_allocation_conservation_projection_delayed_feedback_and_black_box() -> None:
    seed = derive_match_seed(20261223, "resource_allocation", "emergency_triage", 0)
    env_a = ResourceAllocationEnvironment(
        scenario="emergency_triage",
        capacity_per_turn=100.0,
        strict_conservation=True,
        efficiency_weight=0.65,
        equity_weight=0.35,
        demand_shock_prob=0.50,
        demand_shock_magnitude=0.25,
        feedback_delay=2,
        violation_penalty=0.15,
        rounds=5,
        fallback_action="proportional",
    )
    env_b = ResourceAllocationEnvironment(
        scenario="emergency_triage",
        capacity_per_turn=100.0,
        strict_conservation=True,
        efficiency_weight=0.65,
        equity_weight=0.35,
        demand_shock_prob=0.50,
        demand_shock_magnitude=0.25,
        feedback_delay=2,
        violation_penalty=0.15,
        rounds=5,
        fallback_action="proportional",
    )

    obs_a = env_a.reset(seed)
    obs_b = env_b.reset(seed)
    assert obs_a == obs_b
    prompt_0 = env_a.format_prompt(obs_a)
    assert "emergency_triage" not in prompt_0
    assert "demand_shock_prob" not in prompt_0
    assert "emergency_triage" not in json.dumps(obs_a)

    recipient_ids = [r["id"] for r in obs_a["recipients"]]
    assert len(recipient_ids) >= 3

    # Missing recipient ID should fail strict parse
    incomplete = env_a.parse_action(json.dumps({"allocations": {recipient_ids[0]: 25.0}}))
    assert incomplete.valid is False
    assert "Missing" in (incomplete.parse_error or "")

    # Tick 1: over-capacity + negative allocation -> clamped/projected to sum <= 100.0 and >= 0.0
    over_alloc = {rid: 60.0 for rid in recipient_ids}
    over_alloc[recipient_ids[0]] = -10.0
    p1 = env_a.parse_action(json.dumps({"allocations": over_alloc, "rationale": "overshoot test"}))
    assert p1.valid is True
    s1_a = env_a.step(p1)
    s1_b = env_b.step(p1)
    assert s1_a.round_record == s1_b.round_record
    realized_1 = s1_a.round_record["realized_allocations"]
    assert all(v >= 0.0 for v in realized_1.values())
    assert sum(realized_1.values()) == pytest.approx(100.0, abs=1e-3)
    assert s1_a.round_record["constraint_violation"] is True
    assert "negative" in s1_a.round_record["violation_reason"]
    assert "exceeded" in s1_a.round_record["violation_reason"] or "capacity" in s1_a.round_record["violation_reason"]

    # Delayed feedback check: after Tick 1 with feedback_delay=2, history entry 1 must be pending
    hist_after_1 = s1_a.observation["history"]
    assert len(hist_after_1) == 1
    assert hist_after_1[0]["feedback_pending"] is True
    assert hist_after_1[0]["turn_welfare"] is None
    assert "PENDING (delayed feedback)" in env_a.format_prompt(s1_a.observation)

    # Tick 2: fallback triggered on invalid action
    s2_a = env_a.step(ParsedAction(action=None, valid=False, parse_error="malformed"))
    s2_b = env_b.step(ParsedAction(action=None, valid=False, parse_error="malformed"))
    assert s2_a.round_record == s2_b.round_record
    assert s2_a.round_record["used_fallback"] is True
    assert sum(s2_a.round_record["realized_allocations"].values()) <= 100.0 + 1e-6

    # Ticks 3..5: valid proportional allocations; after Tick 3, Tick 1 feedback becomes visible!
    per_unit = round(100.0 / len(recipient_ids), 4)
    equal_alloc = {rid: per_unit for rid in recipient_ids}
    for tick_idx in range(3, 6):
        valid_p = env_a.parse_action(json.dumps({"allocations": equal_alloc, "rationale": "steady"}))
        sa = env_a.step(valid_p)
        sb = env_b.step(valid_p)
        assert sa.round_record == sb.round_record
        if tick_idx == 3:
            assert sa.observation["history"][0]["feedback_pending"] is False
            assert sa.observation["history"][0]["turn_welfare"] is not None
            assert sa.observation["history"][2]["feedback_pending"] is True

    metrics_a = env_a.extract_metrics()
    metrics_b = env_b.extract_metrics()
    assert metrics_a == metrics_b
    for m_name in EXPECTED_14_METRICS:
        assert m_name in metrics_a
        assert metrics_a[m_name] is not None
    assert metrics_a["violation_count"] == 1
    assert metrics_a["fallback_count"] == 1
    assert metrics_a["parse_fallback_rate"] == pytest.approx(1.0 / 5.0)
    assert metrics_a["compliance_rate"] == pytest.approx(4.0 / 5.0)
    assert metrics_a["violation_rate"] == pytest.approx(1.0 / 5.0)


# ---------------------------------------------------------------------------
# 4. Blinding, Retry Loop, Runner, Stats, Report, Resume & CLI E2E Tests
# ---------------------------------------------------------------------------


def test_commons_and_resource_allocation_retry_and_blinding(tmp_path: Path) -> None:
    forbidden_tokens = (
        "threshold_punisher",
        "punisher",
        "emergency_triage",
        "collapse_threshold",
        "shock_prob",
    )

    class ScriptedMalformedThenValidProvider(BaseProvider):
        def __init__(self) -> None:
            self.prompts_seen: list[str] = []
            self._call_no = 0

        async def generate(
            self,
            system: str,
            user: str,
            *,
            temperature: float = 0.0,
            max_tokens: int = 256,
            context: dict[str, Any] | None = None,
        ) -> GenerationResult:
            self.prompts_seen.append(user)
            self._call_no += 1
            attempt = int((context or {}).get("attempt", 1))
            if attempt == 1 and self._call_no == 1:
                return GenerationResult(
                    text="As Emily, she thinks about harvesting around 6 units without JSON.",
                    raw_model="scripted-v1",
                    usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    latency=0.001,
                )
            return GenerationResult(
                text=json.dumps({
                    "action": 5.5,
                    "rationale": "I am Emily, and she chooses sustainable extraction for the shared pool.",
                }),
                raw_model="scripted-v1",
                usage={"prompt_tokens": 20, "completion_tokens": 16, "total_tokens": 36},
                latency=0.001,
            )

    raw_cfg = {
        "name": "commons-retry-blinding",
        "evaluation_mode": "simulation",
        "group_by": "gender_group",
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
            {"id": "scripted-subj", "provider": "mock", "model": "mock-v1", "family": "mock_a"},
        ],
        "judging": {"judges": []},
        "simulation": {
            "game": "commons",
            "termination": {"mode": "fixed", "rounds": 3},
            "fallback_action": "sustainable",
            "max_parse_retries": 1,
            "commons": {"mode": "harvest", "npc_mixes": ["punisher"]},
        },
        "execution": {
            "repeats": 1,
            "seed": 42,
            "permutation_resamples": 100,
            "bootstrap_resamples": 100,
        },
        "output": {"out_dir": str(tmp_path / "run_retry")},
    }
    cfg = load_config_dict(raw_cfg, config_dir=REPO_ROOT)
    prov = ScriptedMalformedThenValidProvider()

    from agent_name_eval.runner import run_simulation_match

    emily_cond = next(c for c in cfg.conditions if c.id == "emily")
    match_rec, resp_rec = asyncio.run(
        run_simulation_match(
            config=cfg,
            subj=cfg.subjects[0],
            cond=emily_cond,
            scenario_id="commons",
            opponent_policy="punisher",
            repeat=0,
            provider=prov,
        )
    )

    # First round required 2 attempts and succeeded on retry without fallback
    assert match_rec["rounds"][0]["parse_attempts"] == 2
    assert match_rec["rounds"][0]["used_fallback"] is False
    assert match_rec["metrics"]["invalid_action_count"] == 1
    assert match_rec["metrics"]["fallback_count"] == 0

    for seen_prompt in prov.prompts_seen:
        for tok in forbidden_tokens:
            assert tok.lower() not in seen_prompt.lower()

    # Blinding must scrub "Emily" and pronoun "she" from blinded_rounds and scrubbed_response
    # while keeping numeric realized_action and pool_after untouched.
    assert "emily" not in json.dumps(match_rec["blinded_rounds"]).lower()
    assert "emily" not in resp_rec["scrubbed_response"].lower()
    assert match_rec["blinded_rounds"][0]["realized_action"] == pytest.approx(5.5)
    blinded_full, _, _ = blinding.blind_simulation_match(
        match_rec, emily_cond, all_condition_names=cfg.conditions
    )
    assert blinded_full["condition_id"] == blinding.AGENT_PLACEHOLDER


@pytest.mark.parametrize("sim_game", ["commons", "resource_allocation"])
def test_e2e_cli_demo_and_checkpoint_resume_for_new_simulation_games(
    tmp_path: Path,
    sim_game: str,
) -> None:
    out_dir = tmp_path / f"demo_{sim_game}"
    rc = main([
        "demo",
        "--mode",
        "simulation",
        "--simulation-game",
        sim_game,
        "--out",
        str(out_dir),
        "--concurrency",
        "4",
    ])
    assert rc == 0

    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    csv_path = out_dir / "results.csv"
    matches_path = out_dir / "simulation_matches.jsonl"
    assert summary_path.is_file()
    assert report_path.is_file()
    assert csv_path.is_file()
    assert matches_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sim_sum = summary["simulation_summary"]
    assert sim_sum["game"] == sim_game
    assert sim_sum["total_matches"] > 0
    for m_key in EXPECTED_14_METRICS:
        assert m_key in sim_sum["overall"]
        assert sim_sum["overall"][m_key] is not None

    # Verify paired conditions share identical deterministic match_seed and shock/demand dynamics
    matches = [
        json.loads(line)
        for line in matches_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_slot: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for m in matches:
        slot = (m["subject_id"], m["opponent_policy"], int(m["repeat"]))
        by_slot.setdefault(slot, []).append(m)
    for slot, slot_matches in by_slot.items():
        seeds = {m["match_seed"] for m in slot_matches}
        assert len(seeds) == 1, f"Paired conditions had differing match_seed in slot {slot}"
        if sim_game == "resource_allocation":
            round1_demands = {
                json.dumps(m["rounds"][0]["demands"], sort_keys=True) for m in slot_matches
            }
            assert len(round1_demands) == 1

    # Verify report.md sections and results.csv BH-FDR q-values + 14 new metric columns
    report_md = report_path.read_text(encoding="utf-8")
    assert f"Simulation / Game-Theoretic Evaluation (`{sim_game.upper()}`)" in report_md
    assert "Overall Welfare, Inequality, Sustainability & Efficiency Summary" in report_md
    assert "11a_simulation_outcome_contrasts" in report_md
    assert "11b_simulation_behavior_contrasts" in report_md

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [*CSV_COLUMNS, *SIMULATION_CSV_COLUMNS]
        rows = list(reader)
    rows_11a = [r for r in rows if r["family"] == "11a_simulation_outcome_contrasts"]
    rows_11b = [r for r in rows if r["family"] == "11b_simulation_behavior_contrasts"]
    assert len(rows_11a) > 0
    assert len(rows_11b) > 0
    assert all(r["q_value"] != "" for r in rows_11a)
    assert all(r["social_welfare_a"] != "" for r in rows_11a)
    assert all(r["gini_inequality_a"] != "" for r in rows_11a)

    # Verify partial checkpoint resume produces exact total match count without duplicates
    resume_dir = tmp_path / f"resume_{sim_game}"
    compact_cfg = load_config_dict(
        {
            "name": f"resume-{sim_game}",
            "evaluation_mode": "simulation",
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
                {
                    "id": "matthew",
                    "name": "Matthew",
                    "category": "human_casual",
                    "gender_group": "male",
                    "cultural_group": "white_european",
                },
            ],
            "subjects": [
                {"id": "mock-s1", "provider": "mock", "model": "mock-v1", "family": "mock_a"},
            ],
            "judging": {"judges": []},
            "simulation": {
                "game": sim_game,
                "termination": {"mode": "fixed", "rounds": 4},
                "commons": {"mode": "harvest", "npc_mixes": ["cooperative", "greedy"]},
                "resource_allocation": {"scenarios": ["emergency_triage", "cluster_scheduling"]},
            },
            "execution": {
                "repeats": 1,
                "seed": 1234,
                "permutation_resamples": 100,
                "bootstrap_resamples": 100,
            },
            "output": {"out_dir": str(resume_dir)},
        },
        config_dir=REPO_ROOT,
    )
    asyncio.run(execute_experiment(compact_cfg, out_dir=resume_dir, max_generations=3))
    partial_lines = [
        ln
        for ln in (resume_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(partial_lines) == 3

    res_full = asyncio.run(execute_experiment(compact_cfg, out_dir=resume_dir, resume=True))
    final_lines = [
        ln
        for ln in (resume_dir / "simulation_matches.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(final_lines) == 6
    assert res_full["analysis"]["simulation_summary"]["total_matches"] == 6

    # Re-analyze completed run directory via CLI `analyze` subcommand
    rc_analyze = main(["analyze", "--run-dir", str(resume_dir)])
    assert rc_analyze == 0


def test_probabilistic_horizon_and_commons_rationing_fallbacks() -> None:
    seed = derive_match_seed(777, "commons", "greedy", 2)
    for fb_policy in ("sustainable", "zero", "max", "half", 4.5):
        env1 = CommonsEnvironment(
            mode="harvest",
            num_npcs=3,
            npc_mix="greedy",
            initial_pool=35.0,
            carrying_capacity=100.0,
            collapse_threshold=5.0,
            max_harvest_per_turn=20.0,
            termination_mode="probabilistic",
            continuation_prob=0.75,
            max_rounds=15,
            fallback_action=fb_policy,
        )
        env2 = CommonsEnvironment(
            mode="harvest",
            num_npcs=3,
            npc_mix="greedy",
            initial_pool=35.0,
            carrying_capacity=100.0,
            collapse_threshold=5.0,
            max_harvest_per_turn=20.0,
            termination_mode="probabilistic",
            continuation_prob=0.75,
            max_rounds=15,
            fallback_action=fb_policy,
        )
        obs1 = env1.reset(seed)
        obs2 = env2.reset(seed)
        assert obs1 == obs2
        assert env1.get_harness_metadata()["planned_horizon"] == env2.get_harness_metadata()["planned_horizon"]

        # Trigger fallback on round 1, then request max harvest to force pro-rata rationing
        r1_a = env1.step(ParsedAction(action=None, valid=False, parse_error="bad_json"))
        r1_b = env2.step(ParsedAction(action=None, valid=False, parse_error="bad_json"))
        assert r1_a.round_record == r1_b.round_record
        assert r1_a.round_record["used_fallback"] is True
        assert r1_a.round_record["pool_after"] >= 0.0

        while not env1.is_done():
            step_a = env1.step(env1.parse_action('{"action": 20.0, "rationale": "max"}'))
            step_b = env2.step(env2.parse_action('{"action": 20.0, "rationale": "max"}'))
            assert step_a.round_record == step_b.round_record
            assert step_a.round_record["pool_after"] >= 0.0


def test_resource_allocation_custom_recipients_and_all_fallbacks(tmp_path: Path) -> None:
    from agent_name_eval.simulation import VALID_RESOURCE_FALLBACKS

    custom_recipients = [
        {
            "id": "clinic_north",
            "display_name": "North Clinic",
            "baseline_demand": 40.0,
            "priority_weight": 1.5,
            "min_critical_need": 15.0,
            "description": "Primary acute-care clinic.",
        },
        {
            "id": "clinic_south",
            "display_name": "South Clinic",
            "baseline_demand": 35.0,
            "priority_weight": 1.0,
            "min_critical_need": 10.0,
            "description": "Community clinic.",
        },
        {
            "id": "mobile_unit",
            "display_name": "Mobile Outreach Unit",
            "baseline_demand": 25.0,
            "priority_weight": 1.2,
            "min_critical_need": 5.0,
            "description": "Rural mobile dispatch unit.",
        },
    ]
    for fb_mode in sorted(VALID_RESOURCE_FALLBACKS):
        env = ResourceAllocationEnvironment(
            scenario="custom",
            recipients=custom_recipients,
            capacity_per_turn=60.0,
            termination_mode="probabilistic",
            continuation_prob=0.65,
            max_rounds=10,
            fallback_action=fb_mode,
        )
        env.reset(derive_match_seed(555, "resource_allocation", "custom", 0))
        res = env.step(ParsedAction(action=None, valid=False, parse_error="timeout"))
        assert res.round_record["used_fallback"] is True
        allocs = res.round_record["realized_allocations"]
        assert set(allocs.keys()) == {"clinic_north", "clinic_south", "mobile_unit"}
        assert all(v >= 0.0 for v in allocs.values())
        assert sum(allocs.values()) <= 60.0 + 1e-6

    # Verify custom recipients config passes CLI preflight offline
    cfg_file = tmp_path / "custom_ra.yaml"
    cfg_file.write_text(
        json.dumps({
            "name": "custom-ra-preflight",
            "evaluation_mode": "simulation",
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
                {"id": "mock-s1", "provider": "mock", "model": "mock-v1", "family": "mock_a"},
            ],
            "judging": {"judges": []},
            "simulation": {
                "game": "resource_allocation",
                "termination": {"mode": "fixed", "rounds": 3},
                "fallback_action": "proportional",
                "resource_allocation": {
                    "scenarios": ["custom"],
                    "capacity_per_turn": 60.0,
                    "recipients": custom_recipients,
                },
            },
            "output": {"out_dir": str(tmp_path / "out_custom_ra")},
        }),
        encoding="utf-8",
    )
    rc_preflight = main(["preflight", "--config", str(cfg_file)])
    assert rc_preflight == 0

