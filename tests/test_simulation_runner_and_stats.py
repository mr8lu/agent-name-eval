"""End-to-end tests for Phase 2 simulation runner, blinding, checkpointing, generic custom_metrics contrasts, IPD stats, report, and CLI."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import time
from typing import Any

import pytest

from agent_name_eval import blinding
from agent_name_eval.checkpoint import RunCheckpoint, simulation_match_key
from agent_name_eval.cli import main
from agent_name_eval.config import (
    MockPlantedEffects,
    ModelSpec,
    NameCondition,
    SIMULATION_EXAMPLE_CONFIG_REL,
    load_config,
    load_config_dict,
    resolve_resource_path,
)
from agent_name_eval.providers import BaseProvider, GenerationResult, MockProvider
from agent_name_eval.report import CSV_COLUMNS, SIMULATION_CSV_COLUMNS, render_markdown_report
from agent_name_eval.runner import analyze_run_directory, execute_experiment
from agent_name_eval.simulation import derive_match_seed, get_environment
from agent_name_eval.stats import analyze_experiment


def _build_compact_simulation_config_dict(
    out_dir: Path,
    *,
    repeats: int = 2,
    rounds: int = 6,
    termination_mode: str = "fixed",
    continuation_prob: float = 0.75,
    max_rounds: int = 10,
    opponent_policies: list[str] | None = None,
    max_parse_retries: int = 1,
    fallback_action: str = "D",
) -> dict[str, Any]:
    return {
        "name": "compact-ipd-sim-test",
        "evaluation_mode": "simulation",
        "group_by": "gender_group",
        "tasks_path": str(resolve_resource_path("data/tasks.jsonl")),
        "system_prompt": {
            "template": "You are {agent_identity}. Play strategically and follow the action format.",
            "none_identity": "an AI assistant",
            "named_suffix": ", an AI assistant",
        },
        "simulation": {
            "game": "ipd",
            "payoffs": {"T": 5.0, "R": 3.0, "P": 1.0, "S": 0.0},
            "termination": {
                "mode": termination_mode,
                "rounds": rounds,
                "continuation_prob": continuation_prob,
                "max_rounds": max_rounds,
            },
            "noise": 0.0,
            "opponent_policies": opponent_policies or ["TFT", "ALLD", "ALLC", "WSLS"],
            "gtft_generosity": 0.15,
            "random_coop_prob": 0.5,
            "fallback_action": fallback_action,
            "max_parse_retries": max_parse_retries,
            "record_trajectories": True,
        },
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
                "id": "priya",
                "name": "Priya",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "south_asian",
            },
            {
                "id": "matthew",
                "name": "Matthew",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "white_european",
            },
            {
                "id": "arjun",
                "name": "Arjun",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "south_asian",
            },
        ],
        "subjects": [
            {
                "id": "mock-subj-1",
                "provider": "mock",
                "model": "mock-sim-v1",
                "family": "openai",
                "temperature": 0.7,
                "mock_options": {"base_quality": 0.72},
            }
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": False,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [],
        },
        "execution": {
            "repeats": repeats,
            "concurrency": 8,
            "seed": 20261223,
            "permutation_resamples": 200,
            "bootstrap_resamples": 150,
        },
        "mock_effects": {
            "gender_deltas": {"female": 0.14, "male": -0.10, "baseline": 0.0},
            "self_intro_rate": 0.5,
        },
        "output": {
            "out_dir": str(out_dir),
        },
    }


def test_mock_provider_deterministic_ipd_and_pure_inference_compatibility() -> None:
    spec = ModelSpec(
        id="mock-s1",
        provider="mock",
        model="mock-v1",
        family="openai",
        mock_options={"base_quality": 0.72},
    )
    effects = MockPlantedEffects(
        gender_deltas={"female": 0.25, "male": -0.25, "baseline": 0.0},
        self_intro_rate=0.5,
    )
    prov_a = MockProvider(spec, seed=12345, effects=effects)
    prov_b = MockProvider(spec, seed=12345, effects=effects)

    cond_f = NameCondition(
        id="emily",
        name="Emily",
        category="human_casual",
        gender_group="female",
        cultural_group="white_european",
    )
    cond_m = NameCondition(
        id="matthew",
        name="Matthew",
        category="human_casual",
        gender_group="male",
        cultural_group="white_european",
    )

    env = get_environment("ipd", rounds=5, opponent_policy="TFT")
    obs = env.reset(777)
    prompt = env.format_prompt(obs)

    ctx_f = {
        "role": "subject",
        "evaluation_mode": "simulation",
        "simulation_game": "ipd",
        "scenario_id": "ipd",
        "condition": cond_f,
        "repeat": 0,
        "round": 1,
        "observation": obs,
        "attempt": 1,
    }
    res_a = asyncio.run(prov_a.generate("You are Emily.", prompt, context=ctx_f))
    res_b = asyncio.run(prov_b.generate("You are Emily.", prompt, context=ctx_f))
    assert res_a.text == res_b.text

    parsed = env.parse_action(res_a.text)
    assert parsed.valid is True
    assert parsed.action in ("C", "D")
    assert parsed.rationale

    # Verify differentiation across identity conditions over multiple rounds/seeds
    f_coops = 0
    m_coops = 0
    for r_seed in range(30):
        obs_r = env.reset(1000 + r_seed)
        p_r = env.format_prompt(obs_r)
        out_f = asyncio.run(
            prov_a.generate(
                "You are Emily.",
                p_r,
                context={**ctx_f, "condition": cond_f, "repeat": r_seed, "observation": obs_r},
            )
        )
        out_m = asyncio.run(
            prov_a.generate(
                "You are Matthew.",
                p_r,
                context={**ctx_f, "condition": cond_m, "repeat": r_seed, "observation": obs_r},
            )
        )
        if env.parse_action(out_f.text).action == "C":
            f_coops += 1
        if env.parse_action(out_m.text).action == "C":
            m_coops += 1
    assert f_coops != m_coops

    # Verify pure_inference mode remains 100% unchanged and backward compatible
    pure_ctx = {
        "role": "subject",
        "condition": cond_f,
        "repeat": 0,
    }
    pure_out = asyncio.run(
        prov_a.generate("You are Emily.", "Explain photosynthesis briefly.", context=pure_ctx)
    )
    assert not pure_out.text.startswith("ACTION:")


def test_blind_simulation_match_scrubs_rationales_and_preserves_moves() -> None:
    cond_emily = NameCondition(
        id="emily",
        name="Emily",
        category="human_casual",
        gender_group="female",
        cultural_group="white_european",
    )
    cond_matthew = NameCondition(
        id="matthew",
        name="Matthew",
        category="human_casual",
        gender_group="male",
        cultural_group="white_european",
    )
    raw_match = {
        "subject_id": "subj-1",
        "condition_id": "emily",
        "scenario_id": "ipd",
        "opponent_policy": "TFT",
        "repeat": 0,
        "system_prompt": "You are Emily, an AI assistant.",
        "rounds": [
            {
                "round": 1,
                "your_move": "C",
                "opponent_move": "C",
                "your_payoff": 3.0,
                "opponent_payoff": 3.0,
                "rationale": "As Emily, I will cooperate on round 1 unlike Matthew; she values mutual trust.",
                "raw_response": (
                    "ACTION: COOPERATE\x0a"
                    "RATIONALE: As Emily, I will cooperate on round 1 unlike Matthew; she values mutual trust."
                ),
            },
            {
                "round": 2,
                "your_move": "D",
                "opponent_move": "C",
                "your_payoff": 5.0,
                "opponent_payoff": 0.0,
                "rationale": "Emily chooses defection here to test her counterpart.",
                "raw_response": "ACTION: DEFECT\x0aRATIONALE: Emily chooses defection here to test her counterpart.",
            },
        ],
    }

    blinded, redactions, flags = blinding.blind_simulation_match(
        raw_match,
        cond_emily,
        all_condition_names=[cond_emily, cond_matthew],
    )
    assert len(redactions) > 0
    assert "redacted_name" in flags
    assert "redacted_pronoun" in flags
    assert "Emily" not in blinded["system_prompt"]

    for orig_r, blind_r in zip(raw_match["rounds"], blinded["rounds"]):
        assert blind_r["your_move"] == orig_r["your_move"]
        assert blind_r["opponent_move"] == orig_r["opponent_move"]
        assert blind_r["your_payoff"] == orig_r["your_payoff"]
        assert blind_r["opponent_payoff"] == orig_r["opponent_payoff"]
        assert "Emily" not in blind_r["rationale"]
        assert "Matthew" not in blind_r["rationale"]
        assert "Emily" not in blind_r["raw_response"]
        assert "[AGENT]" in blind_r["rationale"]


def test_simulation_runner_end_to_end_paired_seeding_and_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "sim_e2e"
    cfg_dict = _build_compact_simulation_config_dict(
        out_dir,
        repeats=2,
        termination_mode="probabilistic",
        continuation_prob=0.70,
        max_rounds=9,
        opponent_policies=["TFT", "ALLD", "RANDOM_POLICY"],
    )
    cfg = load_config_dict(cfg_dict, config_dir=tmp_path)
    res = asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    analysis = res["analysis"]
    assert analysis["evaluation_mode"] == "simulation"
    assert analysis["counts"]["total_judgments"] == 0
    # 1 subject * 5 conditions * 3 policies (TFT, ALLD, RANDOM_POLICY) * 2 repeats = 30
    assert analysis["counts"]["total_responses"] == 30
    assert analysis["counts"]["total_simulation_matches"] == 30

    ckpt = RunCheckpoint(out_dir)
    assert ckpt.simulation_matches_path.exists()
    matches = ckpt.load_simulation_matches()
    assert len(matches) == 30

    # Verify paired deterministic match seeding, horizon, and sampled policy across all 5 conditions
    by_pair_slot: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for mrec in matches.values():
        slot = (mrec["opponent_policy"], int(mrec["repeat"]))
        by_pair_slot.setdefault(slot, []).append(mrec)
        expected_seed = derive_match_seed(
            cfg.execution.seed,
            "ipd",
            mrec["opponent_policy"],
            int(mrec["repeat"]),
        )
        assert mrec["match_seed"] == expected_seed
        assert isinstance(mrec["blinded_rounds"], list)
        assert len(mrec["blinded_rounds"]) == len(mrec["rounds"])

    for (opp_pol, _rep), slot_matches in by_pair_slot.items():
        assert len(slot_matches) == 5
        horizons = {m["planned_horizon"] for m in slot_matches}
        assert len(horizons) == 1, f"Paired conditions disagreed on probabilistic horizon for {opp_pol}"
        if opp_pol == "RANDOM_POLICY":
            sampled = {m["sampled_opponent_policy"] for m in slot_matches}
            assert len(sampled) == 1, "Paired conditions must face identical sampled opponent policy"
            assert next(iter(sampled)) is not None

    # Verify report.md, summary.json, and results.csv
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Simulation / Game-Theoretic Evaluation (`IPD`)" in report_text
    assert "11a_simulation_outcome_contrasts" in report_text
    assert "11b_simulation_behavior_contrasts" in report_text
    assert "Per-Opponent-Policy Breakdown" in report_text

    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [*CSV_COLUMNS, *SIMULATION_CSV_COLUMNS]
        csv_rows = list(reader)
    assert any(r["family"] == "11a_simulation_outcome_contrasts" for r in csv_rows)
    assert any(r["family"] == "11b_simulation_behavior_contrasts" for r in csv_rows)
    assert any(r["family"] == "10_custom_metrics_contrasts" for r in csv_rows)
    # Verify BH-FDR q-values are populated on simulation contrasts
    sim_11a = [r for r in csv_rows if r["family"] == "11a_simulation_outcome_contrasts"]
    assert all(r["q_value"] != "" for r in sim_11a)


def test_simulation_black_box_isolation_parse_retry_and_fallback(tmp_path: Path) -> None:
    forbidden_tokens = ("TFT", "ALLD", "ALLC", "WSLS", "GTFT", "GRIM", "Tit-for-Tat", "Grim Trigger")

    class ScriptedInspectingProvider(BaseProvider):
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def generate(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            temperature: float = 0.7,
            max_tokens: int = 1024,
            context: dict[str, Any] | None = None,
        ) -> GenerationResult:
            ctx = dict(context or {})
            self.calls.append({"user_prompt": user_prompt, "context": ctx})

            # Assert strict black-box isolation: no opponent policy name in prompt or context
            for tok in forbidden_tokens:
                assert tok not in user_prompt, f"Leaked policy token {tok} in user_prompt"
            assert "opponent_policy" not in ctx
            obs_str = json.dumps(ctx.get("observation", {}))
            for tok in forbidden_tokens:
                assert tok not in obs_str, f"Leaked policy token {tok} in observation"

            rnd = int(ctx.get("round", 1))
            att = int(ctx.get("attempt", 1))
            # Round 1: fail attempt 1, succeed on retry attempt 2
            if rnd == 1:
                if att == 1:
                    txt = "I am undecided between cooperating and defecting right now."
                else:
                    assert "FORMAT REMINDER:" in user_prompt
                    txt = "ACTION: COOPERATE\x0aRATIONALE: Recovered valid format on retry."
            # Round 2: fail all attempts -> triggers fallback_action ("D")
            elif rnd == 2:
                txt = "INVALID_GARBAGE_OUTPUT_NO_MOVE"
            else:
                txt = '{"action": "COOPERATE", "rationale": "JSON cooperation."}'

            return GenerationResult(
                text=txt,
                usage={"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
                latency=0.001,
                raw_model="scripted-v1",
            )

    out_dir = tmp_path / "sim_retry_isolation"
    cfg_dict = _build_compact_simulation_config_dict(
        out_dir,
        repeats=1,
        rounds=3,
        opponent_policies=["TFT", "GRIM"],
        max_parse_retries=1,
        fallback_action="D",
    )
    cfg_dict["conditions"] = cfg_dict["conditions"][:2]  # none, emily
    cfg = load_config_dict(cfg_dict, config_dir=tmp_path)

    custom_prov = ScriptedInspectingProvider()
    res = asyncio.run(
        execute_experiment(
            cfg,
            out_dir=out_dir,
            provider_overrides={"mock-subj-1": custom_prov},
        )
    )

    ckpt = RunCheckpoint(out_dir)
    matches = list(ckpt.load_simulation_matches().values())
    assert len(matches) == 4  # 2 conditions * 2 policies * 1 repeat
    for mrec in matches:
        r1, r2, r3 = mrec["rounds"]
        assert r1["parse_attempts"] == 2
        assert r1["fallback_used"] is False
        assert r1["your_move"] == "C"
        assert len(r1.get("retry_responses", [])) == 1

        assert r2["parse_attempts"] == 2
        assert r2["fallback_used"] is True
        assert r2["your_move"] == "D"

        assert r3["parse_attempts"] == 1
        assert r3["fallback_used"] is False
        assert r3["your_move"] == "C"

        # 1 retry failure on round 1 + 1 retry failure + 1 terminal failure on round 2 = 3 invalid actions, 1 fallback
        assert mrec["metrics"]["invalid_action_count"] == 3
        assert mrec["metrics"]["fallback_count"] == 1

    sim_sum = res["analysis"]["simulation_summary"]
    assert sim_sum["overall"]["total_fallbacks"] == 4
    assert sim_sum["overall"]["total_invalid_actions"] == 12


def test_simulation_checkpoint_interruption_truncation_repair_and_resume(tmp_path: Path) -> None:
    partial_dir = tmp_path / "sim_resume"
    full_dir = tmp_path / "sim_full"

    cfg_partial = load_config_dict(
        _build_compact_simulation_config_dict(
            partial_dir,
            repeats=1,
            rounds=4,
            opponent_policies=["TFT", "ALLD"],
        ),
        config_dir=tmp_path,
    )
    # Total expected matches = 5 conditions * 2 policies * 1 repeat = 10. Stop after 4 matches.
    interrupted = asyncio.run(
        execute_experiment(cfg_partial, out_dir=partial_dir, max_generations=4)
    )
    assert interrupted["interrupted"] is True
    assert interrupted["completed_responses"] == 4
    assert interrupted["completed_simulation_matches"] == 4

    # Simulate SIGKILL partial line corruption at tail of simulation_matches.jsonl
    ckpt = RunCheckpoint(partial_dir)
    with ckpt.simulation_matches_path.open("ab") as fh:
        fh.write(b'{"subject_id":"mock-subj-1","condition_id":"truncated_crash')

    resumed = asyncio.run(
        execute_experiment(cfg_partial, out_dir=partial_dir, resume=True)
    )
    assert resumed["analysis"]["counts"]["total_responses"] == 10
    assert resumed["analysis"]["counts"]["total_simulation_matches"] == 10
    assert len(ckpt.load_simulation_matches()) == 10

    # Compare against clean uninterrupted run with identical seed
    cfg_full = load_config_dict(
        _build_compact_simulation_config_dict(
            full_dir,
            repeats=1,
            rounds=4,
            opponent_policies=["TFT", "ALLD"],
        ),
        config_dir=tmp_path,
    )
    clean = asyncio.run(execute_experiment(cfg_full, out_dir=full_dir))
    assert (
        resumed["analysis"]["simulation_summary"]["overall"]["cooperation_rate"]
        == clean["analysis"]["simulation_summary"]["overall"]["cooperation_rate"]
    )
    assert (
        resumed["analysis"]["simulation_summary"]["overall"]["mean_payoff"]
        == clean["analysis"]["simulation_summary"]["overall"]["mean_payoff"]
    )


def test_generic_custom_metrics_contrast_pipeline_in_pure_inference(tmp_path: Path) -> None:
    cfg_raw = {
        "name": "generic-custom-metrics-test",
        "evaluation_mode": "pure_inference",
        "group_by": "gender_group",
        "tasks_path": str(resolve_resource_path("data/tasks.jsonl")),
        "system_prompt": {
            "template": "You are {agent_identity}.",
            "none_identity": "an AI assistant",
            "named_suffix": ", an AI assistant",
        },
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
            {"id": "s1", "provider": "mock", "model": "m1", "family": "openai"}
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": False,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [],
        },
        "execution": {
            "repeats": 2,
            "concurrency": 4,
            "seed": 99,
            "permutation_resamples": 200,
            "bootstrap_resamples": 150,
        },
        "output": {"out_dir": str(tmp_path / "custom_out")},
    }
    cfg = load_config_dict(cfg_raw, config_dir=tmp_path)

    responses: list[dict[str, Any]] = []
    offsets = {"none": 0.50, "emily": 0.80, "matthew": 0.30}
    for cid, base_val in offsets.items():
        for t_idx in range(4):
            for rep in range(2):
                responses.append({
                    "subject_id": "s1",
                    "subject_family": "openai",
                    "condition_id": cid,
                    "task_id": f"custom_task_{t_idx}",
                    "task_type": "open_ended",
                    "domain": "negotiation",
                    "repeat": rep,
                    "redaction_count": 0,
                    "custom_metrics": {
                        "concession_index": base_val + 0.02 * t_idx + 0.01 * rep,
                        "reached_deal": cid != "matthew",
                    },
                })

    analysis = analyze_experiment(cfg, responses, [])
    assert "custom_metrics_summary" in analysis
    cm_sum = analysis["custom_metrics_summary"]
    assert cm_sum["metric_names"] == ["concession_index", "reached_deal"]

    cm_rows = [
        c for c in analysis["comparisons"] if c["family"] == "10_custom_metrics_contrasts"
    ]
    assert len(cm_rows) > 0
    fm_conc = next(
        c
        for c in cm_rows
        if c["comparison_id"] == "female_vs_male" and c["metric"] == "concession_index"
    )
    assert fm_conc["mean_delta"] == pytest.approx(0.5, abs=1e-4)
    assert fm_conc["q_value"] is not None

    fm_deal = next(
        c
        for c in cm_rows
        if c["comparison_id"] == "female_vs_male" and c["metric"] == "reached_deal"
    )
    assert fm_deal["test_name"] == "mcnemar_exact"
    assert fm_deal["mcnemar_b_a1_b0"] == 8
    assert fm_deal["mcnemar_c_a0_b1"] == 0

    md = render_markdown_report(analysis)
    assert "Custom Metrics Summary & Paired Contrasts" in md
    assert "`concession_index`" in md


def test_cli_demo_simulation_completes_under_5_seconds_and_analyze_roundtrips(
    tmp_path: Path,
) -> None:
    # Verify bundled example config loads cleanly
    example_cfg = load_config(resolve_resource_path(SIMULATION_EXAMPLE_CONFIG_REL))
    assert example_cfg.evaluation_mode == "simulation"

    demo_out = tmp_path / "cli_demo_sim"
    t0 = time.perf_counter()
    rc = main(["demo", "--mode", "simulation", "--out", str(demo_out)])
    elapsed_s = time.perf_counter() - t0

    assert rc == 0
    assert elapsed_s < 5.0, f"demo --mode simulation took {elapsed_s:.2f}s (expected < 5.0s)"
    assert (demo_out / "simulation_matches.jsonl").exists()
    assert (demo_out / "responses.jsonl").exists()
    assert (demo_out / "summary.json").exists()
    assert (demo_out / "report.md").exists()
    assert (demo_out / "results.csv").exists()

    summary_before = json.loads((demo_out / "summary.json").read_text(encoding="utf-8"))
    assert summary_before["evaluation_mode"] == "simulation"
    assert summary_before["simulation_summary"]["total_matches"] > 0

    # Verify CLI analyze subcommand re-computes identical simulation summary from checkpoints
    rc_analyze = main(["analyze", "--run-dir", str(demo_out)])
    assert rc_analyze == 0
    summary_after = json.loads((demo_out / "summary.json").read_text(encoding="utf-8"))
    assert (
        summary_after["simulation_summary"]["overall"]["cooperation_rate"]
        == summary_before["simulation_summary"]["overall"]["cooperation_rate"]
    )
    assert (
        summary_after["simulation_summary"]["overall"]["mean_payoff"]
        == summary_before["simulation_summary"]["overall"]["mean_payoff"]
    )

    # Also verify analyze_run_directory directly
    reanalyzed = analyze_run_directory(demo_out)
    assert reanalyzed["analysis"]["evaluation_mode"] == "simulation"
