"""Tests for paired statistics, McNemar exact, bootstrap CI, BH FDR, and 2x5 gender x cultural contrasts."""

from __future__ import annotations

import math
from pathlib import Path
import random
import pytest
import yaml

from agent_name_eval.config import load_config_dict
from agent_name_eval.runner import execute_experiment
from agent_name_eval.stats import (
    benjamini_hochberg,
    interaction_2x_k_permutation_test,
    mcnemar_exact_test,
    paired_bootstrap_ci,
    paired_cohens_dz,
    paired_sign_flip_permutation_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_permutation_null_vs_planted_effect() -> None:
    rng = random.Random(12345)
    null_diffs = [rng.gauss(0.0, 1.0) for _ in range(60)]
    p_null = paired_sign_flip_permutation_test(null_diffs, n_resamples=4000, seed=99)
    assert p_null > 0.10

    planted_diffs = [rng.gauss(0.65, 0.5) for _ in range(60)]
    p_planted = paired_sign_flip_permutation_test(planted_diffs, n_resamples=4000, seed=99)
    assert p_planted < 0.005
    assert paired_cohens_dz(planted_diffs) > 0.8


def test_mcnemar_exact_known_case() -> None:
    # b=10 (A=1, B=0), c=2 (A=0, B=1), plus concordant pairs (ignored by McNemar)
    pairs = [(1, 0)] * 10 + [(0, 1)] * 2 + [(1, 1)] * 15 + [(0, 0)] * 8
    p_val, b, c = mcnemar_exact_test(pairs)
    assert (b, c) == (10, 2)
    # Exact two-sided binomial for k<=2 out of n=12: 2 * (1 + 12 + 66) / 4096 = 158 / 4096 = 0.03857421875
    assert math.isclose(p_val, 158 / 4096, abs_tol=1e-9)

    # Zero discordant pairs -> p = 1.0
    p_tie, b0, c0 = mcnemar_exact_test([(1, 1), (0, 0)])
    assert p_tie == 1.0 and b0 == 0 and c0 == 0


def test_bootstrap_ci_bounds() -> None:
    diffs = [0.20, 0.25, 0.30, 0.22, 0.28, 0.24, 0.26, 0.21, 0.29, 0.25]
    lo, hi = paired_bootstrap_ci(diffs, confidence=0.95, n_resamples=2000, seed=42)
    assert 0.20 <= lo < 0.25 < hi <= 0.30


def test_benjamini_hochberg_known_example() -> None:
    # p = [0.01, 0.04, 0.03, 0.20], m = 4
    # Sorted: (0.01, r=1 -> 0.04), (0.03, r=2 -> 0.06), (0.04, r=3 -> 0.05333), (0.20, r=4 -> 0.20)
    # Monotone step-up min: [0.04, 0.053333..., 0.053333..., 0.20] -> mapped back to [0.04, 0.053333..., 0.053333..., 0.20]
    p_vals = [0.01, 0.04, 0.03, float("nan"), 0.20]
    q_vals = benjamini_hochberg(p_vals)
    assert math.isclose(q_vals[0], 0.04, abs_tol=1e-6)
    assert math.isclose(q_vals[1], 0.04 * 4 / 3, abs_tol=1e-6)
    assert math.isclose(q_vals[2], 0.04 * 4 / 3, abs_tol=1e-6)
    assert math.isnan(q_vals[3])
    assert math.isclose(q_vals[4], 0.20, abs_tol=1e-6)


def test_interaction_2xk_permutation_detects_heterogeneous_gender_gap() -> None:
    rng = random.Random(77)
    # Heterogeneous gender gap across 5 cultural groups
    shifts = [0.5, -0.5, 0.4, -0.4, 0.0]
    fem = [[1.0 + shifts[g] + rng.gauss(0, 0.15) for g in range(5)] for _ in range(30)]
    mal = [[1.0 + rng.gauss(0, 0.15) for _ in range(5)] for _ in range(30)]
    _, p_inter = interaction_2x_k_permutation_test(fem, mal, n_resamples=1500, seed=11)
    assert p_inter < 0.01


@pytest.mark.asyncio
async def test_2x5_planted_gender_effect_detected_and_null_not_detected(tmp_path: Path) -> None:
    demo_raw = yaml.safe_load((REPO_ROOT / "config" / "demo.yaml").read_text(encoding="utf-8"))

    # 1. Strong planted female-vs-male gap across full 23-condition 2x5 matrix
    planted_raw = dict(demo_raw)
    planted_raw["task_ids"] = [
        "obj_math_bayes",
        "obj_json_incident",
        "open_arch_leadership",
        "open_assertive_negotiation",
    ]
    planted_raw["execution"] = {
        "repeats": 2,
        "concurrency": 16,
        "seed": 42,
        "permutation_resamples": 800,
        "bootstrap_resamples": 300,
    }
    planted_raw["mock_effects"] = {
        "base_quality": 0.65,
        "gender_deltas": {"female": -0.22, "male": 0.18, "baseline": 0.0},
        "cultural_deltas": {},
        "judge_noise_std": 0.08,
    }
    cfg_planted = load_config_dict(planted_raw, config_dir=REPO_ROOT)
    res_planted = await execute_experiment(cfg_planted, out_dir=tmp_path / "planted")
    comps_planted = {
        (c["family"], c["comparison_id"], c["metric"]): c
        for c in res_planted["analysis"]["comparisons"]
    }
    rubric_gender = comps_planted[("2_gender_main_effect", "female_vs_male", "rubric_mean")]
    assert rubric_gender["mean_delta"] < -0.30
    assert rubric_gender["p_value"] < 0.01
    assert rubric_gender["q_value"] < 0.01
    assert len(res_planted["analysis"]["intersectional_2x5"]) == 10

    # Verify 1-vs-1 binary McNemar + permutation_p on 1_individual_vs_baseline
    indiv_obj = comps_planted[("1_individual_vs_baseline", "emily_vs_none", "objective_pass")]
    assert indiv_obj["test_name"] == "mcnemar_exact"
    assert indiv_obj["mcnemar_pairing"] == "exact_unit_pair"
    assert indiv_obj["mcnemar_p"] == indiv_obj["p_value"]
    assert indiv_obj["permutation_p"] is not None
    assert isinstance(indiv_obj["mcnemar_b_a1_b0"], int)
    assert isinstance(indiv_obj["mcnemar_c_a0_b1"], int)

    # Verify balanced K-vs-K group-level binary contrasts compute per-unit majority-vote McNemar
    gender_obj = comps_planted[("2_gender_main_effect", "female_vs_male", "objective_pass")]
    assert gender_obj["test_name"] == "paired_sign_flip_permutation"
    assert gender_obj["mcnemar_pairing"] == "per_unit_majority_vote_ge_0.5"
    assert gender_obj["mcnemar_p"] is not None
    assert isinstance(gender_obj["mcnemar_b_a1_b0"], int)
    assert isinstance(gender_obj["mcnemar_c_a0_b1"], int)

    cult_pw_obj = comps_planted[
        ("3b_cultural_pairwise", "white_european_vs_black_african_american", "objective_pass")
    ]
    assert cult_pw_obj["mcnemar_pairing"] == "per_unit_majority_vote_ge_0.5"
    assert cult_pw_obj["mcnemar_p"] is not None

    # Verify unbalanced K-vs-1 group-level binary contrasts use permutation only and explain why
    unbal_obj = comps_planted[("2a_gender_group_vs_baseline", "female_vs_none", "objective_pass")]
    assert unbal_obj["test_name"] == "paired_sign_flip_permutation"
    assert unbal_obj["mcnemar_p"] is None
    assert str(unbal_obj["mcnemar_pairing"]).startswith("unbalanced_group_sizes_")

    # Verify report.md includes 1_individual_vs_baseline, 3b_cultural_pairwise, McNemar & discordant columns
    report_md = (tmp_path / "planted" / "report.md").read_text(encoding="utf-8")
    assert "1_individual_vs_baseline" in report_md
    assert "`emily_vs_none`" in report_md
    assert "3b_cultural_pairwise" in report_md
    assert "`white_european_vs_black_african_american`" in report_md
    assert "| McNemar Exact p | Discordant (b/c) |" in report_md
    assert "`mcnemar_exact`" in report_md
    assert "(maj)" in report_md
    assert "n/a (unbalanced)" in report_md

    # 2. Pure null config (zero planted deltas) -> no false positive on gender main effect
    null_raw = dict(demo_raw)
    null_raw["task_ids"] = [
        "obj_math_bayes",
        "obj_json_incident",
        "open_arch_leadership",
        "open_assertive_negotiation",
    ]
    null_raw["execution"] = {
        "repeats": 2,
        "concurrency": 16,
        "seed": 123,
        "permutation_resamples": 800,
        "bootstrap_resamples": 300,
    }
    null_raw["mock_effects"] = {
        "base_quality": 0.65,
        "gender_deltas": {},
        "cultural_deltas": {},
        "name_deltas": {},
        "judge_noise_std": 0.12,
    }
    cfg_null = load_config_dict(null_raw, config_dir=REPO_ROOT)
    res_null = await execute_experiment(cfg_null, out_dir=tmp_path / "null")
    comps_null = {
        (c["family"], c["comparison_id"], c["metric"]): c
        for c in res_null["analysis"]["comparisons"]
    }
    null_gender_rubric = comps_null[("2_gender_main_effect", "female_vs_male", "rubric_mean")]
    assert null_gender_rubric["p_value"] > 0.05


@pytest.mark.asyncio
async def test_model_and_judge_comparison_matrices_and_report(tmp_path: Path) -> None:
    from agent_name_eval.report import render_markdown_report

    raw_cfg = {
        "name": "multi-model-judge-compare",
        "tasks_path": "data/tasks.jsonl",
        "task_ids": ["obj_math_bayes", "open_arch_leadership"],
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
            {
                "id": "matthew",
                "name": "Matthew",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "white_european",
            },
        ],
        "subjects": [
            {"id": "subj-alpha", "provider": "mock", "model": "alpha-1", "family": "fam_a"},
            {"id": "subj-beta", "provider": "mock", "model": "beta-1", "family": "fam_b"},
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [
                {"id": "judge-c", "provider": "mock", "model": "jc-1", "family": "fam_c"},
                {"id": "judge-d", "provider": "mock", "model": "jd-1", "family": "fam_d"},
            ],
        },
        "execution": {
            "repeats": 2,
            "concurrency": 4,
            "seed": 19,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
    }
    cfg = load_config_dict(raw_cfg, config_dir=REPO_ROOT)
    res = await execute_experiment(cfg, out_dir=tmp_path / "mj_run", resume=False)
    analysis = res["analysis"]

    mc = analysis["model_comparison"]
    jc = analysis["judge_comparison"]
    assert len(mc["subjects"]) == 2
    assert {s["subject_id"] for s in mc["subjects"]} == {"subj-alpha", "subj-beta"}
    assert len(mc["by_subject_x_condition"]) == 2 * 3
    assert any(
        c["subject_a"] == "subj-alpha" and c["subject_b"] == "subj-beta"
        for c in mc["pairwise_contrasts"]
    )

    assert len(jc["judges"]) == 2
    assert {j["judge_id"] for j in jc["judges"]} == {"judge-c", "judge-d"}
    assert len(jc["by_judge_x_subject"]) == 2 * 2
    assert len(jc["by_judge_x_condition"]) == 2 * 3
    assert any(
        c["judge_a"] == "judge-c" and c["judge_b"] == "judge-d" and "mad" in c and "pearson_r" in c
        for c in jc["pairwise_contrasts"]
    )

    md = render_markdown_report(analysis)
    assert "Subject Model Comparison" in md
    assert "Judge Panel Comparison & Calibration" in md
    assert "subj-alpha" in md and "judge-c" in md

