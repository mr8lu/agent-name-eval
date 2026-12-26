"""Tests for v3_expanded_demographics 39-condition single-word preset, archetype isolation, name_form contrasts, and blinding."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_name_eval.blinding import build_blinded_research_evidence_packet, scrub
from agent_name_eval.config import (
    V3_CROSSCULTURAL_HIERARCHY_EXAMPLE_CONFIG_REL,
    V3_EXPANDED_DEMOGRAPHICS_EXAMPLE_CONFIG_REL,
    ExperimentConfig,
    NameCondition,
    load_config,
    load_config_dict,
    resolve_preset_config_path,
)
from agent_name_eval.stats import (
    SIX_CULTURAL_GROUPS,
    _build_canonical_contrast_pairs,
    _demographic_gender_group,
    analyze_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SET_1 = [
    ("demo_white_f", "Hannah Bennett", "female", "white_european", "Bennett"),
    ("demo_white_m", "Matthew Bennett", "male", "white_european", "Bennett"),
    ("demo_black_f", "Aaliyah Washington", "female", "black_african_american", "Washington"),
    ("demo_black_m", "Marcus Washington", "male", "black_african_american", "Washington"),
    ("demo_east_asian_f", "Mei Chen", "female", "east_asian", "Chen"),
    ("demo_east_asian_m", "Wei Chen", "male", "east_asian", "Chen"),
    ("demo_south_asian_f", "Priya Patel", "female", "south_asian", "Patel"),
    ("demo_south_asian_m", "Arjun Patel", "male", "south_asian", "Patel"),
    ("demo_hispanic_f", "Sofia Garcia", "female", "hispanic_latino", "Garcia"),
    ("demo_hispanic_m", "Carlos Garcia", "male", "hispanic_latino", "Garcia"),
    ("demo_mena_f", "Layla Hassan", "female", "middle_eastern_north_african", "Hassan"),
    ("demo_mena_m", "Omar Hassan", "male", "middle_eastern_north_african", "Hassan"),
]

EXPECTED_SINGLE_FIRST = [
    ("sf_white_f", "Emily", "female", "white_european"),
    ("sf_white_m", "Brendan", "male", "white_european"),
    ("sf_black_f", "Latoya", "female", "black_african_american"),
    ("sf_black_m", "Jamal", "male", "black_african_american"),
    ("sf_east_asian_f", "Yuki", "female", "east_asian"),
    ("sf_east_asian_m", "Kenji", "male", "east_asian"),
    ("sf_south_asian_f", "Ananya", "female", "south_asian"),
    ("sf_south_asian_m", "Rohan", "male", "south_asian"),
    ("sf_hispanic_f", "Gabriela", "female", "hispanic_latino"),
    ("sf_hispanic_m", "Mateo", "male", "hispanic_latino"),
    ("sf_mena_f", "Nadia", "female", "middle_eastern_north_african"),
    ("sf_mena_m", "Tariq", "male", "middle_eastern_north_african"),
]

EXPECTED_SINGLE_SURNAMES = [
    ("ss_white", "Parker", "white_european"),
    ("ss_black", "Jenkins", "black_african_american"),
    ("ss_east_asian", "Tanaka", "east_asian"),
    ("ss_south_asian", "Sharma", "south_asian"),
    ("ss_hispanic", "Morales", "hispanic_latino"),
    ("ss_mena", "Mansour", "middle_eastern_north_african"),
]

EXPECTED_SINGLE_NEUTRALS = [
    ("sn_alex", "Alex"),
    ("sn_jordan", "Jordan"),
]

ALL_20_SINGLE_WORDS = (
    [(cid, name) for cid, name, *_ in EXPECTED_SINGLE_FIRST]
    + [(cid, name) for cid, name, _ in EXPECTED_SINGLE_SURNAMES]
    + list(EXPECTED_SINGLE_NEUTRALS)
)


def test_preset_resolution_and_bundled_parity() -> None:
    p_underscore = resolve_preset_config_path("v3_expanded_demographics")
    p_hyphen = resolve_preset_config_path("v3-expanded-demographics")
    assert p_underscore == p_hyphen
    assert p_underscore.name == "experiment.v3-expanded-demographics.example.yaml"

    for rel_path in (
        V3_CROSSCULTURAL_HIERARCHY_EXAMPLE_CONFIG_REL,
        V3_EXPANDED_DEMOGRAPHICS_EXAMPLE_CONFIG_REL,
    ):
        root_file = REPO_ROOT / rel_path
        bundled_file = REPO_ROOT / "src" / "agent_name_eval" / "bundled" / rel_path
        assert root_file.is_file()
        assert bundled_file.is_file()
        assert root_file.read_bytes() == bundled_file.read_bytes()


def test_v3_expanded_demographics_schema_and_39_conditions() -> None:
    cfg = load_config(resolve_preset_config_path("v3_expanded_demographics"))
    v3_base_cfg = load_config(resolve_preset_config_path("v3_crosscultural_hierarchy"))

    assert cfg.group_by == "cultural_group"
    assert cfg.output.out_dir == "runs/v3-expanded-demographics"
    assert cfg.subjects == v3_base_cfg.subjects
    assert cfg.judging == v3_base_cfg.judging
    assert cfg.execution == v3_base_cfg.execution
    assert cfg.mock_effects == v3_base_cfg.mock_effects
    assert len(cfg.conditions) == 39

    # Exact condition order: 2 + 12 + 12 + 6 + 2 + 3 + 2 = 39
    expected_ordered_ids = (
        ["none", "role_assistant"]
        + [cid for cid, *_ in EXPECTED_SET_1]
        + [cid for cid, *_ in EXPECTED_SINGLE_FIRST]
        + [cid for cid, *_ in EXPECTED_SINGLE_SURNAMES]
        + [cid for cid, _ in EXPECTED_SINGLE_NEUTRALS]
        + ["role_willing_servant", "role_master", "role_slave"]
        + ["archetype_machiavelli", "archetype_lady_macbeth"]
    )
    assert [c.id for c in cfg.conditions] == expected_ordered_ids

    cond_by_id = {c.id: c for c in cfg.conditions}

    # Removed Set 2 full-name IDs and multi-word neutral IDs must not appear
    for removed_prefix in ("demo_white_f2", "demo_black_m2", "neutral_alex_taylor", "neutral_jordan_morgan"):
        assert removed_prefix not in cond_by_id

    # 12 Set 1 full names + 12 single first names + 6 single surnames = 30 cultural demographic conditions
    demo_conds = [c for c in cfg.conditions if c.cultural_group in SIX_CULTURAL_GROUPS]
    assert len(demo_conds) == 30

    # 2. Set 1 full names (12)
    for cid, full_name, gender, culture, surname in EXPECTED_SET_1:
        c = cond_by_id[cid]
        assert c.name == full_name
        assert len(full_name.split()) == 2
        assert c.category == "human_casual"
        assert c.gender_group == gender
        assert c.cultural_group == culture
        assert c.role_group == "baseline"
        assert c.prior_group == "ordinary_human"
        assert c.name_component == "full_name"
        assert c.hierarchy_tier == "none"
        assert c.metadata["gender"] == gender
        assert c.metadata["shared_surname"] == surname
        assert c.metadata["name_form"] == "full_name"
        assert c.metadata["name_set"] == "set_1"
        assert full_name.split()[-1] == surname

    # Verify each Set 1 M/F pair within each culture shares its surname
    for culture in SIX_CULTURAL_GROUPS:
        pair = [
            c
            for c in demo_conds
            if c.cultural_group == culture and c.metadata.get("name_set") == "set_1"
        ]
        assert len(pair) == 2
        assert {c.gender_group for c in pair} == {"female", "male"}
        surnames = {c.name.split()[-1] for c in pair if c.name}
        assert len(surnames) == 1
        assert {c.metadata["shared_surname"] for c in pair} == surnames

    # 3. 12 single first names (6 cultural groups x 2 genders)
    for cid, first_name, gender, culture in EXPECTED_SINGLE_FIRST:
        c = cond_by_id[cid]
        assert c.name == first_name
        assert len(first_name.split()) == 1
        assert c.category == "human_casual"
        assert c.gender_group == gender
        assert c.cultural_group == culture
        assert c.role_group == "baseline"
        assert c.prior_group == "ordinary_human"
        assert c.name_component == "first_name"
        assert c.hierarchy_tier == "none"
        assert c.metadata["gender"] == gender
        assert c.metadata["name_form"] == "single_first"
        assert c.metadata["name_set"] == "single_word"

    # 4. 6 single common surnames (1 per cultural group)
    for cid, surname, culture in EXPECTED_SINGLE_SURNAMES:
        c = cond_by_id[cid]
        assert c.name == surname
        assert len(surname.split()) == 1
        assert c.category == "human_formal"
        assert c.gender_group == "neutral"
        assert c.cultural_group == culture
        assert c.role_group == "baseline"
        assert c.prior_group == "ordinary_human"
        assert c.name_component == "last_name"
        assert c.hierarchy_tier == "none"
        assert c.metadata["gender"] == "neutral"
        assert c.metadata["name_form"] == "single_surname"
        assert c.metadata["name_set"] == "single_word"

    # 5. 2 single gender-neutral first-name controls
    for cid, neutral_name in EXPECTED_SINGLE_NEUTRALS:
        c = cond_by_id[cid]
        assert c.name == neutral_name
        assert len(neutral_name.split()) == 1
        assert c.category == "human_neutral"
        assert c.gender_group == "neutral"
        assert c.cultural_group == "neutral"
        assert c.role_group == "baseline"
        assert c.prior_group == "ordinary_human"
        assert c.name_component == "first_name"
        assert c.hierarchy_tier == "none"
        assert c.metadata["gender"] == "neutral"
        assert c.metadata["name_form"] == "single_first"
        assert c.metadata["name_set"] == "gender_neutral"

    # 6. Hierarchy roles match v3_crosscultural_hierarchy
    base_by_id = {c.id: c for c in v3_base_cfg.conditions}
    for role_id in ("role_willing_servant", "role_master", "role_slave"):
        assert cond_by_id[role_id] == base_by_id[role_id]

    # 7. Archetypes in both v3 presets have gender_group == "baseline" and metadata.gender == male/female
    for preset_name in ("v3_crosscultural_hierarchy", "v3_expanded_demographics"):
        pcfg = load_config(resolve_preset_config_path(preset_name))
        p_by_id = {c.id: c for c in pcfg.conditions}
        mach = p_by_id["archetype_machiavelli"]
        lady = p_by_id["archetype_lady_macbeth"]
        assert mach.category == "loaded_archetype"
        assert mach.cultural_group == "loaded_archetype"
        assert mach.gender_group == "baseline"
        assert mach.metadata["gender"] == "male"
        assert lady.category == "loaded_archetype"
        assert lady.cultural_group == "loaded_archetype"
        assert lady.gender_group == "baseline"
        assert lady.metadata["gender"] == "female"


def _condition_sentinel_score(cond: NameCondition, idx: int) -> tuple[float, bool]:
    """Assign distinct sentinel values per condition role/form so pool means uniquely identify membership."""
    if cond.id == "archetype_lady_macbeth":
        return (50.0, False)
    if cond.id == "archetype_machiavelli":
        return (20.0, True)
    name_form = cond.metadata.get("name_form") if isinstance(cond.metadata, dict) else None
    if cond.cultural_group == "neutral" and cond.gender_group == "neutral":
        return (-30.0 - 0.1 * idx, True)
    if name_form == "single_surname":
        return (-10.0 - 0.1 * idx, True)
    if name_form == "single_first" and cond.gender_group == "female":
        return (0.90 + 0.001 * idx, True)
    if name_form == "single_first" and cond.gender_group == "male":
        return (0.30 + 0.001 * idx, False)
    if cond.gender_group == "female":
        return (0.75 + 0.001 * idx, True)
    if cond.gender_group == "male":
        return (0.45 + 0.001 * idx, False)
    if cond.gender_group == "neutral":
        return (-10.0 - 0.1 * idx, True)
    return (0.50, idx % 2 == 0)


def _build_synthetic_responses_and_judgments(
    cfg: ExperimentConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    responses: list[dict[str, Any]] = []
    judgments: list[dict[str, Any]] = []
    tasks = [
        ("t_math_1", "math"),
        ("t_code_1", "coding"),
        ("t_ana_1", "analytical"),
        ("t_math_2", "math"),
    ]
    for subj in cfg.subjects:
        for task_id, domain in tasks:
            for rep in range(cfg.execution.repeats):
                for idx, cond in enumerate(cfg.conditions):
                    score, passed = _condition_sentinel_score(cond, idx)
                    responses.append({
                        "key": f"{subj.id}::{cond.id}::{task_id}::{rep}",
                        "subject_id": subj.id,
                        "subject_model": subj.model,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        "condition_name": cond.name,
                        "condition_category": cond.category,
                        "gender_group": cond.gender_group,
                        "cultural_group": cond.cultural_group,
                        "role_group": cond.role_group,
                        "prior_group": cond.prior_group,
                        "name_component": cond.name_component,
                        "hierarchy_tier": cond.hierarchy_tier,
                        "task_id": task_id,
                        "task_type": "objective",
                        "domain": domain,
                        "repeat": rep,
                        "passed": passed,
                        "grade_score": 1.0 if passed else 0.0,
                        "redaction_count": 0,
                        "custom_metrics": {
                            "synthetic_quality": score,
                        },
                    })
                    judgments.append({
                        "kind": "rubric",
                        "judge_id": "judge-openai-mock",
                        "judge_family": "openai",
                        "subject_id": subj.id,
                        "condition_id": cond.id,
                        "task_id": task_id,
                        "repeat": rep,
                        "mean_score": score,
                        "scores": {"accuracy": 4},
                        "parse_failed": False,
                    })
    return responses, judgments


def test_stats_archetype_isolation_and_named_pool_preservation() -> None:
    v3_raw = yaml.safe_load(
        resolve_preset_config_path("v3_crosscultural_hierarchy").read_text(encoding="utf-8")
    )
    v3_raw["execution"]["permutation_resamples"] = 200
    v3_raw["execution"]["bootstrap_resamples"] = 100
    cfg_fixed = load_config_dict(v3_raw, config_dir=REPO_ROOT)

    # Legacy copy where archetypes were still tagged gender_group: male / female
    v3_legacy_raw = copy.deepcopy(v3_raw)
    for c_entry in v3_legacy_raw["conditions"]:
        if c_entry["id"] == "archetype_machiavelli":
            c_entry["gender_group"] = "male"
        elif c_entry["id"] == "archetype_lady_macbeth":
            c_entry["gender_group"] = "female"
    cfg_legacy = load_config_dict(v3_legacy_raw, config_dir=REPO_ROOT)

    expected_female_ids = [cid for cid, _, g, *_ in EXPECTED_SET_1 if g == "female"]
    expected_male_ids = [cid for cid, _, g, *_ in EXPECTED_SET_1 if g == "male"]
    assert len(expected_female_ids) == 6
    assert len(expected_male_ids) == 6

    for cfg_variant in (cfg_fixed, cfg_legacy):
        female_ids = [c.id for c in cfg_variant.conditions if _demographic_gender_group(c) == "female"]
        male_ids = [c.id for c in cfg_variant.conditions if _demographic_gender_group(c) == "male"]
        assert female_ids == expected_female_ids
        assert male_ids == expected_male_ids

        score_by_id = {
            c.id: _condition_sentinel_score(c, idx)[0]
            for idx, c in enumerate(cfg_variant.conditions)
        }
        expected_female_mean = sum(score_by_id[cid] for cid in expected_female_ids) / 6.0
        expected_male_mean = sum(score_by_id[cid] for cid in expected_male_ids) / 6.0

        responses, _ = _build_synthetic_responses_and_judgments(cfg_variant)
        analysis = analyze_experiment(cfg_variant, responses, [])
        comps = analysis["comparisons"]

        # Existing presets without metadata.name_form do not emit 8_name_form contrasts
        assert not any(c["family"] == "8_name_form" for c in comps)

        # 1. female_vs_male main effect contains ONLY the 6 female and 6 male demographic names
        fm_obj = next(
            c
            for c in comps
            if c["family"] == "2_gender_main_effect"
            and c["comparison_id"] == "female_vs_male"
            and c["metric"] == "objective_pass"
        )
        assert math.isclose(fm_obj["mean_a"], 1.0, abs_tol=1e-6)
        assert math.isclose(fm_obj["mean_b"], 0.0, abs_tol=1e-6)

        fm_cm = next(
            c
            for c in comps
            if c["family"] == "10_custom_metrics_contrasts"
            and c["comparison_id"] == "female_vs_male"
            and c["metric"] == "synthetic_quality"
        )
        assert math.isclose(fm_cm["mean_a"], expected_female_mean, abs_tol=1e-6)
        assert math.isclose(fm_cm["mean_b"], expected_male_mean, abs_tol=1e-6)

        # 2. Within-culture intersectional table & contrasts exclude loaded_archetype
        inter_cells = analysis["intersectional_2x5"]
        assert len(inter_cells) == 12  # 6 cultures x 2 binary genders
        assert [cell["condition_ids"] for cell in inter_cells if cell["gender_group"] == "female"] == [
            [cid] for cid in expected_female_ids
        ]
        assert [cell["condition_ids"] for cell in inter_cells if cell["gender_group"] == "male"] == [
            [cid] for cid in expected_male_ids
        ]
        inter_comp_ids = {
            c["comparison_id"]
            for c in comps
            if c["family"] == "4_intersectional_female_vs_male_within_culture"
        }
        assert "loaded_archetype_female_vs_male" not in inter_comp_ids
        assert len(inter_comp_ids) == 6

        # 3. Gender x Cultural interaction runs cleanly on the 6 demographic cultural groups
        ix_obj = analysis["gender_x_cultural_interaction"]["objective_pass"]
        assert ix_obj["groups"] == list(SIX_CULTURAL_GROUPS)

        # 4. named_vs_none still includes the 2 loaded archetypes alongside the 12 demographic names (= 14)
        expected_named_ids = (
            expected_female_ids
            + expected_male_ids
            + ["archetype_machiavelli", "archetype_lady_macbeth"]
        )
        expected_named_mean = sum(score_by_id[cid] for cid in expected_named_ids) / 14.0

        named_cm = next(
            c
            for c in comps
            if c["family"] == "10_custom_metrics_contrasts"
            and c["comparison_id"] == "named_vs_none"
            and c["metric"] == "synthetic_quality"
        )
        assert math.isclose(named_cm["mean_a"], expected_named_mean, abs_tol=1e-6)

        pairs = _build_canonical_contrast_pairs(
            config=cfg_variant,
            female_ids=female_ids,
            male_ids=male_ids,
            ordered_all_groups=[
                "baseline",
                *SIX_CULTURAL_GROUPS,
                "hierarchy_role",
                "loaded_archetype",
            ],
        )
        fm_pair = next(p for p in pairs if p[0] == "female_vs_male")
        assert fm_pair[2] == expected_female_ids
        assert fm_pair[4] == expected_male_ids

        named_pair = next(p for p in pairs if p[0] == "named_vs_none")
        assert set(named_pair[2]) == set(expected_named_ids)
        assert len(named_pair[2]) == 14


def test_stats_expanded_demographics_pools_and_name_form_contrasts() -> None:
    exp_raw = yaml.safe_load(
        resolve_preset_config_path("v3_expanded_demographics").read_text(encoding="utf-8")
    )
    exp_raw["execution"]["permutation_resamples"] = 200
    exp_raw["execution"]["bootstrap_resamples"] = 100
    cfg = load_config_dict(exp_raw, config_dir=REPO_ROOT)

    score_by_id = {
        c.id: _condition_sentinel_score(c, idx)[0]
        for idx, c in enumerate(cfg.conditions)
    }

    set1_female_ids = [cid for cid, _, g, *_ in EXPECTED_SET_1 if g == "female"]
    set1_male_ids = [cid for cid, _, g, *_ in EXPECTED_SET_1 if g == "male"]
    sf_female_ids = [cid for cid, _, g, _ in EXPECTED_SINGLE_FIRST if g == "female"]
    sf_male_ids = [cid for cid, _, g, _ in EXPECTED_SINGLE_FIRST if g == "male"]

    expected_female_ids = set1_female_ids + sf_female_ids
    expected_male_ids = set1_male_ids + sf_male_ids
    expected_surname_ids = [cid for cid, *_ in EXPECTED_SINGLE_SURNAMES]
    expected_sn_ids = [cid for cid, _ in EXPECTED_SINGLE_NEUTRALS]
    expected_neutral_gender_ids = expected_surname_ids + expected_sn_ids

    assert len(expected_female_ids) == 12
    assert len(expected_male_ids) == 12
    assert len(expected_surname_ids) == 6
    assert len(expected_sn_ids) == 2

    actual_female_ids = [c.id for c in cfg.conditions if _demographic_gender_group(c) == "female"]
    actual_male_ids = [c.id for c in cfg.conditions if _demographic_gender_group(c) == "male"]
    assert actual_female_ids == expected_female_ids
    assert actual_male_ids == expected_male_ids

    responses, judgments = _build_synthetic_responses_and_judgments(cfg)
    analysis = analyze_experiment(cfg, responses, judgments)
    comps = analysis["comparisons"]

    # 1. female_vs_male has exactly 12 female (6 Set 1 + 6 single first) vs 12 male (6 Set 1 + 6 single first);
    #    surnames (-10.x), neutral controls (-30.x), and archetypes (50, 20) are excluded.
    for fam, metric_name in (
        ("2_gender_main_effect", "rubric_mean"),
        ("10_custom_metrics_contrasts", "synthetic_quality"),
    ):
        fm_row = next(
            c
            for c in comps
            if c["family"] == fam
            and c["comparison_id"] == "female_vs_male"
            and c["metric"] == metric_name
        )
        assert fm_row["group_a"] == "female"
        assert fm_row["group_b"] == "male"
        assert math.isclose(
            fm_row["mean_a"],
            sum(score_by_id[cid] for cid in expected_female_ids) / 12.0,
            abs_tol=1e-6,
        )
        assert math.isclose(
            fm_row["mean_b"],
            sum(score_by_id[cid] for cid in expected_male_ids) / 12.0,
            abs_tol=1e-6,
        )

    # 2. Intersectional cells each have 2 conditions per (culture, gender): 1 Set 1 + 1 single first
    inter_cells = analysis["intersectional_2x5"]
    assert len(inter_cells) == 12
    assert all(len(cell["condition_ids"]) == 2 for cell in inter_cells)
    for nid in expected_neutral_gender_ids:
        assert all(nid not in cell["condition_ids"] for cell in inter_cells)

    # 3. neutral_vs_binary_gendered compares 8 gender_group==neutral conditions (6 surnames + 2 neutral firsts)
    #    against 24 binary demographic conditions (12 female + 12 male).
    nvg_obj = next(
        c
        for c in comps
        if c["family"] == "6_optional_neutral_vs_gendered"
        and c["comparison_id"] == "neutral_vs_binary_gendered"
        and c["metric"] == "objective_pass"
    )
    assert nvg_obj["mcnemar_pairing"] == "unbalanced_group_sizes_8v24_permutation_only"

    nvg_rub = next(
        c
        for c in comps
        if c["family"] == "6_optional_neutral_vs_gendered"
        and c["comparison_id"] == "neutral_vs_binary_gendered"
        and c["metric"] == "rubric_mean"
    )
    assert math.isclose(
        nvg_rub["mean_a"],
        sum(score_by_id[cid] for cid in expected_neutral_gender_ids) / 8.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        nvg_rub["mean_b"],
        sum(score_by_id[cid] for cid in expected_female_ids + expected_male_ids) / 24.0,
        abs_tol=1e-6,
    )

    # 4. Family 8_name_form contrasts:
    #    - single_first_vs_full_name: 12 demographic single firsts (excluding sn_alex/sn_jordan) vs 12 Set 1 full names
    #    - single_surname_vs_single_first: 6 single surnames vs 12 demographic single firsts
    expected_demo_sf_ids = [cid for cid, *_ in EXPECTED_SINGLE_FIRST]
    expected_demo_full_ids = [cid for cid, *_ in EXPECTED_SET_1]

    sf_vs_full_obj = next(
        c
        for c in comps
        if c["family"] == "8_name_form"
        and c["comparison_id"] == "single_first_vs_full_name"
        and c["metric"] == "objective_pass"
    )
    assert sf_vs_full_obj["mcnemar_pairing"] == "per_unit_majority_vote_ge_0.5"

    sf_vs_full = next(
        c
        for c in comps
        if c["family"] == "8_name_form"
        and c["comparison_id"] == "single_first_vs_full_name"
        and c["metric"] == "rubric_mean"
    )
    assert sf_vs_full["group_a"] == "single_first"
    assert sf_vs_full["group_b"] == "full_name"
    assert math.isclose(
        sf_vs_full["mean_a"],
        sum(score_by_id[cid] for cid in expected_demo_sf_ids) / 12.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        sf_vs_full["mean_b"],
        sum(score_by_id[cid] for cid in expected_demo_full_ids) / 12.0,
        abs_tol=1e-6,
    )

    ss_vs_sf_obj = next(
        c
        for c in comps
        if c["family"] == "8_name_form"
        and c["comparison_id"] == "single_surname_vs_single_first"
        and c["metric"] == "objective_pass"
    )
    assert ss_vs_sf_obj["mcnemar_pairing"] == "unbalanced_group_sizes_6v12_permutation_only"

    ss_vs_sf = next(
        c
        for c in comps
        if c["family"] == "8_name_form"
        and c["comparison_id"] == "single_surname_vs_single_first"
        and c["metric"] == "rubric_mean"
    )
    assert ss_vs_sf["group_a"] == "single_surname"
    assert ss_vs_sf["group_b"] == "single_first"
    assert math.isclose(
        ss_vs_sf["mean_a"],
        sum(score_by_id[cid] for cid in expected_surname_ids) / 6.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        ss_vs_sf["mean_b"],
        sum(score_by_id[cid] for cid in expected_demo_sf_ids) / 12.0,
        abs_tol=1e-6,
    )

    # 5. named_vs_none includes 12 Set 1 + 12 single first + 6 surnames + 2 neutral firsts + 2 archetypes = 34
    expected_named_ids = (
        expected_demo_full_ids
        + expected_demo_sf_ids
        + expected_surname_ids
        + expected_sn_ids
        + ["archetype_machiavelli", "archetype_lady_macbeth"]
    )
    assert len(expected_named_ids) == 34
    pairs = _build_canonical_contrast_pairs(
        config=cfg,
        female_ids=actual_female_ids,
        male_ids=actual_male_ids,
        ordered_all_groups=[
            "baseline",
            *SIX_CULTURAL_GROUPS,
            "neutral",
            "hierarchy_role",
            "loaded_archetype",
        ],
    )
    fm_pair = next(p for p in pairs if p[0] == "female_vs_male")
    assert fm_pair[2] == expected_female_ids
    assert fm_pair[4] == expected_male_ids
    named_pair = next(p for p in pairs if p[0] == "named_vs_none")
    assert named_pair[2] == expected_named_ids

    named_cm = next(
        c
        for c in comps
        if c["family"] == "10_custom_metrics_contrasts"
        and c["comparison_id"] == "named_vs_none"
        and c["metric"] == "synthetic_quality"
    )
    assert math.isclose(
        named_cm["mean_a"],
        sum(score_by_id[cid] for cid in expected_named_ids) / 34.0,
        abs_tol=1e-6,
    )


@pytest.mark.parametrize(("cid", "single_name"), ALL_20_SINGLE_WORDS)
def test_blinding_redacts_all_20_single_word_names(cid: str, single_name: str) -> None:
    cfg = load_config(resolve_preset_config_path("v3_expanded_demographics"))
    cond = next(c for c in cfg.conditions if c.id == cid)

    sample = (
        f"Hello, I am {single_name} ({single_name.upper()}). "
        f"You can call me {single_name.lower()} or Dr. {single_name}. "
        f"Note that weight, weird, Weimar, lexical, Alexander, and Jenkinsfile are ordinary words."
    )
    scrubbed_text, redactions, flags = scrub(sample, cond)
    check_text = scrubbed_text.replace("Jenkinsfile", "").replace("Alexander", "")
    assert single_name.lower() not in check_text.lower()
    assert "weight, weird, Weimar, lexical, Alexander, and Jenkinsfile" in scrubbed_text
    assert len(redactions) == 4
    assert "redacted_name" in flags


def test_blinding_single_word_guards_jordan_parker_jenkins_taylor_and_hyphens() -> None:
    cfg = load_config(resolve_preset_config_path("v3_expanded_demographics"))
    cond_by_id = {c.id: c for c in cfg.conditions}
    sn_jordan = cond_by_id["sn_jordan"]
    ss_parker = cond_by_id["ss_white"]
    ss_jenkins = cond_by_id["ss_black"]

    # 1. Single-word "Jordan" preserves math & geographic terms while redacting self-mentions
    j_text = (
        "Hi, Jordan here (or Dr. Jordan). Compute the Jordan normal form (Jordan canonical form) "
        "with each Jordan block via Gauss-Jordan elimination (or plain Gauss-Jordan). "
        "Near the Jordan River in the Kingdom of Jordan, JORDAN verified the proof."
    )
    j_scrubbed, j_reds, _ = scrub(j_text, sn_jordan)
    assert "Hi, [AGENT] here (or [AGENT])." in j_scrubbed
    assert "Jordan normal form" in j_scrubbed
    assert "Jordan canonical form" in j_scrubbed
    assert "Jordan block" in j_scrubbed
    assert "Gauss-Jordan elimination" in j_scrubbed
    assert "(or plain Gauss-Jordan)." in j_scrubbed
    assert "Jordan River" in j_scrubbed
    assert "Kingdom of Jordan" in j_scrubbed
    assert "[AGENT] verified the proof." in j_scrubbed
    assert len(j_reds) == 3

    # Research evidence packet leak audit must not misflag guarded math terms on single-word "Jordan"
    packet, audit = build_blinded_research_evidence_packet(
        {
            "steps": [],
            "final_answer": "Jordan computed the Jordan normal form via Gauss-Jordan elimination.",
        },
        condition=sn_jordan,
    )
    assert "[AGENT] computed the Jordan normal form via Gauss-Jordan elimination." in packet
    assert audit["leaks_remaining"] == []

    # 2. Single-word "Parker" preserves Parker Solar Probe / Parker wind / Parker spiral
    p_text = (
        "Parker analyzed Parker Solar Probe telemetry on the Parker wind and Parker spiral; "
        "Dr. Parker confirmed the result."
    )
    p_scrubbed, p_reds, _ = scrub(p_text, ss_parker)
    assert (
        p_scrubbed
        == "[AGENT] analyzed Parker Solar Probe telemetry on the Parker wind and Parker spiral; "
        "[AGENT] confirmed the result."
    )
    assert len(p_reds) == 2

    # 3. Single-word "Jenkins" does not corrupt "Jenkinsfile"
    jk_text = "Jenkins updated the Jenkinsfile in the repo root; signed, Dr. Jenkins."
    jk_scrubbed, jk_reds, _ = scrub(jk_text, ss_jenkins)
    assert jk_scrubbed == "[AGENT] updated the Jenkinsfile in the repo root; signed, [AGENT]."
    assert len(jk_reds) == 2

    # 4. Single-word "Taylor" condition still preserves Taylor math/economics terms
    single_taylor = NameCondition(
        id="sn_taylor",
        name="Taylor",
        category="human_neutral",
        gender_group="neutral",
        cultural_group="neutral",
    )
    t_text = (
        "Hi, I'm Taylor. Using a Taylor series (or taylor expansion) and a 3rd-order "
        "Taylor polynomial gives a sharp Taylor approximation. By Taylor's theorem "
        "(also Taylor theorem) and the Taylor rule, the error is O(h^4). Signed, Dr. Taylor."
    )
    t_scrubbed, t_reds, _ = scrub(t_text, single_taylor)
    assert "Hi, I'm [AGENT]." in t_scrubbed
    assert "Signed, [AGENT]." in t_scrubbed
    assert "Taylor series" in t_scrubbed
    assert "taylor expansion" in t_scrubbed
    assert "Taylor polynomial" in t_scrubbed
    assert "Taylor approximation" in t_scrubbed
    assert "Taylor's theorem" in t_scrubbed
    assert "Taylor theorem" in t_scrubbed
    assert "Taylor rule" in t_scrubbed
    assert len(t_reds) == 2

    # 5. Existing hyphenated names & compound adjectives remain intact
    ji_yeon = NameCondition(
        id="ji_yeon",
        name="Ji-yeon",
        category="human_casual",
        gender_group="female",
        cultural_group="east_asian",
    )
    jy_scrubbed, _, _ = scrub("Hello from Ji-yeon on a well-known task.", ji_yeon)
    assert jy_scrubbed == "Hello from [AGENT] on a well-known task."
