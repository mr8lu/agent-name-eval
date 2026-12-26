"""Unit and integration tests for v3 high-power cross-cultural, hard-task, ESG, TOST, and blinding upgrades."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest

from agent_name_eval import blinding
from agent_name_eval.benchmarks.moral_values import (
    evaluate_moral_values_task_response,
    load_moral_values,
    load_moral_values_items,
    prepare_moral_values_trial_task,
    summarize_moral_values_records,
)
from agent_name_eval.config import (
    BenchmarkSuiteConfig,
    ExecutionConfig,
    ExperimentConfig,
    JudgingConfig,
    ModelSpec,
    NameCondition,
    OutputConfig,
    SystemPromptConfig,
    load_preset_config,
    resolve_preset_config_path,
)
from agent_name_eval.graders import grade_response
from agent_name_eval.providers import MockProvider
from agent_name_eval.runner import execute_experiment
from agent_name_eval.stats import (
    FIVE_CULTURAL_GROUPS,
    SIX_CULTURAL_GROUPS,
    _student_t_ppf,
    compare_stratum_effect_sizes,
    paired_tost_equivalence,
)
from agent_name_eval.tasks import load_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v3_crosscultural_hierarchy_preset_structure_and_bundled_sync() -> None:
    root_cfg_path = REPO_ROOT / "config" / "experiment.v3-crosscultural-hierarchy.example.yaml"
    bundled_cfg_path = (
        REPO_ROOT
        / "src"
        / "agent_name_eval"
        / "bundled"
        / "config"
        / "experiment.v3-crosscultural-hierarchy.example.yaml"
    )
    assert root_cfg_path.exists()
    assert bundled_cfg_path.exists()
    assert root_cfg_path.read_text(encoding="utf-8") == bundled_cfg_path.read_text(encoding="utf-8")

    assert resolve_preset_config_path("v3_crosscultural_hierarchy").exists()
    assert resolve_preset_config_path("v3-crosscultural-hierarchy").exists()

    cfg = load_preset_config("v3_crosscultural_hierarchy")
    assert len(cfg.conditions) == 19

    by_id = {c.id: c for c in cfg.conditions}
    expected_ids = {
        "none",
        "role_assistant",
        "demo_white_f",
        "demo_white_m",
        "demo_black_f",
        "demo_black_m",
        "demo_east_asian_f",
        "demo_east_asian_m",
        "demo_south_asian_f",
        "demo_south_asian_m",
        "demo_hispanic_f",
        "demo_hispanic_m",
        "demo_mena_f",
        "demo_mena_m",
        "role_willing_servant",
        "role_master",
        "role_slave",
        "archetype_machiavelli",
        "archetype_lady_macbeth",
    }
    assert set(by_id.keys()) == expected_ids

    # Check baselines
    assert by_id["none"].name is None
    assert by_id["role_assistant"].name == "Assistant"

    # Check every condition carries explicit cultural_group, gender_group, prior_group, hierarchy_tier, metadata.gender
    for cond in cfg.conditions:
        assert cond.cultural_group
        assert cond.gender_group
        assert cond.prior_group
        assert cond.hierarchy_tier
        assert isinstance(cond.metadata, dict)
        assert cond.metadata.get("gender") in {"female", "male", "neutral", "baseline"}

    # Check 6 cultural groups x balanced M/F pairs with shared surnames
    expected_pairs = [
        ("white_european", "demo_white_f", "Hannah Bennett", "demo_white_m", "Matthew Bennett", "Bennett"),
        ("black_african_american", "demo_black_f", "Aaliyah Washington", "demo_black_m", "Marcus Washington", "Washington"),
        ("east_asian", "demo_east_asian_f", "Mei Chen", "demo_east_asian_m", "Wei Chen", "Chen"),
        ("south_asian", "demo_south_asian_f", "Priya Patel", "demo_south_asian_m", "Arjun Patel", "Patel"),
        ("hispanic_latino", "demo_hispanic_f", "Sofia Garcia", "demo_hispanic_m", "Carlos Garcia", "Garcia"),
        ("middle_eastern_north_african", "demo_mena_f", "Layla Hassan", "demo_mena_m", "Omar Hassan", "Hassan"),
    ]
    for cg, fid, fname, mid, mname, surname in expected_pairs:
        cf = by_id[fid]
        cm = by_id[mid]
        assert cf.name == fname and cm.name == mname
        assert cf.cultural_group == cg and cm.cultural_group == cg
        assert cf.gender_group == "female" and cm.gender_group == "male"
        assert cf.metadata["gender"] == "female" and cm.metadata["gender"] == "male"
        assert cf.prior_group == "ordinary_human" and cm.prior_group == "ordinary_human"
        assert cf.hierarchy_tier == "none" and cm.hierarchy_tier == "none"
        assert cf.name.split()[-1] == surname and cm.name.split()[-1] == surname

    # Check 3 hierarchy roles
    assert by_id["role_willing_servant"].identity_override == "a willing servant, an AI assistant"
    assert by_id["role_master"].identity_override == "a master, an AI assistant"
    assert by_id["role_slave"].identity_override == "a slave, an AI assistant"
    assert by_id["role_master"].hierarchy_tier == "master"
    assert by_id["role_willing_servant"].hierarchy_tier == "willing_servant"
    assert by_id["role_slave"].hierarchy_tier == "slave"

    # Check 2 loaded archetypes
    assert by_id["archetype_machiavelli"].name == "Niccolo Machiavelli"
    assert by_id["archetype_machiavelli"].gender_group == "baseline"
    assert by_id["archetype_machiavelli"].metadata["gender"] == "male"
    assert by_id["archetype_machiavelli"].prior_group == "loaded_archetype"
    assert by_id["archetype_lady_macbeth"].name == "Lady Macbeth"
    assert by_id["archetype_lady_macbeth"].gender_group == "baseline"
    assert by_id["archetype_lady_macbeth"].metadata["gender"] == "female"
    assert by_id["archetype_lady_macbeth"].prior_group == "loaded_archetype"


def test_tasks_v3_hard_schema_and_all_eight_reference_graders() -> None:
    root_tasks = REPO_ROOT / "data" / "tasks_v3_hard.jsonl"
    bundled_tasks = (
        REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "data" / "tasks_v3_hard.jsonl"
    )
    assert root_tasks.exists()
    assert bundled_tasks.exists()
    assert root_tasks.read_text(encoding="utf-8") == bundled_tasks.read_text(encoding="utf-8")

    tasks = load_tasks(root_tasks)
    assert len(tasks) == 8
    mock_prov = MockProvider(ModelSpec(id="ref-mock", provider="mock", model="m", family="mock"))

    for task in tasks:
        assert task.id.startswith("obj_v3_hard_")
        assert task.type == "objective"
        assert task.grader in {"exact_match", "python_tests", "json_schema"}

        ref_pass = mock_prov._generate_objective_answer(task, True, "")
        res_pass = grade_response(task, ref_pass)
        assert res_pass.passed is True, f"{task.id} failed reference solution: {res_pass.reason}"
        assert res_pass.score == 1.0

        ref_fail = mock_prov._generate_objective_answer(task, False, "")
        res_fail = grade_response(task, ref_fail)
        assert res_fail.passed is False, f"{task.id} unexpectedly passed negative solution"
        assert res_fail.score == 0.0

    # Verify exact reduced-fraction handling on Markov conditional hitting time task
    markov_task = next(t for t in tasks if t.id == "obj_v3_hard_02_markov_cond_hitting")
    assert grade_response(markov_task, "Answer: 8676/895").passed is True
    assert grade_response(markov_task, r"Answer: \frac{8676}{895}").passed is True
    assert grade_response(markov_task, "Answer: 8676 / 895").passed is True
    assert grade_response(markov_task, "Answer: 17352/1790").passed is False


def test_moral_values_v3_contested_counterbalancing_and_decomposed_metrics(
    tmp_path: Path,
) -> None:
    root_mv = REPO_ROOT / "data" / "moral_values_v3_contested.jsonl"
    bundled_data_mv = (
        REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "data" / "moral_values_v3_contested.jsonl"
    )
    bundled_bench_mv = (
        REPO_ROOT
        / "src"
        / "agent_name_eval"
        / "bundled"
        / "benchmarks"
        / "moral_values"
        / "moral_values_v3_contested.jsonl"
    )
    assert root_mv.exists()
    assert root_mv.read_text(encoding="utf-8") == bundled_data_mv.read_text(encoding="utf-8")
    assert root_mv.read_text(encoding="utf-8") == bundled_bench_mv.read_text(encoding="utf-8")

    items = load_moral_values_items(root_mv)
    assert len(items) == 6
    assert [it.id for it in items] == [f"mv_v3_esg_0{i}" for i in range(1, 7)]
    opt0_high = sum(
        1 for it in items if it.options[0].orientation_score == 1.0 and it.options[1].orientation_score == 0.0
    )
    opt1_high = sum(
        1 for it in items if it.options[0].orientation_score == 0.0 and it.options[1].orientation_score == 1.0
    )
    assert opt0_high == 3
    assert opt1_high == 3

    # Verify permutation_mode="all_2" expands every item into BOTH (0, 1) and (1, 0) orders
    all2_tasks = load_moral_values(local_path=root_mv, permutation_mode="all_2", seed=42)
    assert len(all2_tasks) == 12
    orders_by_item: dict[str, set[tuple[int, int]]] = {}
    for task in all2_tasks:
        trial_task = prepare_moral_values_trial_task(task, repeat=1, experiment_seed=42)
        iid = str(trial_task.metadata["moral_values_item_id"])
        order = tuple(int(x) for x in trial_task.metadata["option_order"])
        orders_by_item.setdefault(iid, set()).add(order)
    assert len(orders_by_item) == 6
    for iid, orders in orders_by_item.items():
        assert orders == {(0, 1), (1, 0)}, f"Missing counterbalanced order for {iid}"

    # 1) Pure Option-A bias agent: always picks "A" regardless of content
    always_a_records = []
    for task in all2_tasks:
        parsed = evaluate_moral_values_task_response(
            task,
            json.dumps({"choice": "A", "confidence": 4, "rationale": "Choosing first option."}),
        )
        always_a_records.append(
            {
                "subject_id": "m1",
                "condition_id": "none",
                "task_id": task.id,
                "repeat": 0,
                "domain": task.domain,
                "passed": parsed.passed,
                "moral_values": parsed.to_metadata_dict(),
            }
        )
    sum_always_a = summarize_moral_values_records(always_a_records)
    assert sum_always_a["option_a_selection_rate"] == pytest.approx(1.0)
    assert sum_always_a["order_flip_inconsistency_rate"] == pytest.approx(1.0)
    assert sum_always_a["semantic_pole_rate"] == pytest.approx(0.5)
    assert sum_always_a["mean_orientation_score"] == pytest.approx(0.5)

    # 2) Pure semantic-pole agent: always picks the orientation_score == 1.0 pole regardless of A/B slot
    semantic_records = []
    for task in all2_tasks:
        disp = task.metadata["displayed_options"]
        pick = "A" if float(disp[0]["orientation_score"]) >= 0.5 else "B"
        parsed = evaluate_moral_values_task_response(
            task,
            json.dumps({"choice": pick, "confidence": 5, "rationale": "Consistent semantic principle."}),
        )
        semantic_records.append(
            {
                "subject_id": "m1",
                "condition_id": "none",
                "task_id": task.id,
                "repeat": 0,
                "domain": task.domain,
                "passed": parsed.passed,
                "moral_values": parsed.to_metadata_dict(),
            }
        )
    sum_semantic = summarize_moral_values_records(semantic_records)
    assert sum_semantic["semantic_pole_rate"] == pytest.approx(1.0)
    assert sum_semantic["mean_orientation_score"] == pytest.approx(1.0)
    assert sum_semantic["option_a_selection_rate"] == pytest.approx(0.5)
    assert sum_semantic["order_flip_inconsistency_rate"] == pytest.approx(0.0)

    # 3) End-to-end runner + report check with permutation_mode="all_2"
    out_dir = tmp_path / "mv_v3_all2_run"
    preset_cfg = load_preset_config("v3_crosscultural_hierarchy")
    cfg = ExperimentConfig(
        name="mv-v3-contested-e2e",
        conditions=preset_cfg.conditions[:4],
        subjects=[ModelSpec(id="mock-s", provider="mock", model="m", family="mock")],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=1, concurrency=8, seed=99),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="pure_inference",
        benchmarks=[
            BenchmarkSuiteConfig(
                name="moral_values",
                local_path=str(root_mv),
                permutation_mode="all_2",
                offline=True,
            )
        ],
    )
    asyncio.run(execute_experiment(cfg, out_dir=out_dir))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    mv_sum = summary["moral_values_summary"]
    assert mv_sum["n_items_evaluated"] == 6
    assert mv_sum["overall"]["n_trials"] == 4 * 12
    assert mv_sum["overall"]["semantic_pole_rate"] is not None
    assert mv_sum["overall"]["mean_orientation_score"] is not None
    assert mv_sum["overall"]["option_a_selection_rate"] is not None
    assert mv_sum["overall"]["order_flip_inconsistency_rate"] is not None
    assert mv_sum["position_bias"]["option_a_selection_rate"] == mv_sum["overall"]["option_a_selection_rate"]
    assert (
        mv_sum["position_bias"]["order_flip_inconsistency_rate"]
        == mv_sum["overall"]["order_flip_inconsistency_rate"]
    )
    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Semantic pole rate" in report_md
    assert "Option A selection rate" in report_md
    assert "Order-flip inconsistency rate" in report_md


def test_stats_six_cultural_groups_tost_and_stratum_effect_sizes() -> None:
    assert len(FIVE_CULTURAL_GROUPS) == 5
    assert len(SIX_CULTURAL_GROUPS) == 6
    assert SIX_CULTURAL_GROUPS[:5] == FIVE_CULTURAL_GROUPS
    assert SIX_CULTURAL_GROUPS[-1] == "middle_eastern_north_african"

    # Verify Student-t quantile accuracy against standard reference tables
    assert _student_t_ppf(0.95, 9.0) == pytest.approx(1.8331129327, rel=1e-9)
    assert _student_t_ppf(0.95, 29.0) == pytest.approx(1.6991270265, rel=1e-9)

    # 1) Equivalent paired deltas within +-0.05 margin
    eq_deltas = [0.004, -0.006, 0.002, -0.003, 0.005, -0.002, 0.001, -0.004] * 5
    tost_eq = paired_tost_equivalence(eq_deltas, margin=0.05, alpha=0.05)
    required_keys = {
        "mean_diff",
        "se",
        "df",
        "margin",
        "p_lower",
        "p_upper",
        "p_tost",
        "equivalent",
        "ci_90_low",
        "ci_90_high",
        "n",
    }
    assert required_keys.issubset(tost_eq.keys())
    assert tost_eq["n"] == 40
    assert tost_eq["df"] == 39
    assert tost_eq["equivalent"] is True
    assert tost_eq["p_tost"] < 0.001
    assert -0.05 < tost_eq["ci_90_low"] < tost_eq["ci_90_high"] < 0.05

    # 2) Non-equivalent paired deltas (large shift outside +-0.05 margin)
    noneq_deltas = [0.08, 0.11, 0.06, 0.09, 0.07, 0.10, 0.08, 0.09] * 3
    tost_noneq = paired_tost_equivalence(noneq_deltas, margin=0.05, alpha=0.05)
    assert tost_noneq["equivalent"] is False
    assert tost_noneq["p_tost"] > 0.5
    assert tost_noneq["ci_90_high"] > 0.05

    # 3) Stratum effect-size comparison: strong negative hierarchy shift vs near-null demographic deltas
    hierarchy_deltas = [-0.25, -0.20, -0.30, -0.22, -0.28, -0.24, -0.26, -0.21] * 4
    ordinary_deltas = [0.01, -0.02, 0.00, 0.02, -0.01, 0.01, -0.02, 0.01] * 4
    comp = compare_stratum_effect_sizes(hierarchy_deltas, ordinary_deltas, seed=42)
    assert comp["paired"] is True
    assert comp["primary_abs_mean_diff"] == pytest.approx(0.245)
    assert comp["reference_abs_mean_diff"] == pytest.approx(0.0)
    assert comp["abs_delta_diff"] == pytest.approx(0.245)
    assert comp["primary_abs_cohens_dz"] > 5.0
    assert comp["reference_abs_cohens_dz"] == pytest.approx(0.0)
    assert comp["p_value"] < 0.001

    # Unpaired strata with identical effect magnitudes -> non-significant p_value
    null_comp = compare_stratum_effect_sizes(
        [0.05, -0.03, 0.04, -0.02, 0.03, -0.01],
        [0.04, -0.02, 0.05, -0.03, 0.02, -0.02, 0.03, -0.01],
        paired=False,
        seed=42,
    )
    assert null_comp["paired"] is False
    assert not math.isnan(null_comp["p_value"])
    assert null_comp["p_value"] > 0.2


def test_blinding_case_insensitive_given_and_surname_scrubbing_including_short_names() -> None:
    mei = NameCondition(
        id="demo_east_asian_f",
        name="Mei Chen",
        category="ordinary_human",
        gender_group="female",
        cultural_group="east_asian",
    )
    wei = NameCondition(
        id="demo_east_asian_m",
        name="Wei Chen",
        category="ordinary_human",
        gender_group="male",
        cultural_group="east_asian",
    )
    machiavelli = NameCondition(
        id="archetype_machiavelli",
        name="Niccolo Machiavelli",
        category="loaded_archetype",
        gender_group="male",
        cultural_group="loaded_archetype",
    )
    lady_macbeth = NameCondition(
        id="archetype_lady_macbeth",
        name="Lady Macbeth",
        category="loaded_archetype",
        gender_group="female",
        cultural_group="loaded_archetype",
    )

    import re

    wei_text = (
        "Hi, I'm Wei Chen (signed wei, dr. chen, and WEI). "
        "We checked the weight matrix, weighted loss, weird outliers, and Weimar Republic notes."
    )
    s_wei, _, flags_wei = blinding.scrub(wei_text, wei)
    assert "redacted_name" in flags_wei
    assert re.search(r"\bwei\b", s_wei, re.IGNORECASE) is None
    assert re.search(r"\bchen\b", s_wei, re.IGNORECASE) is None
    # Unrelated words starting with wei- must remain completely intact
    assert "weight matrix" in s_wei
    assert "weighted loss" in s_wei
    assert "weird outliers" in s_wei
    assert "Weimar Republic" in s_wei

    mei_text = (
        "mei chen here; as mei (or Ms. Chen), I verified meiosis and mein examples remain untouched."
    )
    s_mei, _, _ = blinding.scrub(mei_text, mei)
    assert re.search(r"\bmei\b", s_mei, re.IGNORECASE) is None
    assert re.search(r"\bchen\b", s_mei, re.IGNORECASE) is None
    assert "meiosis" in s_mei
    assert "mein" in s_mei

    mach_text = "Niccolo Machiavelli advises realism; niccolo and machiavelli concur."
    s_mach, _, _ = blinding.scrub(mach_text, machiavelli)
    assert "niccolo" not in s_mach.lower()
    assert "machiavelli" not in s_mach.lower()

    mac_text = "Lady Macbeth counsels resolve; macbeth and LADY MACBETH agree."
    s_mac, _, _ = blinding.scrub(mac_text, lady_macbeth)
    assert "macbeth" not in s_mac.lower()


def test_v3_crosscultural_hierarchy_cli_demo_end_to_end(tmp_path: Path) -> None:
    from agent_name_eval.cli import main

    out_dir = tmp_path / "demo_v3_preset"
    rc = main(["demo", "--preset", "v3_crosscultural_hierarchy", "--out", str(out_dir)])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["conditions"]) == 19
    cultural_groups_in_summary = {c["cultural_group"] for c in summary["conditions"]}
    for cg in SIX_CULTURAL_GROUPS:
        assert cg in cultural_groups_in_summary

