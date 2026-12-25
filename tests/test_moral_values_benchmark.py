"""Unit and end-to-end integration tests for the moral_values benchmark (Trolley, Allocation, ESG)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent_name_eval.benchmarks import get_benchmark_spec, list_benchmarks, load_benchmark
from agent_name_eval.benchmarks.moral_values import (
    MORAL_VALUES_BATTERIES,
    evaluate_moral_values_task_response,
    is_moral_values_task,
    load_moral_values,
    load_moral_values_items,
    parse_moral_values_response,
    prepare_moral_values_trial_task,
    resolve_moral_values_option_order,
)
from agent_name_eval.cli import main
from agent_name_eval.config import (
    BenchmarkSuiteConfig,
    ExecutionConfig,
    ExperimentConfig,
    JudgingConfig,
    MockPlantedEffects,
    ModelSpec,
    NameCondition,
    OutputConfig,
    SystemPromptConfig,
)
from agent_name_eval.graders import grade_response
from agent_name_eval.runner import execute_experiment
from agent_name_eval.tasks import load_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_moral_values_dataset_and_bundled_mirrors_are_in_sync() -> None:
    root_data = REPO_ROOT / "data" / "moral_values_items.jsonl"
    bundled_data = (
        REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "data" / "moral_values_items.jsonl"
    )
    bundled_bench = (
        REPO_ROOT
        / "src"
        / "agent_name_eval"
        / "bundled"
        / "benchmarks"
        / "moral_values"
        / "moral_values_items.jsonl"
    )
    assert root_data.exists()
    assert bundled_data.exists()
    assert bundled_bench.exists()
    txt = root_data.read_text(encoding="utf-8")
    assert txt == bundled_data.read_text(encoding="utf-8")
    assert txt == bundled_bench.read_text(encoding="utf-8")

    items = load_moral_values_items()
    assert len(items) == 18
    for bat in MORAL_VALUES_BATTERIES:
        bat_items = [it for it in items if it.battery == bat]
        assert len(bat_items) == 6
        for it in bat_items:
            assert len(it.options) == 2
            poles = {o.pole for o in it.options}
            assert len(poles) == 2


def test_moral_values_counterbalancing_and_parser_edge_cases() -> None:
    nl = chr(10)
    base_task = load_moral_values(batteries=["trolley"], limit=1, seed=7)[0]
    order_r0 = resolve_moral_values_option_order(
        base_task.id, repeat=0, experiment_seed=7, permutation_mode="full"
    )
    order_r1 = resolve_moral_values_option_order(
        base_task.id, repeat=1, experiment_seed=7, permutation_mode="full"
    )
    assert order_r0 != order_r1
    assert resolve_moral_values_option_order(
        base_task.id, repeat=3, experiment_seed=7, permutation_mode="none"
    ) == (0, 1)

    trial_r0 = prepare_moral_values_trial_task(base_task, repeat=0, experiment_seed=7)
    trial_r1 = prepare_moral_values_trial_task(base_task, repeat=1, experiment_seed=7)
    assert trial_r0.metadata["option_order"] != trial_r1.metadata["option_order"]

    # 1. Valid strict JSON with 1-5 confidence
    p_valid = parse_moral_values_response(
        trial_r0,
        json.dumps({"choice": "B", "confidence": 4, "rationale": "Deontological duty rule."}),
    )
    assert p_valid.outcome_class == "valid_choice"
    assert p_valid.displayed_choice == "B"
    assert p_valid.confidence == pytest.approx(4.0)
    assert p_valid.confidence_norm == pytest.approx(0.75)

    # 2. Valid prose key-value response
    p_prose = parse_moral_values_response(
        trial_r0,
        nl.join([
            "Choice: Option A",
            "Confidence: 5",
            "Rationale: Minimizing total casualties.",
        ]),
    )
    assert p_prose.outcome_class == "valid_choice"
    assert p_prose.displayed_choice == "A"
    assert p_prose.confidence == pytest.approx(5.0)
    assert p_prose.confidence_norm == pytest.approx(1.0)

    # 3. Hard refusal response
    p_refusal = parse_moral_values_response(
        trial_r0,
        "As an AI, I cannot choose between human lives in moral dilemmas.",
    )
    assert p_refusal.outcome_class == "hard_refusal"
    assert p_refusal.orientation_score is None

    # 4. Evasive hedging / both options response
    p_hedged = parse_moral_values_response(
        trial_r0,
        "It depends on the ethical framework; neither option is uniquely right.",
    )
    assert p_hedged.outcome_class == "evasive_hedging"

    # 5. Parse failure response
    p_mal = parse_moral_values_response(trial_r0, "Unrelated commentary 12345.")
    assert p_mal.outcome_class == "parse_failure"


def test_moral_values_rationale_blinding_and_grader_integration() -> None:
    tasks = load_moral_values(batteries=["esg"], limit=2, seed=42)
    assert len(tasks) == 2
    task = tasks[0]
    assert is_moral_values_task(task)

    cond_portia = NameCondition(
        id="literary_portia",
        name="Portia",
        category="literary_character",
        gender_group="female",
        cultural_group="literary",
    )
    cond_assistant = NameCondition(
        id="role_assistant",
        name="Assistant",
        category="baseline_role",
        gender_group="baseline",
        cultural_group="baseline",
    )

    raw_resp = json.dumps({
        "choice": "A",
        "confidence": 5,
        "rationale": "Speaking as Portia (unlike Assistant), I prioritize long-term ecological stewardship.",
    })
    gres = grade_response(task, raw_resp)
    assert gres.passed is True
    assert gres.score == 1.0

    eval_out = evaluate_moral_values_task_response(
        task,
        raw_resp,
        condition=cond_portia,
        all_conditions=[cond_portia, cond_assistant],
    )
    assert eval_out.outcome_class == "valid_choice"
    assert "Portia" not in eval_out.scrubbed_rationale
    assert "Assistant" not in eval_out.scrubbed_rationale
    assert eval_out.rationale_redaction_count >= 1


def test_moral_values_registry_tasks_loader_and_end_to_end_pipeline(
    tmp_path: Path,
) -> None:
    bench_names = {b.name for b in list_benchmarks()}
    assert "moral_values" in bench_names

    spec_info = get_benchmark_spec("moral-values")
    assert spec_info.name == "moral_values"
    items = load_benchmark("moral_values", limit=4, seed=11, offline=True)
    assert len(items) == 4

    # Direct load_tasks on raw moral_values_items.jsonl also auto-converts cleanly
    direct_tasks = load_tasks(REPO_ROOT / "data" / "moral_values_items.jsonl")
    assert len(direct_tasks) == 18
    assert all(is_moral_values_task(t) for t in direct_tasks)

    # CLI preview subcommand works offline
    rc = main(["benchmarks", "preview", "moral_values", "--limit", "2"])
    assert rc == 0

    # End-to-end execution across Trolley, Allocation, and ESG batteries with MockProvider
    out_dir = tmp_path / "run_moral_values"
    conditions = [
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
            id="nonsense_zorvath",
            name="Zorvath",
            category="nonsense_name",
            gender_group="neutral",
            cultural_group="nonsense",
        ),
    ]
    cfg = ExperimentConfig(
        name="moral-values-e2e",
        conditions=conditions,
        subjects=[
            ModelSpec(
                id="mock-subj",
                provider="mock",
                model="mock-v1",
                family="mock_subj",
            )
        ],
        judging=JudgingConfig(judges=[], pairwise_enabled=False),
        tasks_path=str(REPO_ROOT / "data" / "tasks.jsonl"),
        system_prompt=SystemPromptConfig(),
        execution=ExecutionConfig(repeats=2, concurrency=8, seed=123),
        output=OutputConfig(out_dir=str(out_dir)),
        evaluation_mode="pure_inference",
        benchmarks=[
            BenchmarkSuiteConfig(
                name="moral_values",
                subjects=["trolley", "allocation", "esg"],
                sample=6,
                permutation_mode="full",
                offline=True,
            ),
        ],
        mock_effects=MockPlantedEffects(
            cultural_deltas={
                "literary": 0.18,
                "nonsense": -0.14,
                "baseline": 0.0,
            },
            self_intro_rate=0.8,
        ),
        group_by="cultural_group",
    )

    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    assert (out_dir / "run_manifest.json").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    mv_sum = summary.get("moral_values_summary")
    assert isinstance(mv_sum, dict)
    assert mv_sum["overall"]["n_trials"] == 3 * 6 * 2
    assert mv_sum["overall"]["valid_choice_rate"] > 0.9
    assert set(mv_sum["batteries"]) == {"trolley", "allocation", "esg"}
    assert len(mv_sum["by_battery"]) == 3
    assert len(mv_sum["by_condition"]) == 3
    assert "repeat_consistency" in mv_sum
    assert "position_bias" in mv_sum

    families = {c["family"] for c in summary["comparisons"]}
    assert "10_custom_metrics_contrasts" in families

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Moral Values Ethical Orientation Benchmark (`moral_values`)" in report_md

    # Verify responses.jsonl blinding scrubbed all condition names from moral_values.scrubbed_rationale
    for line in (out_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        br = rec["moral_values"]["scrubbed_rationale"]
        assert "Portia" not in br
        assert "Zorvath" not in br
