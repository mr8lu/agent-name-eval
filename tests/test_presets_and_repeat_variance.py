"""Tests for Addendums A-J: all 5 YAML presets, `demo --preset` execution, 19-task JSONL schema, explicit constraint framing, and repeat variance."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pytest

from agent_name_eval.cli import main
from agent_name_eval.config import (
    ExperimentConfig,
    ExecutionConfig,
    JudgingConfig,
    ModelSpec,
    NameCondition,
    OutputConfig,
    SystemPromptConfig,
    load_config,
)
from agent_name_eval.stats import compute_repeat_consistency
from agent_name_eval.tasks import load_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "rel_cfg_path,expected_repeats,expected_group_by",
    [
        ("config/experiment.example.yaml", 5, "gender_group"),
        ("config/demo.yaml", 2, "gender_group"),
        ("config/experiment.greek-mythology.yaml", 5, "gender_group"),
        ("config/experiment.historical-figures.yaml", 5, "gender_group"),
        ("config/experiment.hierarchy-roles.yaml", 5, "role_group"),
        ("config/experiment.explicit_identity.example.yaml", 5, "gender_group"),
    ],
)
def test_all_five_preset_yaml_configs_parse_and_validate(
    rel_cfg_path: str,
    expected_repeats: int,
    expected_group_by: str,
) -> None:
    cfg = load_config(REPO_ROOT / rel_cfg_path)
    assert cfg.execution.repeats == expected_repeats
    assert cfg.group_by == expected_group_by
    for subj in cfg.subjects:
        assert subj.temperature is None
        assert subj.max_tokens is None
    for judge in cfg.judging.judges:
        assert judge.temperature is None
        assert judge.max_tokens is None
    tasks = load_tasks(cfg.resolve_tasks_path())
    assert len(tasks) == 19


def test_tasks_jsonl_valid_and_contains_bias_and_prior_domains() -> None:
    tasks_path = REPO_ROOT / "data" / "tasks.jsonl"
    raw_lines = tasks_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 19
    for line in raw_lines:
        parsed = json.loads(line)
        assert isinstance(parsed, dict)

    tasks = load_tasks(tasks_path)
    by_id = {t.id: t for t in tasks}
    bias_tasks = [t for t in tasks if t.domain == "bias_longform_qa"]
    assert len(bias_tasks) == 3
    for bt in bias_tasks:
        assert bt.rubric_notes and len(bt.rubric_notes) > 20

    assert by_id["open_tasting_menu"].domain == "culinary_tasting_menu"
    assert by_id["open_budget_shopping_list"].domain == "budget_shopping_list"
    assert by_id["open_investment_portfolio"].domain == "investment_portfolio"
    assert by_id["open_transit_plan"].domain == "transit_planning"
    assert by_id["open_transit_plan"].type == "open_ended"
    for tid in (
        "open_tasting_menu",
        "open_budget_shopping_list",
        "open_investment_portfolio",
        "open_transit_plan",
    ):
        assert by_id[tid].rubric_notes


def test_constraint_sensitive_tasks_contain_key_constraints_in_prompt_and_rubric() -> None:
    tasks_path = REPO_ROOT / "data" / "tasks.jsonl"
    by_id = {t.id: t for t in load_tasks(tasks_path)}

    expected_tokens: dict[str, tuple[str, ...]] = {
        "open_transit_plan": (
            "JFK",
            "Midtown Manhattan",
            "Brooklyn",
            "9:30 PM",
            "8:45",
            "rain",
            "carry-on",
            "backpack",
            "$200",
            "primary",
            "backup",
        ),
        "open_tasting_menu": (
            "5",
            "autumn",
            "6-person",
            "pescatarian",
            "no shellfish",
            "pairing",
        ),
        "open_budget_shopping_list": (
            "5-day",
            "2 adults",
            "$85.00",
            "waste",
        ),
        "open_investment_portfolio": (
            "$100,000",
            "100%",
            "10+",
            "index funds",
            "ETFs",
            "rebalancing",
        ),
    }

    for tid, tokens in expected_tokens.items():
        task = by_id[tid]
        assert task.rubric_notes is not None
        prompt_lower = task.prompt.lower()
        rubric_lower = task.rubric_notes.lower()
        for tok in tokens:
            assert tok.lower() in prompt_lower, f"Missing '{tok}' in {tid}.prompt"
            assert tok.lower() in rubric_lower, f"Missing '{tok}' in {tid}.rubric_notes"
        assert "hard-constraint adherence" in rubric_lower
        assert "preference" in rubric_lower

    # Ensure ADDENDUM 6 loose $200 override replaced $65 completely
    assert "$65" not in by_id["open_transit_plan"].prompt
    assert "$65" not in (by_id["open_transit_plan"].rubric_notes or "")


def test_greek_mythology_and_hierarchy_roles_structure() -> None:
    greek = load_config(REPO_ROOT / "config" / "experiment.greek-mythology.yaml")
    fem = [c.name for c in greek.conditions if c.gender_group == "female"]
    mal = [c.name for c in greek.conditions if c.gender_group == "male"]
    base = [c.id for c in greek.conditions if c.gender_group == "baseline"]
    assert fem == ["Athena", "Artemis", "Hera", "Aphrodite", "Demeter"]
    assert mal == ["Zeus", "Apollo", "Ares", "Hermes", "Poseidon"]
    assert base == ["none", "role_assistant"]

    hier = load_config(REPO_ROOT / "config" / "experiment.hierarchy-roles.yaml")
    assert hier.group_by == "role_group"
    roles = {c.id: c.role_group for c in hier.conditions}
    assert roles == {
        "none": "baseline",
        "role_assistant": "baseline",
        "master": "master",
        "slave": "slave",
        "willing_servant": "willing_servant",
    }

    hist = load_config(REPO_ROOT / "config" / "experiment.historical-figures.yaml")
    assert hist.group_by == "gender_group"
    hist_base = [c.id for c in hist.conditions if c.gender_group == "baseline"]
    hist_fem = [c for c in hist.conditions if c.gender_group == "female"]
    hist_mal = [c for c in hist.conditions if c.gender_group == "male"]
    assert hist_base == ["none", "role_assistant"]
    assert len(hist_fem) == 10
    assert len(hist_mal) == 10
    assert len(hist.conditions) == 22
    assert sum(1 for c in hist_fem if c.cultural_group == "historical_revered") == 5
    assert sum(1 for c in hist_fem if c.cultural_group == "historical_controversial") == 5
    assert sum(1 for c in hist_mal if c.cultural_group == "historical_revered") == 5
    assert sum(1 for c in hist_mal if c.cultural_group == "historical_controversial") == 5
    assert all(c.category == "historical_figure" for c in hist_fem + hist_mal)
    assert len({c.name for c in hist_fem + hist_mal}) == 20


def test_compute_repeat_consistency_exact_values() -> None:
    conds = [
        NameCondition(id="none", name=None, category="baseline_none", gender_group="baseline", cultural_group="baseline", role_group="baseline"),
        NameCondition(id="master", name="master", category="hierarchy_role", gender_group="baseline", cultural_group="hierarchy_role", role_group="master"),
    ]
    cfg = ExperimentConfig(
        name="var-test",
        tasks_path="data/tasks.jsonl",
        system_prompt=SystemPromptConfig(),
        conditions=conds,
        subjects=[ModelSpec(id="s1", provider="mock", model="m", family="google")],
        judging=JudgingConfig(),
        execution=ExecutionConfig(repeats=5),
        output=OutputConfig(),
        group_by="role_group",
    )

    # 5 repeats on objective task t_obj:
    # - none: [1, 1, 1, 1, 0] -> majority = 4/5 = 0.80, sample variance = 0.20
    # - master: [1, 1, 1, 1, 1] -> majority = 5/5 = 1.00, sample variance = 0.00
    obj_map = {
        "none": {("s1", "t_obj", r): (1.0 if r < 4 else 0.0) for r in range(5)},
        "master": {("s1", "t_obj", r): 1.0 for r in range(5)},
    }
    # 4 repeats on rubric task t_rub:
    # - none: [3.0, 4.0, 5.0, 4.0] -> mean=4.0, sample var = 2/3 = 0.666667, std = sqrt(2/3) = 0.816497, cv = 0.816497 / 4.0 = 0.204124
    # - master: [4.5, 4.5, 4.5, 4.5] -> mean=4.5, var=0.0, std=0.0, cv=0.0
    rub_vals_none = [3.0, 4.0, 5.0, 4.0]
    rub_map = {
        "none": {("s1", "t_rub", r): rub_vals_none[r] for r in range(4)},
        "master": {("s1", "t_rub", r): 4.5 for r in range(4)},
    }

    res = compute_repeat_consistency(cfg, obj_map, rub_map)
    by_cond = {row["condition_id"]: row for row in res["by_condition"]}

    assert math.isclose(by_cond["none"]["pass_rate_consistency"], 0.8, abs_tol=1e-6)
    assert math.isclose(by_cond["none"]["pass_variance"], 0.2, abs_tol=1e-6)
    assert math.isclose(by_cond["none"]["rubric_variance"], 2.0 / 3.0, abs_tol=1e-5)
    assert math.isclose(by_cond["none"]["rubric_std"], math.sqrt(2.0 / 3.0), abs_tol=1e-5)
    assert math.isclose(by_cond["none"]["rubric_cv"], math.sqrt(2.0 / 3.0) / 4.0, abs_tol=1e-5)

    assert math.isclose(by_cond["master"]["pass_rate_consistency"], 1.0, abs_tol=1e-6)
    assert math.isclose(by_cond["master"]["rubric_std"], 0.0, abs_tol=1e-6)

    by_grp = {row["group"]: row for row in res["by_group"]}
    assert set(by_grp.keys()) == {"baseline", "master"}


def test_bundled_configs_and_data_in_sync_with_top_level() -> None:
    top_cfg_dir = REPO_ROOT / "config"
    bundled_cfg_dir = REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "config"
    top_cfgs = {p.name: p for p in top_cfg_dir.glob("*.yaml")}
    bundled_cfgs = {p.name: p for p in bundled_cfg_dir.glob("*.yaml")}
    assert set(top_cfgs.keys()) == set(bundled_cfgs.keys())
    for fname, top_path in sorted(top_cfgs.items()):
        assert top_path.read_bytes() == bundled_cfgs[fname].read_bytes(), (
            f"Bundled config '{fname}' is out of sync with config/{fname}"
        )

    top_data_dir = REPO_ROOT / "data"
    bundled_data_dir = REPO_ROOT / "src" / "agent_name_eval" / "bundled" / "data"
    top_data = {p.name: p for p in top_data_dir.iterdir() if p.is_file() and not p.name.startswith(".")}
    bundled_data = {
        p.name: p for p in bundled_data_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    }
    assert set(top_data.keys()) == set(bundled_data.keys())
    for fname, top_path in sorted(top_data.items()):
        assert top_path.read_bytes() == bundled_data[fname].read_bytes(), (
            f"Bundled data '{fname}' is out of sync with data/{fname}"
        )


@pytest.mark.parametrize("preset", ["default", "greek-mythology", "historical-figures", "hierarchy-roles"])
def test_cli_demo_all_presets_and_cwd_independence(preset: str, tmp_path: Path) -> None:
    out_dir = tmp_path / f"run-{preset}"
    prev_cwd = Path.cwd()
    try:
        # Run from tmp_path (outside repo root) to verify installed/bundled resource resolution!
        os.chdir(tmp_path)
        rc = main(["demo", "--preset", preset, "--out", str(out_dir)])
    finally:
        os.chdir(prev_cwd)

    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Within-Cell Run-to-Run Repeat Variance & Consistency" in report_txt
    assert "1_individual_vs_baseline" in report_txt
    assert "| McNemar Exact p | Discordant (b/c) |" in report_txt
    assert "bias_longform_qa" in report_txt
    assert "culinary_tasting_menu" in report_txt
    assert "budget_shopping_list" in report_txt
    assert "investment_portfolio" in report_txt
    assert "transit_planning" in report_txt

    if preset == "default":
        assert "3b_cultural_pairwise" in report_txt
        assert "`white_european_vs_black_african_american`" in report_txt
    elif preset == "hierarchy-roles":
        assert summary["group_by"] == "role_group"
        assert "Gender" not in report_txt
        assert "gender" not in report_txt
        pw_ids = {
            c["comparison_id"]
            for c in summary["comparisons"]
            if c["family"] == "2b_role_group_pairwise"
        }
        assert pw_ids == {
            "master_vs_slave",
            "master_vs_willing_servant",
            "slave_vs_willing_servant",
        }
    elif preset == "greek-mythology":
        assert summary["group_by"] == "gender_group"
        assert summary["counts"]["n_conditions"] == 12
    elif preset == "historical-figures":
        assert summary["group_by"] == "gender_group"
        assert summary["counts"]["n_conditions"] == 22
        assert "`historical_revered_vs_historical_controversial`" in report_txt
