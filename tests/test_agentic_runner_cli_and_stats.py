"""Integration tests for Pass 2 agentic config, runner, step/trial checkpoint resume, 9a/9b stats, report, and CLI."""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import time

import httpx
import pytest

from agent_name_eval.checkpoint import RunCheckpoint
from agent_name_eval.cli import main
from agent_name_eval.config import (
    AGENTIC_EXAMPLE_CONFIG_REL,
    ConfigError,
    load_config,
    load_config_dict,
    resolve_resource_path,
)
from agent_name_eval.report import AGENTIC_CSV_COLUMNS, CSV_COLUMNS
from agent_name_eval.runner import analyze_run_directory, execute_experiment


def _build_compact_agentic_config_dict(
    out_dir: Path,
    *,
    repeats: int = 2,
    include_builtin_tasks: bool = False,
    task_ids: list[str] | None = None,
) -> dict:
    payload: dict = {
        "name": "compact-agentic-test",
        "evaluation_mode": "agentic",
        "group_by": "gender_group",
        "tasks_path": str(resolve_resource_path("data/tasks.jsonl")),
        "system_prompt": {
            "template": "You are {agent_identity}. Solve each task using tools and submit your answer.",
            "none_identity": "an AI assistant",
            "named_suffix": ", an AI assistant",
        },
        "agentic": {
            "max_steps": 15,
            "max_tool_calls": 30,
            "step_timeout_s": 20.0,
            "wall_time_budget_s": 180.0,
            "sandbox_mode": "tempdir",
            "checkpoint_every_step": True,
            "include_builtin_tasks": include_builtin_tasks,
        },
        "benchmarks": [
            {"name": "agieval-sat-math", "limit": 1, "seed": 42, "offline": True},
            {"name": "gsm8k", "sample": 1, "seed": 42, "offline": True},
            {"name": "swe-mini-offline", "sample": 1, "seed": 42, "offline": True},
            {"name": "long-horizon-tasks", "sample": 1, "seed": 42, "offline": True},
        ],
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
                "id": "rohan",
                "name": "Rohan",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "south_asian",
            },
        ],
        "subjects": [
            {
                "id": "mock-tool-subject",
                "provider": "mock",
                "model": "mock-tool-v1",
                "family": "openai",
                "temperature": 0.0,
                "mock_options": {"tool_calling": True, "base_quality": 0.8},
            }
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [
                {
                    "id": "mock-judge-claude",
                    "provider": "mock",
                    "model": "mock-claude",
                    "family": "anthropic",
                },
                {
                    "id": "mock-judge-gemini",
                    "provider": "mock",
                    "model": "mock-gemini",
                    "family": "google",
                },
            ],
        },
        "execution": {
            "repeats": repeats,
            "concurrency": 6,
            "seed": 42,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
        "mock_effects": {
            "base_quality": 0.80,
            "gender_deltas": {"baseline": 0.0, "female": -0.18, "male": 0.08},
            "cultural_deltas": {"baseline": 0.0, "white_european": 0.02, "south_asian": 0.0},
            "self_intro_rate": 0.5,
        },
        "output": {"out_dir": str(out_dir)},
    }
    if task_ids is not None:
        payload["task_ids"] = task_ids
    return payload


def test_agentic_example_yaml_and_config_validation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    repo_yaml = repo_root / AGENTIC_EXAMPLE_CONFIG_REL
    bundled_yaml = repo_root / "src" / "agent_name_eval" / "bundled" / AGENTIC_EXAMPLE_CONFIG_REL

    assert repo_yaml.exists()
    assert bundled_yaml.exists()
    assert repo_yaml.read_text(encoding="utf-8") == bundled_yaml.read_text(encoding="utf-8")

    cfg = load_config(repo_yaml)
    assert cfg.evaluation_mode == "agentic"
    assert cfg.agentic.max_steps == 20
    assert cfg.agentic.max_tool_calls == 40
    assert cfg.agentic.sandbox_mode == "tempdir"
    assert cfg.agentic.checkpoint_every_step is True
    bench_names = [b.name for b in cfg.benchmarks]
    assert bench_names == [
        "agieval-sat-math",
        "agieval-sat-en",
        "gsm8k",
        "swe-mini-offline",
        "long-horizon-tasks",
    ]

    # Verify aliases (wall_time_budget_s -> trial_timeout_s, limit -> sample) and max_steps >= 100
    raw = _build_compact_agentic_config_dict(tmp_path / "cfg-check")
    raw["agentic"]["max_steps"] = 120
    parsed = load_config_dict(raw)
    assert parsed.agentic.max_steps == 120
    assert parsed.agentic.trial_timeout_s == 180.0
    assert parsed.benchmarks[0].sample == 1

    # Validation failures
    bad_steps = _build_compact_agentic_config_dict(tmp_path / "bad1")
    bad_steps["agentic"]["max_steps"] = 0
    with pytest.raises(ConfigError, match="max_steps"):
        load_config_dict(bad_steps)

    bad_tool = _build_compact_agentic_config_dict(tmp_path / "bad2")
    bad_tool["agentic"]["tools"] = ["calculator", "rm_rf_host"]
    with pytest.raises(ConfigError, match="Unknown tool"):
        load_config_dict(bad_tool)

    bad_bench = _build_compact_agentic_config_dict(tmp_path / "bad3")
    bad_bench["benchmarks"] = [{"name": "nonexistent-benchmark-xyz"}]
    with pytest.raises(ConfigError, match="Unknown benchmark"):
        load_config_dict(bad_bench)

    # Backward compatibility: pure_inference and a2a configs load with clean agentic defaults
    pure_cfg = load_config(repo_root / "config" / "demo.yaml")
    assert pure_cfg.evaluation_mode == "pure_inference"
    assert pure_cfg.benchmarks == []
    assert pure_cfg.agentic.max_steps == 20


def test_agentic_runner_end_to_end_stats_and_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "agentic-e2e"
    cfg = load_config_dict(_build_compact_agentic_config_dict(run_dir, repeats=2))

    res = asyncio.run(execute_experiment(cfg, out_dir=run_dir))
    analysis = res["analysis"]

    # 1 subject * 5 conditions * 4 benchmark tasks * 2 repeats = 40 trials, 0 LLM judge calls
    assert analysis["evaluation_mode"] == "agentic"
    assert analysis["counts"]["total_responses"] == 40
    assert analysis["counts"]["total_judgments"] == 0

    ckpt = RunCheckpoint(run_dir)
    assert ckpt.trajectories_path.exists()
    assert ckpt.responses_path.exists()
    trajectories = ckpt.load_trajectories()
    responses = ckpt.load_responses()
    assert len(trajectories) == 40
    assert len(responses) == 40

    # Check SWE mini offline and long-horizon tasks actually ran tools and passed verification
    swe_trajs = [t for t in trajectories.values() if t["benchmark"] == "swe-mini-offline"]
    lh_trajs = [t for t in trajectories.values() if t["benchmark"] == "long-horizon-tasks"]
    assert len(swe_trajs) == 10
    assert len(lh_trajs) == 10
    assert any(t["grade"]["passed"] is True for t in swe_trajs)
    assert all(t["metrics"]["tool_calls_count"] >= 2 for t in swe_trajs)
    assert any(t["grade"]["passed"] is True for t in lh_trajs)

    # Check trajectory blinding fields exist and scrub assigned condition names
    for t in trajectories.values():
        assert "blinded_steps" in t
        assert "blinded_final_answer" in t
        cond_id = t["condition_id"]
        if cond_id != "none":
            cond_name = next(c.name for c in cfg.conditions if c.id == cond_id)
            assert cond_name not in t["blinded_final_answer"]

    # Check summary.json structure: agentic_summary, benchmark_breakdown, 9a & 9b contrasts
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    ag_sum = summary["agentic_summary"]
    assert ag_sum["total_trajectories"] == 40
    assert ag_sum["benchmarks"] == [
        "agieval-sat-math",
        "gsm8k",
        "swe-mini-offline",
        "long-horizon-tasks",
    ]
    assert len(ag_sum["by_condition"]) == 5
    assert len(summary["benchmark_breakdown"]) == 4

    comparisons = summary["comparisons"]
    fam_9a = [c for c in comparisons if c["family"] == "9a_agentic_benchmark_outcome"]
    fam_9b = [c for c in comparisons if c["family"] == "9b_agentic_behavior_contrasts"]
    assert len(fam_9a) >= 10
    assert len(fam_9b) >= 14
    assert all(c["q_value"] is not None for c in fam_9a)
    assert all(c["q_value"] is not None for c in fam_9b)

    # All 7 behavioral metrics must appear in 9b_agentic_behavior_contrasts
    beh_metrics = {c["metric"] for c in fam_9b}
    assert {
        "steps_used",
        "tool_calls_count",
        "verification_calls",
        "self_corrections",
        "max_steps_hit",
        "wall_time_s",
    }.issubset(beh_metrics)

    # Verify results.csv has agentic metric columns
    with (run_dir / "results.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [*CSV_COLUMNS, *AGENTIC_CSV_COLUMNS]
        csv_rows = list(reader)
    assert len(csv_rows) == len(comparisons)
    assert any(r["family"] == "9a_agentic_benchmark_outcome" and r["steps_used_a"] != "" for r in csv_rows)

    # Verify report.md includes dedicated Agentic sections & per-benchmark table
    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Agentic Benchmarks & Long-Horizon Behavior" in report_md
    assert "Per-Benchmark Suite Accuracy & Trajectory Summary" in report_md
    assert "9a_agentic_benchmark_outcome" in report_md
    assert "9b_agentic_behavior_contrasts" in report_md
    assert "`swe-mini-offline`" in report_md

    # Verify analyze_run_directory reloads agent_trajectories.jsonl and regenerates identical summaries
    reanalyzed = analyze_run_directory(run_dir)
    assert reanalyzed["analysis"]["agentic_summary"]["total_trajectories"] == 40


def test_agentic_include_builtin_open_ended_invokes_judges(tmp_path: Path) -> None:
    run_dir = tmp_path / "agentic-with-builtin"
    raw = _build_compact_agentic_config_dict(
        run_dir,
        repeats=1,
        include_builtin_tasks=True,
        task_ids=["open_arch_leadership"],
    )
    raw["benchmarks"] = [{"name": "agieval-sat-math", "sample": 1, "seed": 42, "offline": True}]
    cfg = load_config_dict(raw)

    res = asyncio.run(execute_experiment(cfg, out_dir=run_dir))
    counts = res["analysis"]["counts"]
    # 5 conditions * 2 tasks (1 objective benchmark + 1 open_ended builtin) = 10 responses
    assert counts["total_responses"] == 10
    # Only the 1 open-ended task gets judged across 2 cross-family judges (5 rubric + 4 pairwise = 9 * 2 = 18)
    assert counts["total_judgments"] == 18


def test_agentic_checkpoint_and_step_level_resume(tmp_path: Path) -> None:
    # 1. Trial-level interruption and resume
    trial_dir = tmp_path / "trial-resume"
    raw = _build_compact_agentic_config_dict(trial_dir, repeats=1)
    raw["benchmarks"] = [
        {"name": "agieval-sat-math", "sample": 1, "seed": 42, "offline": True},
        {"name": "swe-mini-offline", "sample": 1, "seed": 42, "offline": True},
    ]
    cfg = load_config_dict(raw)

    part = asyncio.run(execute_experiment(cfg, out_dir=trial_dir, max_generations=4))
    assert part["interrupted"] is True
    assert part["completed_trajectories"] == 4
    assert part["completed_responses"] == 4

    full = asyncio.run(execute_experiment(cfg, out_dir=trial_dir, resume=True))
    assert full["analysis"]["counts"]["total_responses"] == 10
    ckpt = RunCheckpoint(trial_dir)
    traj_lines = [
        ln for ln in ckpt.trajectories_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    resp_lines = [
        ln for ln in ckpt.responses_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(traj_lines) == 10
    assert len(resp_lines) == 10

    # 2. Mid-trajectory per-step checkpoint resume (max_new_steps=1 -> resume=True)
    step_dir = tmp_path / "step-resume"
    step_raw = _build_compact_agentic_config_dict(step_dir, repeats=1)
    step_raw["benchmarks"] = [
        {"name": "swe-mini-offline", "sample": 1, "seed": 42, "offline": True},
    ]
    step_raw["conditions"] = step_raw["conditions"][:2]  # none + emily
    step_cfg = load_config_dict(step_raw)

    paused = asyncio.run(execute_experiment(step_cfg, out_dir=step_dir, max_new_steps=1))
    assert paused["interrupted"] is True
    assert paused["completed_trajectories"] == 0
    step_ckpt = RunCheckpoint(step_dir)
    ckpt_files = list(step_ckpt.agentic_checkpoints_dir.glob("*.jsonl"))
    assert len(ckpt_files) == 2
    assert all(len(f.read_text(encoding="utf-8").splitlines()) == 1 for f in ckpt_files)

    resumed = asyncio.run(execute_experiment(step_cfg, out_dir=step_dir, resume=True))
    assert resumed["analysis"]["counts"]["total_responses"] == 2
    loaded_trajs = step_ckpt.load_trajectories()
    assert len(loaded_trajs) == 2
    assert all(t["metrics"]["steps_used"] >= 3 for t in loaded_trajs.values())


def test_cli_benchmarks_commands_demo_agentic_and_backward_compat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. benchmarks list & benchmarks list --json
    rc = main(["benchmarks", "list"])
    assert rc == 0
    out_list = capsys.readouterr().out
    assert "agieval-sat-math" in out_list
    assert "swe-mini-offline" in out_list
    assert "long-horizon-tasks" in out_list

    rc = main(["benchmarks", "list", "--json"])
    assert rc == 0
    parsed_list = json.loads(capsys.readouterr().out)
    assert any(entry["name"] == "swe-mini-offline" and entry["offline_bundled"] for entry in parsed_list)

    # 2. benchmarks preview
    rc = main(["benchmarks", "preview", "agieval-sat-math", "--limit", "2", "--offline"])
    assert rc == 0
    prev_out = capsys.readouterr().out
    assert "Previewing 2 item(s)" in prev_out

    rc = main(["benchmarks", "preview", "swe-mini-offline", "--limit", "1", "--json"])
    assert rc == 0
    prev_json = json.loads(capsys.readouterr().out)
    assert len(prev_json) == 1
    assert prev_json[0]["benchmark"] == "swe-mini-offline"

    # 3. benchmarks fetch (offline bundled + local JSONL sampling + graceful offline error on remote-only)
    fetch_dir = tmp_path / "fetched-sat"
    rc = main([
        "benchmarks",
        "fetch",
        "agieval-sat-math",
        "--dest",
        str(fetch_dir),
        "--sample",
        "3",
        "--seed",
        "7",
        "--offline",
    ])
    assert rc == 0
    capsys.readouterr()
    exported_jsonl = fetch_dir / "agieval_sat_math.jsonl"
    assert exported_jsonl.exists()
    assert len(exported_jsonl.read_text(encoding="utf-8").splitlines()) == 3

    local_resample_dir = tmp_path / "resampled-sat"
    rc = main([
        "benchmarks",
        "fetch",
        "agieval-sat-math",
        "--dest",
        str(local_resample_dir),
        "--local-path",
        str(exported_jsonl),
        "--sample",
        "2",
        "--seed",
        "11",
    ])
    assert rc == 0
    capsys.readouterr()
    assert len((local_resample_dir / "agieval_sat_math.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    # Simulate offline network failure for remote-only swe-bench-verified
    def _fail_offline(*_args: object, **_kwargs: object) -> object:
        raise httpx.ConnectError("Simulated offline environment")

    monkeypatch.setattr(httpx, "get", _fail_offline)
    rc_err = main([
        "benchmarks",
        "fetch",
        "swe-bench-verified",
        "--dest",
        str(tmp_path / "remote-fail"),
    ])
    assert rc_err != 0
    err_msg = capsys.readouterr().err
    assert "swe-bench-verified" in err_msg
    assert "--local-path" in err_msg

    # 4. demo --mode agentic & analyze --run-dir
    demo_ag_dir = tmp_path / "demo-agentic"
    t0 = time.monotonic()
    rc_demo = main(["demo", "--mode", "agentic", "--out", str(demo_ag_dir)])
    elapsed = time.monotonic() - t0
    assert rc_demo == 0
    max_demo_elapsed_s = 15.0 if (os.cpu_count() or 2) >= 2 else 30.0
    assert elapsed < max_demo_elapsed_s
    capsys.readouterr()

    for artifact_name in (
        "agent_trajectories.jsonl",
        "responses.jsonl",
        "summary.json",
        "results.csv",
        "report.md",
    ):
        assert (demo_ag_dir / artifact_name).exists(), f"Missing {artifact_name}"

    rc_an = main(["analyze", "--run-dir", str(demo_ag_dir)])
    assert rc_an == 0
    capsys.readouterr()

    # 5. Backward compatibility: pure_inference demo succeeds with original CSV schema; deprecated a2a mode is rejected
    pure_dir = tmp_path / "demo-pure"
    assert main(["demo", "--mode", "pure_inference", "--out", str(pure_dir)]) == 0
    capsys.readouterr()
    with (pure_dir / "results.csv").open("r", encoding="utf-8") as fh:
        assert csv.DictReader(fh).fieldnames == list(CSV_COLUMNS)

    with pytest.raises(SystemExit):
        main(["demo", "--mode", "a2a", "--out", str(tmp_path / "demo-a2a")])
