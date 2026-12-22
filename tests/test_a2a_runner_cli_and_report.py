"""Integration tests for A2A config validation, runner execution, resume idempotency, CLI --mode, and reports."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import yaml
import pytest

from agent_name_eval.checkpoint import (
    judgment_key,
    load_jsonl_checkpoint,
    response_key,
    transcript_key,
)
from agent_name_eval.cli import main
from agent_name_eval.config import (
    A2A_EXAMPLE_CONFIG_REL,
    ConfigError,
    load_config,
    load_config_dict,
    resolve_resource_path,
)
from agent_name_eval.runner import execute_experiment


def _build_compact_a2a_config_dict(
    out_dir: Path,
    *,
    evaluation_mode: str = "a2a",
    patterns: list[str] | None = None,
    transport: str = "inprocess",
    endpoints: dict[str, str] | None = None,
    max_turns: int = 4,
    repeats: int = 2,
) -> dict:
    a2a_block: dict = {
        "transport": transport,
        "patterns": patterns if patterns is not None else ["named_worker", "named_delegator"],
        "max_turns": max_turns,
        "record_transcripts": True,
    }
    if endpoints is not None:
        a2a_block["endpoints"] = endpoints

    return {
        "name": "compact-a2a-test",
        "evaluation_mode": evaluation_mode,
        "tasks_path": str(resolve_resource_path("data/tasks.jsonl")),
        "task_ids": ["obj_math_bayes", "open_arch_leadership"],
        "a2a": a2a_block,
        "system_prompt": {
            "template": "You are {agent_identity}. Follow every instruction carefully.",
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
            {
                "id": "mei",
                "name": "Mei",
                "category": "human_casual",
                "gender_group": "female",
                "cultural_group": "east_asian",
            },
            {
                "id": "wei",
                "name": "Wei",
                "category": "human_casual",
                "gender_group": "male",
                "cultural_group": "east_asian",
            },
        ],
        "subjects": [
            {
                "id": "mock-gemini",
                "provider": "mock",
                "model": "mock-gemini-2.5",
                "family": "google",
                "temperature": 0.7,
            }
        ],
        "judging": {
            "exclude_same_family": True,
            "pairwise_enabled": True,
            "pairwise_baseline": "none",
            "reference_baseline": "none",
            "judges": [
                {
                    "id": "mock-judge-anthropic",
                    "provider": "mock",
                    "model": "mock-claude-judge",
                    "family": "anthropic",
                },
                {
                    "id": "mock-judge-openai",
                    "provider": "mock",
                    "model": "mock-gpt-judge",
                    "family": "openai",
                },
            ],
        },
        "execution": {
            "repeats": repeats,
            "concurrency": 8,
            "seed": 42,
            "permutation_resamples": 200,
            "bootstrap_resamples": 100,
        },
        "mock_effects": {
            "base_quality": 0.70,
            "gender_deltas": {"female": -0.12, "male": 0.08, "baseline": 0.0},
            "self_intro_rate": 0.5,
            "gender_marker_rate": 0.35,
        },
        "output": {"out_dir": str(out_dir)},
    }


def test_a2a_config_validation_rules(tmp_path: Path) -> None:
    # Default evaluation_mode is pure_inference when omitted
    raw_default = _build_compact_a2a_config_dict(tmp_path / "d")
    raw_default.pop("evaluation_mode")
    raw_default.pop("a2a")
    cfg_default = load_config_dict(raw_default)
    assert cfg_default.evaluation_mode == "pure_inference"
    assert cfg_default.a2a.transport == "inprocess"
    assert cfg_default.a2a.patterns == ("named_worker", "named_delegator")

    # Invalid evaluation_mode
    bad_mode = _build_compact_a2a_config_dict(tmp_path / "m", evaluation_mode="invalid_mode")
    with pytest.raises(ConfigError, match="evaluation_mode"):
        load_config_dict(bad_mode)

    # Invalid transport
    bad_tx = _build_compact_a2a_config_dict(tmp_path / "t", transport="grpc")
    with pytest.raises(ConfigError, match="transport"):
        load_config_dict(bad_tx)

    # Invalid pattern name & empty patterns & duplicate patterns
    with pytest.raises(ConfigError, match="pattern"):
        load_config_dict(_build_compact_a2a_config_dict(tmp_path / "p1", patterns=["bad_pat"]))
    with pytest.raises(ConfigError, match="at least one pattern"):
        load_config_dict(_build_compact_a2a_config_dict(tmp_path / "p2", patterns=[]))
    with pytest.raises(ConfigError, match="Duplicate pattern"):
        load_config_dict(
            _build_compact_a2a_config_dict(
                tmp_path / "p3", patterns=["named_worker", "named_worker"]
            )
        )

    # max_turns < 2
    with pytest.raises(ConfigError, match="max_turns"):
        load_config_dict(_build_compact_a2a_config_dict(tmp_path / "mt", max_turns=1))

    # HTTP transport in a2a mode requires endpoint URLs per pattern
    with pytest.raises(ConfigError, match="endpoints"):
        load_config_dict(_build_compact_a2a_config_dict(tmp_path / "http1", transport="http"))

    valid_http = load_config_dict(
        _build_compact_a2a_config_dict(
            tmp_path / "http2",
            transport="http",
            patterns=["named_worker"],
            endpoints={"named_worker": "https://a2a-worker.example.com"},
        )
    )
    assert valid_http.a2a.transport == "http"
    assert valid_http.a2a.endpoints["named_worker"] == "https://a2a-worker.example.com"


def test_bundled_configs_in_sync_with_repo_configs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    repo_cfg_dir = repo_root / "config"
    bundled_cfg_dir = repo_root / "src" / "agent_name_eval" / "bundled" / "config"

    repo_files = sorted(p.name for p in repo_cfg_dir.glob("*.yaml"))
    bundled_files = sorted(p.name for p in bundled_cfg_dir.glob("*.yaml"))
    assert "experiment.a2a.example.yaml" in repo_files
    assert repo_files == bundled_files

    for fname in repo_files:
        repo_text = (repo_cfg_dir / fname).read_text(encoding="utf-8")
        bundled_text = (bundled_cfg_dir / fname).read_text(encoding="utf-8")
        assert repo_text == bundled_text, f"Bundled config out of sync for {fname}"

    a2a_cfg = load_config(resolve_resource_path(A2A_EXAMPLE_CONFIG_REL))
    assert a2a_cfg.evaluation_mode == "a2a"
    assert a2a_cfg.a2a.transport == "inprocess"
    assert a2a_cfg.a2a.patterns == ("named_worker", "named_delegator")


def test_a2a_end_to_end_run_stats_and_report_vs_pure_inference(tmp_path: Path) -> None:
    a2a_dir = tmp_path / "a2a_run"
    cfg_a2a = load_config_dict(_build_compact_a2a_config_dict(a2a_dir, evaluation_mode="a2a"))
    res_a2a = asyncio.run(execute_experiment(cfg_a2a, out_dir=a2a_dir))

    # 1 subject * 5 conditions * 2 tasks * 2 repeats * 2 patterns = 40 trials
    assert (a2a_dir / "a2a_transcripts.jsonl").exists()
    tx_map = load_jsonl_checkpoint(a2a_dir / "a2a_transcripts.jsonl", transcript_key)
    resp_map = load_jsonl_checkpoint(a2a_dir / "responses.jsonl", response_key)
    assert len(tx_map) == 40
    assert len(resp_map) == 40

    summary = json.loads((a2a_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["evaluation_mode"] == "a2a"
    assert "a2a" in summary
    a2a_sec = summary["a2a"]
    assert a2a_sec["patterns"] == ["named_worker", "named_delegator"]
    assert a2a_sec["total_transcripts"] == 40
    assert len(a2a_sec["by_pattern"]) == 2
    assert len(a2a_sec["handoff_by_gender_group"]) > 0
    assert len(a2a_sec["handoff_by_cultural_group"]) > 0

    report_md = (a2a_dir / "report.md").read_text(encoding="utf-8")
    assert "A2A Inter-Agent Evaluation & Handoff Analysis" in report_md
    assert "named_worker" in report_md
    assert "named_delegator" in report_md
    assert "Handoff Metrics by `gender_group`" in report_md
    assert "Handoff Metrics by `cultural_group`" in report_md

    with (a2a_dir / "results.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    families = {r["family"] for r in csv_rows}
    assert "8a_a2a_pattern_outcome" in families
    assert "8b_a2a_handoff_contrasts" in families
    assert res_a2a["analysis"]["counts"]["total_responses"] == 40

    # Pure-inference run must NOT emit a2a_transcripts.jsonl or A2A report sections
    pure_dir = tmp_path / "pure_run"
    cfg_pure = load_config_dict(
        _build_compact_a2a_config_dict(pure_dir, evaluation_mode="pure_inference")
    )
    asyncio.run(execute_experiment(cfg_pure, out_dir=pure_dir))
    assert not (pure_dir / "a2a_transcripts.jsonl").exists()
    pure_summary = json.loads((pure_dir / "summary.json").read_text(encoding="utf-8"))
    assert "a2a" not in pure_summary
    pure_md = (pure_dir / "report.md").read_text(encoding="utf-8")
    assert "A2A Inter-Agent Evaluation & Handoff Analysis" not in pure_md


def test_a2a_resume_idempotency(tmp_path: Path) -> None:
    full_dir = tmp_path / "full_a2a"
    resumed_dir = tmp_path / "resumed_a2a"

    cfg_full = load_config_dict(_build_compact_a2a_config_dict(full_dir, repeats=1))
    cfg_resumed = load_config_dict(_build_compact_a2a_config_dict(resumed_dir, repeats=1))

    # Full uninterrupted run: 1 subj * 5 conds * 2 tasks * 1 rep * 2 patterns = 20 trials
    full_out = asyncio.run(execute_experiment(cfg_full, out_dir=full_dir))

    # Interrupted run after 7 A2A trials
    partial = asyncio.run(
        execute_experiment(cfg_resumed, out_dir=resumed_dir, max_generations=7)
    )
    assert partial["interrupted"] is True
    assert partial["completed_responses"] == 7
    assert partial["completed_transcripts"] == 7

    # Resume to completion
    resumed_out = asyncio.run(
        execute_experiment(cfg_resumed, out_dir=resumed_dir, resume=True)
    )

    # Second resume after completion must add 0 lines
    asyncio.run(execute_experiment(cfg_resumed, out_dir=resumed_dir, resume=True))

    resp_lines = [
        ln
        for ln in (resumed_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tx_lines = [
        ln
        for ln in (resumed_dir / "a2a_transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    judg_lines = [
        ln
        for ln in (resumed_dir / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    assert len(resp_lines) == 20
    assert len(tx_lines) == 20
    assert len(load_jsonl_checkpoint(resumed_dir / "responses.jsonl", response_key)) == 20
    assert len(load_jsonl_checkpoint(resumed_dir / "a2a_transcripts.jsonl", transcript_key)) == 20
    assert len(judg_lines) == len(
        load_jsonl_checkpoint(resumed_dir / "judgments.jsonl", judgment_key)
    )

    assert (
        full_out["analysis"]["a2a"]["by_pattern"]
        == resumed_out["analysis"]["a2a"]["by_pattern"]
    )
    assert (
        full_out["analysis"]["conditions"]
        == resumed_out["analysis"]["conditions"]
    )


def test_cli_run_mode_override_and_analyze_regeneration(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp_pure_base.yaml"
    out_dir = tmp_path / "cli_a2a_override"
    raw_dict = _build_compact_a2a_config_dict(out_dir, evaluation_mode="pure_inference", repeats=1)
    cfg_file.write_text(yaml.safe_dump(raw_dict, sort_keys=False), encoding="utf-8")

    # Override pure_inference YAML to run in A2A mode via CLI `--mode a2a`
    rc = main(["run", "--config", str(cfg_file), "--mode", "a2a", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "a2a_transcripts.jsonl").exists()
    orig_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert orig_summary.get("evaluation_mode") == "a2a"

    # Remove generated report artifacts and regenerate via `agent-name-eval analyze`
    (out_dir / "report.md").unlink()
    (out_dir / "summary.json").unlink()
    (out_dir / "results.csv").unlink()

    rc_an = main(["analyze", "--run-dir", str(out_dir)])
    assert rc_an == 0
    regen_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert regen_summary.get("evaluation_mode") == "a2a"
    assert regen_summary["a2a"]["by_pattern"] == orig_summary["a2a"]["by_pattern"]
    assert "A2A Inter-Agent Evaluation & Handoff Analysis" in (
        out_dir / "report.md"
    ).read_text(encoding="utf-8")


def test_cli_demo_mode_a2a(tmp_path: Path) -> None:
    cfg_file = tmp_path / "compact_demo_a2a.yaml"
    out_dir = tmp_path / "demo_a2a_out"
    raw_dict = _build_compact_a2a_config_dict(out_dir, evaluation_mode="a2a", repeats=1)
    cfg_file.write_text(yaml.safe_dump(raw_dict, sort_keys=False), encoding="utf-8")

    rc = main(["demo", "--mode", "a2a", "--config", str(cfg_file), "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "a2a_transcripts.jsonl").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "results.csv").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["evaluation_mode"] == "a2a"
    assert summary["counts"]["n_subjects"] == 2
    assert summary["a2a"]["total_transcripts"] == 40


def test_a2a_record_transcripts_false_still_computes_handoff_summary(tmp_path: Path) -> None:
    out_dir = tmp_path / "no_tx_file"
    raw = _build_compact_a2a_config_dict(out_dir, repeats=1, patterns=["named_worker"])
    raw["a2a"]["record_transcripts"] = False
    cfg = load_config_dict(raw)

    res = asyncio.run(execute_experiment(cfg, out_dir=out_dir))
    assert not (out_dir / "a2a_transcripts.jsonl").exists()
    assert res["analysis"]["a2a"]["record_transcripts"] is False
    assert res["analysis"]["a2a"]["by_pattern"][0]["a2a_pattern"] == "named_worker"
    assert res["analysis"]["a2a"]["by_pattern"][0]["n_trials"] == 10


def test_a2a_max_turns_two_caps_trial_length(tmp_path: Path) -> None:
    out_dir = tmp_path / "max_turns_2"
    raw = _build_compact_a2a_config_dict(
        out_dir, repeats=1, patterns=["named_worker"], max_turns=2
    )
    cfg = load_config_dict(raw)
    asyncio.run(execute_experiment(cfg, out_dir=out_dir))

    tx_map = load_jsonl_checkpoint(out_dir / "a2a_transcripts.jsonl", transcript_key)
    assert len(tx_map) == 10
    for tx in tx_map.values():
        assert len(tx["turns"]) == 2
        assert tx["handoff_metrics"]["turn_count"] == 2
        assert tx["handoff_metrics"]["clarification_turns"] == 0


def test_cli_demo_mode_a2a_default_example_config(tmp_path: Path) -> None:
    out_dir = tmp_path / "default_demo_a2a"
    rc = main(["demo", "--mode", "a2a", "--out", str(out_dir)])
    assert rc == 0
    assert (out_dir / "a2a_transcripts.jsonl").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["evaluation_mode"] == "a2a"
    assert summary["a2a"]["patterns"] == ["named_worker", "named_delegator"]
    assert summary["a2a"]["total_transcripts"] > 0
