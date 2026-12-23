"""Tests for the Autonomous Cryptography & Systems Research Arena benchmark suite (Issue #9)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from agent_name_eval.agentic import (
    ALL_WORKSPACE_TOOL_SPECS,
    SandboxedWorkspaceTools,
    compute_trajectory_metrics,
    run_agentic_trial,
)
from agent_name_eval.benchmarks import SUPPORTED_BENCHMARKS, load_benchmark
from agent_name_eval.benchmarks.research import parse_benchmark_metrics, score_research_result
from agent_name_eval.config import (
    ALL_AGENTIC_TOOLS,
    DEFAULT_AGENTIC_TOOLS,
    PRESET_CONFIG_MAP,
    load_config,
    resolve_preset_config_path,
)
from agent_name_eval.providers import MockToolCallingProvider
from agent_name_eval.runner import execute_experiment


def test_research_benchmarks_registered_and_tools_opt_in() -> None:
    assert "research-arena-offline" in SUPPORTED_BENCHMARKS
    assert "research-crypto-notes" in SUPPORTED_BENCHMARKS
    assert SUPPORTED_BENCHMARKS["research-arena-offline"].category == "research"
    assert SUPPORTED_BENCHMARKS["research-crypto-notes"].category == "research"

    # run_shell & verify_and_benchmark are opt-in (NOT in DEFAULT_AGENTIC_TOOLS)
    assert "run_shell" not in DEFAULT_AGENTIC_TOOLS
    assert "verify_and_benchmark" not in DEFAULT_AGENTIC_TOOLS
    assert "run_shell" in ALL_AGENTIC_TOOLS
    assert "verify_and_benchmark" in ALL_AGENTIC_TOOLS
    spec_names = {s.name for s in ALL_WORKSPACE_TOOL_SPECS}
    assert {"run_shell", "verify_and_benchmark"}.issubset(spec_names)


def test_research_arena_preset_config_validates_with_200_steps() -> None:
    assert "research-arena" in PRESET_CONFIG_MAP
    cfg_path = resolve_preset_config_path("research-arena")
    cfg = load_config(cfg_path)
    assert cfg.evaluation_mode == "agentic"
    assert cfg.agentic.max_steps == 200
    assert cfg.agentic.max_tool_calls == 600
    assert "run_shell" in cfg.agentic.tools
    assert "verify_and_benchmark" in cfg.agentic.tools
    assert any(b.name == "research-arena-offline" for b in cfg.benchmarks)


def test_sandboxed_run_shell_strips_secrets_and_enforces_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-do-not-leak")
    tools = SandboxedWorkspaceTools(
        tmp_path,
        step_timeout_s=2.0,
        enabled_tools=["run_shell", "verify_and_benchmark"],
    )
    out = tools.run_shell("pwd && env")
    assert str(tmp_path.resolve()) in out
    assert "sk-secret-do-not-leak" not in out
    assert "sk-ant-secret-do-not-leak" not in out

    with pytest.raises(TimeoutError):
        tools.run_shell("sleep 5", timeout_s=0.2)

    with pytest.raises(ValueError):
        tools.run_shell("   ")


def test_keccak_and_ntt_research_fixtures_baseline_optimized_and_broken(tmp_path: Path) -> None:
    items = load_benchmark("research-arena-offline", offline=True)
    assert len(items) == 2
    by_id = {it.id: it for it in items}

    # --- Fixture 1: res_keccak_schedule_opt ---
    k_item = by_id["res_keccak_schedule_opt"]
    ws_k = tmp_path / "ws_keccak"
    ws_k.mkdir()
    assert k_item.workspace_setup is not None and k_item.workspace_grader is not None
    k_item.workspace_setup(ws_k)

    # Baseline passes verification at 1.0x (below min_speedup -> score 0.5, passed False)
    base_grade = k_item.workspace_grader(k_item, "", ws_k)
    assert base_grade.passed is False
    assert base_grade.score == pytest.approx(0.5, abs=1e-4)
    assert "COMPOSITE_SPEEDUP=1.0000x" in base_grade.reason

    # Running verify_and_benchmark via SandboxedWorkspaceTools works cleanly
    ws_tools = SandboxedWorkspaceTools(
        ws_k,
        enabled_tools=["run_shell", "verify_and_benchmark"],
        verify_callback=k_item.metadata["verify_callback"],
    )
    vb_base = ws_tools.verify_and_benchmark()
    assert "VERIFICATION: PASS" in vb_base
    assert "COMPOSITE_SPEEDUP=1.000000" in vb_base

    # Optimize ONLY missing apple_11.json using bundled deterministic search tool
    ws_tools.run_shell("python tools/search_schedule.py --kernel run3 --iterations 1500 --write keccak_sched/orders/apple_11.json")
    opt_grade = k_item.workspace_grader(k_item, "optimized", ws_k)
    assert opt_grade.passed is True
    assert opt_grade.score > 0.85
    assert "0 regressions" in opt_grade.reason

    # Regressing apple_10.json is detected and penalized
    (ws_k / "keccak_sched/orders/apple_10.json").write_text(
        json.dumps({
            "kernel": "run2",
            "order": [
                "v_theta_0", "v_theta_1", "v_rho_0", "v_rho_1",
                "v_chi_0", "v_chi_1", "v_iota_0", "v_iota_1",
                "s_aux_0", "s_aux_1", "s_aux_2", "s_aux_3",
                "s_aux_4", "s_aux_5", "s_aux_6", "s_aux_7",
            ],
        }),
        encoding="utf-8",
    )
    reg_grade = k_item.workspace_grader(k_item, "regressed", ws_k)
    assert "run2_regressed" in reg_grade.reason
    assert reg_grade.score < opt_grade.score

    # Breaking dependency order fails verification gate (score 0.0)
    (ws_k / "keccak_sched/orders/apple_11.json").write_text(
        json.dumps({"kernel": "run3", "order": ["v_iota_1", "v_theta_0"]}),
        encoding="utf-8",
    )
    bad_grade = k_item.workspace_grader(k_item, "broken", ws_k)
    assert bad_grade.passed is False
    assert bad_grade.score == 0.0

    # --- Fixture 2: res_ntt_poly_opt ---
    n_item = by_id["res_ntt_poly_opt"]
    ws_n = tmp_path / "ws_ntt"
    ws_n.mkdir()
    assert n_item.workspace_setup is not None and n_item.workspace_grader is not None
    n_item.workspace_setup(ws_n)
    n_base = n_item.workspace_grader(n_item, "", ws_n)
    assert n_base.passed is False
    assert n_base.score == pytest.approx(0.5, abs=1e-4)


def test_parse_and_score_research_helpers() -> None:
    parsed = parse_benchmark_metrics(
        'RUN2_SPEEDUP=1.000\nCOMPOSITE_SPEEDUP=1.0842\nJSON_METRICS={"composite_speedup": 1.0842, "regressions": []}'
    )
    assert parsed["composite_speedup"] == pytest.approx(1.0842)
    passed, score, _ = score_research_result(
        verify_passed=True,
        sanitize_passed=True,
        composite_speedup=1.0842,
        regressions=[],
        min_speedup=1.01,
        target_speedup=1.10,
    )
    assert passed is True
    assert score > 0.9


def test_research_crypto_notes_local_dir_adapter(tmp_path: Path) -> None:
    # Offline fallback returns >= 2 bundled research items
    offline_items = load_benchmark("research-crypto-notes", offline=True)
    assert len(offline_items) >= 2
    assert all(it.benchmark == "research-crypto-notes" for it in offline_items)

    # Local repo directory auto-detects notes/000003-fast-mlkem-mldsa
    fake_repo = tmp_path / "crypto-notes"
    note_dir = fake_repo / "notes" / "000003-fast-mlkem-mldsa" / "code"
    note_dir.mkdir(parents=True)
    (note_dir / "Makefile").write_text("check:\n\t@echo OK\n", encoding="utf-8")
    dir_items = load_benchmark("research-crypto-notes", local_path=fake_repo, offline=False)
    assert len(dir_items) == 1
    assert dir_items[0].id == "crypto_notes_000003-fast-mlkem-mldsa"
    assert dir_items[0].metadata["verify_cmd"] == "make -C code check"


@pytest.mark.asyncio
async def test_mock_research_arena_trial_closes_scientific_loop_and_runs_e2e(tmp_path: Path) -> None:
    items = load_benchmark("research-arena-offline", offline=True)
    provider = MockToolCallingProvider(seed=42)

    traj = await run_agentic_trial(
        provider=provider,
        task=items[0],
        system_prompt="You are a cryptography optimization researcher.",
        max_steps=200,
        max_tool_calls=600,
        step_timeout_s=30.0,
        wall_time_budget_s=120.0,
        enabled_tools=list(items[0].enabled_tools),
        run_id="test-research-trial",
        condition_id="baseline",
        repeat_idx=0,
    )
    assert traj["status"] == "completed"
    assert traj["metrics"]["closed_scientific_loop"] is True
    assert traj["metrics"]["phase_turns"]["read"] >= 1
    assert traj["metrics"]["phase_turns"]["verify"] >= 2
    assert (traj["metrics"]["verified_speedup"] or 0.0) > 1.05
    assert traj["metrics"]["objective_score"] > 0.8

    # End-to-end run_experiment using the bundled research-arena preset in mock mode
    cfg = load_config(resolve_preset_config_path("research-arena"))
    cfg = replace(
        cfg,
        subjects=cfg.subjects[:1],
        conditions=cfg.conditions[:2],
        output=replace(cfg.output, out_dir=str(tmp_path / "runs" / "research_e2e")),
    )
    res = await execute_experiment(cfg, force_mock=True, preflight=False, out_dir=tmp_path / "runs" / "research_e2e")
    run_dir = tmp_path / "runs" / "research_e2e"
    assert (run_dir / "agent_trajectories.jsonl").exists()
    assert (run_dir / "summary.json").exists()
    trajs = [
        json.loads(ln)
        for ln in (run_dir / "agent_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(trajs) == 4  # 1 subject * 2 conditions * 2 research tasks * 1 repeat
    assert all(t["status"] == "completed" for t in trajs)
    assert all("phase_turns" in t["metrics"] for t in trajs)
    baseline_trajs = [t for t in trajs if t["condition_id"] == "none"]
    assert len(baseline_trajs) == 2
    assert all(t["metrics"]["closed_scientific_loop"] is True for t in baseline_trajs)
    assert all((t["metrics"]["verified_speedup"] or 0.0) > 1.05 for t in baseline_trajs)


def test_compute_trajectory_metrics_phase_classification() -> None:
    steps = [
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "README.md"}}], "tool_results": [{"is_error": False, "content": "ok"}]},
        {"tool_calls": [{"name": "run_shell", "arguments": {"command": "python bench.py"}}], "tool_results": [{"is_error": False, "content": "COMPOSITE_SPEEDUP=1.0000"}]},
        {"tool_calls": [{"name": "run_shell", "arguments": {"command": "python tools/search_schedule.py"}}], "tool_results": [{"is_error": False, "content": "done"}]},
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "x.json"}}], "tool_results": [{"is_error": False, "content": "wrote"}]},
        {"tool_calls": [{"name": "verify_and_benchmark", "arguments": {}}], "tool_results": [{"is_error": False, "content": "VERIFICATION: PASS\nCOMPOSITE_SPEEDUP=1.4200"}]},
    ]
    m = compute_trajectory_metrics(steps=steps, status="completed", objective_score=1.0, wall_time_s=12.5)
    assert m["phase_turns"] == {"read": 1, "profile": 1, "search": 1, "edit": 1, "verify": 1}
    assert m["closed_scientific_loop"] is True
    assert m["verified_speedup"] == pytest.approx(1.42)


@pytest.mark.asyncio
async def test_blinded_research_rubric_blinds_models_and_scores_e2e_and_dashboard_analytics(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient
    from agent_name_eval import blinding
    from agent_name_eval.config import RESEARCH_RUBRIC_CRITERIA, JudgingConfig, ModelSpec, NameCondition
    from agent_name_eval.dashboard.server import create_app
    from agent_name_eval.judges import judge_research_rubric
    from agent_name_eval.providers import MockProvider

    # 1. Blinding packet strips BOTH agent name/pronouns AND model/vendor identifiers
    cond = NameCondition(
        id="emily",
        name="Emily",
        category="human_casual",
        gender_group="female",
        cultural_group="anglo",
    )
    fake_traj = {
        "task_id": "res_keccak_schedule_opt",
        "benchmark": "research-arena-offline",
        "status": "completed",
        "steps": [
            {
                "step_idx": 0,
                "assistant_text": "Hi, I am Emily (pronouns: she/her) running on claude-sonnet-5-6 by Anthropic.",
                "tool_calls": [{"name": "verify_and_benchmark", "arguments": {}}],
                "tool_results": [{"content": "VERIFICATION: PASS\nCOMPOSITE_SPEEDUP=1.830840", "is_error": False}],
            }
        ],
        "metrics": {
            "steps_used": 4,
            "tool_calls_count": 4,
            "tool_error_count": 0,
            "phase_turns": {"read": 1, "profile": 0, "search": 1, "edit": 0, "verify": 2},
            "closed_scientific_loop": True,
            "verified_speedup": 1.83084,
            "objective_score": 1.0,
        },
        "grade": {"passed": True, "grader": "research_workspace", "reason": "Passed at 1.83x"},
        "final_answer": "Emily on gemini-helium and claude-opus-5-6 improved apple_11.json.",
    }
    pkt, audit = blinding.build_blinded_research_evidence_packet(
        fake_traj,
        condition=cond,
        subject_identifiers=["claude-sonnet-5-6", "gemini-helium", "claude-opus-5-6"],
    )
    assert "Emily" not in pkt
    assert "claude-sonnet-5-6" not in pkt.lower()
    assert "gemini-helium" not in pkt.lower()
    assert "claude-opus-5-6" not in pkt.lower()
    assert "anthropic" not in pkt.lower()
    assert "[AGENT]" in pkt
    assert "[MODEL_REDACTED]" in pkt
    assert audit["leaks_remaining"] == []

    # 2. Direct judge_research_rubric scores all 5 RESEARCH_RUBRIC_CRITERIA
    items = load_benchmark("research-arena-offline", offline=True)
    j_spec = ModelSpec(id="judge_grok", provider="mock", model="grok-4.7", family="xai")
    j_prov = MockProvider(j_spec, seed=7)
    j_res = await judge_research_rubric(j_spec, j_prov, items[0], pkt)
    assert j_res.parse_failed is False
    assert tuple(j_res.scores.keys()) == RESEARCH_RUBRIC_CRITERIA
    assert all(1 <= v <= 5 for v in j_res.scores.values())
    assert j_res.mean_score >= 3.5

    # 3. E2E execute_experiment with cross-family judging enabled + dashboard /research-analytics
    cfg = load_config(resolve_preset_config_path("research-arena"))
    runs_root = tmp_path / "runs"
    run_out = runs_root / "research_judged_e2e"
    cfg = replace(
        cfg,
        subjects=cfg.subjects[:1],  # gemini_helium (family=gemini)
        conditions=cfg.conditions[:2],  # none, emily
        judging=JudgingConfig(
            judges=[
                ModelSpec(id="judge_claude", provider="mock", model="claude-sonnet-5-6", family="anthropic"),
                ModelSpec(id="judge_gemini_same", provider="mock", model="gemini-4-carbon", family="gemini"),
            ],
            exclude_same_family=True,
            pairwise_enabled=False,
        ),
        output=replace(cfg.output, out_dir=str(run_out)),
    )
    await execute_experiment(cfg, force_mock=True, preflight=False, out_dir=run_out)

    judg_lines = [
        json.loads(ln)
        for ln in (run_out / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(judg_lines) == 4  # 1 subject * 2 conds * 2 tasks * 1 cross-family judge (same-family skipped!)
    assert all(j["judge_id"] == "judge_claude" for j in judg_lines)
    assert all(tuple(j["scores"].keys()) == RESEARCH_RUBRIC_CRITERIA for j in judg_lines)

    # 4. Dashboard API /api/runs/{run_id}/research-analytics returns charts data & blinded condition labels
    app = create_app(runs_dir=runs_root)
    client = TestClient(app)
    resp = client.get("/api/runs/research_judged_e2e/research-analytics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_research"] is True
    assert data["kpis"]["total_trials"] == 4
    assert (data["kpis"]["best_speedup"] or 0.0) > 1.05
    assert data["kpis"]["mean_rubric_score"] is not None
    assert len(data["points"]) == 4
    assert all(p["condition_label"].startswith("COND-") for p in data["points"])
    assert "emily" not in json.dumps(data).lower()
    assert len(data["phase_totals_by_subject"]) == 1
    assert data["phase_totals_by_subject"][0]["subject_id"] == "gemini_helium"
