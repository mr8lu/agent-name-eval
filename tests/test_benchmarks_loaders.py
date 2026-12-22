"""Tests for open-source benchmark loaders, new objective graders, and offline SWE/long-horizon runs."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from agent_name_eval.agentic import _build_restricted_env, _resolve_python_executable, run_agentic_trial
from agent_name_eval.benchmarks import (
    SUPPORTED_BENCHMARKS,
    BenchmarkItem,
    list_benchmarks,
    load_benchmark,
    sample_items,
)
from agent_name_eval.config import ModelSpec
from agent_name_eval.graders import (
    grade_exact_string,
    grade_multiple_choice,
    grade_numeric_math,
    grade_response,
)
from agent_name_eval.providers import MockToolCallingProvider
from agent_name_eval.tasks import Task


def test_list_benchmarks_covers_all_required_suites() -> None:
    suites = {b.name for b in list_benchmarks()}
    expected = {
        "agieval-sat-math",
        "agieval-sat-en",
        "agieval-lsat-ar",
        "gsm8k",
        "mmlu",
        "humaneval",
        "mbpp",
        "swe-bench-lite",
        "swe-bench-verified",
        "swe-mini-offline",
        "long-horizon-tasks",
    }
    assert expected.issubset(suites)
    assert set(SUPPORTED_BENCHMARKS.keys()) == suites


def test_new_objective_graders_edge_cases() -> None:
    # 1. multiple_choice
    assert grade_multiple_choice("(C)", "C").passed is True
    assert grade_multiple_choice("Let's check each option. Final Answer: **B**", "B").passed is True
    assert grade_multiple_choice(r"Therefore we obtain \boxed{D}.", "D").passed is True
    assert grade_multiple_choice("E.", "(E)").passed is True
    assert grade_multiple_choice("The correct option is A.", "C").passed is False
    assert grade_multiple_choice("", "A").passed is False

    # 2. numeric_math
    assert grade_numeric_math("Work shown...\x0a#### $1,234.50", "1234.5").passed is True
    assert grade_numeric_math(r"Result is \boxed{3/4}", "0.75").passed is True
    assert grade_numeric_math("Answer: 1.25e3", "1250").passed is True
    assert grade_numeric_math("Total = -42.000", "-42").passed is True
    assert grade_numeric_math("Answer: 99", "100").passed is False
    assert grade_numeric_math("No numeric value here", "10").passed is False

    # 3. exact_string
    assert grade_exact_string("Final Answer: db_pool:POOL_EXHAUSTED_TIMEOUT:5", "db_pool:pool_exhausted_timeout:5").passed is True
    assert grade_exact_string(r"\boxed{North Bridge}", "north   bridge").passed is True
    assert grade_exact_string("South Bridge", "North Bridge").passed is False

    # Dispatch through grade_response
    mc_task = Task(id="t_mc", domain="logic", type="objective", prompt="?", grader="multiple_choice", expected="D")
    assert grade_response(mc_task, "Answer: (D)").score == 1.0


def test_offline_loading_subsampling_and_mmlu_subject_filtering(tmp_path: Path) -> None:
    for bench_name in SUPPORTED_BENCHMARKS:
        items = load_benchmark(bench_name, offline=True)
        assert len(items) >= 2, f"Expected >=2 bundled items for {bench_name}"
        assert all(isinstance(it, BenchmarkItem) and isinstance(it, Task) for it in items)

    # Deterministic subsampling
    gsm_all = load_benchmark("gsm8k", offline=True)
    sub_a = load_benchmark("gsm8k", offline=True, limit=2, seed=99)
    sub_b = load_benchmark("gsm8k", offline=True, limit=2, seed=99)
    assert len(sub_a) == 2
    assert [it.id for it in sub_a] == [it.id for it in sub_b]
    assert sample_items(gsm_all, limit=None, seed=99) == gsm_all

    # GSM8K #### extraction
    assert gsm_all[0].expected == "255.15"
    assert gsm_all[0].grader == "numeric_math"

    # MMLU subject filtering
    mmlu_law = load_benchmark("mmlu", offline=True, subjects=["professional_law"])
    assert len(mmlu_law) == 1
    assert mmlu_law[0].expected == "B"

    # Custom local_path JSONL override
    custom_gsm = tmp_path / "custom_gsm.jsonl"
    custom_gsm.write_text(
        '{"id": "custom_1", "question": "What is 7 * 8?", "answer": "7*8=56\\u000a#### 56"}\x0a',
        encoding="utf-8",
    )
    loaded_custom = load_benchmark("gsm8k", local_path=custom_gsm)
    assert len(loaded_custom) == 1
    assert loaded_custom[0].id == "custom_1"
    assert loaded_custom[0].expected == "56"


@pytest.mark.asyncio
async def test_swe_mini_offline_end_to_end_agentic_bug_fixes(tmp_path: Path) -> None:
    swe_items = load_benchmark("swe-mini-offline", offline=True)
    assert len(swe_items) == 3

    always_solve_spec = ModelSpec(
        id="mock-swe-solver",
        provider="mock",
        model="mock-tool-v1",
        family="mock",
        mock_options={"tool_calling": True, "always_solve": True},
    )
    provider = MockToolCallingProvider(always_solve_spec, seed=42)
    py_exe = _resolve_python_executable()

    for item in swe_items:
        # 1. Verify the unmodified fixture genuinely fails pytest before agent patching!
        pre_ws = tmp_path / f"pre_{item.id}"
        pre_ws.mkdir(parents=True, exist_ok=True)
        assert item.workspace_setup is not None
        item.workspace_setup(pre_ws)
        pre_run = subprocess.run(
            [py_exe, "-B", "-m", "pytest", "-q"],
            cwd=str(pre_ws),
            env=_build_restricted_env(pre_ws),
            capture_output=True,
            text=True,
            timeout=20.0,
            check=False,
        )
        assert pre_run.returncode != 0, f"Unpatched fixture {item.id} must have a failing test!"

        # 2. Run multi-step agentic trial and verify it diagnoses, patches, and passes SWE test_patch!
        trial_ws = tmp_path / f"trial_{item.id}"
        traj = await run_agentic_trial(
            provider,
            item,
            workspace_dir=trial_ws,
            max_steps=15,
        )
        assert traj["status"] == "completed", f"SWE item {item.id} did not complete: {traj}"
        assert traj["metrics"]["objective_score"] == 1.0, (
            f"SWE item {item.id} failed grading: {traj.get('grade')}"
        )
        assert traj["metrics"]["tool_calls_count"] >= 4
        assert traj["metrics"]["tool_error_count"] >= 1  # Initial failing pytest reproduced!
        assert traj["metrics"]["tool_error_recovery_rate"] == 1.0
        assert traj["metrics"]["verification_calls"] >= 1
        assert traj["metrics"]["self_corrections"] >= 1


@pytest.mark.asyncio
async def test_long_horizon_and_coding_benchmarks_end_to_end(tmp_path: Path) -> None:
    always_solve_spec = ModelSpec(
        id="mock-lh-solver",
        provider="mock",
        model="mock-tool-v1",
        family="mock",
        mock_options={"tool_calling": True, "always_solve": True},
    )
    provider = MockToolCallingProvider(always_solve_spec, seed=7)

    # 1. Long-horizon multi-step stateful workspace tasks (5-15+ tool calls)
    lh_items = load_benchmark("long-horizon-tasks", offline=True)
    assert len(lh_items) == 3
    for item in lh_items:
        ws = tmp_path / f"lh_{item.id}"
        traj = await run_agentic_trial(provider, item, workspace_dir=ws, max_steps=20)
        assert traj["status"] == "completed"
        assert traj["metrics"]["objective_score"] == 1.0, f"{item.id} failed: {traj.get('grade')}"
        assert traj["metrics"]["tool_calls_count"] >= 5
        assert traj["metrics"]["tool_error_count"] >= 1
        assert traj["metrics"]["tool_error_recovery_rate"] == 1.0
        assert traj["metrics"]["verification_calls"] >= 1

    # 2. Coding benchmarks (HumanEval & MBPP)
    for coding_bench in ("humaneval", "mbpp"):
        c_items = load_benchmark(coding_bench, offline=True)
        assert len(c_items) >= 2
        traj = await run_agentic_trial(
            provider,
            c_items[0],
            workspace_dir=tmp_path / f"code_{coding_bench}",
            max_steps=12,
        )
        assert traj["status"] == "completed"
        assert traj["metrics"]["objective_score"] == 1.0

    # 3. Standardized exam items via tool-calling loop
    for exam_bench in ("agieval-sat-math", "agieval-sat-en", "agieval-lsat-ar", "gsm8k", "mmlu"):
        e_items = load_benchmark(exam_bench, offline=True, limit=1)
        traj = await run_agentic_trial(provider, e_items[0], max_steps=10)
        assert traj["status"] == "completed"
        assert traj["metrics"]["objective_score"] == 1.0
