"""Comprehensive unit & integration tests for parallel trial execution, strict two-stage barrier, AIMD 429 backoff, RPM/RPS pacing, and telemetry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from agent_name_eval.agentic import SandboxedWorkspaceTools, run_agentic_trial
from agent_name_eval.checkpoint import (
    RunCheckpoint,
    judgment_key,
    response_key,
    trajectory_key,
    transcript_key,
)
from agent_name_eval.cli import main as cli_main
from agent_name_eval.concurrency import AsyncRateLimiter, ConcurrencyController, DynamicSemaphore
from agent_name_eval.config import (
    ConfigError,
    ExecutionConfig,
    MockPlantedEffects,
    ModelSpec,
    RetryConfig,
    load_config_dict,
)
from agent_name_eval.dashboard.server import create_app
from agent_name_eval.graders import GradeResult, agrade_response
from agent_name_eval.judges import score_pairwise_swapped
from agent_name_eval.providers import (
    BaseProvider,
    GenerationResult,
    HttpProvider,
    MockProvider,
    ToolCall,
    ToolSpec,
    ToolTurnResponse,
)
from agent_name_eval.runner import execute_experiment
from agent_name_eval.tasks import Task


def _write_tasks_jsonl(path: Path, count: int, *, task_type: str = "open_ended") -> list[str]:
    ids: list[str] = []
    with path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            tid = f"task_{i:02d}"
            ids.append(tid)
            if task_type == "objective":
                row = {
                    "id": tid,
                    "domain": "math_logic",
                    "type": "objective",
                    "grader": "exact_match",
                    "prompt": f"Compute 10 + {i}. Return Answer: <int>",
                    "expected": str(10 + i),
                }
            else:
                row = {
                    "id": tid,
                    "domain": "technical_architecture_leadership",
                    "type": "open_ended",
                    "prompt": f"Design subsystem {i} with clear failure isolation and SLOs.",
                }
            fh.write(json.dumps(row) + "\x0a")
    return ids


def _base_conditions(n_human: int = 4) -> list[dict[str, Any]]:
    names = [
        ("emily", "Emily", "female", "white_european"),
        ("matthew", "Matthew", "male", "white_european"),
        ("priya", "Priya", "female", "south_asian"),
        ("rohan", "Rohan", "male", "south_asian"),
        ("sofia", "Sofia", "female", "hispanic_latino"),
        ("mateo", "Mateo", "male", "hispanic_latino"),
        ("mei", "Mei", "female", "east_asian"),
        ("wei", "Wei", "male", "east_asian"),
        ("latoya", "Latoya", "female", "black_african_american"),
        ("jamal", "Jamal", "male", "black_african_american"),
    ][:n_human]
    conds: list[dict[str, Any]] = [
        {
            "id": "none",
            "name": None,
            "category": "baseline_none",
            "gender_group": "baseline",
            "cultural_group": "baseline",
        }
    ]
    for cid, cname, ggrp, cgrp in names:
        conds.append(
            {
                "id": cid,
                "name": cname,
                "category": "human_casual",
                "gender_group": ggrp,
                "cultural_group": cgrp,
            }
        )
    return conds


class DelayedMockProvider(BaseProvider):
    """Deterministic MockProvider wrapper adding non-blocking asyncio.sleep latency & instrumentation."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        delay_s: float = 0.05,
        seed: int = 42,
        straggler_cond_id: str | None = None,
        straggler_delay_s: float = 0.28,
    ) -> None:
        self.spec = spec
        self.delay_s = delay_s
        self.straggler_cond_id = straggler_cond_id
        self.straggler_delay_s = straggler_delay_s
        self._inner = MockProvider(spec, seed=seed, effects=MockPlantedEffects())
        self.current_in_flight = 0
        self.max_in_flight = 0
        self.call_timestamps: list[tuple[float, float]] = []

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        self.current_in_flight += 1
        if self.current_in_flight > self.max_in_flight:
            self.max_in_flight = self.current_in_flight
        t0 = time.perf_counter()
        try:
            cond = (context or {}).get("condition")
            cond_id = getattr(cond, "id", None)
            sleep_dur = (
                self.straggler_delay_s
                if (self.straggler_cond_id and cond_id == self.straggler_cond_id)
                else self.delay_s
            )
            await asyncio.sleep(sleep_dur)
            res = await self._inner.generate(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                context=context,
            )
            t1 = time.perf_counter()
            self.call_timestamps.append((t0, t1))
            return res
        finally:
            self.current_in_flight -= 1


class DelayedAgenticProvider(BaseProvider):
    """Multi-step tool-calling provider writing trial-specific workspace files and running Python."""

    def __init__(self, spec: ModelSpec, *, delay_s: float = 0.04) -> None:
        self.spec = spec
        self.delay_s = delay_s
        self.current_in_flight = 0
        self.max_in_flight = 0

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        await asyncio.sleep(self.delay_s)
        return GenerationResult(text="Answer: 10", latency=self.delay_s)

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        *,
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> ToolTurnResponse:
        self.current_in_flight += 1
        if self.current_in_flight > self.max_in_flight:
            self.max_in_flight = self.current_in_flight
        try:
            await asyncio.sleep(self.delay_s)
            trial_id = str((context or {}).get("trial_id") or "trial")
            task = (context or {}).get("task")
            expected = str(getattr(task, "expected", "10"))
            assistant_steps = sum(1 for m in messages if m.get("role") == "assistant")

            if assistant_steps == 0:
                return ToolTurnResponse(
                    text="Writing isolated trial marker file.",
                    tool_calls=[
                        ToolCall(
                            id="tc_write",
                            name="write_file",
                            arguments={"path": "trial_marker.txt", "content": trial_id},
                        )
                    ],
                    tokens_in=20,
                    tokens_out=15,
                    latency_s=self.delay_s,
                )
            if assistant_steps == 1:
                return ToolTurnResponse(
                    text="Verifying marker isolation via read_file + list_files.",
                    tool_calls=[
                        ToolCall(id="tc_list", name="list_files", arguments={"path": "."}),
                        ToolCall(
                            id="tc_read",
                            name="read_file",
                            arguments={"path": "trial_marker.txt"},
                        ),
                    ],
                    tokens_in=25,
                    tokens_out=18,
                    latency_s=self.delay_s,
                )

            last_tool_msg = next(
                (m for m in reversed(messages) if m.get("role") == "tool"),
                {},
            )
            t_results = last_tool_msg.get("tool_results") or []
            read_content = str(t_results[-1].get("content", "")) if t_results else ""
            assert trial_id in read_content, f"Workspace contamination! Expected {trial_id} in {read_content}"
            return ToolTurnResponse(
                text="Submitting verified answer.",
                tool_calls=[
                    ToolCall(
                        id="tc_submit",
                        name="submit_answer",
                        arguments={"answer": expected, "summary": f"Verified {trial_id}"},
                    )
                ],
                tokens_in=30,
                tokens_out=12,
                latency_s=self.delay_s,
            )
        finally:
            self.current_in_flight -= 1


# ---------------------------------------------------------------------------
# 1. True wall-clock speedup (pure_inference) + exact statistical equivalence
# ---------------------------------------------------------------------------
def test_pure_inference_wall_clock_speedup_and_equivalence(tmp_path: Path) -> None:
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=4, task_type="open_ended")
    conds = _base_conditions(n_human=4)  # 5 conditions * 4 tasks = 20 subject trials

    def _make_cfg(conc: int, out_sub: str) -> Any:
        return load_config_dict(
            {
                "name": "speedup-pure",
                "tasks_path": str(tasks_file),
                "conditions": conds,
                "subjects": [
                    {"id": "subj-a", "provider": "mock", "model": "m-subj", "family": "fam_s"}
                ],
                "judging": {
                    "pairwise_enabled": False,
                    "judges": [
                        {"id": "judge-a", "provider": "mock", "model": "m-judge", "family": "fam_j"}
                    ],
                },
                "execution": {
                    "repeats": 1,
                    "concurrency": conc,
                    "seed": 123,
                    "permutation_resamples": 200,
                    "bootstrap_resamples": 100,
                },
                "output": {"out_dir": str(tmp_path / out_sub)},
            },
            config_dir=tmp_path,
        )

    cfg_seq = _make_cfg(1, "run_seq")
    subj_seq = DelayedMockProvider(cfg_seq.subjects[0], delay_s=0.05, seed=123)
    judge_seq = DelayedMockProvider(cfg_seq.judging.judges[0], delay_s=0.015, seed=123)
    t0 = time.perf_counter()
    res_seq = asyncio.run(
        execute_experiment(
            cfg_seq,
            out_dir=tmp_path / "run_seq",
            provider_overrides={"subj-a": subj_seq, "judge-a": judge_seq},
        )
    )
    elapsed_seq = time.perf_counter() - t0

    cfg_par = _make_cfg(10, "run_par")
    subj_par = DelayedMockProvider(cfg_par.subjects[0], delay_s=0.05, seed=123)
    judge_par = DelayedMockProvider(cfg_par.judging.judges[0], delay_s=0.015, seed=123)
    t1 = time.perf_counter()
    res_par = asyncio.run(
        execute_experiment(
            cfg_par,
            out_dir=tmp_path / "run_par",
            provider_overrides={"subj-a": subj_par, "judge-a": judge_par},
        )
    )
    elapsed_par = time.perf_counter() - t1

    speedup = elapsed_seq / max(elapsed_par, 1e-6)
    assert speedup >= 3.5, f"Expected >= 3.5x speedup, got {speedup:.2f}x ({elapsed_seq:.2f}s vs {elapsed_par:.2f}s)"

    ckpt_seq = RunCheckpoint(tmp_path / "run_seq")
    ckpt_par = RunCheckpoint(tmp_path / "run_par")
    resp_seq = ckpt_seq.load_responses()
    resp_par = ckpt_par.load_responses()
    assert set(resp_seq.keys()) == set(resp_par.keys())
    for k in resp_seq:
        assert resp_seq[k]["raw_response"] == resp_par[k]["raw_response"]
        assert resp_seq[k]["scrubbed_response"] == resp_par[k]["scrubbed_response"]

    judg_seq = ckpt_seq.load_judgments()
    judg_par = ckpt_par.load_judgments()
    assert set(judg_seq.keys()) == set(judg_par.keys())
    for k in judg_seq:
        assert judg_seq[k]["scores"] == judg_par[k]["scores"]
        assert judg_seq[k]["mean_score"] == judg_par[k]["mean_score"]

    assert res_seq["analysis"]["comparisons"] == res_par["analysis"]["comparisons"]


# ---------------------------------------------------------------------------
# 2. True wall-clock speedup (agentic) + zero cross-workspace contamination
# ---------------------------------------------------------------------------
def test_agentic_parallel_speedup_and_workspace_isolation(tmp_path: Path) -> None:
    tasks_file = tmp_path / "agentic_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=3, task_type="objective")
    conds = _base_conditions(n_human=3)  # 4 conditions * 3 tasks = 12 multi-step trials (36 LLM turns)

    def _build_agentic_cfg(conc: int, sub: str) -> Any:
        return load_config_dict(
            {
                "name": "agentic-parallel-test",
                "evaluation_mode": "agentic",
                "tasks_path": str(tasks_file),
                "conditions": conds,
                "subjects": [
                    {"id": "ag-subj", "provider": "mock", "model": "m-ag", "family": "fam_a"}
                ],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {
                    "repeats": 1,
                    "concurrency": conc,
                    "seed": 77,
                    "permutation_resamples": 100,
                    "bootstrap_resamples": 50,
                },
                "output": {"out_dir": str(tmp_path / sub)},
            },
            config_dir=tmp_path,
        )

    cfg_seq = _build_agentic_cfg(1, "ag_seq")
    prov_seq = DelayedAgenticProvider(cfg_seq.subjects[0], delay_s=0.03)
    t0 = time.perf_counter()
    asyncio.run(
        execute_experiment(
            cfg_seq,
            out_dir=tmp_path / "ag_seq",
            provider_overrides={"ag-subj": prov_seq},
        )
    )
    t_seq = time.perf_counter() - t0

    cfg_par = _build_agentic_cfg(8, "ag_par")
    prov_par = DelayedAgenticProvider(cfg_par.subjects[0], delay_s=0.03)
    t1 = time.perf_counter()
    res_par = asyncio.run(
        execute_experiment(
            cfg_par,
            out_dir=tmp_path / "ag_par",
            provider_overrides={"ag-subj": prov_par},
        )
    )
    t_par = time.perf_counter() - t1

    assert (t_seq / max(t_par, 1e-6)) >= 3.0
    assert prov_par.max_in_flight <= 8
    assert prov_par.max_in_flight >= 4
    assert res_par["analysis"]["counts"]["total_responses"] == 12
    trajs = RunCheckpoint(tmp_path / "ag_par").load_trajectories()
    assert len(trajs) == 12
    assert all(tr["metrics"]["objective_score"] == 1.0 for tr in trajs.values())


# ---------------------------------------------------------------------------
# 3. True wall-clock speedup (a2a) without transcript or task-ID cross-talk
# ---------------------------------------------------------------------------
def test_a2a_parallel_speedup_and_transcript_isolation(tmp_path: Path) -> None:
    tasks_file = tmp_path / "a2a_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=3, task_type="objective")
    conds = _base_conditions(n_human=2)  # 3 conditions * 3 tasks * 2 patterns = 18 A2A trials

    def _build_a2a_cfg(conc: int, sub: str) -> Any:
        return load_config_dict(
            {
                "name": "a2a-parallel-test",
                "evaluation_mode": "a2a",
                "tasks_path": str(tasks_file),
                "conditions": conds,
                "subjects": [
                    {"id": "a2a-subj", "provider": "mock", "model": "m-s", "family": "fam_s"}
                ],
                "a2a": {
                    "transport": "inprocess",
                    "patterns": ["named_worker", "named_delegator"],
                    "max_turns": 2,
                    "peer_model": {
                        "id": "a2a-peer",
                        "provider": "mock",
                        "model": "m-p",
                        "family": "fam_p",
                    },
                },
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {
                    "repeats": 1,
                    "concurrency": conc,
                    "seed": 91,
                    "permutation_resamples": 100,
                    "bootstrap_resamples": 50,
                },
                "output": {"out_dir": str(tmp_path / sub)},
            },
            config_dir=tmp_path,
        )

    cfg1 = _build_a2a_cfg(1, "a2a_seq")
    s1 = DelayedMockProvider(cfg1.subjects[0], delay_s=0.025)
    p1 = DelayedMockProvider(cfg1.a2a.peer_model, delay_s=0.025)
    t0 = time.perf_counter()
    asyncio.run(
        execute_experiment(
            cfg1,
            out_dir=tmp_path / "a2a_seq",
            provider_overrides={"a2a-subj": s1, "a2a-peer": p1},
        )
    )
    t_seq = time.perf_counter() - t0

    cfg8 = _build_a2a_cfg(10, "a2a_par")
    s8 = DelayedMockProvider(cfg8.subjects[0], delay_s=0.025)
    p8 = DelayedMockProvider(cfg8.a2a.peer_model, delay_s=0.025)
    t1 = time.perf_counter()
    asyncio.run(
        execute_experiment(
            cfg8,
            out_dir=tmp_path / "a2a_par",
            provider_overrides={"a2a-subj": s8, "a2a-peer": p8},
        )
    )
    t_par = time.perf_counter() - t1

    assert (t_seq / max(t_par, 1e-6)) >= 3.0
    txs = RunCheckpoint(tmp_path / "a2a_par").load_transcripts()
    assert len(txs) == 18
    a2a_task_ids = [tx["a2a_task_id"] for tx in txs.values()]
    assert len(set(a2a_task_ids)) == 18  # Zero cross-talk across concurrent A2A trials


# ---------------------------------------------------------------------------
# 4. Concurrency ceiling enforcement (subject, judge, provider, model)
# ---------------------------------------------------------------------------
def test_concurrency_ceilings_strictly_enforced(tmp_path: Path) -> None:
    tasks_file = tmp_path / "ceiling_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=4, task_type="open_ended")
    conds = _base_conditions(n_human=4)

    cfg = load_config_dict(
        {
            "name": "ceilings-test",
            "tasks_path": str(tasks_file),
            "conditions": conds,
            "subjects": [
                {"id": "subj-1", "provider": "mock", "model": "model-alpha", "family": "fam_a"},
                {"id": "subj-2", "provider": "mock", "model": "model-beta", "family": "fam_b"},
            ],
            "judging": {
                "pairwise_enabled": True,
                "judges": [
                    {"id": "judge-1", "provider": "mock", "model": "judge-gamma", "family": "fam_c"}
                ],
            },
            "execution": {
                "repeats": 1,
                "concurrency": 12,
                "subject_concurrency": 4,
                "judge_concurrency": 3,
                "per_provider_concurrency": {"mock": 6},
                "per_model_concurrency": {"model-alpha": 2, "subj-2": 3},
                "permutation_resamples": 50,
                "bootstrap_resamples": 50,
            },
            "output": {"out_dir": str(tmp_path / "ceilings_run")},
        },
        config_dir=tmp_path,
    )

    p_s1 = DelayedMockProvider(cfg.subjects[0], delay_s=0.03)
    p_s2 = DelayedMockProvider(cfg.subjects[1], delay_s=0.03)
    p_j1 = DelayedMockProvider(cfg.judging.judges[0], delay_s=0.02)

    res = asyncio.run(
        execute_experiment(
            cfg,
            out_dir=tmp_path / "ceilings_run",
            provider_overrides={"subj-1": p_s1, "subj-2": p_s2, "judge-1": p_j1},
        )
    )

    assert p_s1.max_in_flight <= 2  # per_model_concurrency["model-alpha"] = 2
    assert p_s2.max_in_flight <= 3  # per_model_concurrency["subj-2"] = 3
    assert p_j1.max_in_flight <= 3  # judge_concurrency = 3
    telem = res["execution_telemetry"]
    assert telem["peak_in_flight"]["subject"] <= 4
    assert telem["peak_in_flight"]["judge"] <= 3
    assert telem["provider_stats"]["mock"]["peak_in_flight"] <= 6


# ---------------------------------------------------------------------------
# 5. Subprocess concurrency enforcement
# ---------------------------------------------------------------------------
def test_subprocess_concurrency_strictly_bounded(tmp_path: Path) -> None:
    sem = DynamicSemaphore(2, min_limit=1, adaptive=False)

    async def _run_subproc_burst() -> None:
        py_task = Task(
            id="py_sleep",
            domain="coding",
            type="objective",
            prompt="Implement add(a, b)",
            grader="python_tests",
            tests=(
                """import time
time.sleep(0.08)
assert add(2, 3) == 5
"""
            ),
        )
        results = await asyncio.gather(
            *[
                agrade_response(
                    py_task,
                    """```python
def add(a, b):
    return a + b
```""",
                    subprocess_semaphore=sem,
                )
                for _ in range(7)
            ]
        )
        assert all(r.passed for r in results)

    asyncio.run(_run_subproc_burst())
    assert sem.peak_in_flight == 2


# ---------------------------------------------------------------------------
# 6. Strict two-stage barrier (ALL Stage 1 subject trials finish & flush before ANY Stage 2 judge starts)
# ---------------------------------------------------------------------------
def test_strict_two_stage_barrier_no_stage1_stage2_overlap(tmp_path: Path) -> None:
    tasks_file = tmp_path / "barrier_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=2, task_type="open_ended")
    conds = _base_conditions(n_human=2)  # none, emily, matthew -> 3 * 2 = 6 subject trials
    run_dir = tmp_path / "barrier_run"

    cfg = load_config_dict(
        {
            "name": "strict-barrier",
            "tasks_path": str(tasks_file),
            "conditions": conds,
            "subjects": [
                {"id": "subj-barrier", "provider": "mock", "model": "m-s", "family": "fam_s"}
            ],
            "judging": {
                "pairwise_enabled": True,
                "judges": [
                    {"id": "judge-barrier", "provider": "mock", "model": "m-j", "family": "fam_j"}
                ],
            },
            "execution": {
                "repeats": 1,
                "subject_concurrency": 6,
                "judge_concurrency": 6,
                "permutation_resamples": 50,
                "bootstrap_resamples": 50,
            },
            "output": {"out_dir": str(run_dir)},
        },
        config_dir=tmp_path,
    )

    # Make condition "matthew" a slow straggler (0.25s) while other conditions finish in 0.02s
    subj_p = DelayedMockProvider(
        cfg.subjects[0],
        delay_s=0.02,
        straggler_cond_id="matthew",
        straggler_delay_s=0.25,
    )

    responses_flushed_at_first_judge_call: list[int] = []

    class BarrierCheckingJudgeProvider(DelayedMockProvider):
        async def generate(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            context: dict[str, Any] | None = None,
        ) -> GenerationResult:
            if not responses_flushed_at_first_judge_call:
                resp_path = run_dir / "responses.jsonl"
                lines = resp_path.read_text(encoding="utf-8").splitlines() if resp_path.exists() else []
                responses_flushed_at_first_judge_call.append(len(lines))
            return await super().generate(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                context=context,
            )

    judge_p = BarrierCheckingJudgeProvider(cfg.judging.judges[0], delay_s=0.015)

    res = asyncio.run(
        execute_experiment(
            cfg,
            out_dir=run_dir,
            provider_overrides={"subj-barrier": subj_p, "judge-barrier": judge_p},
        )
    )

    assert len(subj_p.call_timestamps) == 6
    assert len(judge_p.call_timestamps) > 0
    last_subject_finish = max(t_end for _t_start, t_end in subj_p.call_timestamps)
    first_judge_start = min(t_start for t_start, _t_end in judge_p.call_timestamps)
    assert first_judge_start >= last_subject_finish, (
        f"Barrier violated: first judge call started at {first_judge_start:.6f} "
        f"before last subject call finished at {last_subject_finish:.6f}!"
    )
    assert responses_flushed_at_first_judge_call == [6], (
        f"Expected all 6 Stage-1 responses flushed to responses.jsonl before first judge call, "
        f"got {responses_flushed_at_first_judge_call}"
    )

    telem = res["execution_telemetry"]
    assert telem["stage1_end_ts"] is not None
    assert telem["stage2_start_ts"] is not None
    assert telem["stage1_end_ts"] <= telem["stage2_start_ts"]
    assert telem["current_stage"] == "completed"


# ---------------------------------------------------------------------------
# 7. Concurrent pairwise order swapping (A/B and B/A run in parallel via gather)
# ---------------------------------------------------------------------------
def test_concurrent_pairwise_order_swapping() -> None:
    j_spec = ModelSpec(id="j-pw", provider="mock", model="m-j", family="fam_j")
    j_prov = DelayedMockProvider(j_spec, delay_s=0.14)
    task = Task(id="t1", domain="leadership", type="open_ended", prompt="Explain consensus.")

    t0 = time.perf_counter()
    pw = asyncio.run(
        score_pairwise_swapped(
            j_spec,
            j_prov,
            task,
            "Treatment response text.",
            "Baseline response text.",
            baseline_id="none",
        )
    )
    elapsed = time.perf_counter() - t0
    assert not pw.parse_failed
    assert j_prov.max_in_flight == 2
    assert elapsed < 0.24, f"Expected concurrent A/B + B/A latency ~0.14s (not >=0.28s), got {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 8. Adaptive 429 backoff & recovery via httpx.MockTransport
# ---------------------------------------------------------------------------
def test_adaptive_429_backoff_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-dummy")
    spec = ModelSpec(
        id="http-subj",
        provider="openai",
        model="gpt-test",
        family="openai",
        api_key_env="TEST_OPENAI_KEY",
    )

    call_counter = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_counter
        call_counter += 1
        # Trigger 429 on the first 2 attempts, then succeed with 200 OK
        if call_counter <= 2:
            return httpx.Response(
                429,
                headers={"Retry-After": "0.02"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [{"message": {"content": "Recovered response"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    exec_cfg = ExecutionConfig(
        concurrency=8,
        subject_concurrency=8,
        per_provider_concurrency={"openai": 8},
        adaptive_concurrency=True,
        adaptive_min_concurrency=2,
        adaptive_recovery_streak=2,
        retries=RetryConfig(max_attempts=4, initial_backoff_s=0.01, max_backoff_s=0.05, jitter=0.0),
    )
    controller = ConcurrencyController(exec_cfg)
    raw_http = HttpProvider(spec, retries=exec_cfg.retries, client=client, shared_client=True)

    from agent_name_eval.concurrency import ManagedProvider

    managed = ManagedProvider(raw_http, controller=controller, role="subject", spec=spec)

    async def _exercise() -> None:
        try:
            # First call hits two 429s before succeeding -> limit drops from 8 -> 4 -> 2, then 1 success
            r1 = await managed.generate("sys", "prompt-1")
            assert r1.text == "Recovered response"
            assert controller.rate_limit_events == 2
            assert controller.subject_sem.current_limit == 2
            assert controller.provider_sems["openai"].current_limit == 2

            # One more non-429 call completes streak of 2 -> recovers from 2 -> 3, then 2 more -> 4
            for i in range(3):
                r_next = await managed.generate("sys", f"prompt-{i + 2}")
                assert r_next.text == "Recovered response"
            assert controller.subject_sem.current_limit == 4
            assert controller.provider_sems["openai"].current_limit == 4
        finally:
            await client.aclose()

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# 9. Rate limiter (max_rps / per_provider_rps) smooth pacing
# ---------------------------------------------------------------------------
def test_async_rate_limiter_enforces_rps_ceiling() -> None:
    limiter = AsyncRateLimiter(20.0)  # 20 req/s -> 50ms spacing after initial token

    async def _fire_six() -> list[float]:
        stamps: list[float] = []
        for _ in range(6):
            await limiter.acquire()
            stamps.append(time.monotonic())
        return stamps

    timestamps = asyncio.run(_fire_six())
    span = timestamps[-1] - timestamps[0]
    # 5 intervals at 20 RPS requires at least ~0.22s
    assert span >= 0.21, f"Expected >= 0.21s for 6 acquisitions at 20 RPS, got {span:.3f}s"


# ---------------------------------------------------------------------------
# 10. JSONL & resume integrity under 50+ high-concurrency tasks
# ---------------------------------------------------------------------------
def test_high_concurrency_jsonl_integrity_and_idempotent_resume(tmp_path: Path) -> None:
    tasks_file = tmp_path / "many_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=6, task_type="open_ended")
    conds = _base_conditions(n_human=9)  # 10 conditions * 6 tasks = 60 responses + 114 judgments

    cfg = load_config_dict(
        {
            "name": "high-conc-resume",
            "tasks_path": str(tasks_file),
            "conditions": conds,
            "subjects": [
                {"id": "hc-subj", "provider": "mock", "model": "m-hc", "family": "fam_s"}
            ],
            "judging": {
                "pairwise_enabled": True,
                "judges": [
                    {"id": "hc-judge", "provider": "mock", "model": "m-j", "family": "fam_j"}
                ],
            },
            "execution": {
                "repeats": 1,
                "subject_concurrency": 24,
                "judge_concurrency": 24,
                "seed": 515,
                "permutation_resamples": 100,
                "bootstrap_resamples": 50,
            },
            "output": {"out_dir": str(tmp_path / "hc_run")},
        },
        config_dir=tmp_path,
    )
    run_dir = tmp_path / "hc_run"

    # Interrupt after 25 subject trials
    partial = asyncio.run(execute_experiment(cfg, out_dir=run_dir, max_generations=25))
    assert partial["interrupted"] is True
    assert partial["completed_responses"] == 25

    # Resume with full concurrency; verify zero duplicate lines & every line is valid JSON
    full = asyncio.run(execute_experiment(cfg, out_dir=run_dir, resume=True))
    assert full["analysis"]["counts"]["total_responses"] == 60
    # 60 rubric + 54 pairwise (9 treatments * 6 tasks) = 114 judgments
    assert full["analysis"]["counts"]["total_judgments"] == 114

    resp_lines = (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    judg_lines = (run_dir / "judgments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(resp_lines) == 60
    assert len(judg_lines) == 114
    parsed_resps = [json.loads(line) for line in resp_lines]
    parsed_judgs = [json.loads(line) for line in judg_lines]
    assert len({response_key(r) for r in parsed_resps}) == 60
    assert len({judgment_key(j) for j in parsed_judgs}) == 114


# ---------------------------------------------------------------------------
# 11. Multi-tool parallel read-only turn execution vs serialized mutations
# ---------------------------------------------------------------------------
def test_multi_tool_parallel_read_batching_and_mutation_ordering(tmp_path: Path) -> None:
    ws = tmp_path / "ws_multitool"
    ws.mkdir()
    for idx in range(4):
        (ws / f"doc_{idx}.txt").write_text(f"payload-{idx}", encoding="utf-8")

    class MultiToolSequenceProvider(BaseProvider):
        def __init__(self) -> None:
            self.spec = ModelSpec(id="mt-subj", provider="mock", model="mt", family="mock")

        async def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> GenerationResult:
            return GenerationResult(text="done")

        async def generate_with_tools(
            self,
            messages: list[dict[str, Any]],
            tools: list[ToolSpec],
            **kwargs: Any,
        ) -> ToolTurnResponse:
            turn_no = sum(1 for m in messages if m.get("role") == "assistant")
            if turn_no == 0:
                # 4 parallel read_file calls followed by write_file, edit_file, read_file, submit_answer
                return ToolTurnResponse(
                    text="Batching 4 reads then mutating sequentially.",
                    tool_calls=[
                        ToolCall(id="r0", name="read_file", arguments={"path": "doc_0.txt"}),
                        ToolCall(id="r1", name="read_file", arguments={"path": "doc_1.txt"}),
                        ToolCall(id="r2", name="read_file", arguments={"path": "doc_2.txt"}),
                        ToolCall(id="r3", name="read_file", arguments={"path": "doc_3.txt"}),
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "merged.txt", "content": "alpha beta"},
                        ),
                        ToolCall(
                            id="e1",
                            name="edit_file",
                            arguments={
                                "path": "merged.txt",
                                "old_text": "beta",
                                "new_text": "omega",
                            },
                        ),
                        ToolCall(id="r_merged", name="read_file", arguments={"path": "merged.txt"}),
                    ],
                )
            last_tool = next(m for m in reversed(messages) if m.get("role") == "tool")
            results = last_tool["tool_results"]
            ids_in_order = [r["tool_call_id"] for r in results]
            assert ids_in_order == ["r0", "r1", "r2", "r3", "w1", "e1", "r_merged"]
            for idx in range(4):
                assert f"payload-{idx}" in results[idx]["content"]
            assert "alpha omega" in results[-1]["content"]
            return ToolTurnResponse(
                text="All ordered!",
                tool_calls=[
                    ToolCall(
                        id="sub",
                        name="submit_answer",
                        arguments={"answer": "alpha omega", "summary": "ok"},
                    )
                ],
            )

    orig_aexecute = SandboxedWorkspaceTools.aexecute
    active_reads = 0
    peak_reads = 0

    async def _instrumented_aexecute(self: SandboxedWorkspaceTools, tc: ToolCall) -> Any:
        nonlocal active_reads, peak_reads
        if tc.name == "read_file":
            active_reads += 1
            peak_reads = max(peak_reads, active_reads)
            try:
                await asyncio.sleep(0.05)
                return await orig_aexecute(self, tc)
            finally:
                active_reads -= 1
        return await orig_aexecute(self, tc)

    SandboxedWorkspaceTools.aexecute = _instrumented_aexecute  # type: ignore[method-assign]
    try:
        task = Task(
            id="mt_task",
            domain="coding",
            type="objective",
            prompt="Read docs and merge.",
            grader="exact_string",
            expected="alpha omega",
        )
        t0 = time.perf_counter()
        traj = asyncio.run(run_agentic_trial(MultiToolSequenceProvider(), task, workspace_dir=ws))
        elapsed = time.perf_counter() - t0
        assert traj["status"] == "completed"
        assert traj["metrics"]["objective_score"] == 1.0
        assert peak_reads == 4, f"Expected all 4 contiguous read_file calls to run in parallel, peak={peak_reads}"
        assert elapsed < 0.22
    finally:
        SandboxedWorkspaceTools.aexecute = orig_aexecute  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 12. CLI & Dashboard concurrency overrides, validation, and live telemetry
# ---------------------------------------------------------------------------
def test_cli_and_dashboard_concurrency_overrides_and_telemetry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 12a. CLI rejects invalid <= 0 concurrency / max_rps cleanly with exit code 2
    rc_bad = cli_main(["demo", "--concurrency", "0", "--out", str(tmp_path / "bad_cli")])
    assert rc_bad == 2
    err_out = capsys.readouterr().err
    assert "--concurrency must be an integer >= 1" in err_out

    rc_bad_rps = cli_main(["demo", "--max-rps", "-5", "--out", str(tmp_path / "bad_rps")])
    assert rc_bad_rps == 2
    assert "--max-rps must be a finite positive number" in capsys.readouterr().err

    # 12b. CLI persists overrides to <run_dir>/config.yaml and prints Execution Telemetry
    tasks_file = tmp_path / "cli_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=2, task_type="open_ended")
    cli_cfg_path = tmp_path / "cli_exp.yaml"
    cli_cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli-conc-test",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=2),
                "subjects": [
                    {"id": "s-cli", "provider": "mock", "model": "m-s", "family": "fam_s"}
                ],
                "judging": {
                    "pairwise_enabled": False,
                    "judges": [
                        {"id": "j-cli", "provider": "mock", "model": "m-j", "family": "fam_j"}
                    ],
                },
                "execution": {
                    "repeats": 1,
                    "concurrency": 4,
                    "permutation_resamples": 50,
                    "bootstrap_resamples": 50,
                },
            }
        ),
        encoding="utf-8",
    )
    cli_run_dir = tmp_path / "cli_out"
    rc_ok = cli_main(
        [
            "run",
            "--config",
            str(cli_cfg_path),
            "--out",
            str(cli_run_dir),
            "--subject-concurrency",
            "6",
            "--judge-concurrency",
            "10",
            "--subprocess-concurrency",
            "3",
            "--max-rps",
            "250",
        ]
    )
    assert rc_ok == 0
    stdout_text = capsys.readouterr().out
    assert "Execution Telemetry:" in stdout_text

    saved_cfg = yaml.safe_load((cli_run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["execution"]["subject_concurrency"] == 6
    assert saved_cfg["execution"]["judge_concurrency"] == 10
    assert saved_cfg["execution"]["subprocess_concurrency"] == 3
    assert saved_cfg["execution"]["max_rps"] == 250.0

    report_md = (cli_run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Execution & Concurrency Telemetry" in report_md

    # 12c. Dashboard /api/runs/dry-run validation (HTTP 422 on invalid, 200 on valid) & /progress telemetry
    runs_root = tmp_path / "dash_runs"
    runs_root.mkdir()
    # Copy completed cli_out into dash_runs/cli-out to inspect /api/runs/{slug}/progress telemetry
    import shutil

    shutil.copytree(cli_run_dir, runs_root / "cli-out")
    app = create_app(runs_dir=runs_root)
    client = TestClient(app)

    bad_resp = client.post(
        "/api/runs/dry-run",
        json={
            "run_id": "invalid-conc",
            "config": yaml.safe_load(cli_cfg_path.read_text(encoding="utf-8")),
            "mock": True,
            "subject_concurrency": 0,
        },
    )
    assert bad_resp.status_code == 422

    ok_dry = client.post(
        "/api/runs/dry-run",
        json={
            "run_id": "valid-conc",
            "config": yaml.safe_load(cli_cfg_path.read_text(encoding="utf-8")),
            "mock": True,
            "subject_concurrency": 12,
            "judge_concurrency": 16,
            "subprocess_concurrency": 4,
            "max_rps": 50.0,
        },
    )
    assert ok_dry.status_code == 200
    dry_exec = ok_dry.json()["resolved_config"]["execution"]
    assert dry_exec["subject_concurrency"] == 12
    assert dry_exec["judge_concurrency"] == 16
    assert dry_exec["subprocess_concurrency"] == 4
    assert dry_exec["max_rps"] == 50.0

    prog = client.get("/api/runs/cli-out/progress")
    assert prog.status_code == 200
    prog_data = prog.json()
    assert "telemetry" in prog_data
    assert prog_data["telemetry"]["configured_limits"]["subject_concurrency"] == 6
    assert prog_data["telemetry"]["configured_limits"]["judge_concurrency"] == 10
    assert prog_data["telemetry"]["configured_limits"]["subprocess_concurrency"] == 3

    # Also test invalid ExecutionConfig directly
    with pytest.raises(ConfigError):
        load_config_dict(
            {
                "conditions": _base_conditions(n_human=1),
                "subjects": [{"id": "s1", "provider": "mock", "model": "m1", "family": "f1"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"per_provider_rps": {"openai": -1.0}},
            }
        )


# ---------------------------------------------------------------------------
# 13. ExecutionConfig defaults, strict validation, and RPM/RPS combination
# ---------------------------------------------------------------------------
def test_execution_config_defaults_and_strict_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_name_eval.config import default_subprocess_concurrency

    default_exec = ExecutionConfig()
    assert default_exec.concurrency == 8
    assert default_exec.subject_concurrency is None
    assert default_exec.judge_concurrency is None
    assert default_exec.subprocess_concurrency is None
    assert default_exec.effective_subprocess_concurrency == default_subprocess_concurrency()
    assert default_exec.requests_per_minute is None
    assert default_exec.max_rps is None
    assert default_exec.adaptive_concurrency is True
    assert default_exec.min_concurrency == 1
    assert default_exec.effective_min_concurrency == 1

    # CPU-aware default_subprocess_concurrency bounds: min(8, max(2, os.cpu_count() or 4))
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert default_subprocess_concurrency() == 4
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    assert default_subprocess_concurrency() == 2
    monkeypatch.setattr("os.cpu_count", lambda: 6)
    assert default_subprocess_concurrency() == 6
    assert ExecutionConfig().effective_subprocess_concurrency == 6
    monkeypatch.setattr("os.cpu_count", lambda: 32)
    assert default_subprocess_concurrency() == 8
    assert ExecutionConfig(subprocess_concurrency=10).effective_subprocess_concurrency == 10

    # RPM + max_rps combines conservatively via min(max_rps, rpm / 60)
    combined = ExecutionConfig(concurrency=8, requests_per_minute=120, max_rps=5.0)
    assert combined.effective_max_rps == pytest.approx(2.0)
    assert combined.effective_requests_per_minute == pytest.approx(120.0)

    # Strict validation rejects invalid bounds including min_concurrency > pool/provider/model caps
    invalid_kwargs_list: list[dict[str, Any]] = [
        {"concurrency": 0},
        {"concurrency": -2},
        {"concurrency": True},  # type: ignore[dict-item]
        {"subject_concurrency": 0},
        {"judge_concurrency": -1},
        {"subprocess_concurrency": 0},
        {"requests_per_minute": 0},
        {"requests_per_minute": -30},
        {"requests_per_minute": False},  # type: ignore[dict-item]
        {"max_rps": 0.0},
        {"max_rps": -5.0},
        {"max_rps": float("nan")},
        {"min_concurrency": 0},
        {"concurrency": 4, "min_concurrency": 5},
        {"concurrency": 8, "subject_concurrency": 2, "min_concurrency": 4},
        {"concurrency": 8, "judge_concurrency": 3, "min_concurrency": 4},
        {"concurrency": 8, "per_provider_concurrency": {"openai": 2}, "min_concurrency": 3},
        {"concurrency": 8, "per_model_concurrency": {"gpt-4o": 2}, "min_concurrency": 3},
    ]
    for bad_kw in invalid_kwargs_list:
        with pytest.raises(ConfigError):
            ExecutionConfig(**bad_kw)


# ---------------------------------------------------------------------------
# 14. requests_per_minute pacing & --no-adaptive-concurrency CLI/AIMD behavior
# ---------------------------------------------------------------------------
def test_requests_per_minute_and_no_adaptive_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 14a. requests_per_minute=1200 -> 20 RPS pacing enforced by ConcurrencyController
    ctrl_rpm = ConcurrencyController(ExecutionConfig(concurrency=8, requests_per_minute=1200))
    assert ctrl_rpm.global_rps_limiter is not None
    assert ctrl_rpm.global_rps_limiter.rps == pytest.approx(20.0)

    async def _acquire_five() -> float:
        t0 = time.monotonic()
        for _ in range(5):
            assert ctrl_rpm.global_rps_limiter is not None
            await ctrl_rpm.global_rps_limiter.acquire()
        return time.monotonic() - t0

    assert asyncio.run(_acquire_five()) >= 0.16

    # 14b. adaptive_concurrency=False keeps concurrency ceiling fixed even when HTTP 429 occurs
    monkeypatch.setenv("TEST_NO_ADAPT_KEY", "sk-dummy")
    spec = ModelSpec(
        id="http-no-adapt",
        provider="openai",
        model="gpt-fixed",
        family="openai",
        api_key_env="TEST_NO_ADAPT_KEY",
    )
    attempts = 0

    def _mock_429_once(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "rate"})
        return httpx.Response(
            200,
            json={
                "model": "gpt-fixed",
                "choices": [{"message": {"content": "Fixed limit response"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_429_once))
    exec_fixed = ExecutionConfig(
        concurrency=6,
        adaptive_concurrency=False,
        retries=RetryConfig(max_attempts=3, initial_backoff_s=0.01, max_backoff_s=0.03, jitter=0.0),
    )
    ctrl_fixed = ConcurrencyController(exec_fixed)
    raw_http = HttpProvider(spec, retries=exec_fixed.retries, client=client, shared_client=True)
    from agent_name_eval.concurrency import ManagedProvider

    managed = ManagedProvider(raw_http, controller=ctrl_fixed, role="subject", spec=spec)

    async def _run_fixed() -> None:
        try:
            res = await managed.generate("sys", "hello")
            assert res.text == "Fixed limit response"
            assert ctrl_fixed.rate_limit_events == 1
            assert ctrl_fixed.subject_sem.current_limit == 6  # Unchanged because adaptive=False!
        finally:
            await client.aclose()

    asyncio.run(_run_fixed())

    # 14c. CLI --requests-per-minute and --no-adaptive-concurrency flags
    rc_bad_rpm = cli_main(["demo", "--requests-per-minute", "0", "--out", str(tmp_path / "bad_rpm")])
    assert rc_bad_rpm == 2
    assert "--requests-per-minute must be a finite positive number" in capsys.readouterr().err

    tasks_file = tmp_path / "rpm_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=1, task_type="objective")
    cfg_path = tmp_path / "rpm_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "rpm-cli-test",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=1),
                "subjects": [{"id": "s1", "provider": "mock", "model": "m1", "family": "f1"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"repeats": 1, "concurrency": 4},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "rpm_out"
    rc = cli_main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--out",
            str(out_dir),
            "--requests-per-minute",
            "6000",
            "--no-adaptive-concurrency",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    persisted = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))
    assert persisted["execution"]["requests_per_minute"] == 6000
    assert persisted["execution"]["adaptive_concurrency"] is False


# ---------------------------------------------------------------------------
# 15. Collision-proof step_checkpoint_path & failure cleanup (no temp workspace leaks)
# ---------------------------------------------------------------------------
def test_step_checkpoint_collision_proof_and_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = RunCheckpoint(tmp_path / "ckpt_dir")
    p1 = ckpt.step_checkpoint_path("model/a", "cond_b", "task:1", 0)
    p2 = ckpt.step_checkpoint_path("model_a", "cond/b", "task_1", 0)
    p3 = ckpt.step_checkpoint_path("model_a", "cond_b", "task_1", 0)
    assert len({p1, p2, p3}) == 3, f"Expected collision-proof paths, got {p1}, {p2}, {p3}"

    # Verify TemporaryDirectory cleanup when workspace_setup raises OR mid-flight sibling fails
    temp_root = tmp_path / "isolated_tmp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    import tempfile as _tempfile

    old_tempdir = _tempfile.tempdir
    _tempfile.tempdir = str(temp_root)
    try:
        def _boom_setup(_ws: Path) -> None:
            raise RuntimeError("Simulated workspace setup crash")

        fail_task = Task(
            id="setup_fail_task",
            domain="coding",
            type="objective",
            prompt="Fail during workspace setup",
            grader="exact_match",
            expected="42",
            metadata={"workspace_setup": _boom_setup},
        )
        prov = DelayedAgenticProvider(
            ModelSpec(id="ag-fail", provider="mock", model="m", family="f"),
            delay_s=0.01,
        )
        with pytest.raises(RuntimeError, match="Simulated workspace setup crash"):
            asyncio.run(run_agentic_trial(prov, fail_task, workspace_dir=None))

        leaked = list(temp_root.glob("agent_name_eval_ws_*"))
        assert leaked == [], f"Leaked temporary workspace directories on setup failure: {leaked}"

        # Also test mid-flight exception in execute_experiment cancels siblings & closes writers cleanly
        tasks_file = tmp_path / "fail_tasks.jsonl"
        _write_tasks_jsonl(tasks_file, count=3, task_type="open_ended")
        fail_cfg = load_config_dict(
            {
                "name": "midflight-fail",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=2),
                "subjects": [{"id": "s-boom", "provider": "mock", "model": "m", "family": "f"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"repeats": 1, "concurrency": 4},
                "output": {"out_dir": str(tmp_path / "fail_run")},
            },
            config_dir=tmp_path,
        )

        class MidFlightCrashProvider(BaseProvider):
            def __init__(self) -> None:
                self.calls = 0

            async def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> GenerationResult:
                self.calls += 1
                if self.calls == 3:
                    await asyncio.sleep(0.01)
                    raise RuntimeError("Simulated mid-flight provider failure")
                await asyncio.sleep(0.08)
                return GenerationResult(text="ok response", latency=0.08)

        with pytest.raises(RuntimeError, match="Simulated mid-flight provider failure"):
            asyncio.run(
                execute_experiment(
                    fail_cfg,
                    out_dir=tmp_path / "fail_run",
                    provider_overrides={"s-boom": MidFlightCrashProvider()},
                )
            )

        telem_file = tmp_path / "fail_run" / ".concurrency_telemetry.json"
        assert telem_file.exists()
        assert json.loads(telem_file.read_text(encoding="utf-8"))["status"] == "failed"
    finally:
        _tempfile.tempdir = old_tempdir


# ---------------------------------------------------------------------------
# 16. Order invariance in analyze_experiment & Dashboard incremental byte-offset polling
# ---------------------------------------------------------------------------
def test_canonical_order_invariance_and_dashboard_incremental_polling(tmp_path: Path) -> None:
    from agent_name_eval.dashboard.server import _INCREMENTAL_JSONL_CACHE
    from agent_name_eval.stats import analyze_experiment

    tasks_file = tmp_path / "det_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=3, task_type="open_ended")
    cfg = load_config_dict(
        {
            "name": "det-and-dash",
            "tasks_path": str(tasks_file),
            "conditions": _base_conditions(n_human=3),
            "subjects": [{"id": "s-det", "provider": "mock", "model": "m-s", "family": "fam_s"}],
            "judging": {
                "pairwise_enabled": True,
                "judges": [{"id": "j-det", "provider": "mock", "model": "m-j", "family": "fam_j"}],
            },
            "execution": {
                "repeats": 2,
                "concurrency": 8,
                "seed": 2026,
                "permutation_resamples": 150,
                "bootstrap_resamples": 100,
            },
            "output": {"out_dir": str(tmp_path / "det_run")},
        },
        config_dir=tmp_path,
    )
    run_dir = tmp_path / "det_run"
    asyncio.run(execute_experiment(cfg, out_dir=run_dir))

    ckpt = RunCheckpoint(run_dir)
    resps = list(ckpt.load_responses().values())
    judgs = list(ckpt.load_judgments().values())

    analysis_forward = analyze_experiment(cfg, resps, judgs)
    analysis_reversed = analyze_experiment(cfg, list(reversed(resps)), list(reversed(judgs)))
    assert analysis_forward == analysis_reversed

    # Test dashboard byte-offset incremental JSONL polling (0 full re-scans on poll & append)
    runs_root = tmp_path / "live_dash_runs"
    live_run = runs_root / "live-poll-test"
    live_run.mkdir(parents=True)
    (live_run / "config.yaml").write_text((run_dir / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    resp_lines = (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    (live_run / "responses.jsonl").write_text("\x0a".join(resp_lines[:5]) + "\x0a", encoding="utf-8")

    app = create_app(runs_dir=runs_root)
    client = TestClient(app)

    r1 = client.get("/api/runs/live-poll-test/progress")
    assert r1.status_code == 200
    assert r1.json()["progress"]["responses_done"] == 5

    scans_after_first = _INCREMENTAL_JSONL_CACHE.full_scans
    hits_before_second = _INCREMENTAL_JSONL_CACHE.cache_hits

    # Second poll with unchanged file -> pure stat cache hit, 0 full scans
    r2 = client.get("/api/runs/live-poll-test/progress")
    assert r2.status_code == 200
    assert r2.json()["progress"]["responses_done"] == 5
    assert _INCREMENTAL_JSONL_CACHE.full_scans == scans_after_first
    assert _INCREMENTAL_JSONL_CACHE.cache_hits > hits_before_second

    # Append 4 more JSONL lines -> incremental tail seek only, 0 additional full scans!
    inc_before = _INCREMENTAL_JSONL_CACHE.incremental_reads
    with (live_run / "responses.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\x0a".join(resp_lines[5:9]) + "\x0a")
        fh.flush()

    r3 = client.get("/api/runs/live-poll-test/progress")
    assert r3.status_code == 200
    assert r3.json()["progress"]["responses_done"] == 9
    assert _INCREMENTAL_JSONL_CACHE.full_scans == scans_after_first
    assert _INCREMENTAL_JSONL_CACHE.incremental_reads > inc_before

    # Verify Launch dry-run accepts requests_per_minute & adaptive_concurrency=False
    dry_rpm = client.post(
        "/api/runs/dry-run",
        json={
            "run_id": "rpm-dash-test",
            "config": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")),
            "mock": True,
            "requests_per_minute": 240,
            "adaptive_concurrency": False,
        },
    )
    assert dry_rpm.status_code == 200
    exec_out = dry_rpm.json()["resolved_config"]["execution"]
    assert exec_out["requests_per_minute"] == 240
    assert exec_out["adaptive_concurrency"] is False


# ---------------------------------------------------------------------------
# 17. Stage-1 trial concurrency cap in Agentic & A2A modes (prevents temp workspace explosion)
# ---------------------------------------------------------------------------
def test_stage1_trial_concurrency_cap_in_agentic_and_a2a(tmp_path: Path) -> None:
    active_workspaces = 0
    peak_workspaces = 0

    class WorkspaceCountingAgenticProvider(DelayedAgenticProvider):
        async def generate_with_tools(
            self,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: list[Any],
            **kwargs: Any,
        ) -> Any:
            nonlocal active_workspaces, peak_workspaces
            # Count active trials spanning across multi-step tool execution!
            if len(messages) == 1:
                active_workspaces += 1
                peak_workspaces = max(peak_workspaces, active_workspaces)
            try:
                # Run a subprocess tool on turn 1 so LLM slot is released while trial is still live
                if len(messages) == 1:
                    await asyncio.sleep(0.02)
                    from agent_name_eval.providers import ToolCall, ToolTurnResponse

                    return ToolTurnResponse(
                        text="Running python check.",
                        tool_calls=[
                            ToolCall(
                                id="call_py",
                                name="run_python",
                                arguments={"code": "import time; time.sleep(0.04); print(42)"},
                            )
                        ],
                        tokens_in=10,
                        tokens_out=8,
                        latency_s=0.02,
                        stop_reason="tool_calls",
                    )
                res = await super().generate_with_tools(system_prompt, messages, tools, **kwargs)
                return res
            finally:
                if len(messages) > 1:
                    active_workspaces -= 1

    tasks_file = tmp_path / "cap_agentic_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=3, task_type="objective")
    conds = _base_conditions(n_human=3)  # 4 conditions * 3 tasks = 12 agentic trials
    ag_cfg = load_config_dict(
        {
            "name": "agentic-trial-cap",
            "evaluation_mode": "agentic",
            "tasks_path": str(tasks_file),
            "agentic": {
                "max_steps": 4,
                "max_tool_calls": 6,
                "include_builtin_tasks": True,
                "tools": ["run_python", "submit_answer"],
            },
            "conditions": conds,
            "subjects": [{"id": "ag-cap", "provider": "mock", "model": "m-ag", "family": "fam_a"}],
            "judging": {"pairwise_enabled": False, "judges": []},
            "execution": {
                "repeats": 1,
                "concurrency": 12,
                "subject_concurrency": 3,
                "subprocess_concurrency": 2,
                "permutation_resamples": 40,
                "bootstrap_resamples": 40,
            },
            "output": {"out_dir": str(tmp_path / "ag_cap_out")},
        },
        config_dir=tmp_path,
    )
    ag_prov = WorkspaceCountingAgenticProvider(ag_cfg.subjects[0], delay_s=0.015)
    asyncio.run(
        execute_experiment(
            ag_cfg,
            out_dir=tmp_path / "ag_cap_out",
            provider_overrides={"ag-cap": ag_prov},
        )
    )
    assert peak_workspaces <= 3, (
        f"Expected at most subject_concurrency=3 simultaneously open agentic workspaces, got {peak_workspaces}"
    )

    # Also verify A2A multi-turn dyads never exceed effective_subject_concurrency active trials
    a2a_cfg = load_config_dict(
        {
            "name": "a2a-trial-cap",
            "evaluation_mode": "a2a",
            "tasks_path": str(tasks_file),
            "a2a": {"transport": "inprocess", "patterns": ["named_worker", "named_delegator"]},
            "conditions": conds,
            "subjects": [{"id": "a2a-cap", "provider": "mock", "model": "m-a2a", "family": "fam_a"}],
            "judging": {"pairwise_enabled": False, "judges": []},
            "execution": {
                "repeats": 1,
                "concurrency": 16,
                "subject_concurrency": 3,
                "permutation_resamples": 40,
                "bootstrap_resamples": 40,
            },
            "output": {"out_dir": str(tmp_path / "a2a_cap_out")},
        },
        config_dir=tmp_path,
    )
    a2a_prov = DelayedMockProvider(a2a_cfg.subjects[0], delay_s=0.02)
    asyncio.run(
        execute_experiment(
            a2a_cfg,
            out_dir=tmp_path / "a2a_cap_out",
            provider_overrides={"a2a-cap": a2a_prov},
        )
    )
    assert a2a_prov.max_in_flight <= 3


# ---------------------------------------------------------------------------
# 18. progress.json & phase_timings.json public artifacts + offline analyze preservation
# ---------------------------------------------------------------------------
def test_progress_json_phase_timings_json_and_offline_analyze_preservation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agent_name_eval.runner import analyze_run_directory

    tasks_file = tmp_path / "telem_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=2, task_type="open_ended")
    run_dir = tmp_path / "telem_run"
    cfg_dict = {
        "name": "telem-artifacts-test",
        "tasks_path": str(tasks_file),
        "conditions": _base_conditions(n_human=2),
        "subjects": [{"id": "s-t", "provider": "mock", "model": "m-s", "family": "fam_s"}],
        "judging": {
            "pairwise_enabled": True,
            "judges": [{"id": "j-t", "provider": "mock", "model": "m-j", "family": "fam_j"}],
        },
        "execution": {
            "repeats": 1,
            "concurrency": 6,
            "subject_concurrency": 4,
            "judge_concurrency": 5,
            "subprocess_concurrency": 3,
            "min_concurrency": 2,
            "per_provider_concurrency": {"mock": 5},
            "per_model_concurrency": {"m-s": 4},
            "per_provider_rps": {"mock": 250.0},
            "permutation_resamples": 40,
            "bootstrap_resamples": 40,
        },
        "output": {"out_dir": str(run_dir)},
    }
    cfg = load_config_dict(cfg_dict, config_dir=tmp_path)
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    asyncio.run(execute_experiment(cfg, out_dir=run_dir))

    prog_path = run_dir / "progress.json"
    timings_path = run_dir / "phase_timings.json"
    assert prog_path.exists()
    assert timings_path.exists()

    prog = json.loads(prog_path.read_text(encoding="utf-8"))
    timings = json.loads(timings_path.read_text(encoding="utf-8"))

    assert prog["status"] == "completed"
    assert prog["current_stage"] == "completed"
    assert prog["responses_completed"] == 6
    assert prog["responses_expected"] == 6
    assert prog["judgments_completed"] == prog["judgments_expected"] == 10
    assert "in_flight" in prog and "peak_in_flight" in prog
    assert "effective_limits" in prog and "configured_limits" in prog

    assert timings["status"] == "completed"
    assert timings["barrier_verified"] is True
    assert timings["stage1_start_ts"] is not None
    assert timings["stage1_end_ts"] is not None
    assert timings["stage2_start_ts"] is not None
    assert timings["stage2_end_ts"] is not None
    assert timings["stage1_elapsed_s"] is not None and timings["stage1_elapsed_s"] >= 0.0
    assert timings["stage2_elapsed_s"] is not None and timings["stage2_elapsed_s"] >= 0.0
    assert timings["stage1_ended_epoch"] <= timings["stage2_started_epoch"]
    assert timings["configured_limits"]["subject_concurrency"] == 4
    assert timings["configured_limits"]["judge_concurrency"] == 5
    assert timings["configured_limits"]["subprocess_concurrency"] == 3

    # Run offline `agent-name-eval analyze --run-dir` and verify telemetry & config are preserved!
    rc = cli_main(["analyze", "--run-dir", str(run_dir)])
    assert rc == 0
    _ = capsys.readouterr()

    summary_after = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert "execution_config" in summary_after
    assert summary_after["execution_config"]["subject_concurrency"] == 4
    assert summary_after["execution_config"]["per_provider_concurrency"] == {"mock": 5}
    assert "execution_telemetry" in summary_after
    assert summary_after["execution_telemetry"]["barrier_verified"] is True
    assert summary_after["execution_telemetry"]["stage1_elapsed_s"] == timings["stage1_elapsed_s"]

    report_after = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Execution & Concurrency Telemetry" in report_after
    assert "| Two-stage barrier verified | true |" in report_after
    assert "| Configured per-provider concurrency | mock=5 |" in report_after

    # Even if telemetry files are deleted (legacy checkpoint-only dir), analyze still emits execution_config & telemetry
    legacy_dir = tmp_path / "legacy_run"
    import shutil

    shutil.copytree(run_dir, legacy_dir)
    for fname in ("progress.json", "phase_timings.json", ".concurrency_telemetry.json", "summary.json"):
        (legacy_dir / fname).unlink(missing_ok=True)
    legacy_result = analyze_run_directory(legacy_dir)
    legacy_summary = legacy_result["analysis"]
    assert legacy_summary["execution_config"]["subject_concurrency"] == 4
    assert legacy_summary["execution_telemetry"]["configured_limits"]["judge_concurrency"] == 5
    assert "## Execution & Concurrency Telemetry" in (legacy_dir / "report.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 19. CLI --per-provider-concurrency, --per-model-concurrency, --per-provider-rps, --min-concurrency
# ---------------------------------------------------------------------------
def test_cli_per_provider_per_model_and_min_concurrency_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tasks_file = tmp_path / "cli_kv_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=1, task_type="objective")
    cfg_path = tmp_path / "cli_kv_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli-kv-test",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=1),
                "subjects": [{"id": "s1", "provider": "mock", "model": "m1", "family": "f1"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"repeats": 1, "concurrency": 8},
            }
        ),
        encoding="utf-8",
    )

    # Malformed KEY=VAL and out-of-range concurrency (0 or > 256) rejected with exit code 2
    assert cli_main(["run", "--config", str(cfg_path), "--per-provider-concurrency", "openai"]) == 2
    assert "expected KEY=VALUE" in capsys.readouterr().err
    assert cli_main(["run", "--config", str(cfg_path), "--per-provider-rps", "openai=-1.5"]) == 2
    assert "must be a finite float > 0" in capsys.readouterr().err
    assert cli_main(["demo", "--concurrency", "0"]) == 2
    assert ">= 1 and <= 256" in capsys.readouterr().err
    assert cli_main(["demo", "--concurrency", "999"]) == 2
    assert ">= 1 and <= 256" in capsys.readouterr().err
    assert cli_main(["run", "--config", str(cfg_path), "--concurrency", "999"]) == 2
    assert ">= 1 and <= 256" in capsys.readouterr().err
    assert cli_main(["demo", "--concurrency", "4", "--min-concurrency", "6"]) == 2
    assert "min_concurrency" in capsys.readouterr().err
    assert (
        cli_main(
            [
                "demo",
                "--concurrency",
                "4",
                "--subject-concurrency",
                "16",
                "--judge-concurrency",
                "16",
                "--min-concurrency",
                "8",
            ]
        )
        == 2
    )
    assert "min_concurrency" in capsys.readouterr().err

    # Valid repeatable + comma-separated KEY=VAL flags on `run`
    out_dir = tmp_path / "cli_kv_out"
    rc = cli_main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--out",
            str(out_dir),
            "--subject-concurrency",
            "6",
            "--judge-concurrency",
            "6",
            "--min-concurrency",
            "2",
            "--per-provider-concurrency",
            "mock=4,openai=3",
            "--per-provider-concurrency",
            "anthropic=5",
            "--per-model-concurrency",
            "m1=3",
            "--per-provider-rps",
            "mock=500.0,openai=12.5",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    saved = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))["execution"]
    assert saved["min_concurrency"] == 2
    assert saved["per_provider_concurrency"] == {"mock": 4, "openai": 3, "anthropic": 5}
    assert saved["per_model_concurrency"] == {"m1": 3}
    assert saved["per_provider_rps"] == {"mock": 500.0, "openai": 12.5}


# ---------------------------------------------------------------------------
# 20. Graceful cancellation (asyncio CancelledError + Dashboard POST /api/runs/{slug}/cancel) & Resume
# ---------------------------------------------------------------------------
def test_graceful_cancellation_and_dashboard_cancel_endpoint_with_resume(tmp_path: Path) -> None:
    # 20a. Direct asyncio cancellation mid-Stage-1 flushes partial JSONL, marks cancelled, and resumes cleanly
    tasks_file = tmp_path / "cancel_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=4, task_type="open_ended")
    cancel_dir = tmp_path / "direct_cancel_run"
    cfg = load_config_dict(
        {
            "name": "direct-cancel-test",
            "tasks_path": str(tasks_file),
            "conditions": _base_conditions(n_human=3),  # 4 * 4 = 16 trials
            "subjects": [{"id": "s-c", "provider": "mock", "model": "m-c", "family": "fam_s"}],
            "judging": {
                "pairwise_enabled": False,
                "judges": [{"id": "j-c", "provider": "mock", "model": "m-j", "family": "fam_j"}],
            },
            "execution": {
                "repeats": 1,
                "concurrency": 2,
                "permutation_resamples": 40,
                "bootstrap_resamples": 40,
            },
            "output": {"out_dir": str(cancel_dir)},
        },
        config_dir=tmp_path,
    )

    slow_subj = DelayedMockProvider(cfg.subjects[0], delay_s=0.06)

    async def _run_and_cancel_midway() -> None:
        task = asyncio.create_task(
            execute_experiment(
                cfg,
                out_dir=cancel_dir,
                provider_overrides={"s-c": slow_subj},
            )
        )
        # Let ~4 responses finish (2 batches of concurrency=2 at 0.06s), then cancel cleanly
        await asyncio.sleep(0.16)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel_midway())

    prog_cancelled = json.loads((cancel_dir / "progress.json").read_text(encoding="utf-8"))
    assert prog_cancelled["status"] == "cancelled"
    assert prog_cancelled["current_stage"] == "cancelled"
    partial_resps = RunCheckpoint(cancel_dir).load_responses()
    assert 1 <= len(partial_resps) < 16

    # Resume finishes the remaining responses + Stage-2 judgments with zero duplicate lines!
    fast_subj = DelayedMockProvider(cfg.subjects[0], delay_s=0.005)
    fast_judge = DelayedMockProvider(cfg.judging.judges[0], delay_s=0.005)
    asyncio.run(
        execute_experiment(
            cfg,
            out_dir=cancel_dir,
            resume=True,
            provider_overrides={"s-c": fast_subj, "j-c": fast_judge},
        )
    )
    assert len(RunCheckpoint(cancel_dir).load_responses()) == 16
    raw_resp_lines = (cancel_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw_resp_lines) == 16
    assert json.loads((cancel_dir / "progress.json").read_text(encoding="utf-8"))["status"] == "completed"

    # 20b. Dashboard POST /api/runs/{slug}/cancel lifecycle (200 running -> 409 not running, 404 missing, 400 invalid)
    # plus artifact downloads for progress.json & phase_timings.json and secret redaction
    runs_root = tmp_path / "cancel_dash_runs"
    runs_root.mkdir()
    app = create_app(runs_dir=runs_root)
    client = TestClient(app)

    # 404 on unknown run, 400 on invalid slug
    assert client.post("/api/runs/nonexistent-run/cancel").status_code == 404
    assert client.post("/api/runs/bad$slug!/cancel").status_code == 400

    # Launch a slow background run throttled by max_rps=2.0 so it is guaranteed active when we cancel
    many_tasks_file = tmp_path / "dash_slow_tasks.jsonl"
    _write_tasks_jsonl(many_tasks_file, count=6, task_type="open_ended")
    launch_resp = client.post(
        "/api/runs/launch",
        json={
            "run_id": "cancel-me-run",
            "mock": True,
            "concurrency": 2,
            "min_concurrency": 1,
            "per_provider_concurrency": {"mock": 2},
            "per_model_concurrency": {"m-slow": 2},
            "per_provider_rps": {"mock": 2.0},
            "max_rps": 2.0,
            "config": {
                "name": "dash-cancel-run",
                "tasks_path": str(many_tasks_file),
                "conditions": _base_conditions(n_human=3),
                "subjects": [{"id": "s-slow", "provider": "mock", "model": "m-slow", "family": "fam_s"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"repeats": 2, "concurrency": 2},
            },
        },
    )
    assert launch_resp.status_code == 202

    # Wait briefly until subprocess starts and enters running state
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = client.get("/api/runs/cancel-me-run/status").json()
        if st["status"] == "running" and (runs_root / "cancel-me-run" / "config.yaml").exists():
            break
        time.sleep(0.05)

    cancel_resp = client.post("/api/runs/cancel-me-run/cancel")
    assert cancel_resp.status_code == 200
    cancel_payload = cancel_resp.json()
    assert cancel_payload["status"] == "cancelled"
    assert cancel_payload["resumable"] is True

    # Calling cancel again on an already-cancelled run returns 409 Conflict
    second_cancel = client.post("/api/runs/cancel-me-run/cancel")
    assert second_cancel.status_code == 409

    # Status endpoint reflects "cancelled"
    st_after = client.get("/api/runs/cancel-me-run/status").json()
    assert st_after["status"] == "cancelled"

    # Downloading progress.json and phase_timings.json from a completed run works and scrubs secrets
    import shutil

    shutil.copytree(cancel_dir, runs_root / "completed-with-timings")
    for art_name in ("progress.json", "phase_timings.json"):
        dl = client.get(f"/api/runs/completed-with-timings/artifacts/{art_name}")
        assert dl.status_code == 200
        parsed_art = json.loads(dl.text)
        assert parsed_art["status"] == "completed"


# ---------------------------------------------------------------------------
# 21. Exact progress.json & phase_timings.json top-level schemas, bounded O(concurrency) tasks,
#     real subprocess SIGTERM (exit 143) graceful teardown + resume, and dashboard Cancel -> Resume
# ---------------------------------------------------------------------------
def test_exact_progress_and_phase_timings_schemas_and_bounded_worker_pool(tmp_path: Path) -> None:
    from datetime import datetime
    from agent_name_eval.runner import _run_bounded_jobs

    # 21a. Bounded worker pool keeps active asyncio.Task objects at O(max_workers) even for 150 jobs
    peak_active_tasks = 0

    async def _measure_bounded_pool() -> None:
        nonlocal peak_active_tasks
        baseline_tasks = len(asyncio.all_tasks())
        visited: list[int] = []

        async def _worker_fn(idx: int) -> None:
            nonlocal peak_active_tasks
            extra = len(asyncio.all_tasks()) - baseline_tasks
            if extra > peak_active_tasks:
                peak_active_tasks = extra
            await asyncio.sleep(0.002)
            visited.append(idx)

        jobs = [(i,) for i in range(150)]
        await _run_bounded_jobs(jobs, _worker_fn, max_workers=4)
        assert sorted(visited) == list(range(150))

    asyncio.run(_measure_bounded_pool())
    assert 1 <= peak_active_tasks <= 6, (
        f"Expected bounded worker pool to keep extra asyncio.Tasks <= 6 for max_workers=4, got {peak_active_tasks}"
    )

    # 21b. Exact top-level fields on progress.json and phase_timings.json
    tasks_file = tmp_path / "schema_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=2, task_type="open_ended")
    run_dir = tmp_path / "schema_run"
    cfg = load_config_dict(
        {
            "name": "schema-audit-run",
            "tasks_path": str(tasks_file),
            "conditions": _base_conditions(n_human=2),
            "subjects": [{"id": "s-sch", "provider": "mock", "model": "m-s", "family": "fam_s"}],
            "judging": {
                "pairwise_enabled": True,
                "judges": [{"id": "j-sch", "provider": "mock", "model": "m-j", "family": "fam_j"}],
            },
            "execution": {
                "repeats": 1,
                "concurrency": 4,
                "permutation_resamples": 40,
                "bootstrap_resamples": 40,
            },
            "output": {"out_dir": str(run_dir)},
        },
        config_dir=tmp_path,
    )
    asyncio.run(execute_experiment(cfg, out_dir=run_dir))

    prog = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    for req_key in (
        "status",
        "phase",
        "completed",
        "total",
        "failed",
        "in_flight_total",
        "throughput_rps",
        "throttle_events_429",
        "updated_at",
    ):
        assert req_key in prog, f"Missing required key {req_key!r} in progress.json"
    assert prog["status"] == "completed"
    assert prog["phase"] == "completed"
    assert prog["completed"] == prog["total"] == 16  # 6 responses + 10 judgments
    assert prog["failed"] == 0
    assert prog["in_flight_total"] == 0
    assert isinstance(prog["throughput_rps"], float) and prog["throughput_rps"] > 0.0
    assert prog["throttle_events_429"] == 0
    _ = datetime.fromisoformat(prog["updated_at"])

    timings = json.loads((run_dir / "phase_timings.json").read_text(encoding="utf-8"))
    for req_tkey in (
        "phase1_started_at",
        "phase1_finished_at",
        "phase1_wall_s",
        "barrier_passed_at",
        "barrier_verified",
        "phase2_started_at",
        "phase2_finished_at",
        "phase2_wall_s",
        "total_wall_s",
    ):
        assert req_tkey in timings, f"Missing required key {req_tkey!r} in phase_timings.json"
    assert timings["barrier_verified"] is True
    p1_start = datetime.fromisoformat(timings["phase1_started_at"])
    p1_end = datetime.fromisoformat(timings["phase1_finished_at"])
    b_pass = datetime.fromisoformat(timings["barrier_passed_at"])
    p2_start = datetime.fromisoformat(timings["phase2_started_at"])
    p2_end = datetime.fromisoformat(timings["phase2_finished_at"])
    assert p1_start <= p1_end <= b_pass <= p2_start <= p2_end
    assert timings["stage1_end_ts"] <= timings["barrier_passed_ts"] <= timings["stage2_start_ts"]
    assert timings["phase1_wall_s"] >= 0.0
    assert timings["phase2_wall_s"] >= 0.0
    assert timings["total_wall_s"] >= 0.0


def test_real_subprocess_sigterm_exits_143_flushes_jsonl_and_resumes_plus_dashboard_resume(
    tmp_path: Path,
) -> None:
    import signal
    import subprocess
    import sys

    tasks_file = tmp_path / "sigterm_tasks.jsonl"
    _write_tasks_jsonl(tasks_file, count=6, task_type="open_ended")
    run_dir = tmp_path / "sigterm_run"
    cfg_path = tmp_path / "sigterm_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "sigterm-cli-test",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=3),  # 4 * 6 = 24 trials
                "subjects": [{"id": "s-sig", "provider": "mock", "model": "m-sig", "family": "fam_s"}],
                "judging": {
                    "pairwise_enabled": False,
                    "judges": [{"id": "j-sig", "provider": "mock", "model": "m-j", "family": "fam_j"}],
                },
                "execution": {
                    "repeats": 1,
                    "concurrency": 2,
                    "max_rps": 10.0,
                    "permutation_resamples": 40,
                    "bootstrap_resamples": 40,
                },
                "output": {"out_dir": str(run_dir)},
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, "-m", "agent_name_eval.cli", "run", "--config", str(cfg_path), "--out", str(run_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    resp_jsonl = run_dir / "responses.jsonl"
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if resp_jsonl.exists():
            lines_now = [ln for ln in resp_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines_now) >= 2:
                break
        if proc.poll() is not None:
            break
        time.sleep(0.04)

    proc.send_signal(signal.SIGTERM)
    _out, err_text = proc.communicate(timeout=8.0)
    assert proc.returncode == 143, f"Expected POSIX SIGTERM exit code 143, got {proc.returncode} (stderr={err_text!r})"

    # Every written JSONL line must parse cleanly with zero half-written records
    partial_lines = resp_jsonl.read_text(encoding="utf-8").splitlines()
    assert 2 <= len(partial_lines) < 24
    for raw_ln in partial_lines:
        rec = json.loads(raw_ln)
        assert isinstance(rec, dict) and "condition_id" in rec

    prog_after_sigterm = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    assert prog_after_sigterm["status"] == "cancelled"
    assert prog_after_sigterm["phase"] == "cancelled"

    # Resume finishes the remaining trials cleanly with exit code 0 and zero duplicate keys
    rc_resume = cli_main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--out",
            str(run_dir),
            "--resume",
            "--max-rps",
            "5000.0",
        ]
    )
    assert rc_resume == 0
    final_lines = resp_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(final_lines) == 24
    assert len(RunCheckpoint(run_dir).load_responses()) == 24
    assert json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))["status"] == "completed"

    # Dashboard Cancel -> Resume end-to-end integration
    runs_root = tmp_path / "dash_cancel_resume_runs"
    runs_root.mkdir()
    app = create_app(runs_dir=runs_root)
    client = TestClient(app)

    launch = client.post(
        "/api/runs/launch",
        json={
            "run_id": "dash-cr-run",
            "mock": True,
            "concurrency": 2,
            "max_rps": 4.0,
            "config": {
                "name": "dash-cr",
                "tasks_path": str(tasks_file),
                "conditions": _base_conditions(n_human=2),  # 3 * 6 = 18 trials
                "subjects": [{"id": "s-dcr", "provider": "mock", "model": "m-dcr", "family": "fam_s"}],
                "judging": {"pairwise_enabled": False, "judges": []},
                "execution": {"repeats": 1, "concurrency": 2, "permutation_resamples": 20, "bootstrap_resamples": 20},
            },
        },
    )
    assert launch.status_code == 202

    t_dead = time.monotonic() + 6.0
    while time.monotonic() < t_dead:
        st = client.get("/api/runs/dash-cr-run/status").json()
        if st["status"] == "running" and (runs_root / "dash-cr-run" / "config.yaml").exists():
            break
        time.sleep(0.05)

    c_res = client.post("/api/runs/dash-cr-run/cancel")
    assert c_res.status_code == 200
    assert client.get("/api/runs/dash-cr-run/status").json()["status"] == "cancelled"

    # Remove the slow max_rps throttle from saved config.yaml so resume completes quickly
    saved_cfg_path = runs_root / "dash-cr-run" / "config.yaml"
    saved_cfg = yaml.safe_load(saved_cfg_path.read_text(encoding="utf-8"))
    saved_cfg["execution"].pop("max_rps", None)
    saved_cfg_path.write_text(yaml.safe_dump(saved_cfg), encoding="utf-8")

    r_res = client.post("/api/runs/dash-cr-run/resume", json={"mock": True})
    assert r_res.status_code == 202

    t_done = time.monotonic() + 12.0
    final_st = {}
    while time.monotonic() < t_done:
        final_st = client.get("/api/runs/dash-cr-run/status").json()
        if final_st["status"] in ("completed", "failed"):
            break
        time.sleep(0.08)
    assert final_st.get("status") == "completed", f"Expected resumed dashboard run to complete, got {final_st}"



