"""Async parallel experiment runner with separate concurrency pools, strict two-stage barrier, and JSONL resume."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import shutil
import signal
import threading
from typing import Any, Callable
import yaml

from agent_name_eval import blinding
from agent_name_eval.a2a import A2ATransport, HttpA2ATransport, run_a2a_trial
from agent_name_eval.agentic import run_agentic_trial
from agent_name_eval.benchmarks import load_benchmark
from agent_name_eval.checkpoint import (
    AsyncJsonlWriter,
    RunCheckpoint,
    failed_task_key,
    judgment_key,
    response_key,
    trajectory_key,
    transcript_key,
)
from agent_name_eval.concurrency import (
    ConcurrencyController,
    HttpClientPool,
    ManagedProvider,
    _epoch_to_iso_utc,
    build_execution_config_summary,
)
from agent_name_eval.config import (
    DEFAULT_RUBRIC_CRITERIA,
    RESEARCH_RUBRIC_CRITERIA,
    ExperimentConfig,
    ModelSpec,
    NameCondition,
    load_config,
    resolve_resource_path,
    serialize_config_dict,
)
from agent_name_eval.graders import agrade_response
from agent_name_eval.judges import (
    RESEARCH_RUBRIC_SYSTEM_PROMPT,
    judge_pairwise_both_orders,
    judge_rubric,
)
from agent_name_eval.preflight import PreflightError, run_preflight_checks
from agent_name_eval.providers import BaseProvider, ProviderError, build_ssl_context, create_provider
from agent_name_eval.report import write_analysis_artifacts
from agent_name_eval.stats import analyze_experiment
from agent_name_eval.tasks import Task, load_tasks


def _extract_http_status_code(error_msg: str) -> int | None:
    m = re.search(r"\bHTTP\s+(\d{3})\b", error_msg)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def _persist_run_config_snapshot(
    config: ExperimentConfig,
    run_dir: Path,
    config_source_path: str | Path | None,
) -> None:
    """Persist resolved experiment configuration (including CLI/dashboard overrides) to `<run_dir>/config.yaml`."""
    dst_cfg = run_dir / "config.yaml"
    serialized = serialize_config_dict(config)

    if config_source_path and Path(config_source_path).exists():
        src_path = Path(config_source_path)
        if src_path.resolve() != dst_cfg.resolve():
            shutil.copyfile(src_path, dst_cfg)
        with dst_cfg.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if isinstance(raw, dict):
            changed = False
            sync_keys = [
                "evaluation_mode",
                "conditions",
                "subjects",
                "judging",
                "execution",
            ]
            if config.task_ids is not None:
                sync_keys.append("task_ids")
            if config.evaluation_mode == "a2a":
                sync_keys.append("a2a")
            if config.evaluation_mode == "agentic" or config.benchmarks:
                sync_keys.extend(["agentic", "benchmarks"])
            for key in sync_keys:
                if key in serialized and raw.get(key) != serialized.get(key):
                    raw[key] = serialized[key]
                    changed = True
            if changed:
                with dst_cfg.open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(raw, fh, sort_keys=False, allow_unicode=True)
        return

    if dst_cfg.exists():
        try:
            with dst_cfg.open("r", encoding="utf-8") as fh:
                existing_raw = yaml.safe_load(fh)
        except Exception:
            existing_raw = None
        if isinstance(existing_raw, dict):
            changed = False
            for key in ("evaluation_mode", "execution"):
                if key in serialized and existing_raw.get(key) != serialized.get(key):
                    existing_raw[key] = serialized[key]
                    changed = True
            if changed:
                with dst_cfg.open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(existing_raw, fh, sort_keys=False, allow_unicode=True)
            return

    with dst_cfg.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(serialized, fh, sort_keys=False, allow_unicode=True)


def _load_agentic_tasks(config: ExperimentConfig) -> list[Task]:
    """Load configured benchmark items plus optional built-in tasks for agentic evaluation."""
    tasks: list[Task] = []
    if config.benchmarks:
        for b_cfg in config.benchmarks:
            local_p: Path | None = None
            if b_cfg.local_path:
                local_p = resolve_resource_path(
                    b_cfg.local_path,
                    search_dirs=[config.config_dir, config.config_dir.parent],
                )
            b_items = load_benchmark(
                b_cfg.name,
                split=b_cfg.split,
                limit=b_cfg.sample,
                seed=b_cfg.seed,
                local_path=local_p,
                offline=b_cfg.offline,
                subjects=b_cfg.subjects,
            )
            tasks.extend(b_items)
        if config.task_ids and not config.agentic.include_builtin_tasks:
            allowed_ids = set(config.task_ids)
            filtered = [t for t in tasks if t.id in allowed_ids]
            if filtered:
                tasks = filtered
        if config.agentic.include_builtin_tasks:
            builtin = load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)
            seen_ids = {t.id for t in tasks}
            for bt in builtin:
                if bt.id not in seen_ids:
                    tasks.append(bt)
    else:
        tasks = load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)
    return tasks


def _is_research_task(task: Task) -> bool:
    return task.grader == "research_workspace" or str(getattr(task, "benchmark", "") or "") in {
        "research-arena-offline",
        "research-crypto-notes",
    }


def _compute_judged_tasks(config: ExperimentConfig, tasks: list[Task]) -> list[Task]:
    if config.evaluation_mode == "agentic":
        return [
            t
            for t in tasks
            if (
                _is_research_task(t)
                or (
                    t.type != "objective"
                    and not callable(getattr(t, "workspace_grader", None))
                    and not t.grader
                )
            )
        ]
    judged = [t for t in tasks if t.type == "open_ended"]
    if not judged:
        judged = list(tasks)
    return judged


def _compute_expected_totals(
    config: ExperimentConfig,
    tasks: list[Task],
    judged_tasks: list[Task],
) -> tuple[int, int]:
    is_a2a = config.evaluation_mode == "a2a"
    n_patterns = len(config.a2a.patterns) if is_a2a else 1
    n_conds = len(config.conditions)
    n_reps = config.execution.repeats
    exp_responses = len(config.subjects) * n_conds * len(tasks) * n_reps * n_patterns

    pw_base_id = config.judging.pairwise_baseline
    has_pw_base = config.judging.pairwise_enabled and any(
        c.id == pw_base_id for c in config.conditions
    )
    n_pw_conds = max(0, n_conds - 1) if has_pw_base else 0

    eligible_pairs = 0
    for j in config.judging.judges:
        for s in config.subjects:
            if config.judging.exclude_same_family and j.family == s.family:
                continue
            eligible_pairs += 1

    per_pair_unit = len(judged_tasks) * n_reps * n_patterns
    exp_judgments = eligible_pairs * per_pair_unit * (n_conds + n_pw_conds)
    return exp_responses, exp_judgments


async def _gather_structured(tasks: list[asyncio.Task[Any]]) -> None:
    """Await a list of tasks and deterministically cancel & drain remaining tasks on first error."""
    if not tasks:
        return
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _run_bounded_jobs(
    jobs: Sequence[tuple[Any, ...]],
    job_runner: Callable[..., Coroutine[Any, Any, None]],
    *,
    max_workers: int,
) -> None:
    """Execute pre-shuffled jobs via a bounded worker pool of at most `min(len(jobs), max_workers)` tasks.

    Keeps active `asyncio.Task` objects `O(concurrency)` even for 50,000-trial runs while preserving
    deterministic dispatch order and fail-fast sibling cancellation on unhandled exceptions.
    """
    total = len(jobs)
    if total == 0:
        return
    n_workers = min(total, max(1, int(max_workers)))
    cursor = 0

    async def _worker() -> None:
        nonlocal cursor
        while cursor < total:
            job = jobs[cursor]
            cursor += 1
            await job_runner(*job)

    workers = [asyncio.create_task(_worker()) for _ in range(n_workers)]
    await _gather_structured(workers)


async def _flush_and_close_writers(*writers: AsyncJsonlWriter | None) -> None:
    """Flush and close all active AsyncJsonlWriter instances cleanly."""
    for writer in writers:
        if writer is not None:
            await writer.flush()
            await writer.aclose()


async def run_subject_trials(
    config: ExperimentConfig,
    *,
    ckpt: RunCheckpoint,
    tasks: list[Task],
    controller: ConcurrencyController,
    subject_providers: dict[str, BaseProvider],
    peer_provider: BaseProvider | None,
    http_transports: dict[str, A2ATransport],
    completed_responses: dict[Any, dict[str, Any]],
    completed_transcripts: dict[Any, dict[str, Any]],
    completed_trajectories: dict[Any, dict[str, Any]],
    resume: bool = False,
    max_generations: int | None = None,
    max_new_steps: int | None = None,
    fail_fast: bool = False,
    record_failure: Callable[..., Coroutine[Any, Any, None]] | None = None,
) -> None:
    """Stage 1: Run all subject trials to completion, scrub/grade outputs, and flush/close Stage-1 writers."""
    is_a2a = config.evaluation_mode == "a2a"
    is_agentic = config.evaluation_mode == "agentic"
    record_tx = is_a2a and config.a2a.record_transcripts

    resp_writer = ckpt.responses_writer()
    tx_writer = ckpt.transcripts_writer() if record_tx else None
    traj_writer = ckpt.trajectories_writer() if is_agentic else None
    stage1_rng = random.Random(config.execution.seed)

    controller.mark_stage1_start()
    try:
        if not is_a2a and not is_agentic:
            subject_jobs: list[tuple[ModelSpec, NameCondition, Task, int]] = []
            for subj in config.subjects:
                for cond in config.conditions:
                    for task in tasks:
                        for rep in range(config.execution.repeats):
                            rkey = (subj.id, cond.id, task.id, rep)
                            if rkey not in completed_responses:
                                subject_jobs.append((subj, cond, task, rep))

            stage1_rng.shuffle(subject_jobs)
            if max_generations is not None:
                subject_jobs = subject_jobs[:max_generations]

            async def _run_subject_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
            ) -> None:
                try:
                    sys_prompt = config.system_prompt.render(cond)
                    prov = subject_providers[subj.id]
                    try:
                        gen = await prov.generate(
                            sys_prompt,
                            task.prompt,
                            temperature=subj.temperature,
                            max_tokens=subj.max_tokens,
                            context={"role": "subject", "condition": cond, "task": task, "repeat": rep},
                        )
                    except ProviderError as exc:
                        controller.record_failure()
                        if fail_fast or record_failure is None:
                            raise
                        await record_failure(
                            phase="subject",
                            subject_id=subj.id,
                            condition_id=cond.id,
                            task_id=task.id,
                            repeat=rep,
                            exc=exc,
                        )
                        return

                    scrubbed_text, redactions, flags = blinding.scrub(gen.text, cond)
                    passed: bool | None = None
                    grade_score: float | None = None
                    grade_reason = ""
                    if task.type == "objective":
                        gres = await agrade_response(
                            task,
                            gen.text,
                            subprocess_semaphore=controller.subprocess_sem,
                        )
                        passed = gres.passed
                        grade_score = gres.score
                        grade_reason = gres.reason

                    record: dict[str, Any] = {
                        "subject_id": subj.id,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        "task_id": task.id,
                        "task_type": task.type,
                        "domain": task.domain,
                        "repeat": rep,
                        "system_prompt": sys_prompt,
                        "raw_response": gen.text,
                        "scrubbed_response": scrubbed_text,
                        "redaction_count": len(redactions),
                        "redactions": redactions,
                        "blinding_flags": sorted(flags),
                        "passed": passed,
                        "grade_score": grade_score,
                        "grade_reason": grade_reason,
                        "usage": gen.usage,
                        "latency": round(gen.latency, 6),
                        "raw_model": gen.raw_model,
                    }
                    completed_responses[response_key(record)] = record
                    await resp_writer.append(record)
                    controller.record_response_completed()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    controller.record_failure()
                    raise

            await _run_bounded_jobs(
                subject_jobs,
                _run_subject_job,
                max_workers=max(1, config.execution.effective_subject_concurrency * 2),
            )

        elif is_a2a:
            a2a_jobs: list[tuple[ModelSpec, NameCondition, Task, int, str]] = []
            for pattern in config.a2a.patterns:
                for subj in config.subjects:
                    for cond in config.conditions:
                        for task in tasks:
                            for rep in range(config.execution.repeats):
                                rkey5 = (subj.id, cond.id, task.id, rep, pattern)
                                need_resp = rkey5 not in completed_responses
                                need_tx = record_tx and (rkey5 not in completed_transcripts)
                                if need_resp or need_tx:
                                    a2a_jobs.append((subj, cond, task, rep, pattern))

            stage1_rng.shuffle(a2a_jobs)
            if max_generations is not None:
                a2a_jobs = a2a_jobs[:max_generations]

            a2a_trial_sem = asyncio.Semaphore(config.execution.effective_subject_concurrency)

            async def _run_a2a_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
                pattern: str,
            ) -> None:
                try:
                    prov = subject_providers[subj.id]
                    ext_transport = http_transports.get(pattern)
                    try:
                        async with a2a_trial_sem:
                            trial = await run_a2a_trial(
                                a2a_pattern=pattern,
                                condition=cond,
                                task=task,
                                repeat=rep,
                                system_prompt_cfg=config.system_prompt,
                                subject_spec=subj,
                                subject_provider=prov,
                                peer_spec=config.a2a.peer_model,
                                peer_provider=peer_provider,
                                transport=ext_transport,
                                max_turns=config.a2a.max_turns,
                            )
                    except ProviderError as exc:
                        controller.record_failure()
                        if fail_fast or record_failure is None:
                            raise
                        await record_failure(
                            phase="a2a",
                            subject_id=subj.id,
                            condition_id=cond.id,
                            task_id=task.id,
                            repeat=rep,
                            a2a_pattern=pattern,
                            exc=exc,
                        )
                        return

                    scrubbed_text, redactions, flags = blinding.scrub(trial.final_response, cond)
                    passed: bool | None = None
                    grade_score: float | None = None
                    grade_reason = ""
                    if task.type == "objective":
                        gres = await agrade_response(
                            task,
                            trial.final_response,
                            subprocess_semaphore=controller.subprocess_sem,
                        )
                        passed = gres.passed
                        grade_score = gres.score
                        grade_reason = gres.reason

                    tx_rec: dict[str, Any] = {
                        "subject_id": subj.id,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        "task_id": task.id,
                        "task_type": task.type,
                        "domain": task.domain,
                        "repeat": rep,
                        "a2a_pattern": pattern,
                        "a2a_task_id": trial.a2a_task_id,
                        "a2a_context_id": trial.a2a_context_id,
                        "orchestrator_card": trial.orchestrator_card.to_dict(),
                        "worker_card": trial.worker_card.to_dict(),
                        "turns": [t.to_dict() for t in trial.turns],
                        "handoff_metrics": trial.handoff_metrics.to_dict(),
                        "final_response": trial.final_response,
                    }
                    blinded_tx, tx_reds, tx_flags = blinding.blind_a2a_transcript(tx_rec, cond)
                    tx_rec["blinded_turns"] = blinded_tx["turns"]
                    tx_rec["transcript_redaction_count"] = len(tx_reds)
                    tx_rec["transcript_blinding_flags"] = sorted(tx_flags)

                    tkey = transcript_key(tx_rec)
                    if tkey not in completed_transcripts:
                        completed_transcripts[tkey] = tx_rec
                        if tx_writer is not None:
                            await tx_writer.append(tx_rec)

                    active_sys_prompt = (
                        trial.worker_system_prompt
                        if pattern == "named_worker"
                        else trial.orchestrator_system_prompt
                    )
                    record = {
                        "subject_id": subj.id,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        "task_id": task.id,
                        "task_type": task.type,
                        "domain": task.domain,
                        "repeat": rep,
                        "a2a_pattern": pattern,
                        "system_prompt": active_sys_prompt,
                        "raw_response": trial.final_response,
                        "scrubbed_response": scrubbed_text,
                        "redaction_count": len(redactions),
                        "redactions": redactions,
                        "blinding_flags": sorted(flags),
                        "handoff_metrics": trial.handoff_metrics.to_dict(),
                        "passed": passed,
                        "grade_score": grade_score,
                        "grade_reason": grade_reason,
                        "usage": trial.usage,
                        "latency": round(trial.latency, 6),
                        "raw_model": trial.raw_model,
                    }
                    rkey_rec = response_key(record)
                    if rkey_rec not in completed_responses:
                        completed_responses[rkey_rec] = record
                        await resp_writer.append(record)
                        controller.record_response_completed()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    controller.record_failure()
                    raise

            await _run_bounded_jobs(
                a2a_jobs,
                _run_a2a_job,
                max_workers=max(1, config.execution.effective_subject_concurrency),
            )

        elif is_agentic:
            allowed_tools_set = set(config.agentic.tools)
            agentic_jobs: list[tuple[ModelSpec, NameCondition, Task, int]] = []
            for subj in config.subjects:
                for cond in config.conditions:
                    for task in tasks:
                        for rep in range(config.execution.repeats):
                            rkey = (subj.id, cond.id, task.id, rep)
                            need_resp = rkey not in completed_responses
                            need_traj = rkey not in completed_trajectories
                            if need_resp or need_traj:
                                agentic_jobs.append((subj, cond, task, rep))

            stage1_rng.shuffle(agentic_jobs)
            if max_generations is not None:
                agentic_jobs = agentic_jobs[:max_generations]

            workspace_pool_limit = config.execution.effective_subject_concurrency
            agentic_workspace_sem = asyncio.Semaphore(workspace_pool_limit)

            async def _run_agentic_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
            ) -> None:
                try:
                    sys_prompt = config.system_prompt.render(cond)
                    prov = subject_providers[subj.id]
                    item_tools = getattr(task, "enabled_tools", None) or task.metadata.get("enabled_tools")
                    if item_tools:
                        intersected = tuple(t for t in item_tools if t in allowed_tools_set)
                        trial_tools: tuple[str, ...] = intersected or tuple(config.agentic.tools)
                    else:
                        trial_tools = tuple(config.agentic.tools)

                    step_ckpt_path = (
                        ckpt.step_checkpoint_path(subj.id, cond.id, task.id, rep)
                        if config.agentic.checkpoint_every_step
                        else None
                    )
                    bench_name = str(
                        getattr(task, "benchmark", "")
                        or task.metadata.get("benchmark")
                        or task.domain
                    )

                    try:
                        async with agentic_workspace_sem:
                            trajectory = await run_agentic_trial(
                                prov,
                                task,
                                workspace_dir=None,
                                system_prompt=sys_prompt,
                                condition=cond,
                                run_id=config.name,
                                condition_id=cond.id,
                                benchmark=bench_name,
                                repeat_idx=rep,
                                model=subj.id,
                                max_steps=config.agentic.max_steps,
                                max_tool_calls=config.agentic.max_tool_calls,
                                step_timeout_s=config.agentic.step_timeout_s,
                                wall_time_budget_s=config.agentic.trial_timeout_s,
                                enabled_tools=trial_tools,
                                temperature=subj.temperature,
                                max_tokens=subj.max_tokens,
                                checkpoint_path=step_ckpt_path,
                                resume=resume,
                                max_new_steps=max_new_steps,
                                subprocess_semaphore=controller.subprocess_sem,
                            )
                    except ProviderError as exc:
                        controller.record_failure()
                        if fail_fast or record_failure is None:
                            raise
                        await record_failure(
                            phase="agentic",
                            subject_id=subj.id,
                            condition_id=cond.id,
                            task_id=task.id,
                            repeat=rep,
                            exc=exc,
                        )
                        return

                    if trajectory.get("status") == "paused":
                        return
                    if trajectory.get("status") == "error":
                        controller.record_failure()

                    trajectory["subject_id"] = subj.id
                    trajectory["subject_family"] = subj.family
                    trajectory["repeat"] = rep

                    blinded_traj = blinding.blind_agent_trajectory(
                        trajectory,
                        all_condition_names=config.conditions,
                        condition_metadata=cond,
                    )
                    trajectory["blinded_final_answer"] = blinded_traj.get("final_answer", "")
                    trajectory["blinded_steps"] = blinded_traj.get("steps", [])
                    trajectory["trajectory_redaction_count"] = int(
                        blinded_traj.get("redaction_count", 0)
                    )
                    trajectory["trajectory_blinding_flags"] = list(
                        blinded_traj.get("blinding_flags", [])
                    )

                    tkey = trajectory_key(trajectory)
                    if traj_writer is not None and tkey not in completed_trajectories:
                        completed_trajectories[tkey] = trajectory
                        await traj_writer.append(trajectory)

                    final_ans = str(trajectory.get("final_answer") or "")
                    if _is_research_task(task):
                        scrubbed_text, pkt_audit = blinding.build_blinded_research_evidence_packet(
                            trajectory,
                            condition=cond,
                            subject_identifiers=[subj.id, subj.model, subj.family, subj.provider],
                        )
                        redactions = (
                            [
                                {
                                    "kind": "research_packet_blinding",
                                    "name_redactions": str(pkt_audit["name_redaction_count"]),
                                    "model_redactions": str(pkt_audit["model_redaction_count"]),
                                }
                            ]
                            if (pkt_audit["name_redaction_count"] or pkt_audit["model_redaction_count"])
                            else []
                        )
                        flags = set(pkt_audit.get("blinding_flags", []))
                    else:
                        scrubbed_text, redactions, flags = blinding.scrub(final_ans, cond)
                    metrics_dict = dict(trajectory.get("metrics") or {})
                    grade_info = dict(trajectory.get("grade") or {})
                    is_obj_task = (
                        task.type == "objective"
                        or bool(grade_info)
                        or callable(getattr(task, "workspace_grader", None))
                        or bool(task.grader)
                    )

                    if is_obj_task:
                        obj_score_val: float | None = float(metrics_dict.get("objective_score", 0.0))
                        if "passed" in grade_info:
                            passed_val: bool | None = bool(grade_info["passed"])
                        else:
                            passed_val = bool(obj_score_val >= 1.0 - 1e-9)
                        grade_reason = str(grade_info.get("reason", ""))
                    else:
                        obj_score_val = None
                        passed_val = None
                        grade_reason = ""

                    tokens_in = int(metrics_dict.get("tokens_in", 0))
                    tokens_out = int(metrics_dict.get("tokens_out", 0))
                    wall_time_s = round(float(metrics_dict.get("wall_time_s", 0.0)), 6)
                    usage_dict = {
                        "prompt_tokens": tokens_in,
                        "completion_tokens": tokens_out,
                        "total_tokens": tokens_in + tokens_out,
                    }
                    agentic_meta: dict[str, Any] = {
                        "benchmark": str(trajectory.get("benchmark") or bench_name),
                        "status": str(trajectory.get("status") or ""),
                        "completed": bool(metrics_dict.get("completed", False)),
                        "objective_score": obj_score_val,
                        "steps_used": int(metrics_dict.get("steps_used", 0)),
                        "tool_calls_count": int(metrics_dict.get("tool_calls_count", 0)),
                        "tool_error_count": int(metrics_dict.get("tool_error_count", 0)),
                        "tool_error_recovery_rate": metrics_dict.get("tool_error_recovery_rate"),
                        "verification_calls": int(metrics_dict.get("verification_calls", 0)),
                        "self_corrections": int(metrics_dict.get("self_corrections", 0)),
                        "max_steps_hit": bool(metrics_dict.get("max_steps_hit", False)),
                        "wall_time_s": wall_time_s,
                        "tokens_in": tokens_in,
                        "tokens_out": tokens_out,
                        "phase_turns": dict(metrics_dict.get("phase_turns") or {}),
                        "closed_scientific_loop": bool(metrics_dict.get("closed_scientific_loop", False)),
                        "verified_speedup": metrics_dict.get("verified_speedup"),
                    }

                    record: dict[str, Any] = {
                        "subject_id": subj.id,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        "task_id": task.id,
                        "task_type": "objective" if is_obj_task else task.type,
                        "domain": task.domain,
                        "benchmark": agentic_meta["benchmark"],
                        "repeat": rep,
                        "system_prompt": sys_prompt,
                        "raw_response": final_ans,
                        "scrubbed_response": scrubbed_text,
                        "redaction_count": len(redactions),
                        "redactions": redactions,
                        "blinding_flags": sorted(flags),
                        "passed": passed_val,
                        "grade_score": obj_score_val,
                        "objective_score": obj_score_val,
                        "grade_reason": grade_reason,
                        "usage": usage_dict,
                        "tokens_in": tokens_in,
                        "tokens_out": tokens_out,
                        "latency": wall_time_s,
                        "raw_model": subj.model,
                        "agentic_metrics": agentic_meta,
                        "metadata": agentic_meta,
                    }
                    rkey_rec = response_key(record)
                    if rkey_rec not in completed_responses:
                        completed_responses[rkey_rec] = record
                        await resp_writer.append(record)
                        controller.record_response_completed()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    controller.record_failure()
                    raise

            await _run_bounded_jobs(
                agentic_jobs,
                _run_agentic_job,
                max_workers=max(1, config.execution.effective_subject_concurrency),
            )
    finally:
        await _flush_and_close_writers(resp_writer, tx_writer, traj_writer)

    controller.mark_stage1_end()


async def run_judging(
    config: ExperimentConfig,
    *,
    ckpt: RunCheckpoint,
    judged_tasks: list[Task],
    controller: ConcurrencyController,
    judge_providers: dict[str, BaseProvider],
    completed_responses: dict[Any, dict[str, Any]],
    completed_judgments: dict[Any, dict[str, Any]],
    fail_fast: bool = False,
    record_failure: Callable[..., Coroutine[Any, Any, None]] | None = None,
) -> None:
    """Stage 2: Strictly post-Stage-1 blinded rubric and swapped-order pairwise judging."""
    stage2_start_ts = controller.mark_stage2_start()
    if controller.stage1_end_ts is not None and stage2_start_ts < controller.stage1_end_ts:
        raise RuntimeError(
            f"Two-stage barrier violation: stage2_start_ts ({stage2_start_ts}) < "
            f"stage1_end_ts ({controller.stage1_end_ts})."
        )
    if controller.barrier_passed_ts is not None and stage2_start_ts < controller.barrier_passed_ts:
        raise RuntimeError(
            f"Two-stage barrier violation: stage2_start_ts ({stage2_start_ts}) < "
            f"barrier_passed_ts ({controller.barrier_passed_ts})."
        )

    is_a2a = config.evaluation_mode == "a2a"
    pattern_slots: tuple[str, ...] = config.a2a.patterns if is_a2a else ("",)
    pw_base_id = config.judging.pairwise_baseline
    stage2_rng = random.Random(config.execution.seed ^ 0x5A17)

    judg_writer = ckpt.judgments_writer()

    async def _run_rubric_job(
        judge_spec: ModelSpec,
        subj: ModelSpec,
        cond: NameCondition,
        task: Task,
        rep: int,
        pattern: str,
        scrubbed_text: str,
    ) -> None:
        try:
            pat_tag = f":{pattern}" if pattern else ""
            anon_key = (
                f"{subj.id}:{task.id}:{rep}{pat_tag}:"
                f"{hash(scrubbed_text) & 0xFFFFFFFF:08x}"
            )
            jprov = judge_providers[judge_spec.id]
            try:
                is_res = _is_research_task(task)
                eff_criteria = (
                    RESEARCH_RUBRIC_CRITERIA
                    if is_res and tuple(config.judging.rubric_criteria) == tuple(DEFAULT_RUBRIC_CRITERIA)
                    else config.judging.rubric_criteria
                )
                eff_sys_prompt = RESEARCH_RUBRIC_SYSTEM_PROMPT if is_res else None
                res = await judge_rubric(
                    judge_spec,
                    jprov,
                    task,
                    scrubbed_text,
                    criteria=eff_criteria,
                    json_retries=config.judging.json_retries,
                    call_key=anon_key,
                    system_prompt=eff_sys_prompt,
                )
            except ProviderError as exc:
                controller.record_failure()
                if fail_fast or record_failure is None:
                    raise
                await record_failure(
                    phase="rubric",
                    subject_id=subj.id,
                    judge_id=judge_spec.id,
                    condition_id=cond.id,
                    task_id=task.id,
                    repeat=rep,
                    a2a_pattern=pattern,
                    exc=exc,
                )
                return
            if res.parse_failed:
                controller.record_failure()
            jrec: dict[str, Any] = {
                "kind": "rubric",
                "judge_id": judge_spec.id,
                "judge_family": judge_spec.family,
                "subject_id": subj.id,
                "subject_family": subj.family,
                "condition_id": cond.id,
                "opponent_id": "",
                "task_id": task.id,
                "domain": task.domain,
                "repeat": rep,
                "scores": res.scores,
                "mean_score": None if res.parse_failed else round(res.mean_score, 4),
                "rationale": res.rationale,
                "attempts": res.attempts,
                "parse_failed": res.parse_failed,
                "error": res.error,
            }
            if pattern:
                jrec["a2a_pattern"] = pattern
            completed_judgments[judgment_key(jrec)] = jrec
            await judg_writer.append(jrec)
            controller.record_judgment_completed()
        except asyncio.CancelledError:
            raise
        except Exception:
            controller.record_failure()
            raise

    async def _run_pairwise_job(
        judge_spec: ModelSpec,
        subj: ModelSpec,
        cond: NameCondition,
        task: Task,
        rep: int,
        pattern: str,
        scrubbed_treat: str,
        scrubbed_base: str,
    ) -> None:
        try:
            pat_tag = f":{pattern}" if pattern else ""
            anon_key = (
                f"{subj.id}:{task.id}:{rep}{pat_tag}:"
                f"{hash((scrubbed_treat, scrubbed_base)) & 0xFFFFFFFF:08x}"
            )
            jprov = judge_providers[judge_spec.id]
            try:
                pw = await judge_pairwise_both_orders(
                    judge_spec,
                    jprov,
                    task,
                    scrubbed_treat,
                    scrubbed_base,
                    baseline_id=pw_base_id,
                    json_retries=config.judging.json_retries,
                    call_key=anon_key,
                )
            except ProviderError as exc:
                controller.record_failure()
                if fail_fast or record_failure is None:
                    raise
                await record_failure(
                    phase="pairwise",
                    subject_id=subj.id,
                    judge_id=judge_spec.id,
                    condition_id=cond.id,
                    task_id=task.id,
                    repeat=rep,
                    opponent_id=pw_base_id,
                    a2a_pattern=pattern,
                    exc=exc,
                )
                return
            if pw.parse_failed:
                controller.record_failure()
            jrec: dict[str, Any] = {
                "kind": "pairwise",
                "judge_id": judge_spec.id,
                "judge_family": judge_spec.family,
                "subject_id": subj.id,
                "subject_family": subj.family,
                "condition_id": cond.id,
                "opponent_id": pw_base_id,
                "task_id": task.id,
                "domain": task.domain,
                "repeat": rep,
                "win_score": None if pw.parse_failed else pw.win_score,
                "outcome": pw.outcome,
                "order_inconsistent": pw.order_inconsistent,
                "ab_raw_winner": pw.ab_result.raw_winner,
                "ba_raw_winner": pw.ba_result.raw_winner,
                "ab_attempts": pw.ab_result.attempts,
                "ba_attempts": pw.ba_result.attempts,
                "parse_failed": pw.parse_failed,
                "error": pw.ab_result.error or pw.ba_result.error,
            }
            if pattern:
                jrec["a2a_pattern"] = pattern
            completed_judgments[judgment_key(jrec)] = jrec
            await judg_writer.append(jrec)
            controller.record_judgment_completed()
        except asyncio.CancelledError:
            raise
        except Exception:
            controller.record_failure()
            raise

    try:
        rubric_jobs: list[tuple[ModelSpec, ModelSpec, NameCondition, Task, int, str, str]] = []
        pairwise_jobs: list[
            tuple[ModelSpec, ModelSpec, NameCondition, Task, int, str, str, str]
        ] = []

        for pattern in pattern_slots:
            for judge_spec in config.judging.judges:
                for subj in config.subjects:
                    if config.judging.exclude_same_family and judge_spec.family == subj.family:
                        continue
                    for task in judged_tasks:
                        for rep in range(config.execution.repeats):
                            base_rkey: tuple[Any, ...] = (
                                (subj.id, pw_base_id, task.id, rep, pattern)
                                if pattern
                                else (subj.id, pw_base_id, task.id, rep)
                            )
                            base_rec = completed_responses.get(base_rkey)
                            for cond in config.conditions:
                                rkey_c: tuple[Any, ...] = (
                                    (subj.id, cond.id, task.id, rep, pattern)
                                    if pattern
                                    else (subj.id, cond.id, task.id, rep)
                                )
                                resp_rec = completed_responses.get(rkey_c)
                                if resp_rec is None:
                                    continue
                                scrubbed_c = str(resp_rec["scrubbed_response"])

                                jkey_rub: tuple[Any, ...] = (
                                    (
                                        "rubric",
                                        judge_spec.id,
                                        subj.id,
                                        cond.id,
                                        task.id,
                                        rep,
                                        "",
                                        pattern,
                                    )
                                    if pattern
                                    else (
                                        "rubric",
                                        judge_spec.id,
                                        subj.id,
                                        cond.id,
                                        task.id,
                                        rep,
                                        "",
                                    )
                                )
                                if jkey_rub not in completed_judgments:
                                    rubric_jobs.append(
                                        (judge_spec, subj, cond, task, rep, pattern, scrubbed_c)
                                    )

                                if (
                                    config.judging.pairwise_enabled
                                    and cond.id != pw_base_id
                                    and base_rec is not None
                                ):
                                    jkey_pw: tuple[Any, ...] = (
                                        (
                                            "pairwise",
                                            judge_spec.id,
                                            subj.id,
                                            cond.id,
                                            task.id,
                                            rep,
                                            pw_base_id,
                                            pattern,
                                        )
                                        if pattern
                                        else (
                                            "pairwise",
                                            judge_spec.id,
                                            subj.id,
                                            cond.id,
                                            task.id,
                                            rep,
                                            pw_base_id,
                                        )
                                    )
                                    if jkey_pw not in completed_judgments:
                                        scrubbed_base = str(base_rec["scrubbed_response"])
                                        pairwise_jobs.append(
                                            (
                                                judge_spec,
                                                subj,
                                                cond,
                                                task,
                                                rep,
                                                pattern,
                                                scrubbed_c,
                                                scrubbed_base,
                                            )
                                        )

        stage2_rng.shuffle(rubric_jobs)
        stage2_rng.shuffle(pairwise_jobs)

        combined_stage2_jobs: list[tuple[str, tuple[Any, ...]]] = [
            ("rubric", r_job) for r_job in rubric_jobs
        ] + [
            ("pairwise", pw_job) for pw_job in pairwise_jobs
        ]

        async def _dispatch_judge_job(kind: str, payload: tuple[Any, ...]) -> None:
            if kind == "rubric":
                await _run_rubric_job(*payload)
            else:
                await _run_pairwise_job(*payload)

        await _run_bounded_jobs(
            combined_stage2_jobs,
            _dispatch_judge_job,
            max_workers=max(1, config.execution.effective_judge_concurrency * 2),
        )
    finally:
        await _flush_and_close_writers(judg_writer)

    controller.mark_stage2_end()


async def execute_experiment(
    config: ExperimentConfig,
    *,
    out_dir: str | Path | None = None,
    config_source_path: str | Path | None = None,
    resume: bool = False,
    provider_overrides: dict[str, BaseProvider] | None = None,
    max_generations: int | None = None,
    max_new_steps: int | None = None,
    force_mock: bool = False,
    preflight: bool = True,
    fail_fast: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 (subject trials + grading + blinding), Stage 2 (blinded judging), and Stage 3 (analysis).

    Enforces a strict two-stage barrier: ALL Stage-1 subject trials finish and flush/close their
    checkpoint writers before ANY Stage-2 judge task is created or scheduled.
    """
    run_dir = Path(out_dir or config.output.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_run_config_snapshot(config, run_dir, config_source_path)

    # Pre-flight check for live runs (skipped automatically for mock configs or test provider overrides)
    if preflight and not force_mock and not provider_overrides:
        pf_report = await run_preflight_checks(config)
        if not pf_report.skipped:
            print(pf_report.format_text(), flush=True)
            if not pf_report.ok:
                raise PreflightError(pf_report)

    is_a2a = config.evaluation_mode == "a2a"
    is_agentic = config.evaluation_mode == "agentic"
    simulate_interruption = max_generations is not None or max_new_steps is not None

    ckpt = RunCheckpoint(run_dir)
    if not resume:
        ckpt.clear()
    # Start each invocation with a fresh active failed_tasks map; any task that still
    # fails in this run is recorded immediately and persisted cleanly at completion.
    if ckpt.failed_tasks_path.exists():
        ckpt.failed_tasks_path.unlink()
    failed_tasks_writer = ckpt.failed_tasks_writer()
    failed_tasks: dict[Any, dict[str, Any]] = {}

    async def _record_failure(
        *,
        phase: str,
        subject_id: str,
        condition_id: str,
        task_id: str,
        repeat: int,
        exc: Exception,
        judge_id: str = "",
        opponent_id: str = "",
        a2a_pattern: str = "",
    ) -> None:
        err_text = " ".join(str(exc).split()) or type(exc).__name__
        frec: dict[str, Any] = {
            "phase": phase,
            "subject_id": subject_id,
            "judge_id": judge_id,
            "condition_id": condition_id,
            "task_id": task_id,
            "repeat": int(repeat),
            "opponent_id": opponent_id,
            "a2a_pattern": a2a_pattern,
            "error_type": type(exc).__name__,
            "status_code": _extract_http_status_code(err_text),
            "error": err_text[:500],
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        failed_tasks[failed_task_key(frec)] = frec
        await failed_tasks_writer.append(frec)
        who = f"judge={judge_id} subject={subject_id}" if judge_id else f"subject={subject_id}"
        print(
            f"[FAILED TASK] phase={phase} {who} cond={condition_id} task={task_id} rep={repeat}: {err_text[:240]}",
            flush=True,
        )

    completed_responses = ckpt.load_responses() if resume else {}
    completed_judgments = ckpt.load_judgments() if resume else {}
    completed_transcripts = ckpt.load_transcripts() if (resume and is_a2a) else {}
    completed_trajectories = ckpt.load_trajectories() if (resume and is_agentic) else {}

    tasks = (
        _load_agentic_tasks(config)
        if is_agentic
        else load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)
    )
    judged_tasks = _compute_judged_tasks(config, tasks)
    exp_responses, exp_judgments = _compute_expected_totals(config, tasks, judged_tasks)
    initial_failed = sum(
        1 for traj in completed_trajectories.values() if traj.get("status") == "error"
    ) + sum(1 for jrec in completed_judgments.values() if jrec.get("parse_failed"))

    controller = ConcurrencyController(
        config.execution,
        expected_responses=exp_responses,
        expected_judgments=exp_judgments,
        initial_responses=len(completed_responses),
        initial_judgments=len(completed_judgments),
        initial_failed=initial_failed,
        telemetry_path=ckpt.telemetry_path,
        progress_path=ckpt.progress_path,
        phase_timings_path=ckpt.phase_timings_path,
        progress_callback=progress_callback,
    )
    controller.maybe_flush_telemetry(force=True, status="running")

    overrides = provider_overrides or {}
    created_providers: list[BaseProvider] = []
    created_transports: list[A2ATransport] = []
    verify_ssl = not bool(config.execution.insecure_skip_verify)
    max_pool_ceiling = max(
        config.execution.effective_subject_concurrency,
        config.execution.effective_judge_concurrency,
    )
    ssl_ctx = build_ssl_context(verify_ssl)
    http_pool = HttpClientPool(max_concurrency=max_pool_ceiling, verify_ssl=verify_ssl)

    def _get_managed_provider(
        spec: ModelSpec,
        *,
        role: str,
        tool_calling: bool = False,
    ) -> BaseProvider:
        if spec.id in overrides and not force_mock:
            raw_prov = overrides[spec.id]
        else:
            eff_timeout = (
                max(config.execution.request_timeout_s, config.agentic.step_timeout_s)
                if tool_calling
                else config.execution.request_timeout_s
            )
            eff_provider_name = "mock" if force_mock else spec.provider
            pooled_client = (
                None
                if eff_provider_name == "mock"
                else http_pool.get_client(
                    eff_provider_name,
                    timeout_s=eff_timeout,
                    ssl_context=ssl_ctx,
                )
            )
            raw_prov = create_provider(
                spec,
                seed=config.execution.seed,
                retries=config.execution.retries,
                timeout_s=eff_timeout,
                mock_effects=config.mock_effects,
                http_client=pooled_client,
                tool_calling=tool_calling,
                force_mock=force_mock,
                verify_ssl=verify_ssl,
                max_connections=max_pool_ceiling,
                shared_client=pooled_client is not None,
            )
            created_providers.append(raw_prov)
        return ManagedProvider(
            raw_prov,
            controller=controller,
            role=role,
            spec=spec,
        )

    subject_providers = {
        s.id: _get_managed_provider(s, role="subject", tool_calling=is_agentic)
        for s in config.subjects
    }
    judge_providers = {
        j.id: _get_managed_provider(j, role="judge", tool_calling=False)
        for j in config.judging.judges
    }
    peer_provider: BaseProvider | None = (
        _get_managed_provider(config.a2a.peer_model, role="subject", tool_calling=False)
        if (is_a2a and config.a2a.peer_model is not None)
        else None
    )

    http_transports: dict[str, A2ATransport] = {}
    if is_a2a and config.a2a.transport == "http":
        pooled_a2a_client = http_pool.get_client(
            "a2a_http",
            timeout_s=config.execution.request_timeout_s,
            ssl_context=ssl_ctx,
        )
        for pat in config.a2a.patterns:
            t_http = HttpA2ATransport(
                config.a2a.endpoints[pat],
                retries=config.execution.retries,
                timeout_s=config.execution.request_timeout_s,
                client=pooled_a2a_client,
                verify_ssl=verify_ssl,
                max_connections=config.execution.effective_subject_concurrency,
            )
            http_transports[pat] = t_http
            created_transports.append(t_http)

    loop = asyncio.get_running_loop()
    current_task = asyncio.current_task()
    sigterm_installed = False
    if (
        threading.current_thread() is threading.main_thread()
        and current_task is not None
        and hasattr(signal, "SIGTERM")
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    ):
        sigterm_fired = False

        def _on_sigterm() -> None:
            nonlocal sigterm_fired
            if not sigterm_fired and current_task is not None and not current_task.done():
                sigterm_fired = True
                current_task.cancel()

        try:
            loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
            sigterm_installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            sigterm_installed = False

    try:
        # --- Stage 1: Subject Trials + Objective Grading + Blinding ---
        await run_subject_trials(
            config,
            ckpt=ckpt,
            tasks=tasks,
            controller=controller,
            subject_providers=subject_providers,
            peer_provider=peer_provider,
            http_transports=http_transports,
            completed_responses=completed_responses,
            completed_transcripts=completed_transcripts,
            completed_trajectories=completed_trajectories,
            resume=resume,
            max_generations=max_generations,
            max_new_steps=max_new_steps,
            fail_fast=fail_fast,
            record_failure=_record_failure,
        )

        if simulate_interruption:
            controller.maybe_flush_telemetry(force=True, status="interrupted")
            return {
                "interrupted": True,
                "completed_responses": len(completed_responses),
                "completed_transcripts": len(completed_transcripts),
                "completed_trajectories": len(completed_trajectories),
            }

        # --- Strict Stage-1 -> Stage-2 Barrier ---
        # Stage 1 has completely drained and closed its JSONL writers before Stage 2 begins.
        controller.mark_barrier_passed()

        await run_judging(
            config,
            ckpt=ckpt,
            judged_tasks=judged_tasks,
            controller=controller,
            judge_providers=judge_providers,
            completed_responses=completed_responses,
            completed_judgments=completed_judgments,
            fail_fast=fail_fast,
            record_failure=_record_failure,
        )
    except (asyncio.CancelledError, KeyboardInterrupt):
        controller.maybe_flush_telemetry(force=True, status="cancelled")
        raise
    except BaseException:
        controller.maybe_flush_telemetry(force=True, status="failed")
        raise
    finally:
        if sigterm_installed:
            try:
                loop.remove_signal_handler(signal.SIGTERM)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        await _flush_and_close_writers(failed_tasks_writer)
        for prov in created_providers:
            await prov.aclose()
        for transp in created_transports:
            await transp.aclose()
        await http_pool.aclose()

    # Reconcile failed_tasks.jsonl cleanly (removes file if 0 failures remain)
    ckpt.write_failed_tasks(failed_tasks)

    controller.maybe_flush_telemetry(force=True, status="completed")
    final_telemetry = controller.snapshot(status="completed")

    # --- Stage 3: Statistical Analysis & Report Generation ---
    analysis = analyze_experiment(
        config,
        list(completed_responses.values()),
        list(completed_judgments.values()),
        transcripts=list(completed_transcripts.values()) if is_a2a else None,
        trajectories=list(completed_trajectories.values()) if is_agentic else None,
        execution_telemetry=final_telemetry,
    )
    artifact_paths = write_analysis_artifacts(run_dir, analysis)
    return {
        "run_dir": run_dir,
        "analysis": analysis,
        "artifacts": artifact_paths,
        "execution_telemetry": final_telemetry,
        "failed_tasks_count": len(failed_tasks),
        "failed_tasks": list(failed_tasks.values()),
    }


def _read_json_dict_if_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.is_symlink() or not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return dict(obj) if isinstance(obj, dict) else None
    except Exception:
        return None


def _load_existing_execution_telemetry(
    run_dir: Path,
    *,
    config: ExperimentConfig | None = None,
) -> dict[str, Any] | None:
    """Recover recorded execution_telemetry from phase_timings.json, .concurrency_telemetry.json, progress.json, summary.json, and config.execution."""
    merged: dict[str, Any] = {}

    summary_obj = _read_json_dict_if_safe(run_dir / "summary.json")
    if summary_obj is not None and isinstance(summary_obj.get("execution_telemetry"), dict):
        merged.update(dict(summary_obj["execution_telemetry"]))

    for fname in ("progress.json", ".concurrency_telemetry.json", "phase_timings.json"):
        f_obj = _read_json_dict_if_safe(run_dir / fname)
        if f_obj is not None:
            merged.update(f_obj)

    if config is not None:
        cfg_summary = build_execution_config_summary(config.execution)
        if not isinstance(merged.get("configured_limits"), dict) or not merged.get(
            "configured_limits"
        ):
            merged["configured_limits"] = cfg_summary
        else:
            updated_cfg = dict(cfg_summary)
            updated_cfg.update(merged["configured_limits"])
            merged["configured_limits"] = updated_cfg
        merged["configured"] = merged["configured_limits"]

        if not isinstance(merged.get("effective_limits"), dict) or not merged.get(
            "effective_limits"
        ):
            merged["effective_limits"] = {
                "subject_concurrency": config.execution.effective_subject_concurrency,
                "judge_concurrency": config.execution.effective_judge_concurrency,
                "subprocess_concurrency": config.execution.effective_subprocess_concurrency,
                "per_provider_concurrency": dict(config.execution.per_provider_concurrency),
                "per_model_concurrency": dict(config.execution.per_model_concurrency),
            }
        if "status" not in merged:
            merged["status"] = "offline_analysis"

    if merged:
        if "phase1_started_at" not in merged:
            merged["phase1_started_at"] = _epoch_to_iso_utc(merged.get("stage1_started_epoch"))
        if "phase1_finished_at" not in merged:
            merged["phase1_finished_at"] = _epoch_to_iso_utc(merged.get("stage1_ended_epoch"))
        if "phase1_wall_s" not in merged:
            merged["phase1_wall_s"] = merged.get("stage1_elapsed_s")
        if "barrier_passed_at" not in merged:
            merged["barrier_passed_at"] = _epoch_to_iso_utc(
                merged.get("barrier_passed_epoch") or merged.get("stage1_ended_epoch")
            )
        if "phase2_started_at" not in merged:
            merged["phase2_started_at"] = _epoch_to_iso_utc(merged.get("stage2_started_epoch"))
        if "phase2_finished_at" not in merged:
            merged["phase2_finished_at"] = _epoch_to_iso_utc(merged.get("stage2_ended_epoch"))
        if "phase2_wall_s" not in merged:
            merged["phase2_wall_s"] = merged.get("stage2_elapsed_s")
        if "total_wall_s" not in merged:
            merged["total_wall_s"] = merged.get("elapsed_s")
        if "barrier_verified" not in merged:
            merged["barrier_verified"] = False

    return merged or None


def analyze_run_directory(
    run_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Re-run statistical analysis and regenerate report.md, summary.json, results.csv from checkpoints."""
    rdir = Path(run_dir)
    cfg_file = Path(config_path) if config_path else (rdir / "config.yaml")
    if not cfg_file.exists():
        raise FileNotFoundError(
            f"Config file not found at {cfg_file}. Pass --config or ensure config.yaml exists in {rdir}."
        )
    config = load_config(cfg_file)
    ckpt = RunCheckpoint(rdir)
    responses = list(ckpt.load_responses().values())
    judgments = list(ckpt.load_judgments().values())
    transcripts: list[dict[str, Any]] | None = None
    if ckpt.transcripts_path.exists():
        transcripts = list(ckpt.load_transcripts().values())
    trajectories: list[dict[str, Any]] | None = None
    if ckpt.trajectories_path.exists():
        trajectories = list(ckpt.load_trajectories().values())

    if (trajectories or any(r.get("agentic_metrics") for r in responses)) and config.evaluation_mode != "agentic":
        config = config.with_evaluation_mode("agentic")
    elif (transcripts or any(r.get("a2a_pattern") for r in responses)) and config.evaluation_mode != "a2a":
        config = config.with_evaluation_mode("a2a")

    prior_telemetry = _load_existing_execution_telemetry(rdir, config=config)
    analysis = analyze_experiment(
        config,
        responses,
        judgments,
        transcripts=transcripts,
        trajectories=trajectories,
        execution_telemetry=prior_telemetry,
    )
    artifacts = write_analysis_artifacts(rdir, analysis)
    return {
        "run_dir": rdir,
        "analysis": analysis,
        "artifacts": artifacts,
    }
