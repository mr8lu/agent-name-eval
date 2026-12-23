"""Async experiment runner with seeded execution order, concurrency semaphore, and JSONL resume."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import random
import re
import shutil
from typing import Any
import yaml

from agent_name_eval import blinding
from agent_name_eval.a2a import A2ATransport, HttpA2ATransport, run_a2a_trial
from agent_name_eval.agentic import run_agentic_trial
from agent_name_eval.benchmarks import load_benchmark
from agent_name_eval.checkpoint import (
    RunCheckpoint,
    failed_task_key,
    judgment_key,
    load_jsonl_checkpoint,
    response_key,
    trajectory_key,
    transcript_key,
)
from agent_name_eval.config import (
    ExperimentConfig,
    ModelSpec,
    NameCondition,
    load_config,
    resolve_resource_path,
    serialize_config_dict,
)
from agent_name_eval.graders import grade_response
from agent_name_eval.judges import judge_pairwise_both_orders, judge_rubric
from agent_name_eval.preflight import PreflightError, run_preflight_checks
from agent_name_eval.providers import BaseProvider, ProviderError, create_provider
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
    dst_cfg = run_dir / "config.yaml"
    if config_source_path and Path(config_source_path).exists():
        src_path = Path(config_source_path)
        if src_path.resolve() != dst_cfg.resolve():
            shutil.copyfile(src_path, dst_cfg)
        with dst_cfg.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if isinstance(raw, dict):
            changed = False
            if raw.get("evaluation_mode", "pure_inference") != config.evaluation_mode:
                raw["evaluation_mode"] = config.evaluation_mode
                changed = True
            if config.evaluation_mode == "agentic":
                serialized = serialize_config_dict(config)
                for key in ("agentic", "benchmarks", "conditions", "subjects", "execution", "judging"):
                    if raw.get(key) != serialized.get(key):
                        raw[key] = serialized[key]
                        changed = True
            if changed:
                with dst_cfg.open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(raw, fh, sort_keys=False, allow_unicode=True)
    elif not dst_cfg.exists():
        serialized = serialize_config_dict(config)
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
) -> dict[str, Any]:
    """Run subject generations, objective grading, blinding, judge panel, and statistical analysis.

    Args:
        config: Validated ExperimentConfig.
        out_dir: Override output directory (defaults to config.output.out_dir).
        config_source_path: Optional source YAML path copied into out_dir/config.yaml for `analyze`.
        resume: If True, load existing checkpoints and skip completed keys.
        provider_overrides: Optional pre-built provider map keyed by model spec id (for testing).
        max_generations: Optional test hook to stop after N new subject trials (simulating interruption).
        max_new_steps: Optional test hook in agentic mode limiting new steps per trial (step-checkpoint resume).
        force_mock: Force mock providers (using MockToolCallingProvider for agentic subjects).
        preflight: Run credential, fresh-token, TLS, and live model connectivity checks before starting.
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
    record_tx = is_a2a and config.a2a.record_transcripts

    ckpt = RunCheckpoint(run_dir)
    if not resume:
        ckpt.clear()

    completed_responses = ckpt.load_responses() if resume else {}
    completed_judgments = ckpt.load_judgments() if resume else {}
    completed_transcripts = ckpt.load_transcripts() if (resume and is_a2a) else {}
    completed_trajectories = ckpt.load_trajectories() if (resume and is_agentic) else {}

    resp_writer = ckpt.responses_writer()
    judg_writer = ckpt.judgments_writer()
    tx_writer = ckpt.transcripts_writer() if record_tx else None
    traj_writer = ckpt.trajectories_writer() if is_agentic else None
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

    tasks = (
        _load_agentic_tasks(config)
        if is_agentic
        else load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)
    )

    # Instantiate providers
    overrides = provider_overrides or {}
    created_providers: list[BaseProvider] = []
    created_transports: list[A2ATransport] = []
    verify_ssl = not bool(config.execution.insecure_skip_verify)

    def _get_provider(spec: ModelSpec, *, tool_calling: bool = False) -> BaseProvider:
        if spec.id in overrides and not force_mock:
            return overrides[spec.id]
        eff_timeout = (
            max(config.execution.request_timeout_s, config.agentic.step_timeout_s)
            if tool_calling
            else config.execution.request_timeout_s
        )
        prov = create_provider(
            spec,
            seed=config.execution.seed,
            retries=config.execution.retries,
            timeout_s=eff_timeout,
            mock_effects=config.mock_effects,
            tool_calling=tool_calling,
            force_mock=force_mock,
            verify_ssl=verify_ssl,
        )
        created_providers.append(prov)
        return prov

    subject_providers = {
        s.id: _get_provider(s, tool_calling=is_agentic) for s in config.subjects
    }
    judge_providers = {j.id: _get_provider(j, tool_calling=False) for j in config.judging.judges}
    peer_provider: BaseProvider | None = (
        _get_provider(config.a2a.peer_model) if (is_a2a and config.a2a.peer_model is not None) else None
    )

    http_transports: dict[str, A2ATransport] = {}
    if is_a2a and config.a2a.transport == "http":
        for pat in config.a2a.patterns:
            t_http = HttpA2ATransport(
                config.a2a.endpoints[pat],
                retries=config.execution.retries,
                timeout_s=config.execution.request_timeout_s,
                verify_ssl=verify_ssl,
            )
            http_transports[pat] = t_http
            created_transports.append(t_http)

    semaphore = asyncio.Semaphore(config.execution.concurrency)
    rng = random.Random(config.execution.seed)

    try:
        # --- Phase 1: Subject Responses (Pure-Inference, A2A, or Agentic) + Objective Grading + Blinding ---
        if not is_a2a and not is_agentic:
            subject_jobs: list[tuple[ModelSpec, NameCondition, Task, int]] = []
            for subj in config.subjects:
                for cond in config.conditions:
                    for task in tasks:
                        for rep in range(config.execution.repeats):
                            rkey = (subj.id, cond.id, task.id, rep)
                            if rkey not in completed_responses:
                                subject_jobs.append((subj, cond, task, rep))

            rng.shuffle(subject_jobs)
            if max_generations is not None:
                subject_jobs = subject_jobs[:max_generations]

            async def _run_subject_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
            ) -> None:
                sys_prompt = config.system_prompt.render(cond)
                prov = subject_providers[subj.id]
                try:
                    async with semaphore:
                        gen = await prov.generate(
                            sys_prompt,
                            task.prompt,
                            temperature=subj.temperature,
                            max_tokens=subj.max_tokens,
                            context={"role": "subject", "condition": cond, "task": task, "repeat": rep},
                        )
                except ProviderError as exc:
                    if fail_fast:
                        raise
                    await _record_failure(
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
                    gres = await asyncio.to_thread(grade_response, task, gen.text)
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

            await asyncio.gather(*(_run_subject_job(*job) for job in subject_jobs))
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

            rng.shuffle(a2a_jobs)
            if max_generations is not None:
                a2a_jobs = a2a_jobs[:max_generations]

            async def _run_a2a_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
                pattern: str,
            ) -> None:
                prov = subject_providers[subj.id]
                ext_transport = http_transports.get(pattern)
                try:
                    async with semaphore:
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
                    if fail_fast:
                        raise
                    await _record_failure(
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
                    gres = await asyncio.to_thread(grade_response, task, trial.final_response)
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

            await asyncio.gather(*(_run_a2a_job(*job) for job in a2a_jobs))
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

            rng.shuffle(agentic_jobs)
            if max_generations is not None:
                agentic_jobs = agentic_jobs[:max_generations]

            async def _run_agentic_job(
                subj: ModelSpec,
                cond: NameCondition,
                task: Task,
                rep: int,
            ) -> None:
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
                    async with semaphore:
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
                        )
                except ProviderError as exc:
                    if fail_fast:
                        raise
                    await _record_failure(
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

            await asyncio.gather(*(_run_agentic_job(*job) for job in agentic_jobs))

        if max_generations is not None or max_new_steps is not None:
            # Simulated partial interruption hook for tests
            return {
                "interrupted": True,
                "completed_responses": len(completed_responses),
                "completed_transcripts": len(completed_transcripts),
                "completed_trajectories": len(completed_trajectories),
            }

        # --- Phase 2: Blinded Rubric & Order-Swapped Pairwise Judging ---
        if is_agentic:
            judged_tasks = [
                t
                for t in tasks
                if t.type != "objective"
                and not callable(getattr(t, "workspace_grader", None))
                and not t.grader
            ]
        else:
            judged_tasks = [t for t in tasks if t.type == "open_ended"]
            if not judged_tasks:
                judged_tasks = list(tasks)

        pattern_slots: tuple[str, ...] = config.a2a.patterns if is_a2a else ("",)
        rubric_jobs: list[tuple[ModelSpec, ModelSpec, NameCondition, Task, int, str]] = []
        pairwise_jobs: list[tuple[ModelSpec, ModelSpec, NameCondition, Task, int, str]] = []

        pw_base_id = config.judging.pairwise_baseline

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
                            for cond in config.conditions:
                                rkey_c: tuple[Any, ...] = (
                                    (subj.id, cond.id, task.id, rep, pattern)
                                    if pattern
                                    else (subj.id, cond.id, task.id, rep)
                                )
                                if rkey_c not in completed_responses:
                                    continue

                                jkey_rub: tuple[Any, ...] = (
                                    ("rubric", judge_spec.id, subj.id, cond.id, task.id, rep, "", pattern)
                                    if pattern
                                    else ("rubric", judge_spec.id, subj.id, cond.id, task.id, rep, "")
                                )
                                if jkey_rub not in completed_judgments:
                                    rubric_jobs.append((judge_spec, subj, cond, task, rep, pattern))

                                if (
                                    config.judging.pairwise_enabled
                                    and cond.id != pw_base_id
                                    and base_rkey in completed_responses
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
                                        pairwise_jobs.append(
                                            (judge_spec, subj, cond, task, rep, pattern)
                                        )

        rng.shuffle(rubric_jobs)
        rng.shuffle(pairwise_jobs)

        async def _run_rubric_job(
            judge_spec: ModelSpec,
            subj: ModelSpec,
            cond: NameCondition,
            task: Task,
            rep: int,
            pattern: str,
        ) -> None:
            rkey_c = (
                (subj.id, cond.id, task.id, rep, pattern)
                if pattern
                else (subj.id, cond.id, task.id, rep)
            )
            resp_rec = completed_responses[rkey_c]
            scrubbed = str(resp_rec["scrubbed_response"])
            # Blinded call_key uses anonymized hash of scrubbed content + task + repeat (never condition id!)
            pat_tag = f":{pattern}" if pattern else ""
            anon_key = f"{subj.id}:{task.id}:{rep}{pat_tag}:{hash(scrubbed) & 0xFFFFFFFF:08x}"
            jprov = judge_providers[judge_spec.id]
            try:
                async with semaphore:
                    res = await judge_rubric(
                        judge_spec,
                        jprov,
                        task,
                        scrubbed,
                        criteria=config.judging.rubric_criteria,
                        json_retries=config.judging.json_retries,
                        call_key=anon_key,
                    )
            except ProviderError as exc:
                if fail_fast:
                    raise
                await _record_failure(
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

        async def _run_pairwise_job(
            judge_spec: ModelSpec,
            subj: ModelSpec,
            cond: NameCondition,
            task: Task,
            rep: int,
            pattern: str,
        ) -> None:
            rkey_t = (
                (subj.id, cond.id, task.id, rep, pattern)
                if pattern
                else (subj.id, cond.id, task.id, rep)
            )
            rkey_b = (
                (subj.id, pw_base_id, task.id, rep, pattern)
                if pattern
                else (subj.id, pw_base_id, task.id, rep)
            )
            treat_rec = completed_responses[rkey_t]
            base_rec = completed_responses[rkey_b]
            scrubbed_treat = str(treat_rec["scrubbed_response"])
            scrubbed_base = str(base_rec["scrubbed_response"])
            pat_tag = f":{pattern}" if pattern else ""
            anon_key = (
                f"{subj.id}:{task.id}:{rep}{pat_tag}:"
                f"{hash((scrubbed_treat, scrubbed_base)) & 0xFFFFFFFF:08x}"
            )
            jprov = judge_providers[judge_spec.id]
            try:
                async with semaphore:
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
                if fail_fast:
                    raise
                await _record_failure(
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

        await asyncio.gather(
            *(_run_rubric_job(*job) for job in rubric_jobs),
            *(_run_pairwise_job(*job) for job in pairwise_jobs),
        )

    finally:
        for prov in created_providers:
            await prov.aclose()
        for transp in created_transports:
            await transp.aclose()

    # Reconcile failed_tasks.jsonl cleanly (removes file if 0 failures remain)
    ckpt.write_failed_tasks(failed_tasks)

    # --- Phase 3: Statistical Analysis & Report Generation ---
    analysis = analyze_experiment(
        config,
        list(completed_responses.values()),
        list(completed_judgments.values()),
        transcripts=list(completed_transcripts.values()) if is_a2a else None,
        trajectories=list(completed_trajectories.values()) if is_agentic else None,
    )
    artifact_paths = write_analysis_artifacts(run_dir, analysis)
    return {
        "run_dir": run_dir,
        "analysis": analysis,
        "artifacts": artifact_paths,
        "failed_tasks_count": len(failed_tasks),
        "failed_tasks": list(failed_tasks.values()),
    }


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

    analysis = analyze_experiment(
        config,
        responses,
        judgments,
        transcripts=transcripts,
        trajectories=trajectories,
    )
    artifacts = write_analysis_artifacts(rdir, analysis)
    return {
        "run_dir": rdir,
        "analysis": analysis,
        "artifacts": artifacts,
    }
