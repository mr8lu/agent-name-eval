"""Async experiment runner with seeded execution order, concurrency semaphore, and JSONL resume."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
import shutil
from typing import Any
import yaml

from agent_name_eval import blinding
from agent_name_eval.a2a import A2ATransport, HttpA2ATransport, run_a2a_trial
from agent_name_eval.checkpoint import (
    JsonlCheckpointWriter,
    judgment_key,
    load_jsonl_checkpoint,
    response_key,
    transcript_key,
)
from agent_name_eval.config import ExperimentConfig, ModelSpec, NameCondition, load_config
from agent_name_eval.graders import grade_response
from agent_name_eval.judges import judge_pairwise_both_orders, judge_rubric
from agent_name_eval.providers import BaseProvider, create_provider
from agent_name_eval.report import write_analysis_artifacts
from agent_name_eval.stats import analyze_experiment
from agent_name_eval.tasks import Task, load_tasks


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
        if isinstance(raw, dict) and raw.get("evaluation_mode", "pure_inference") != config.evaluation_mode:
            raw["evaluation_mode"] = config.evaluation_mode
            with dst_cfg.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(raw, fh, sort_keys=False, allow_unicode=True)


async def execute_experiment(
    config: ExperimentConfig,
    *,
    out_dir: str | Path | None = None,
    config_source_path: str | Path | None = None,
    resume: bool = False,
    provider_overrides: dict[str, BaseProvider] | None = None,
    max_generations: int | None = None,
) -> dict[str, Any]:
    """Run subject generations, objective grading, blinding, judge panel, and statistical analysis.

    Args:
        config: Validated ExperimentConfig.
        out_dir: Override output directory (defaults to config.output.out_dir).
        config_source_path: Optional source YAML path copied into out_dir/config.yaml for `analyze`.
        resume: If True, load existing checkpoints and skip completed keys.
        provider_overrides: Optional pre-built provider map keyed by model spec id (for testing).
        max_generations: Optional test hook to stop after N new subject trials (simulating interruption).
    """
    run_dir = Path(out_dir or config.output.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _persist_run_config_snapshot(config, run_dir, config_source_path)

    is_a2a = config.evaluation_mode == "a2a"
    record_tx = is_a2a and config.a2a.record_transcripts

    responses_path = run_dir / "responses.jsonl"
    judgments_path = run_dir / "judgments.jsonl"
    transcripts_path = run_dir / "a2a_transcripts.jsonl"

    if not resume:
        for p in (responses_path, judgments_path, transcripts_path):
            if p.exists():
                p.unlink()

    completed_responses = load_jsonl_checkpoint(responses_path, response_key) if resume else {}
    completed_judgments = load_jsonl_checkpoint(judgments_path, judgment_key) if resume else {}
    completed_transcripts = (
        load_jsonl_checkpoint(transcripts_path, transcript_key)
        if (resume and is_a2a and transcripts_path.exists())
        else {}
    )

    resp_writer = JsonlCheckpointWriter(responses_path)
    judg_writer = JsonlCheckpointWriter(judgments_path)
    tx_writer = JsonlCheckpointWriter(transcripts_path) if record_tx else None

    tasks = load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)

    # Instantiate providers
    overrides = provider_overrides or {}
    created_providers: list[BaseProvider] = []
    created_transports: list[A2ATransport] = []

    def _get_provider(spec: ModelSpec) -> BaseProvider:
        if spec.id in overrides:
            return overrides[spec.id]
        prov = create_provider(
            spec,
            seed=config.execution.seed,
            retries=config.execution.retries,
            timeout_s=config.execution.request_timeout_s,
            mock_effects=config.mock_effects,
        )
        created_providers.append(prov)
        return prov

    subject_providers = {s.id: _get_provider(s) for s in config.subjects}
    judge_providers = {j.id: _get_provider(j) for j in config.judging.judges}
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
            )
            http_transports[pat] = t_http
            created_transports.append(t_http)

    semaphore = asyncio.Semaphore(config.execution.concurrency)
    rng = random.Random(config.execution.seed)

    try:
        # --- Phase 1: Subject Responses (Pure-Inference or A2A) + Objective Grading + Blinding ---
        if not is_a2a:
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
                async with semaphore:
                    gen = await prov.generate(
                        sys_prompt,
                        task.prompt,
                        temperature=subj.temperature,
                        max_tokens=subj.max_tokens,
                        context={"role": "subject", "condition": cond, "task": task, "repeat": rep},
                    )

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
        else:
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

        if max_generations is not None:
            # Simulated partial interruption hook for tests
            return {
                "interrupted": True,
                "completed_responses": len(completed_responses),
                "completed_transcripts": len(completed_transcripts),
            }

        # --- Phase 2: Blinded Rubric & Order-Swapped Pairwise Judging ---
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

    # --- Phase 3: Statistical Analysis & Report Generation ---
    analysis = analyze_experiment(
        config,
        list(completed_responses.values()),
        list(completed_judgments.values()),
        transcripts=list(completed_transcripts.values()) if is_a2a else None,
    )
    artifact_paths = write_analysis_artifacts(run_dir, analysis)
    return {
        "run_dir": run_dir,
        "analysis": analysis,
        "artifacts": artifact_paths,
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
    responses = list(load_jsonl_checkpoint(rdir / "responses.jsonl", response_key).values())
    judgments = list(load_jsonl_checkpoint(rdir / "judgments.jsonl", judgment_key).values())
    tx_path = rdir / "a2a_transcripts.jsonl"
    transcripts: list[dict[str, Any]] | None = None
    if tx_path.exists():
        transcripts = list(load_jsonl_checkpoint(tx_path, transcript_key).values())
    if (transcripts or any(r.get("a2a_pattern") for r in responses)) and config.evaluation_mode != "a2a":
        config = config.with_evaluation_mode("a2a")
    analysis = analyze_experiment(config, responses, judgments, transcripts=transcripts)
    artifacts = write_analysis_artifacts(rdir, analysis)
    return {
        "run_dir": rdir,
        "analysis": analysis,
        "artifacts": artifacts,
    }
