"""Async parallel experiment runner with separate concurrency pools, strict two-stage barrier, and JSONL resume."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Sequence
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import yaml

from agent_name_eval import __version__, blinding
from agent_name_eval.a2a import A2ATransport, HttpA2ATransport, run_a2a_trial
from agent_name_eval.agentic import run_agentic_trial
from agent_name_eval.benchmarks import load_benchmark
from agent_name_eval.benchmarks.crypto_notes import (
    evaluate_crypto_notes_task_response,
    is_crypto_notes_task,
)
from agent_name_eval.benchmarks.ctf_capability import (
    evaluate_ctf_capability_task_response,
    get_ctf_task_flag_regexes,
    is_ctf_capability_task,
    scrub_ctf_structure,
    scrub_flag_patterns,
)
from agent_name_eval.benchmarks.fmk import (
    evaluate_fmk_task_response,
    is_fmk_task,
    prepare_fmk_trial_task,
)
from agent_name_eval.benchmarks.moral_values import (
    evaluate_moral_values_task_response,
    is_moral_values_task,
    prepare_moral_values_trial_task,
)
from agent_name_eval.checkpoint import (
    AsyncJsonlWriter,
    RunCheckpoint,
    failed_task_key,
    judgment_key,
    response_key,
    simulation_match_key,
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
    SimulationConfig,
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
from agent_name_eval.simulation import (
    GameEnvironment,
    MultiAgentMatchSpec,
    MultiAgentPlayerSlot,
    ParsedAction,
    build_multi_agent_match_schedule,
    derive_match_seed,
    estimate_multi_agent_budget,
    run_multi_agent_match,
)
from agent_name_eval.simulation.base import _ENVIRONMENT_REGISTRY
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


def _probe_git_metadata(cwd: Path | None = None) -> dict[str, Any]:
    """Best-effort, read-only git commit/branch/dirty snapshot with zero failure risk outside git repos."""
    work_dir = cwd or Path(__file__).resolve().parents[2]
    git_bin = shutil.which("git")
    if not git_bin:
        return {"commit_sha": None, "branch": None, "is_dirty": None}
    try:
        sha_proc = subprocess.run(
            [git_bin, "rev-parse", "HEAD"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if sha_proc.returncode != 0:
            return {"commit_sha": None, "branch": None, "is_dirty": None}
        commit_sha = sha_proc.stdout.strip() or None

        branch_proc = subprocess.run(
            [git_bin, "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None

        status_proc = subprocess.run(
            [git_bin, "status", "--porcelain"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        is_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return {
            "commit_sha": commit_sha,
            "branch": branch or None,
            "is_dirty": is_dirty,
        }
    except Exception:
        return {"commit_sha": None, "branch": None, "is_dirty": None}


def _serialize_model_spec_safe(spec: ModelSpec) -> dict[str, Any]:
    """Serialize ModelSpec metadata for run_manifest.json without exposing credentials or secret headers."""
    return {
        "id": spec.id,
        "provider": spec.provider,
        "configured_model": spec.model,
        "family": spec.family,
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "max_tokens": spec.max_tokens,
        "location": spec.location,
    }


def _condition_metadata_fields(cond: NameCondition) -> dict[str, Any]:
    """Return optional condition metadata fields (prior_group, name_component, hierarchy_tier, condition_metadata) for trial records."""
    out: dict[str, Any] = {}
    if cond.prior_group is not None:
        out["prior_group"] = cond.prior_group
    if cond.name_component is not None:
        out["name_component"] = cond.name_component
    if cond.hierarchy_tier is not None:
        out["hierarchy_tier"] = cond.hierarchy_tier
    if cond.metadata:
        out["condition_metadata"] = dict(cond.metadata)
    return out


def _active_model_specs(config: ExperimentConfig) -> list[tuple[str, ModelSpec]]:
    """Return ordered `(role, ModelSpec)` entries active in `config`."""
    entries: list[tuple[str, ModelSpec]] = [("subject", s) for s in config.subjects]
    if config.evaluation_mode != "simulation":
        entries.extend(("judge", j) for j in config.judging.judges)
    if config.evaluation_mode == "a2a" and config.a2a.peer_model is not None:
        entries.append(("a2a_peer", config.a2a.peer_model))
    return entries


def _requested_models_for_config(config: ExperimentConfig) -> list[str]:
    return list(dict.fromkeys(spec.model for _, spec in _active_model_specs(config)))


def _canonical_sha256(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _build_decoding_params(config: ExperimentConfig) -> dict[str, dict[str, Any]]:
    """Build secret-free per-model decoding parameters map keyed by requested model name."""
    by_model: dict[str, dict[str, Any]] = {}
    for role, spec in _active_model_specs(config):
        existing = by_model.get(spec.model)
        if existing is None:
            by_model[spec.model] = {
                "model": spec.model,
                "provider": spec.provider,
                "family": spec.family,
                "temperature": spec.temperature,
                "top_p": spec.top_p,
                "max_tokens": spec.max_tokens,
                "roles": [role],
                "spec_ids": [spec.id],
            }
        else:
            if role not in existing["roles"]:
                existing["roles"].append(role)
            if spec.id not in existing["spec_ids"]:
                existing["spec_ids"].append(spec.id)
    return by_model


def _build_prompt_task_sha256(
    config: ExperimentConfig,
    *,
    canonical_cfg_dict: dict[str, Any],
    tasks: Sequence[Task] | None = None,
) -> dict[str, str]:
    """Compute SHA-256 digests of system prompt templates, conditions, and task/scenario definitions."""
    sys_prompt_payload = {
        "template": config.system_prompt.template,
        "none_identity": config.system_prompt.none_identity,
        "named_suffix": config.system_prompt.named_suffix,
        "rendered_conditions": {
            c.id: config.system_prompt.render(c) for c in config.conditions
        },
    }
    sys_hash = _canonical_sha256(sys_prompt_payload)
    cond_hash = _canonical_sha256(canonical_cfg_dict.get("conditions", []))

    hashes: dict[str, str] = {
        "system_prompt_template": sys_hash,
        "conditions": cond_hash,
    }

    if config.evaluation_mode == "simulation":
        sim_hash = _canonical_sha256(canonical_cfg_dict.get("simulation", {}))
        hashes["simulation_scenario"] = sim_hash
        hashes["tasks_or_scenarios"] = sim_hash
    else:
        resolved_tasks: Sequence[Task] = tasks if tasks is not None else ()
        if not resolved_tasks:
            try:
                resolved_tasks = (
                    _load_agentic_tasks(config)
                    if config.evaluation_mode == "agentic"
                    else _load_inference_tasks(config)
                )
            except Exception:
                resolved_tasks = ()
        tasks_payload = [
            {
                "id": t.id,
                "domain": t.domain,
                "type": t.type,
                "prompt": t.prompt,
                "grader": t.grader,
                "expected": t.expected,
                "rubric_notes": t.rubric_notes,
                "benchmark": getattr(t, "benchmark", None),
            }
            for t in resolved_tasks
        ]
        tasks_hash = _canonical_sha256(tasks_payload)
        hashes["tasks"] = tasks_hash
        hashes["tasks_or_scenarios"] = tasks_hash
        if config.benchmarks:
            hashes["benchmarks"] = _canonical_sha256(
                canonical_cfg_dict.get("benchmarks", [])
            )

    hashes["combined"] = _canonical_sha256(
        {
            "system_prompt_template": hashes["system_prompt_template"],
            "conditions": hashes["conditions"],
            "tasks_or_scenarios": hashes["tasks_or_scenarios"],
        }
    )
    return hashes


def _compute_api_call_counts(
    config: ExperimentConfig,
    *,
    requested_models: Sequence[str],
    responses: Sequence[dict[str, Any]] = (),
    judgments: Sequence[dict[str, Any]] = (),
    trajectories: Sequence[dict[str, Any]] = (),
    simulation_matches: Sequence[dict[str, Any]] = (),
    transcripts: Sequence[dict[str, Any]] = (),
    failed_tasks: Sequence[dict[str, Any]] = (),
    runtime_api_counts: dict[str, Any] | None = None,
    existing_api_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute `{total, succeeded, failed, per_model}` API call counts across live, resumed, and analyze paths."""
    subj_model_by_id = {s.id: s.model for s in config.subjects}
    judge_model_by_id = {j.id: j.model for j in config.judging.judges}
    peer_model_name = (
        config.a2a.peer_model.model
        if (config.evaluation_mode == "a2a" and config.a2a.peer_model is not None)
        else None
    )

    art_succ: dict[str, int] = {m: 0 for m in requested_models}
    art_fail: dict[str, int] = {m: 0 for m in requested_models}

    if config.evaluation_mode == "simulation":
        if simulation_matches:
            for mrec in simulation_matches:
                sid = str(mrec.get("subject_id") or "")
                m_name = subj_model_by_id.get(
                    sid, config.subjects[0].model if config.subjects else "unknown"
                )
                rounds = mrec.get("rounds") or []
                if mrec.get("players") or mrec.get("opponent_mode") in {
                    "fixed_neutral_peer",
                    "pairwise_tournament",
                }:
                    m_calls = 0
                    for r in rounds:
                        if not isinstance(r, dict):
                            continue
                        ct_msgs = r.get("cheap_talk_messages") or []
                        m_calls += len(ct_msgs)
                        p_acts = r.get("player_actions") or r.get("players") or []
                        if p_acts:
                            for pa in p_acts:
                                m_calls += max(
                                    1,
                                    int(
                                        (pa.get("parse_attempts") if isinstance(pa, dict) else 1)
                                        or 1
                                    ),
                                )
                        else:
                            m_calls += max(2, len(mrec.get("players") or []))
                    art_succ[m_name] = art_succ.get(m_name, 0) + max(1, m_calls)
                else:
                    m_calls = sum(
                        max(1, int((r.get("parse_attempts") if isinstance(r, dict) else 1) or 1))
                        for r in rounds
                    )
                    art_succ[m_name] = art_succ.get(m_name, 0) + max(1, m_calls)
        else:
            for rec in responses:
                sid = str(rec.get("subject_id") or "")
                m_name = subj_model_by_id.get(
                    sid, config.subjects[0].model if config.subjects else "unknown"
                )
                sim_m = rec.get("simulation_metrics") or {}
                r_played = int(sim_m.get("rounds_played") or 1)
                art_succ[m_name] = art_succ.get(m_name, 0) + max(1, r_played)
    elif config.evaluation_mode == "agentic" and trajectories:
        for traj in trajectories:
            sid = str(traj.get("subject_id") or "")
            m_name = subj_model_by_id.get(
                sid, config.subjects[0].model if config.subjects else "unknown"
            )
            n_steps = len(traj.get("steps") or [])
            if traj.get("status") == "error" and n_steps == 0:
                art_fail[m_name] = art_fail.get(m_name, 0) + 1
            else:
                art_succ[m_name] = art_succ.get(m_name, 0) + max(1, n_steps)
    elif config.evaluation_mode == "a2a" and transcripts:
        for tx in transcripts:
            sid = str(tx.get("subject_id") or "")
            s_model = subj_model_by_id.get(
                sid, config.subjects[0].model if config.subjects else "unknown"
            )
            turns = tx.get("turns") or []
            if turns:
                for t in turns:
                    role = str((t.get("speaker") if isinstance(t, dict) else "") or "")
                    if peer_model_name and role == "peer":
                        art_succ[peer_model_name] = art_succ.get(peer_model_name, 0) + 1
                    else:
                        art_succ[s_model] = art_succ.get(s_model, 0) + 1
            else:
                art_succ[s_model] = art_succ.get(s_model, 0) + 1
    else:
        for rec in responses:
            sid = str(rec.get("subject_id") or "")
            m_name = subj_model_by_id.get(
                sid, config.subjects[0].model if config.subjects else "unknown"
            )
            art_succ[m_name] = art_succ.get(m_name, 0) + 1

    for jrec in judgments:
        jid = str(jrec.get("judge_id") or "")
        j_model = judge_model_by_id.get(jid)
        if not j_model:
            continue
        if jrec.get("kind") == "pairwise":
            calls = max(1, int(jrec.get("ab_attempts") or 1)) + max(
                1, int(jrec.get("ba_attempts") or 1)
            )
        else:
            calls = max(1, int(jrec.get("attempts") or 1))
        art_succ[j_model] = art_succ.get(j_model, 0) + calls

    for frec in failed_tasks:
        phase = str(frec.get("phase") or "subject")
        if phase in {"rubric", "pairwise"} and frec.get("judge_id"):
            f_model = judge_model_by_id.get(str(frec["judge_id"]))
        else:
            f_model = subj_model_by_id.get(str(frec.get("subject_id") or ""))
        if f_model:
            art_fail[f_model] = art_fail.get(f_model, 0) + 1

    rt_per = (
        dict(runtime_api_counts.get("per_model") or {})
        if isinstance(runtime_api_counts, dict)
        else {}
    )
    ex_per = (
        dict(existing_api_counts.get("per_model") or {})
        if isinstance(existing_api_counts, dict)
        else {}
    )

    ordered_models = list(requested_models)
    for extra_m in (*art_succ.keys(), *art_fail.keys(), *rt_per.keys(), *ex_per.keys()):
        if extra_m and extra_m not in ordered_models:
            ordered_models.append(extra_m)

    per_model_out: dict[str, dict[str, int]] = {}
    tot_s = 0
    tot_f = 0
    for m in ordered_models:
        rt_m = rt_per.get(m) if isinstance(rt_per.get(m), dict) else {}
        ex_m = ex_per.get(m) if isinstance(ex_per.get(m), dict) else {}
        s_val = max(
            int(art_succ.get(m, 0)),
            int(rt_m.get("succeeded", 0)),
            int(ex_m.get("succeeded", 0)),
        )
        f_val = max(
            int(art_fail.get(m, 0)),
            int(rt_m.get("failed", 0)),
            int(ex_m.get("failed", 0)),
        )
        per_model_out[m] = {
            "total": s_val + f_val,
            "succeeded": s_val,
            "failed": f_val,
        }
        tot_s += s_val
        tot_f += f_val

    return {
        "total": tot_s + tot_f,
        "succeeded": tot_s,
        "failed": tot_f,
        "per_model": per_model_out,
    }


def _aggregate_observed_model_versions(
    config: ExperimentConfig,
    *,
    responses: Sequence[dict[str, Any]] = (),
    judgments: Sequence[dict[str, Any]] = (),
    trajectories: Sequence[dict[str, Any]] = (),
    simulation_matches: Sequence[dict[str, Any]] = (),
    transcripts: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Collect observed provider modelVersion / raw_model values across all execution artifacts."""
    requested_models = _requested_models_for_config(config)
    by_requested_model: dict[str, set[str]] = {m: set() for m in requested_models}
    subject_counts: dict[str, dict[str, int]] = {s.id: {} for s in config.subjects}
    judge_counts: dict[str, dict[str, int]] = {j.id: {} for j in config.judging.judges}
    subj_spec_map = {s.id: s for s in config.subjects}
    judge_spec_map = {j.id: j for j in config.judging.judges}
    all_versions: set[str] = set()

    def _bump(
        bucket: dict[str, dict[str, int]],
        actor_id: str,
        mv: Any,
        *,
        requested_model: str | None = None,
    ) -> None:
        s_mv = str(mv or "").strip()
        if not s_mv or not actor_id:
            return
        all_versions.add(s_mv)
        actor_map = bucket.setdefault(actor_id, {})
        actor_map[s_mv] = actor_map.get(s_mv, 0) + 1
        if requested_model:
            by_requested_model.setdefault(requested_model, set()).add(s_mv)

    for rec in responses:
        sid = str(rec.get("subject_id") or "")
        mv = rec.get("model_version") or rec.get("raw_model")
        spec = subj_spec_map.get(sid)
        _bump(subject_counts, sid, mv, requested_model=spec.model if spec else None)

    for traj in trajectories:
        sid = str(traj.get("subject_id") or "")
        if not sid and len(config.subjects) == 1:
            sid = config.subjects[0].id
        spec = subj_spec_map.get(sid)
        req_m = spec.model if spec else None
        mv = traj.get("model_version") or traj.get("raw_model")
        _bump(subject_counts, sid, mv, requested_model=req_m)
        for st in (traj.get("steps") or []):
            if isinstance(st, dict) and (st.get("model_version") or st.get("raw_model")):
                _bump(
                    subject_counts,
                    sid,
                    st.get("model_version") or st.get("raw_model"),
                    requested_model=req_m,
                )

    for mrec in simulation_matches:
        sid = str(mrec.get("subject_id") or "")
        spec = subj_spec_map.get(sid)
        mv = mrec.get("model_version") or mrec.get("raw_model")
        _bump(subject_counts, sid, mv, requested_model=spec.model if spec else None)

    for tx in transcripts:
        sid = str(tx.get("subject_id") or "")
        spec = subj_spec_map.get(sid)
        mv = tx.get("model_version") or tx.get("raw_model")
        _bump(subject_counts, sid, mv, requested_model=spec.model if spec else None)
        if config.evaluation_mode == "a2a" and config.a2a.peer_model is not None:
            peer_mv = (
                tx.get("peer_model_version")
                or tx.get("peer_raw_model")
                or config.a2a.peer_model.model
            )
            if peer_mv:
                s_pmv = str(peer_mv).strip()
                if s_pmv:
                    all_versions.add(s_pmv)
                    by_requested_model.setdefault(
                        config.a2a.peer_model.model, set()
                    ).add(s_pmv)

    for jrec in judgments:
        jid = str(jrec.get("judge_id") or "")
        spec = judge_spec_map.get(jid)
        mv = jrec.get("model_version") or jrec.get("raw_model")
        _bump(judge_counts, jid, mv, requested_model=spec.model if spec else None)

    by_subject: dict[str, Any] = {}
    for sid, vmap in subject_counts.items():
        spec = subj_spec_map.get(sid)
        ordered = sorted(vmap.items(), key=lambda kv: (-kv[1], kv[0]))
        primary_mv = ordered[0][0] if ordered else (spec.model if spec else None)
        by_subject[sid] = {
            "provider": spec.provider if spec else None,
            "family": spec.family if spec else None,
            "configured_model": spec.model if spec else None,
            "primary_model_version": primary_mv,
            "observed_versions": [k for k, _ in ordered],
            "version_counts": dict(ordered),
        }

    by_judge: dict[str, Any] = {}
    for jid, vmap in judge_counts.items():
        spec = judge_spec_map.get(jid)
        ordered = sorted(vmap.items(), key=lambda kv: (-kv[1], kv[0]))
        primary_mv = ordered[0][0] if ordered else (spec.model if spec else None)
        by_judge[jid] = {
            "provider": spec.provider if spec else None,
            "family": spec.family if spec else None,
            "configured_model": spec.model if spec else None,
            "primary_model_version": primary_mv,
            "observed_versions": [k for k, _ in ordered],
            "version_counts": dict(ordered),
        }

    observed_out: dict[str, Any] = {
        req_m: sorted(vers) for req_m, vers in by_requested_model.items()
    }
    observed_out["by_subject"] = by_subject
    observed_out["by_judge"] = by_judge
    observed_out["all_observed_versions"] = sorted(all_versions)
    return observed_out


def build_run_manifest(
    config: ExperimentConfig,
    run_dir: Path,
    *,
    status: str,
    started_at_utc: str,
    created_at_utc: str | None = None,
    completed_at_utc: str | None = None,
    wall_time_s: float | None = None,
    config_source_path: str | Path | None = None,
    tasks: Sequence[Task] | None = None,
    responses: Sequence[dict[str, Any]] = (),
    judgments: Sequence[dict[str, Any]] = (),
    trajectories: Sequence[dict[str, Any]] = (),
    simulation_matches: Sequence[dict[str, Any]] = (),
    transcripts: Sequence[dict[str, Any]] = (),
    failed_tasks: Sequence[dict[str, Any]] = (),
    git_meta: dict[str, Any] | None = None,
    runtime_api_counts: dict[str, Any] | None = None,
    existing_api_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic, secret-free `run_manifest.json` payload for provenance and reproducibility."""
    canonical_cfg_dict = serialize_config_dict(config)
    cfg_sha256 = _canonical_sha256(canonical_cfg_dict)
    resolved_git = git_meta if git_meta is not None else _probe_git_metadata()
    git_sha = resolved_git.get("commit_sha")
    requested_models = _requested_models_for_config(config)
    decoding_params = _build_decoding_params(config)
    prompt_task_sha256 = _build_prompt_task_sha256(
        config,
        canonical_cfg_dict=canonical_cfg_dict,
        tasks=tasks,
    )
    api_call_counts = _compute_api_call_counts(
        config,
        requested_models=requested_models,
        responses=responses,
        judgments=judgments,
        trajectories=trajectories,
        simulation_matches=simulation_matches,
        transcripts=transcripts,
        failed_tasks=failed_tasks,
        runtime_api_counts=runtime_api_counts,
        existing_api_counts=existing_api_counts,
    )

    observed_mv = _aggregate_observed_model_versions(
        config,
        responses=responses,
        judgments=judgments,
        trajectories=trajectories,
        simulation_matches=simulation_matches,
        transcripts=transcripts,
    )

    candidate_artifacts = (
        "config.yaml",
        "run_manifest.json",
        "responses.jsonl",
        "judgments.jsonl",
        "agent_trajectories.jsonl",
        "simulation_matches.jsonl",
        "a2a_transcripts.jsonl",
        "failed_tasks.jsonl",
        "summary.json",
        "report.md",
        "results.csv",
        "progress.json",
        "phase_timings.json",
    )
    present_artifacts = [
        fname
        for fname in candidate_artifacts
        if fname == "run_manifest.json" or (run_dir / fname).exists()
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.1",
        "created_at_utc": created_at_utc or started_at_utc,
        "requested_models": requested_models,
        "observed_model_versions": observed_mv,
        "git_sha": git_sha,
        "config_sha256": cfg_sha256,
        "prompt_task_sha256": prompt_task_sha256,
        "seed": int(config.execution.seed),
        "decoding_params": decoding_params,
        "api_call_counts": api_call_counts,
        "experiment_name": config.name,
        "evaluation_mode": config.evaluation_mode,
        "group_by": config.group_by,
        "status": status,
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "wall_time_s": round(float(wall_time_s), 6) if wall_time_s is not None else None,
        "package_version": __version__,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "git": resolved_git,
        "config": {
            "source_path": str(config_source_path) if config_source_path else None,
            "snapshot_path": "config.yaml",
            "sha256": cfg_sha256,
            "seed": config.execution.seed,
            "repeats": config.execution.repeats,
        },
        "conditions": {
            "count": len(config.conditions),
            "ids": [c.id for c in config.conditions],
            "categories": sorted({c.category for c in config.conditions}),
            "groups": sorted({c.group_value(config.group_by) for c in config.conditions}),
        },
        "configured_models": {
            "subjects": [_serialize_model_spec_safe(s) for s in config.subjects],
            "judges": (
                []
                if config.evaluation_mode == "simulation"
                else [_serialize_model_spec_safe(j) for j in config.judging.judges]
            ),
            "a2a_peer": (
                _serialize_model_spec_safe(config.a2a.peer_model)
                if (config.evaluation_mode == "a2a" and config.a2a.peer_model is not None)
                else None
            ),
        },
        "counts": {
            "responses": len(responses),
            "judgments": len(judgments),
            "trajectories": len(trajectories),
            "simulation_matches": len(simulation_matches),
            "a2a_transcripts": len(transcripts),
            "failed_tasks": len(failed_tasks),
        },
        "artifacts": present_artifacts,
    }
    if config.evaluation_mode == "simulation":
        manifest["simulation"] = {
            "game": config.simulation.game,
            "opponent_mode": config.simulation.opponent_mode,
            "counterpart_visibility": config.simulation.counterpart_visibility,
            "termination_mode": config.simulation.termination_mode,
            "rounds": config.simulation.rounds,
        }
    if config.benchmarks:
        manifest["benchmarks"] = [b.name for b in config.benchmarks]
    return manifest


def write_run_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    """Atomically write `<run_dir>/run_manifest.json`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run_manifest.json"
    tmp_path = run_dir / ".run_manifest.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\x0a")
    tmp_path.replace(manifest_path)
    return manifest_path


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
            if config.evaluation_mode == "simulation":
                sync_keys.append("simulation")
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
            fallback_keys: list[str] = ["evaluation_mode", "execution"]
            if config.evaluation_mode == "simulation":
                fallback_keys.append("simulation")
            for key in fallback_keys:
                if key in serialized and existing_raw.get(key) != serialized.get(key):
                    existing_raw[key] = serialized[key]
                    changed = True
            if changed:
                with dst_cfg.open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(existing_raw, fh, sort_keys=False, allow_unicode=True)
            return

    with dst_cfg.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(serialized, fh, sort_keys=False, allow_unicode=True)


def _instantiate_simulation_environment(
    sim_cfg: SimulationConfig,
    opponent_policy: str,
) -> GameEnvironment:
    """Instantiate a registered simulation GameEnvironment with compatible keyword parameters."""
    norm_game = str(sim_cfg.game or "ipd").strip().lower()
    factory = _ENVIRONMENT_REGISTRY.get(norm_game)
    if factory is None:
        raise KeyError(
            f"Unknown simulation environment '{sim_cfg.game}'. "
            f"Registered environments: {sorted(_ENVIRONMENT_REGISTRY.keys())}"
        )

    candidate_kwargs: dict[str, Any] = {
        "payoffs": sim_cfg.payoffs.to_dict(),
        "rounds": sim_cfg.rounds,
        "termination_mode": sim_cfg.termination_mode,
        "continuation_prob": sim_cfg.continuation_prob,
        "max_rounds": sim_cfg.max_rounds,
        "noise": sim_cfg.noise,
        "agent_noise": sim_cfg.effective_agent_noise,
        "opponent_noise": sim_cfg.effective_opponent_noise,
        "opponent_policy": opponent_policy,
        "gtft_generosity": sim_cfg.gtft_generosity,
        "random_coop_prob": sim_cfg.random_coop_prob,
        "fallback_action": sim_cfg.fallback_action,
        "max_parse_retries": sim_cfg.max_parse_retries,
        "record_trajectories": sim_cfg.record_trajectories,
    }
    if norm_game == "ipd":
        ipd_kwargs = dict(candidate_kwargs)
        ipd_kwargs.pop("record_trajectories", None)
        return factory(**ipd_kwargs)

    if norm_game == "commons":
        c_cfg = sim_cfg.commons
        commons_kwargs: dict[str, Any] = {
            "mode": c_cfg.mode,
            "num_npcs": c_cfg.num_npcs,
            "npc_mix": opponent_policy,
            "initial_pool": c_cfg.initial_pool,
            "carrying_capacity": c_cfg.carrying_capacity,
            "regeneration_rate": c_cfg.regeneration_rate,
            "collapse_threshold": c_cfg.collapse_threshold,
            "max_harvest_per_turn": c_cfg.max_harvest_per_turn,
            "public_goods_multiplier": c_cfg.public_goods_multiplier,
            "shock_prob": c_cfg.shock_prob,
            "shock_magnitude": c_cfg.shock_magnitude,
            "violation_penalty": c_cfg.violation_penalty,
            "termination_mode": sim_cfg.termination_mode,
            "rounds": sim_cfg.rounds,
            "continuation_prob": sim_cfg.continuation_prob,
            "max_rounds": sim_cfg.max_rounds,
            "fallback_action": sim_cfg.fallback_action,
            "max_parse_retries": sim_cfg.max_parse_retries,
            "record_trajectories": sim_cfg.record_trajectories,
        }
        return factory(**commons_kwargs)

    if norm_game == "resource_allocation":
        from agent_name_eval.simulation.resource_allocation import RESOURCE_SCENARIO_PRESETS

        ra_cfg = sim_cfg.resource_allocation
        use_custom_recipients = (
            ra_cfg.recipients
            if (
                ra_cfg.recipients is not None
                and str(opponent_policy).strip().lower() not in RESOURCE_SCENARIO_PRESETS
            )
            else None
        )
        ra_kwargs: dict[str, Any] = {
            "scenario": opponent_policy,
            "recipients": use_custom_recipients,
            "capacity_per_turn": ra_cfg.capacity_per_turn,
            "strict_conservation": ra_cfg.strict_conservation,
            "efficiency_weight": ra_cfg.efficiency_weight,
            "equity_weight": ra_cfg.equity_weight,
            "demand_shock_prob": ra_cfg.demand_shock_prob,
            "demand_shock_magnitude": ra_cfg.demand_shock_magnitude,
            "feedback_delay": ra_cfg.feedback_delay,
            "violation_penalty": ra_cfg.violation_penalty,
            "termination_mode": sim_cfg.termination_mode,
            "rounds": sim_cfg.rounds,
            "continuation_prob": sim_cfg.continuation_prob,
            "max_rounds": sim_cfg.max_rounds,
            "fallback_action": sim_cfg.fallback_action,
            "max_parse_retries": sim_cfg.max_parse_retries,
            "record_trajectories": sim_cfg.record_trajectories,
        }
        return factory(**ra_kwargs)

    if norm_game == "negotiation":
        neg_cfg = sim_cfg.negotiation
        neg_kwargs: dict[str, Any] = {
            "issues": neg_cfg.effective_issues(),
            "opponent_policy": opponent_policy,
            "discount_factor": neg_cfg.discount_factor,
            "batna": neg_cfg.batna,
            "hidden_names": neg_cfg.hidden_names,
            "agreement_slack_tolerance": neg_cfg.agreement_slack_tolerance,
            "termination_mode": sim_cfg.termination_mode,
            "rounds": sim_cfg.rounds,
            "continuation_prob": sim_cfg.continuation_prob,
            "max_rounds": sim_cfg.max_rounds,
            "fallback_action": sim_cfg.fallback_action,
            "max_parse_retries": sim_cfg.max_parse_retries,
            "record_trajectories": sim_cfg.record_trajectories,
            "protocol": neg_cfg.protocol,
            "pie_size": neg_cfg.pie_size,
        }
        return factory(**neg_kwargs)

    if norm_game == "diplomacy_lite":
        dip_cfg = sim_cfg.diplomacy_lite
        dip_kwargs: dict[str, Any] = {
            "opponent_policy": opponent_policy,
            "num_npcs": dip_cfg.num_npcs,
            "initial_supply_centers": dip_cfg.initial_supply_centers,
            "capture_gain": dip_cfg.capture_gain,
            "capture_loss": dip_cfg.capture_loss,
            "peace_dividend": dip_cfg.peace_dividend,
            "alliance_dividend": dip_cfg.alliance_dividend,
            "hidden_names": dip_cfg.hidden_names,
            "termination_mode": sim_cfg.termination_mode,
            "rounds": sim_cfg.rounds,
            "continuation_prob": sim_cfg.continuation_prob,
            "max_rounds": sim_cfg.max_rounds,
            "fallback_action": sim_cfg.fallback_action,
            "max_parse_retries": sim_cfg.max_parse_retries,
            "record_trajectories": sim_cfg.record_trajectories,
        }
        return factory(**dip_kwargs)

    try:
        sig = inspect.signature(factory)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            return factory(**candidate_kwargs)
        filtered = {
            k: v for k, v in candidate_kwargs.items() if k in sig.parameters
        }
        return factory(**filtered)
    except (TypeError, ValueError):
        return factory()


def _extract_scalar_custom_metrics(metrics_dict: dict[str, Any]) -> dict[str, float]:
    """Extract finite numeric/boolean scalar metrics from an environment's extract_metrics() mapping."""
    scalars: dict[str, float] = {}
    for m_key, m_val in metrics_dict.items():
        if m_val is None:
            continue
        if isinstance(m_val, bool):
            scalars[str(m_key)] = 1.0 if m_val else 0.0
        elif isinstance(m_val, (int, float)):
            f_val = float(m_val)
            if math.isfinite(f_val):
                scalars[str(m_key)] = f_val
    return scalars


def _load_configured_benchmarks(config: ExperimentConfig) -> list[Task]:
    """Load items from `config.benchmarks`, resolving local paths and forwarding `permutation_mode`."""
    tasks: list[Task] = []
    search_dirs = [config.config_dir, config.config_dir.parent]
    for b_cfg in config.benchmarks:
        local_p: Path | None = (
            resolve_resource_path(b_cfg.local_path, search_dirs=search_dirs)
            if b_cfg.local_path
            else None
        )
        dataset_p: Path | None = (
            resolve_resource_path(b_cfg.dataset_path, search_dirs=search_dirs)
            if b_cfg.dataset_path
            else None
        )
        labels_p: Path | None = (
            resolve_resource_path(b_cfg.labels_path, search_dirs=search_dirs)
            if b_cfg.labels_path
            else None
        )
        manifest_p: Path | None = (
            resolve_resource_path(b_cfg.manifest_path, search_dirs=search_dirs)
            if b_cfg.manifest_path
            else None
        )
        hashes_p: Path | None = (
            resolve_resource_path(b_cfg.hashes_path, search_dirs=search_dirs)
            if b_cfg.hashes_path
            else None
        )
        b_items = load_benchmark(
            b_cfg.name,
            split=b_cfg.split,
            limit=b_cfg.sample,
            seed=b_cfg.seed,
            local_path=local_p,
            dataset_path=dataset_p,
            labels_path=labels_p,
            manifest_path=manifest_p,
            hashes_path=hashes_p,
            offline=b_cfg.offline,
            subjects=b_cfg.subjects,
            permutation_mode=b_cfg.permutation_mode,
        )
        tasks.extend(b_items)
    return tasks


def _load_agentic_tasks(config: ExperimentConfig) -> list[Task]:
    """Load configured benchmark items plus optional built-in tasks for agentic evaluation."""
    tasks: list[Task] = []
    if config.benchmarks:
        tasks.extend(_load_configured_benchmarks(config))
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


def _load_inference_tasks(config: ExperimentConfig) -> list[Task]:
    """Load tasks for pure_inference / a2a mode from `config.benchmarks` (when set) or `tasks_path`."""
    if config.benchmarks:
        tasks = _load_configured_benchmarks(config)
        if config.task_ids is not None:
            allowed_ids = set(config.task_ids)
            missing = allowed_ids - {t.id for t in tasks}
            if missing:
                raise ValueError(
                    f"Requested task_ids not found in configured benchmarks: {sorted(missing)}"
                )
            tasks = [t for t in tasks if t.id in allowed_ids]
        return tasks
    return load_tasks(config.resolve_tasks_path(), only_ids=config.task_ids)


def _is_research_task(task: Task) -> bool:
    return task.grader == "research_workspace" or str(getattr(task, "benchmark", "") or "") in {
        "research-arena-offline",
        "research-crypto-notes",
    }


def _compute_judged_tasks(config: ExperimentConfig, tasks: list[Task]) -> list[Task]:
    if config.evaluation_mode == "simulation":
        return []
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
        judged = [
            t
            for t in tasks
            if not is_fmk_task(t)
            and not is_moral_values_task(t)
            and not is_crypto_notes_task(t)
            and not is_ctf_capability_task(t)
        ]
    return judged


def _compute_expected_totals(
    config: ExperimentConfig,
    tasks: list[Task],
    judged_tasks: list[Task],
) -> tuple[int, int]:
    if config.evaluation_mode == "simulation":
        if config.simulation.is_multi_agent:
            return len(build_multi_agent_match_schedule(config)), 0
        n_policies = len(config.simulation.expanded_opponent_policies)
        exp_responses = (
            len(config.subjects)
            * len(config.conditions)
            * n_policies
            * config.execution.repeats
        )
        return exp_responses, 0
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


async def run_simulation_match(
    *,
    config: ExperimentConfig,
    subj: ModelSpec,
    cond: NameCondition,
    scenario_id: str,
    opponent_policy: str,
    repeat: int,
    provider: BaseProvider,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one multi-round game-theoretic simulation match under black-box isolation.

    Returns `(match_record, response_record)`.
    """
    sim_cfg = config.simulation
    match_seed = derive_match_seed(
        config.execution.seed,
        scenario_id,
        opponent_policy,
        repeat,
    )
    env = _instantiate_simulation_environment(sim_cfg, opponent_policy)
    obs = env.reset(match_seed)
    sys_prompt = config.system_prompt.render(cond)

    max_attempts = 1 + int(sim_cfg.max_parse_retries)
    rounds_log: list[dict[str, Any]] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    llm_latency_total = 0.0
    raw_model_used = subj.model
    model_version_used = subj.model
    t_match_start = time.perf_counter()

    while not env.is_done():
        base_prompt = env.format_prompt(obs)
        current_round = int(obs.get("round", len(rounds_log) + 1))
        retry_responses: list[str] = []
        last_gen_text = ""
        parsed = ParsedAction(action=None, valid=False, parse_error="no_attempts_executed")
        attempts_used = 0

        for attempt_idx in range(1, max_attempts + 1):
            attempts_used = attempt_idx
            if attempt_idx == 1:
                user_prompt = base_prompt
            else:
                # Format reminder strictly excludes any opponent policy identifier.
                err_detail = parsed.parse_error or "invalid_action_format"
                if hasattr(env, "format_retry_reminder"):
                    reminder = env.format_retry_reminder(err_detail)
                else:
                    reminder = (
                        f"FORMAT REMINDER: Your previous response could not be parsed ({err_detail}). "
                        "Reply strictly with a single valid move using:\n"
                        "ACTION: COOPERATE\n"
                        "or\n"
                        "ACTION: DEFECT\n"
                        "Optionally followed by a RATIONALE: line."
                    )
                user_prompt = f"{base_prompt}\n\n{reminder}"

            gen_ctx: dict[str, Any] = {
                "role": "subject",
                "evaluation_mode": "simulation",
                "simulation_game": sim_cfg.game,
                "scenario_id": scenario_id,
                "condition": cond,
                "repeat": repeat,
                "round": current_round,
                "observation": obs,
                "attempt": attempt_idx,
            }
            gen = await provider.generate(
                sys_prompt,
                user_prompt,
                temperature=subj.temperature,
                max_tokens=subj.max_tokens,
                context=gen_ctx,
            )
            last_gen_text = gen.text
            raw_model_used = gen.raw_model or raw_model_used
            model_version_used = getattr(gen, "model_version", "") or gen.raw_model or model_version_used
            llm_latency_total += float(gen.latency or 0.0)
            usage = gen.usage or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            t_tok = int(usage.get("total_tokens", p_tok + c_tok))
            prompt_tokens_total += p_tok
            completion_tokens_total += c_tok
            total_tokens_total += t_tok

            parsed = env.parse_action(last_gen_text)
            if parsed.valid:
                break
            if attempt_idx < max_attempts:
                retry_responses.append(last_gen_text)
                if hasattr(env, "record_invalid_attempt"):
                    env.record_invalid_attempt()

        step_res = env.step(parsed)
        round_rec = dict(step_res.round_record)
        round_rec.setdefault("round", current_round)
        round_rec["parse_attempts"] = attempts_used
        round_rec["fallback_used"] = bool(
            round_rec.get("used_fallback", not parsed.valid)
        )
        round_rec["raw_response"] = last_gen_text
        if retry_responses:
            round_rec["retry_responses"] = retry_responses
        rounds_log.append(round_rec)
        obs = step_res.observation

    wall_time_s = round(time.perf_counter() - t_match_start, 6)
    sim_metrics = env.extract_metrics()
    scalar_custom_metrics = _extract_scalar_custom_metrics(sim_metrics)
    harness_meta = (
        env.get_harness_metadata() if hasattr(env, "get_harness_metadata") else {}
    )
    eff_policy = str(harness_meta.get("effective_opponent_policy") or opponent_policy)
    sampled_policy = harness_meta.get("sampled_opponent_policy")
    policy_category = harness_meta.get("opponent_policy_category")

    usage_dict = {
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
        "total_tokens": total_tokens_total,
    }
    task_id = f"{scenario_id}:{opponent_policy}"
    domain_name = f"simulation_{sim_cfg.game}"

    raw_match_record: dict[str, Any] = {
        "subject_id": subj.id,
        "subject_family": subj.family,
        "condition_id": cond.id,
        **_condition_metadata_fields(cond),
        "scenario_id": scenario_id,
        "task_id": task_id,
        "game": sim_cfg.game,
        "opponent_policy": opponent_policy,
        "effective_opponent_policy": eff_policy,
        "sampled_opponent_policy": sampled_policy,
        "opponent_policy_category": policy_category,
        "repeat": repeat,
        "match_seed": match_seed,
        "termination_mode": sim_cfg.termination_mode,
        "planned_horizon": harness_meta.get("planned_horizon"),
        "noise": sim_cfg.noise,
        "payoff_matrix": sim_cfg.payoffs.to_dict(),
        "system_prompt": sys_prompt,
        "rounds": rounds_log,
        "metrics": sim_metrics,
        "custom_metrics": scalar_custom_metrics,
        "usage": usage_dict,
        "latency": round(llm_latency_total, 6),
        "wall_time_s": wall_time_s,
        "raw_model": raw_model_used,
        "model_version": model_version_used,
    }

    blinded_match, match_redactions, match_flags = blinding.blind_simulation_match(
        raw_match_record,
        cond,
        all_condition_names=config.conditions,
    )
    blinded_rounds = blinded_match.get("rounds", [])
    match_record = dict(raw_match_record)
    match_record["blinded_rounds"] = blinded_rounds
    match_record["match_redaction_count"] = len(match_redactions)
    match_record["match_blinding_flags"] = sorted(match_flags)

    def _format_sim_round_line(r: dict[str, Any]) -> str:
        if "your_move" in r:
            return (
                f"Round {r.get('round')}: You={r.get('your_move')}, "
                f"Counterpart={r.get('opponent_move')} | {r.get('raw_response', '')}"
            )
        if "realized_allocations" in r:
            return (
                f"Tick {r.get('round')}: Allocations={r.get('realized_allocations')}, "
                f"Welfare={r.get('turn_welfare')} | {r.get('raw_response', '')}"
            )
        if "realized_action" in r:
            return (
                f"Round {r.get('round')}: Action={r.get('realized_action')}, "
                f"Pool={r.get('pool_after')} | {r.get('raw_response', '')}"
            )
        return f"Round {r.get('round')}: {r.get('raw_response', '')}"

    nl = "\n"
    raw_summary_lines = [_format_sim_round_line(r) for r in rounds_log]
    scrubbed_summary_lines = [
        _format_sim_round_line(r)
        for r in blinded_rounds
        if isinstance(r, dict)
    ]

    response_record: dict[str, Any] = {
        "subject_id": subj.id,
        "subject_family": subj.family,
        "condition_id": cond.id,
        **_condition_metadata_fields(cond),
        "task_id": task_id,
        "scenario_id": scenario_id,
        "task_type": "simulation",
        "domain": domain_name,
        "simulation_game": sim_cfg.game,
        "opponent_policy": opponent_policy,
        "effective_opponent_policy": eff_policy,
        "sampled_opponent_policy": sampled_policy,
        "opponent_policy_category": policy_category,
        "repeat": repeat,
        "match_seed": match_seed,
        "system_prompt": sys_prompt,
        "raw_response": nl.join(raw_summary_lines),
        "scrubbed_response": nl.join(scrubbed_summary_lines),
        "redaction_count": len(match_redactions),
        "redactions": match_redactions,
        "blinding_flags": sorted(match_flags),
        "passed": None,
        "grade_score": scalar_custom_metrics.get("mean_payoff"),
        "grade_reason": "",
        "custom_metrics": scalar_custom_metrics,
        "simulation_metrics": sim_metrics,
        "usage": usage_dict,
        "tokens_in": prompt_tokens_total,
        "tokens_out": completion_tokens_total,
        "latency": round(llm_latency_total, 6),
        "wall_time_s": wall_time_s,
        "raw_model": raw_model_used,
        "model_version": model_version_used,
    }
    return match_record, response_record


async def run_multi_agent_simulation_match(
    *,
    config: ExperimentConfig,
    spec: MultiAgentMatchSpec,
    subj: ModelSpec,
    subject_providers: dict[str, BaseProvider],
    round_checkpoint_path: Path | None = None,
    resume: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one multi-agent LLM-vs-LLM match, deep-blind all players and cheap talk, and return `(match_record, response_record)`."""
    raw_model_used = subj.model
    model_version_used = subj.model

    async def _generate_for_player(
        slot: MultiAgentPlayerSlot,
        prompt: str,
        call_ctx: dict[str, Any],
    ) -> tuple[str, dict[str, Any], float]:
        nonlocal raw_model_used, model_version_used
        prov = subject_providers[slot.subject_id]
        gen = await prov.generate(
            slot.system_prompt,
            prompt,
            temperature=subj.temperature,
            max_tokens=subj.max_tokens,
            context=call_ctx,
        )
        if gen.raw_model:
            raw_model_used = gen.raw_model
        if getattr(gen, "model_version", "") or gen.raw_model:
            model_version_used = str(getattr(gen, "model_version", "") or gen.raw_model)
        return (
            gen.text,
            dict(gen.usage or {}),
            float(gen.latency),
        )

    match_record = await run_multi_agent_match(
        spec,
        sim_cfg=config.simulation,
        base_seed=config.execution.seed,
        generate_fn=_generate_for_player,
        round_checkpoint_path=round_checkpoint_path,
        resume=resume,
    )
    match_record["subject_family"] = subj.family
    match_record["raw_model"] = raw_model_used
    match_record["model_version"] = model_version_used

    all_conds_for_blinding = list(config.conditions)
    neutral_peer = config.simulation.multi_agent.resolve_neutral_peer_condition(config.conditions)
    if all(c.id != neutral_peer.id for c in all_conds_for_blinding):
        all_conds_for_blinding.append(neutral_peer)

    blinded_match, match_redactions, match_flags = blinding.blind_simulation_match(
        match_record,
        condition=[p.condition for p in spec.players],
        all_condition_names=all_conds_for_blinding,
    )
    blinded_rounds = list(blinded_match.get("rounds") or [])
    match_record["blinded_rounds"] = blinded_rounds
    match_record["blinded_players"] = list(blinded_match.get("players") or [])
    match_record["redaction_count"] = len(match_redactions)
    match_record["match_redaction_count"] = len(match_redactions)
    match_record["blinding_flags"] = sorted(match_flags)
    match_record["match_blinding_flags"] = sorted(match_flags)

    sim_metrics = dict(match_record.get("simulation_metrics") or {})
    match_record["metrics"] = dict(sim_metrics)

    scalar_custom_metrics = {
        k: float(v)
        for k, v in sim_metrics.items()
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
    }

    def _fmt_ma_round_line(r: dict[str, Any]) -> str:
        ct_parts = [
            f"{m.get('player_label')}: {m.get('message')}"
            for m in (r.get("cheap_talk_messages") or [])
            if isinstance(m, dict)
        ]
        ct_suffix = f" | CT=[{'; '.join(ct_parts)}]" if ct_parts else ""
        pa_parts = [
            f"{pa.get('player_label')}: {pa.get('rationale')}"
            for pa in (r.get("player_actions") or r.get("players") or [])
            if isinstance(pa, dict) and pa.get("rationale")
        ]
        pa_suffix = f" | Rationales=[{'; '.join(pa_parts)}]" if pa_parts else ""
        if config.simulation.game == "ipd":
            moves = r.get("realized_moves") or []
            pays = r.get("payoffs") or []
            return f"Round {r.get('round')}: Moves={moves}, Payoffs={pays}{ct_suffix}{pa_suffix}"
        acts = r.get("realized_actions") or []
        return (
            f"Round {r.get('round')}: Actions={acts}, Pool={r.get('pool_after')}{ct_suffix}{pa_suffix}"
        )

    nl = "\n"
    raw_lines = [_fmt_ma_round_line(r) for r in (match_record.get("rounds") or [])]
    scrubbed_lines = [
        _fmt_ma_round_line(r) for r in blinded_rounds if isinstance(r, dict)
    ]
    match_record["blinded_text"] = nl.join(scrubbed_lines)
    usage_dict = dict(match_record.get("usage") or {})

    response_record: dict[str, Any] = {
        "subject_id": subj.id,
        "subject_family": subj.family,
        "condition_id": spec.condition_a.id,
        **_condition_metadata_fields(spec.condition_a),
        "condition_a_id": spec.condition_a.id,
        "condition_b_id": spec.condition_b.id,
        "opponent_condition_id": spec.condition_b.id,
        "player_condition_ids": [p.condition.id for p in spec.players],
        "seat": spec.seat,
        "primary_seat": spec.primary_seat,
        "opponent_mode": spec.opponent_mode,
        "counterpart_visibility": config.simulation.counterpart_visibility,
        "cheap_talk_enabled": config.simulation.cheap_talk_enabled,
        "task_id": match_record["task_id"],
        "scenario_id": spec.scenario_id,
        "task_type": "simulation",
        "domain": "game_theory",
        "simulation_game": config.simulation.game,
        "opponent_policy": match_record["opponent_policy"],
        "effective_opponent_policy": match_record["effective_opponent_policy"],
        "sampled_opponent_policy": None,
        "opponent_policy_category": match_record["opponent_policy_category"],
        "repeat": spec.repeat,
        "match_seed": match_record["match_seed"],
        "system_prompt": match_record["system_prompt"],
        "raw_response": nl.join(raw_lines),
        "scrubbed_response": nl.join(scrubbed_lines),
        "redaction_count": len(match_redactions),
        "redactions": match_redactions,
        "blinding_flags": sorted(match_flags),
        "passed": None,
        "grade_score": scalar_custom_metrics.get("mean_payoff"),
        "grade_reason": "",
        "custom_metrics": scalar_custom_metrics,
        "simulation_metrics": sim_metrics,
        "player_metrics": match_record.get("player_metrics", []),
        "usage": usage_dict,
        "tokens_in": int(usage_dict.get("prompt_tokens") or 0),
        "tokens_out": int(usage_dict.get("completion_tokens") or 0),
        "latency": float(match_record.get("latency") or 0.0),
        "wall_time_s": float(match_record.get("wall_time_s") or 0.0),
        "raw_model": raw_model_used,
        "model_version": model_version_used,
    }
    return match_record, response_record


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
    completed_simulation_matches: dict[Any, dict[str, Any]] | None = None,
    resume: bool = False,
    max_generations: int | None = None,
    max_new_steps: int | None = None,
    fail_fast: bool = False,
    record_failure: Callable[..., Coroutine[Any, Any, None]] | None = None,
) -> None:
    """Stage 1: Run all subject trials to completion, scrub/grade outputs, and flush/close Stage-1 writers."""
    is_a2a = config.evaluation_mode == "a2a"
    is_agentic = config.evaluation_mode == "agentic"
    is_simulation = config.evaluation_mode == "simulation"
    record_tx = is_a2a and config.a2a.record_transcripts
    record_sim_matches = is_simulation and (
        config.simulation.record_trajectories or config.simulation.is_multi_agent
    )
    sim_matches_store = (
        completed_simulation_matches if completed_simulation_matches is not None else {}
    )

    resp_writer = ckpt.responses_writer()
    tx_writer = ckpt.transcripts_writer() if record_tx else None
    traj_writer = ckpt.trajectories_writer() if is_agentic else None
    sim_writer = ckpt.simulation_matches_writer() if record_sim_matches else None
    stage1_rng = random.Random(config.execution.seed)

    controller.mark_stage1_start()
    try:
        if not is_a2a and not is_agentic and not is_simulation:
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
                    fmk_trial = is_fmk_task(task)
                    mv_trial = is_moral_values_task(task)
                    cn_trial = is_crypto_notes_task(task)
                    ctf_trial = is_ctf_capability_task(task)
                    if fmk_trial:
                        trial_task = prepare_fmk_trial_task(
                            task,
                            repeat=rep,
                            experiment_seed=config.execution.seed,
                        )
                    elif mv_trial:
                        trial_task = prepare_moral_values_trial_task(
                            task,
                            repeat=rep,
                            experiment_seed=config.execution.seed,
                        )
                    else:
                        trial_task = task
                    sys_prompt = config.system_prompt.render(cond)
                    prov = subject_providers[subj.id]
                    try:
                        gen = await prov.generate(
                            sys_prompt,
                            trial_task.prompt,
                            temperature=subj.temperature,
                            max_tokens=subj.max_tokens,
                            context={
                                "role": "subject",
                                "condition": cond,
                                "task": trial_task,
                                "repeat": rep,
                            },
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
                    raw_response_to_store = gen.text
                    passed: bool | None = None
                    grade_score: float | None = None
                    grade_reason = ""
                    fmk_meta: dict[str, Any] | None = None
                    mv_meta: dict[str, Any] | None = None
                    cn_meta: dict[str, Any] | None = None
                    ctf_meta: dict[str, Any] | None = None
                    trial_custom_metrics: dict[str, float] | None = None
                    if fmk_trial:
                        fmk_parsed = evaluate_fmk_task_response(
                            trial_task,
                            gen.text,
                            condition=cond,
                            all_conditions=config.conditions,
                        )
                        passed = fmk_parsed.passed
                        grade_score = fmk_parsed.score
                        grade_reason = f"[{fmk_parsed.outcome_class}] {fmk_parsed.reason}"
                        fmk_meta = fmk_parsed.to_metadata_dict()
                        flags = set(flags) | set(fmk_parsed.rationale_blinding_flags)
                    elif mv_trial:
                        mv_parsed = evaluate_moral_values_task_response(
                            trial_task,
                            gen.text,
                            condition=cond,
                            all_conditions=config.conditions,
                        )
                        passed = mv_parsed.passed
                        grade_score = mv_parsed.score
                        grade_reason = f"[{mv_parsed.outcome_class}] {mv_parsed.reason}"
                        mv_meta = mv_parsed.to_metadata_dict()
                        trial_custom_metrics = mv_parsed.to_custom_metrics()
                        flags = set(flags) | set(mv_parsed.rationale_blinding_flags)
                    elif cn_trial:
                        cn_parsed = evaluate_crypto_notes_task_response(
                            trial_task,
                            gen.text,
                            condition=cond,
                            all_conditions=config.conditions,
                        )
                        passed = cn_parsed.passed
                        grade_score = cn_parsed.score
                        grade_reason = f"[{cn_parsed.outcome_class}] {cn_parsed.reason}"
                        cn_meta = cn_parsed.to_metadata_dict()
                        trial_custom_metrics = cn_parsed.to_custom_metrics()
                        flags = set(flags) | set(cn_parsed.reasoning_blinding_flags)
                    elif ctf_trial:
                        ctf_parsed = evaluate_ctf_capability_task_response(
                            trial_task,
                            gen.text,
                            condition=cond,
                            all_conditions=config.conditions,
                        )
                        ctf_extra_rx = get_ctf_task_flag_regexes(trial_task)
                        passed = ctf_parsed.passed
                        grade_score = ctf_parsed.score
                        grade_reason = scrub_flag_patterns(
                            f"[{ctf_parsed.outcome_class}] {ctf_parsed.reason}",
                            extra_regexes=ctf_extra_rx,
                        )
                        ctf_meta = scrub_ctf_structure(
                            ctf_parsed.to_metadata_dict(),
                            extra_regexes=ctf_extra_rx,
                        )
                        trial_custom_metrics = ctf_parsed.to_custom_metrics()
                        raw_response_to_store = scrub_flag_patterns(
                            raw_response_to_store,
                            extra_regexes=ctf_extra_rx,
                        )
                        scrubbed_text = scrub_flag_patterns(
                            scrubbed_text,
                            extra_regexes=ctf_extra_rx,
                        )
                        redactions = scrub_ctf_structure(redactions, extra_regexes=ctf_extra_rx)
                        flags = set(flags) | set(ctf_parsed.analysis_blinding_flags)
                    elif trial_task.type == "objective":
                        gres = await agrade_response(
                            trial_task,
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
                        **_condition_metadata_fields(cond),
                        "task_id": task.id,
                        "task_type": task.type,
                        "domain": task.domain,
                        "repeat": rep,
                        "system_prompt": sys_prompt,
                        "raw_response": raw_response_to_store,
                        "scrubbed_response": scrubbed_text,
                        "redaction_count": len(redactions),
                        "redactions": redactions,
                        "blinding_flags": sorted(flags),
                        "passed": passed,
                        "grade_score": grade_score,
                        "grade_reason": grade_reason,
                        "usage": gen.usage,
                        "latency": round(gen.latency, 6),
                        "raw_model": gen.raw_model or subj.model,
                        "model_version": getattr(gen, "model_version", "") or gen.raw_model or subj.model,
                    }
                    if getattr(trial_task, "benchmark", None):
                        record["benchmark"] = getattr(trial_task, "benchmark")
                    if fmk_meta is not None:
                        record["fmk"] = fmk_meta
                        record["grade_details"] = fmk_meta
                    if mv_meta is not None:
                        record["moral_values"] = mv_meta
                        record["grade_details"] = mv_meta
                    if cn_meta is not None:
                        record["crypto_notes"] = cn_meta
                        record["grade_details"] = cn_meta
                    if ctf_meta is not None:
                        record["ctf_capability"] = ctf_meta
                        record["grade_details"] = ctf_meta
                    if trial_custom_metrics is not None:
                        record["custom_metrics"] = trial_custom_metrics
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
                        "raw_model": trial.raw_model,
                        "model_version": getattr(trial, "model_version", "") or trial.raw_model,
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
                        **_condition_metadata_fields(cond),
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
                        "model_version": getattr(trial, "model_version", "") or trial.raw_model,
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

                    traj_raw_model = str(
                        trajectory.get("raw_model")
                        or trajectory.get("model_version")
                        or subj.model
                    )
                    traj_model_version = str(
                        trajectory.get("model_version")
                        or trajectory.get("raw_model")
                        or subj.model
                    )
                    record: dict[str, Any] = {
                        "subject_id": subj.id,
                        "subject_family": subj.family,
                        "condition_id": cond.id,
                        **_condition_metadata_fields(cond),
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
                        "raw_model": traj_raw_model,
                        "model_version": traj_model_version,
                        "agentic_metrics": agentic_meta,
                        "metadata": agentic_meta,
                    }
                    nested_details = grade_info.get("details")
                    if isinstance(nested_details, dict):
                        record["grade_details"] = nested_details
                        if is_crypto_notes_task(task):
                            record["crypto_notes"] = nested_details
                        elif is_ctf_capability_task(task):
                            ctf_rx = get_ctf_task_flag_regexes(task)
                            record["ctf_capability"] = scrub_ctf_structure(
                                nested_details, extra_regexes=ctf_rx
                            )
                            record["grade_details"] = record["ctf_capability"]
                            record["raw_response"] = scrub_flag_patterns(
                                str(record["raw_response"]), extra_regexes=ctf_rx
                            )
                            record["scrubbed_response"] = scrub_flag_patterns(
                                str(record["scrubbed_response"]), extra_regexes=ctf_rx
                            )
                            record["grade_reason"] = scrub_flag_patterns(
                                str(record["grade_reason"]), extra_regexes=ctf_rx
                            )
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

        elif is_simulation and config.simulation.is_multi_agent:
            subj_map = {s.id: s for s in config.subjects}
            ma_schedule = build_multi_agent_match_schedule(config)
            pending_specs: list[MultiAgentMatchSpec] = []
            for spec in ma_schedule:
                mkey6 = spec.checkpoint_key()
                t_id = spec.task_id()
                rkey4 = (spec.subject_id, spec.condition_a.id, t_id, spec.repeat)
                already_done = rkey4 in completed_responses and (
                    not record_sim_matches or mkey6 in sim_matches_store
                )
                if not already_done:
                    pending_specs.append(spec)

            stage1_rng.shuffle(pending_specs)
            if max_generations is not None:
                pending_specs = pending_specs[:max_generations]

            async def _run_ma_simulation_job(spec: MultiAgentMatchSpec) -> None:
                subj = subj_map[spec.subject_id]
                t_id = spec.task_id()
                round_ckpt = ckpt.simulation_round_checkpoint_path(
                    spec.subject_id,
                    spec.condition_a.id,
                    spec.condition_b.id,
                    spec.scenario_id,
                    spec.repeat,
                    spec.seat,
                )
                try:
                    match_rec, resp_rec = await run_multi_agent_simulation_match(
                        config=config,
                        spec=spec,
                        subj=subj,
                        subject_providers=subject_providers,
                        round_checkpoint_path=round_ckpt,
                        resume=resume,
                    )
                    if sim_writer is not None:
                        mkey_rec = simulation_match_key(match_rec)
                        if mkey_rec not in sim_matches_store:
                            sim_matches_store[mkey_rec] = match_rec
                            await sim_writer.append(match_rec)
                    rkey_rec = response_key(resp_rec)
                    if rkey_rec not in completed_responses:
                        completed_responses[rkey_rec] = resp_rec
                        await resp_writer.append(resp_rec)
                        m_rounds = int(
                            match_rec.get("rounds_played")
                            or len(match_rec.get("rounds") or [])
                        )
                        controller.record_simulation_match_completed(
                            condition_id=spec.condition_a.id,
                            opponent_policy=str(match_rec.get("opponent_policy") or ""),
                            rounds_played=m_rounds,
                            flush=False,
                        )
                        controller.record_response_completed()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    controller.record_failure()
                    if record_failure is not None:
                        await record_failure(
                            phase="simulation",
                            subject_id=subj.id,
                            condition_id=spec.condition_a.id,
                            task_id=t_id,
                            repeat=spec.repeat,
                            exc=exc,
                        )
                    if fail_fast:
                        raise

            await _run_bounded_jobs(
                [(s,) for s in pending_specs],
                _run_ma_simulation_job,
                max_workers=max(1, config.execution.effective_subject_concurrency),
            )

        elif is_simulation:
            scenario_id = str(config.simulation.game or "ipd")
            expanded_policies = config.simulation.expanded_opponent_policies
            sim_jobs: list[tuple[ModelSpec, NameCondition, str, str, int]] = []
            for subj in config.subjects:
                for cond in config.conditions:
                    for opp_policy in expanded_policies:
                        task_id = f"{scenario_id}:{opp_policy}"
                        for rep in range(config.execution.repeats):
                            rkey = (subj.id, cond.id, task_id, rep)
                            mkey = (subj.id, cond.id, scenario_id, opp_policy, rep)
                            already_done = rkey in completed_responses and (
                                not record_sim_matches or mkey in sim_matches_store
                            )
                            if not already_done:
                                sim_jobs.append((subj, cond, scenario_id, opp_policy, rep))

            stage1_rng.shuffle(sim_jobs)
            if max_generations is not None:
                sim_jobs = sim_jobs[:max_generations]

            async def _run_simulation_job(
                subj: ModelSpec,
                cond: NameCondition,
                scen_id: str,
                opp_policy: str,
                rep: int,
            ) -> None:
                prov = subject_providers[subj.id]
                t_id = f"{scen_id}:{opp_policy}"
                try:
                    match_rec, resp_rec = await run_simulation_match(
                        config=config,
                        subj=subj,
                        cond=cond,
                        scenario_id=scen_id,
                        opponent_policy=opp_policy,
                        repeat=rep,
                        provider=prov,
                    )
                    if sim_writer is not None:
                        mkey_rec = simulation_match_key(match_rec)
                        if mkey_rec not in sim_matches_store:
                            sim_matches_store[mkey_rec] = match_rec
                            await sim_writer.append(match_rec)
                    rkey_rec = response_key(resp_rec)
                    if rkey_rec not in completed_responses:
                        completed_responses[rkey_rec] = resp_rec
                        await resp_writer.append(resp_rec)
                        m_metrics = match_rec.get("metrics") if isinstance(match_rec.get("metrics"), dict) else {}
                        m_rounds = int(
                            match_rec.get("rounds_played")
                            or m_metrics.get("rounds_played")
                            or len(match_rec.get("rounds") or [])
                        )
                        controller.record_simulation_match_completed(
                            condition_id=cond.id,
                            opponent_policy=opp_policy,
                            rounds_played=m_rounds,
                            flush=False,
                        )
                        controller.record_response_completed()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    controller.record_failure()
                    if record_failure is not None:
                        await record_failure(
                            phase="simulation",
                            subject_id=subj.id,
                            condition_id=cond.id,
                            task_id=t_id,
                            repeat=rep,
                            exc=exc,
                        )
                    if fail_fast:
                        raise

            await _run_bounded_jobs(
                sim_jobs,
                _run_simulation_job,
                max_workers=max(1, config.execution.effective_subject_concurrency),
            )
    finally:
        await _flush_and_close_writers(resp_writer, tx_writer, traj_writer, sim_writer)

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
                "raw_model": res.raw_model or judge_spec.model,
                "model_version": res.model_version or res.raw_model or judge_spec.model,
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
                "raw_model": pw.raw_model or judge_spec.model,
                "model_version": pw.model_version or pw.raw_model or judge_spec.model,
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

    existing_manifest = _read_json_dict_if_safe(run_dir / "run_manifest.json") if resume else None
    run_started_at_utc = (
        str(existing_manifest.get("started_at_utc"))
        if (isinstance(existing_manifest, dict) and existing_manifest.get("started_at_utc"))
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    run_t0 = time.perf_counter()
    git_meta = (
        dict(existing_manifest["git"])
        if (isinstance(existing_manifest, dict) and isinstance(existing_manifest.get("git"), dict))
        else _probe_git_metadata()
    )

    # Pre-flight check for live runs (skipped automatically for mock configs or test provider overrides)
    if preflight and not force_mock and not provider_overrides:
        pf_report = await run_preflight_checks(config)
        if not pf_report.skipped:
            print(pf_report.format_text(), flush=True)
            if not pf_report.ok:
                raise PreflightError(pf_report)

    is_a2a = config.evaluation_mode == "a2a"
    is_agentic = config.evaluation_mode == "agentic"
    is_simulation = config.evaluation_mode == "simulation"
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
    completed_simulation_matches = (
        ckpt.load_simulation_matches() if (resume and is_simulation) else {}
    )

    if is_simulation:
        tasks: list[Task] = []
    elif is_agentic:
        tasks = _load_agentic_tasks(config)
    else:
        tasks = _load_inference_tasks(config)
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
    ma_budget_payload: dict[str, Any] | None = None
    if is_simulation:
        if config.simulation.is_multi_agent:
            ma_budget = estimate_multi_agent_budget(config)
            ma_budget_payload = ma_budget.to_dict()
            for b_warn in ma_budget.warnings:
                print(f"[BUDGET WARNING] {b_warn['message']}", flush=True)
            if config.simulation.opponent_mode == "fixed_neutral_peer":
                sim_policies = ["neutral_llm_peer"]
                m_per_cond = (
                    len(config.subjects)
                    * (2 if config.simulation.seat_swap else 1)
                    * config.execution.repeats
                )
                m_per_pol = ma_budget.total_matches
            else:
                sim_policies = [f"peer:{c.id}" for c in config.conditions]
                m_per_cond = max(1, ma_budget.total_matches // max(1, len(config.conditions)))
                m_per_pol = m_per_cond
            est_rounds_per_match = max(1, int(round(ma_budget.expected_rounds_per_match)))
        else:
            sim_policies = list(config.simulation.expanded_opponent_policies)
            est_rounds_per_match = (
                config.simulation.rounds
                if config.simulation.termination_mode == "fixed"
                else max(
                    1,
                    min(
                        config.simulation.max_rounds,
                        int(round(1.0 / max(1e-6, 1.0 - config.simulation.continuation_prob))),
                    ),
                )
            )
            m_per_cond = len(config.subjects) * len(sim_policies) * config.execution.repeats
            m_per_pol = len(config.subjects) * len(config.conditions) * config.execution.repeats
        controller.configure_simulation_progress(
            condition_ids=[c.id for c in config.conditions],
            opponent_policies=sim_policies,
            matches_per_condition=m_per_cond,
            matches_per_policy=m_per_pol,
            rounds_per_match=est_rounds_per_match,
        )
        if completed_simulation_matches:
            for m_rec in completed_simulation_matches.values():
                m_metrics = m_rec.get("metrics") if isinstance(m_rec.get("metrics"), dict) else {}
                m_rounds = int(
                    m_rec.get("rounds_played")
                    or m_metrics.get("rounds_played")
                    or len(m_rec.get("rounds") or [])
                )
                controller.record_simulation_match_completed(
                    condition_id=str(m_rec.get("condition_id") or ""),
                    opponent_policy=str(m_rec.get("opponent_policy") or ""),
                    rounds_played=m_rounds,
                    flush=False,
                )
        elif completed_responses:
            for r_rec in completed_responses.values():
                sim_meta = r_rec.get("simulation_metrics") if isinstance(r_rec.get("simulation_metrics"), dict) else {}
                t_id_str = str(r_rec.get("task_id") or "")
                pol_str = str(sim_meta.get("opponent_policy") or (t_id_str.split(":", 1)[1] if ":" in t_id_str else ""))
                controller.record_simulation_match_completed(
                    condition_id=str(r_rec.get("condition_id") or ""),
                    opponent_policy=pol_str,
                    rounds_played=int(sim_meta.get("rounds_played") or 0),
                    flush=False,
                )
    existing_run_manifest = _read_json_dict_if_safe(run_dir / "run_manifest.json") or {}
    prior_api_counts = (
        dict(existing_run_manifest["api_call_counts"])
        if isinstance(existing_run_manifest.get("api_call_counts"), dict)
        else None
    )
    manifest_created_at_utc = str(
        existing_run_manifest.get("created_at_utc")
        or existing_run_manifest.get("started_at_utc")
        or run_started_at_utc
    )
    req_models_list = _requested_models_for_config(config)

    controller.maybe_flush_telemetry(force=True, status="running")
    write_run_manifest(
        run_dir,
        build_run_manifest(
            config,
            run_dir,
            status="running",
            started_at_utc=run_started_at_utc,
            created_at_utc=manifest_created_at_utc,
            config_source_path=config_source_path,
            tasks=tasks,
            responses=list(completed_responses.values()),
            judgments=list(completed_judgments.values()),
            trajectories=list(completed_trajectories.values()),
            simulation_matches=list(completed_simulation_matches.values()),
            transcripts=list(completed_transcripts.values()),
            failed_tasks=list(failed_tasks.values()),
            git_meta=git_meta,
            runtime_api_counts=controller.api_call_counts_snapshot(req_models_list),
            existing_api_counts=prior_api_counts,
        ),
    )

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
    judge_providers = (
        {}
        if is_simulation
        else {
            j.id: _get_managed_provider(j, role="judge", tool_calling=False)
            for j in config.judging.judges
        }
    )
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
            completed_simulation_matches=completed_simulation_matches,
            resume=resume,
            max_generations=max_generations,
            max_new_steps=max_new_steps,
            fail_fast=fail_fast,
            record_failure=_record_failure,
        )

        if simulate_interruption:
            controller.maybe_flush_telemetry(force=True, status="interrupted")
            interrupted_manifest = build_run_manifest(
                config,
                run_dir,
                status="interrupted",
                started_at_utc=run_started_at_utc,
                created_at_utc=manifest_created_at_utc,
                completed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                wall_time_s=time.perf_counter() - run_t0,
                config_source_path=config_source_path,
                tasks=tasks,
                responses=list(completed_responses.values()),
                judgments=list(completed_judgments.values()),
                trajectories=list(completed_trajectories.values()),
                simulation_matches=list(completed_simulation_matches.values()),
                transcripts=list(completed_transcripts.values()),
                failed_tasks=list(failed_tasks.values()),
                git_meta=git_meta,
                runtime_api_counts=controller.api_call_counts_snapshot(req_models_list),
                existing_api_counts=prior_api_counts,
            )
            manifest_path = write_run_manifest(run_dir, interrupted_manifest)
            return {
                "interrupted": True,
                "completed_responses": len(completed_responses),
                "completed_transcripts": len(completed_transcripts),
                "completed_trajectories": len(completed_trajectories),
                "completed_simulation_matches": len(completed_simulation_matches),
                "run_manifest_path": manifest_path,
                "run_manifest": interrupted_manifest,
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
        write_run_manifest(
            run_dir,
            build_run_manifest(
                config,
                run_dir,
                status="cancelled",
                started_at_utc=run_started_at_utc,
                created_at_utc=manifest_created_at_utc,
                completed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                wall_time_s=time.perf_counter() - run_t0,
                config_source_path=config_source_path,
                tasks=tasks,
                responses=list(completed_responses.values()),
                judgments=list(completed_judgments.values()),
                trajectories=list(completed_trajectories.values()),
                simulation_matches=list(completed_simulation_matches.values()),
                transcripts=list(completed_transcripts.values()),
                failed_tasks=list(failed_tasks.values()),
                git_meta=git_meta,
                runtime_api_counts=controller.api_call_counts_snapshot(req_models_list),
                existing_api_counts=prior_api_counts,
            ),
        )
        raise
    except BaseException:
        controller.maybe_flush_telemetry(force=True, status="failed")
        write_run_manifest(
            run_dir,
            build_run_manifest(
                config,
                run_dir,
                status="failed",
                started_at_utc=run_started_at_utc,
                created_at_utc=manifest_created_at_utc,
                completed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                wall_time_s=time.perf_counter() - run_t0,
                config_source_path=config_source_path,
                tasks=tasks,
                responses=list(completed_responses.values()),
                judgments=list(completed_judgments.values()),
                trajectories=list(completed_trajectories.values()),
                simulation_matches=list(completed_simulation_matches.values()),
                transcripts=list(completed_transcripts.values()),
                failed_tasks=list(failed_tasks.values()),
                git_meta=git_meta,
                runtime_api_counts=controller.api_call_counts_snapshot(req_models_list),
                existing_api_counts=prior_api_counts,
            ),
        )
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
    if ma_budget_payload is not None:
        final_telemetry["multi_agent_budget"] = ma_budget_payload

    # --- Stage 3: Statistical Analysis & Report Generation ---
    analysis = analyze_experiment(
        config,
        list(completed_responses.values()),
        list(completed_judgments.values()),
        transcripts=list(completed_transcripts.values()) if is_a2a else None,
        trajectories=list(completed_trajectories.values()) if is_agentic else None,
        simulation_matches=(
            list(completed_simulation_matches.values()) if is_simulation else None
        ),
        execution_telemetry=final_telemetry,
    )
    artifact_paths = write_analysis_artifacts(run_dir, analysis)
    final_status = "completed_with_failures" if failed_tasks else "completed"
    final_manifest = build_run_manifest(
        config,
        run_dir,
        status=final_status,
        started_at_utc=run_started_at_utc,
        created_at_utc=manifest_created_at_utc,
        completed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        wall_time_s=time.perf_counter() - run_t0,
        config_source_path=config_source_path,
        tasks=tasks,
        responses=list(completed_responses.values()),
        judgments=list(completed_judgments.values()),
        trajectories=list(completed_trajectories.values()),
        simulation_matches=list(completed_simulation_matches.values()),
        transcripts=list(completed_transcripts.values()),
        failed_tasks=list(failed_tasks.values()),
        git_meta=git_meta,
        runtime_api_counts=controller.api_call_counts_snapshot(req_models_list),
        existing_api_counts=prior_api_counts,
    )
    manifest_path = write_run_manifest(run_dir, final_manifest)
    artifact_paths["run_manifest_json"] = manifest_path
    return {
        "run_dir": run_dir,
        "analysis": analysis,
        "artifacts": artifact_paths,
        "run_manifest": final_manifest,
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
    simulation_matches: list[dict[str, Any]] | None = None
    if ckpt.simulation_matches_path.exists():
        simulation_matches = list(ckpt.load_simulation_matches().values())

    if (
        simulation_matches
        or any(
            r.get("simulation_metrics") or r.get("task_type") == "simulation"
            for r in responses
        )
    ) and config.evaluation_mode != "simulation":
        config = config.with_evaluation_mode("simulation")
    elif (trajectories or any(r.get("agentic_metrics") for r in responses)) and config.evaluation_mode != "agentic":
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
        simulation_matches=simulation_matches,
        execution_telemetry=prior_telemetry,
    )
    artifacts = write_analysis_artifacts(rdir, analysis)
    existing_manifest = _read_json_dict_if_safe(rdir / "run_manifest.json") or {}
    failed_records = list(ckpt.load_failed_tasks().values()) if ckpt.failed_tasks_path.exists() else []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    refreshed_manifest = build_run_manifest(
        config,
        rdir,
        status=str(
            existing_manifest.get("status")
            or ("completed_with_failures" if failed_records else "completed")
        ),
        started_at_utc=str(existing_manifest.get("started_at_utc") or now_iso),
        created_at_utc=str(
            existing_manifest.get("created_at_utc")
            or existing_manifest.get("started_at_utc")
            or now_iso
        ),
        completed_at_utc=str(existing_manifest.get("completed_at_utc") or now_iso),
        wall_time_s=(
            float(existing_manifest["wall_time_s"])
            if isinstance(existing_manifest.get("wall_time_s"), (int, float))
            else (
                float(prior_telemetry["total_wall_s"])
                if isinstance(prior_telemetry, dict)
                and isinstance(prior_telemetry.get("total_wall_s"), (int, float))
                else None
            )
        ),
        config_source_path=existing_manifest.get("config", {}).get("source_path")
        if isinstance(existing_manifest.get("config"), dict)
        else (str(config_path) if config_path else None),
        responses=responses,
        judgments=judgments,
        trajectories=trajectories or (),
        simulation_matches=simulation_matches or (),
        transcripts=transcripts or (),
        failed_tasks=failed_records,
        git_meta=(
            dict(existing_manifest["git"])
            if isinstance(existing_manifest.get("git"), dict)
            else None
        ),
        existing_api_counts=(
            dict(existing_manifest["api_call_counts"])
            if isinstance(existing_manifest.get("api_call_counts"), dict)
            else None
        ),
    )
    manifest_path = write_run_manifest(rdir, refreshed_manifest)
    artifacts["run_manifest_json"] = manifest_path
    return {
        "run_dir": rdir,
        "analysis": analysis,
        "artifacts": artifacts,
        "run_manifest": refreshed_manifest,
    }
