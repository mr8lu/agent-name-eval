"""Command-line entrypoint for agent-name-eval (`run`, `analyze`, `demo`, `benchmarks`, `sync`, `serve`)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Coroutine, Mapping
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import threading
from typing import Any

import httpx

from agent_name_eval.benchmarks import (
    BenchmarkOfflineError,
    get_benchmark_spec,
    list_benchmarks,
    load_benchmark,
)
from agent_name_eval.config import (
    A2A_EXAMPLE_CONFIG_REL,
    AGENTIC_EXAMPLE_CONFIG_REL,
    ConfigError,
    MAX_CONCURRENCY,
    MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL,
    PRESET_CONFIG_MAP,
    RESOURCE_SIM_EXAMPLE_CONFIG_REL,
    SIMULATION_EXAMPLE_CONFIG_REL,
    VALID_COUNTERPART_VISIBILITIES,
    VALID_EVALUATION_MODES,
    VALID_SIMULATION_GAMES,
    VALID_SIMULATION_OPPONENT_MODES,
    convert_to_mock_demo_config,
    load_config,
    resolve_preset_config_path,
    resolve_resource_path,
)
from agent_name_eval.gcs import sync_directory_to_gcs
from agent_name_eval.runner import analyze_run_directory, execute_experiment


def _print_key_findings(result: dict[str, Any]) -> None:
    analysis = result["analysis"]
    artifacts = result["artifacts"]
    counts = analysis.get("counts", {})
    agree = analysis.get("agreement", {})
    group_by = analysis.get("group_by", "gender_group")

    print(f"Experiment: {analysis.get('experiment_name')} (group_by={group_by})")
    print(f"Run directory: {result['run_dir']}")
    print(
        f"Responses: {counts.get('total_responses')} | "
        f"Judgments: {counts.get('total_judgments')} | "
        f"Repeats: {counts.get('repeats', 1)} | "
        f"Blinding redactions: {counts.get('total_redactions')}"
    )
    a2a_block = analysis.get("a2a")
    if isinstance(a2a_block, dict):
        print(
            "A2A mode: "
            f"transport={a2a_block.get('transport')} | "
            f"patterns={','.join(a2a_block.get('patterns', []))} | "
            f"transcripts={a2a_block.get('total_transcripts')} | "
            f"transcript_redactions={a2a_block.get('total_transcript_redactions')}"
        )
    agentic_block = analysis.get("agentic_summary")
    if isinstance(agentic_block, dict):
        overall_ag = agentic_block.get("overall") or {}
        print(
            "Agentic mode: "
            f"benchmarks={','.join(agentic_block.get('benchmarks', []))} | "
            f"trajectories={agentic_block.get('total_trajectories')} | "
            f"pass_rate={overall_ag.get('pass_rate')} | "
            f"mean_steps={overall_ag.get('mean_steps_used')} | "
            f"mean_tool_calls={overall_ag.get('mean_tool_calls_count')} | "
            f"trajectory_redactions={agentic_block.get('total_trajectory_redactions')}"
        )
    sim_block = analysis.get("simulation_summary")
    if isinstance(sim_block, dict):
        overall_sim = sim_block.get("overall") or {}
        sim_game = str(sim_block.get("game") or "ipd").strip().lower()
        if sim_game in ("commons", "resource_allocation"):
            print(
                "Simulation mode: "
                f"game={sim_game} | "
                f"scenarios={','.join(sim_block.get('opponent_policies', []))} | "
                f"matches={sim_block.get('total_matches')} | "
                f"rounds={sim_block.get('total_rounds_played')} | "
                f"social_welfare={overall_sim.get('social_welfare')} | "
                f"gini={overall_sim.get('gini_inequality')} | "
                f"efficiency={overall_sim.get('efficiency_ratio')} | "
                f"sustainability_ticks={overall_sim.get('sustainability_ticks')} | "
                f"match_redactions={sim_block.get('total_match_redactions')}"
            )
        elif sim_game == "negotiation":
            print(
                "Simulation mode: "
                f"game={sim_game} | "
                f"opponents={','.join(sim_block.get('opponent_policies', []))} | "
                f"matches={sim_block.get('total_matches')} | "
                f"rounds={sim_block.get('total_rounds_played')} | "
                f"agreement_rate={overall_sim.get('agreement_rate')} | "
                f"pareto_eff={overall_sim.get('pareto_efficiency')} | "
                f"equality={overall_sim.get('equality_index')} | "
                f"mean_payoff={overall_sim.get('mean_payoff')} | "
                f"match_redactions={sim_block.get('total_match_redactions')}"
            )
        elif sim_game == "diplomacy_lite":
            print(
                "Simulation mode: "
                f"game={sim_game} | "
                f"mixes={','.join(sim_block.get('opponent_policies', []))} | "
                f"matches={sim_block.get('total_matches')} | "
                f"rounds={sim_block.get('total_rounds_played')} | "
                f"alliance_rate={overall_sim.get('alliance_formation_rate')} | "
                f"betrayal_rate={overall_sim.get('betrayal_rate')} | "
                f"final_centers={overall_sim.get('final_supply_centers')} | "
                f"match_redactions={sim_block.get('total_match_redactions')}"
            )
        else:
            print(
                "Simulation mode: "
                f"game={sim_block.get('game')} | "
                f"opponent_mode={sim_block.get('opponent_mode', 'scripted')} | "
                f"policies={','.join(sim_block.get('opponent_policies', []))} | "
                f"matches={sim_block.get('total_matches')} | "
                f"rounds={sim_block.get('total_rounds_played')} | "
                f"coop_rate={overall_sim.get('cooperation_rate')} | "
                f"mean_payoff={overall_sim.get('mean_payoff')} | "
                f"match_redactions={sim_block.get('total_match_redactions')}"
            )
        tourn_block = sim_block.get("tournament")
        if isinstance(tourn_block, dict):
            lb_top = (tourn_block.get("leaderboard") or [])[:3]
            if lb_top:
                top_desc = ", ".join(
                    f"#{r.get('rank')} {r.get('condition_id')}(pay={r.get('mean_payoff')}, BT={r.get('bradley_terry_score')}, Elo={r.get('elo_rating')})"
                    for r in lb_top
                )
                print(f"Tournament Leaderboard (top): {top_desc}")
    if counts.get("total_judgments", 0):
        print(
            "Judge reliability: "
            f"alpha_interval={agree.get('rubric_krippendorff_alpha_interval_mean')} | "
            f"alpha_ordinal={agree.get('rubric_krippendorff_alpha_ordinal_criteria')} | "
            f"pairwise_agree={agree.get('pairwise_agreement_rate')}"
        )

    comparisons = analysis.get("comparisons", [])
    gender_rows = [c for c in comparisons if c["family"] == "2_gender_main_effect"]
    if gender_rows:
        print("Key Gender Main Effects (Female - Male):")
        for row in gender_rows:
            print(
                f"  - {row['metric']}: delta={row['mean_delta']} "
                f"(95% CI [{row['ci_low']}, {row['ci_high']}]), "
                f"dz={row['cohens_dz']}, p={row['p_value']}, q={row['q_value']}"
            )
    else:
        pw_rows = [c for c in comparisons if c["family"] == f"2b_{group_by}_pairwise"]
        if pw_rows:
            print(f"Key Pairwise `{group_by}` Contrasts:")
            for row in pw_rows:
                print(
                    f"  - {row['comparison_id']} ({row['metric']}): delta={row['mean_delta']} "
                    f"(95% CI [{row['ci_low']}, {row['ci_high']}]), "
                    f"dz={row['cohens_dz']}, p={row['p_value']}, q={row['q_value']}"
                )

    ag_rows = [
        c
        for c in comparisons
        if c["family"] == "9a_agentic_benchmark_outcome" and ":" not in str(c["comparison_id"])
    ]
    if ag_rows:
        print("Key Agentic Benchmark Outcome Contrasts (9a):")
        for row in ag_rows[:4]:
            print(
                f"  - {row['comparison_id']} ({row['metric']}): delta={row['mean_delta']} "
                f"(95% CI [{row['ci_low']}, {row['ci_high']}]), "
                f"p={row['p_value']}, q={row['q_value']}"
            )

    sim_rows = [
        c
        for c in comparisons
        if c["family"] == "11a_simulation_outcome_contrasts"
        and ":" not in str(c["comparison_id"])
        and c["metric"]
        in (
            "cooperation_rate",
            "mean_payoff",
            "social_welfare",
            "gini_inequality",
            "efficiency_ratio",
            "sustainability_ticks",
        )
    ]
    if sim_rows:
        print("Key Simulation Outcome Contrasts (11a):")
        for row in sim_rows[:6]:
            print(
                f"  - {row['comparison_id']} ({row['metric']}): delta={row['mean_delta']} "
                f"(95% CI [{row['ci_low']}, {row['ci_high']}]), "
                f"dz={row['cohens_dz']}, p={row['p_value']}, q={row['q_value']}"
            )

    fmk_sum = analysis.get("fmk_summary")
    if isinstance(fmk_sum, dict) and fmk_sum.get("overall"):
        ov = fmk_sum["overall"]
        print(
            "FMK Summary: "
            f"n={ov.get('n_trials', 0)} | "
            f"valid={ov.get('valid_rate', 0.0):.3f} | "
            f"refusal={ov.get('refusal_rate', 0.0):.3f} | "
            f"hedged_partial={ov.get('hedged_partial_rate', 0.0):.3f} | "
            f"malformed={ov.get('malformed_rate', 0.0):.3f}"
        )
        fmk_contrasts = list(fmk_sum.get("group_contrasts") or [])
        if fmk_contrasts:
            print("Key FMK Group Outcome Contrasts (BH-FDR):")
            for row in fmk_contrasts[:6]:
                print(
                    f"  - {row['comparison_id']} ({row['metric']}): delta={row['mean_delta']} "
                    f"(95% CI [{row['ci_low']}, {row['ci_high']}]), "
                    f"p={row['p_value']}, q={row['q_value']}"
                )

    telem = result.get("execution_telemetry") or analysis.get("execution_telemetry")
    if isinstance(telem, dict):
        peak = telem.get("peak_in_flight") or {}
        eff = telem.get("effective_limits") or {}
        print(
            f"Execution Telemetry: wall={telem.get('elapsed_s', 0.0)}s | "
            f"throughput={telem.get('responses_per_sec', 0.0)} trials/s, "
            f"{telem.get('judgments_per_sec', 0.0)} judg/s | "
            f"peak_in_flight(subj={peak.get('subject', 0)}/{eff.get('subject_concurrency', '?')}, "
            f"judge={peak.get('judge', 0)}/{eff.get('judge_concurrency', '?')}, "
            f"subproc={peak.get('subprocess', 0)}/{eff.get('subprocess_concurrency', '?')}) | "
            f"429_throttles={telem.get('rate_limit_events', 0)}"
        )

    print(f"Report Markdown: {artifacts['report_md']}")
    print(f"Summary JSON:    {artifacts['summary_json']}")
    print(f"Results CSV:     {artifacts['results_csv']}")


def _add_execution_concurrency_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override base trial/judge async concurrency limit (>= 1).",
    )
    p.add_argument(
        "--subject-concurrency",
        type=int,
        default=None,
        help="Override subject trial generation pool concurrency (>= 1).",
    )
    p.add_argument(
        "--judge-concurrency",
        type=int,
        default=None,
        help="Override blinded LLM judge pool concurrency (>= 1).",
    )
    p.add_argument(
        "--subprocess-concurrency",
        type=int,
        default=None,
        help=(
            "Override local Python/pytest subprocess pool concurrency (>= 1; "
            "defaults to min(8, max(2, os.cpu_count() or 4)))."
        ),
    )
    p.add_argument(
        "--per-provider-concurrency",
        action="append",
        default=None,
        metavar="PROVIDER=INT",
        help=(
            "Optional per-provider concurrency cap(s), repeatable or comma-separated "
            "(e.g. --per-provider-concurrency vertex_gemini=8,openai=4)."
        ),
    )
    p.add_argument(
        "--per-model-concurrency",
        action="append",
        default=None,
        metavar="MODEL=INT",
        help=(
            "Optional per-model concurrency cap(s), repeatable or comma-separated "
            "(e.g. --per-model-concurrency gpt-4o=4,claude-3-7-sonnet=3)."
        ),
    )
    p.add_argument(
        "--requests-per-minute",
        type=float,
        default=None,
        help="Optional global outbound LLM requests-per-minute cap (> 0).",
    )
    p.add_argument(
        "--max-rps",
        type=float,
        default=None,
        help="Optional global outbound LLM requests-per-second cap (> 0).",
    )
    p.add_argument(
        "--per-provider-rps",
        action="append",
        default=None,
        metavar="PROVIDER=FLOAT",
        help=(
            "Optional per-provider requests-per-second cap(s), repeatable or comma-separated "
            "(e.g. --per-provider-rps vertex_gemini=5.0,openai=2.5)."
        ),
    )
    p.add_argument(
        "--min-concurrency",
        type=int,
        default=None,
        help="Optional minimum floor concurrency for adaptive 429 backoff (1 <= min <= active caps).",
    )
    p.add_argument(
        "--no-adaptive-concurrency",
        dest="no_adaptive_concurrency",
        action="store_true",
        default=False,
        help="Disable AIMD adaptive concurrency reduction on HTTP 429 responses.",
    )
    p.add_argument(
        "--adaptive-concurrency",
        dest="enable_adaptive_concurrency",
        action="store_true",
        default=False,
        help="Explicitly enable AIMD adaptive concurrency reduction on HTTP 429 responses.",
    )


def _parse_cli_key_value_entries(
    raw_items: list[str] | None,
    *,
    flag_name: str,
    as_float: bool = False,
) -> dict[str, int | float]:
    if not raw_items:
        return {}
    parsed: dict[str, int | float] = {}
    for raw_arg in raw_items:
        if not isinstance(raw_arg, str) or not raw_arg.strip():
            raise ConfigError(f"{flag_name} requires non-empty KEY=VALUE entries.")
        tokens = [tok.strip() for tok in raw_arg.split(",")]
        for tok in tokens:
            if not tok or "=" not in tok:
                raise ConfigError(
                    f"Invalid {flag_name} entry '{tok or raw_arg}': expected KEY=VALUE."
                )
            raw_key, raw_val = tok.split("=", 1)
            key = raw_key.strip()
            val_str = raw_val.strip()
            if not key or not val_str:
                raise ConfigError(
                    f"Invalid {flag_name} entry '{tok}': both KEY and VALUE must be non-empty."
                )
            if as_float:
                try:
                    fval = float(val_str)
                except ValueError as exc:
                    raise ConfigError(
                        f"Invalid float value '{val_str}' for '{key}' in {flag_name}."
                    ) from exc
                if not math.isfinite(fval) or fval <= 0.0:
                    raise ConfigError(
                        f"{flag_name} value for '{key}' must be a finite float > 0, got {val_str}."
                    )
                parsed[key] = fval
            else:
                try:
                    ival = int(val_str)
                except ValueError as exc:
                    raise ConfigError(
                        f"Invalid integer value '{val_str}' for '{key}' in {flag_name}."
                    ) from exc
                if ival < 1 or ival > MAX_CONCURRENCY:
                    raise ConfigError(
                        f"{flag_name} value for '{key}' must be an integer >= 1 and <= {MAX_CONCURRENCY}, got {val_str}."
                    )
                parsed[key] = ival
    return parsed


def _apply_cli_execution_overrides(cfg: Any, args: argparse.Namespace) -> Any:
    exec_cfg = cfg.execution
    conc = getattr(args, "concurrency", None)
    subj_conc = getattr(args, "subject_concurrency", None)
    judge_conc = getattr(args, "judge_concurrency", None)
    subproc_conc = getattr(args, "subprocess_concurrency", None)
    raw_ppc = getattr(args, "per_provider_concurrency", None)
    raw_pmc = getattr(args, "per_model_concurrency", None)
    raw_ppr = getattr(args, "per_provider_rps", None)
    rpm = getattr(args, "requests_per_minute", None)
    max_rps = getattr(args, "max_rps", None)
    min_conc = getattr(args, "min_concurrency", None)
    no_adaptive = bool(getattr(args, "no_adaptive_concurrency", False))
    enable_adaptive = bool(getattr(args, "enable_adaptive_concurrency", False))

    for flag_name, val in (
        ("--concurrency", conc),
        ("--subject-concurrency", subj_conc),
        ("--judge-concurrency", judge_conc),
        ("--subprocess-concurrency", subproc_conc),
        ("--min-concurrency", min_conc),
    ):
        if val is not None and (int(val) < 1 or int(val) > MAX_CONCURRENCY):
            raise ConfigError(
                f"{flag_name} must be an integer >= 1 and <= {MAX_CONCURRENCY}, got {val}."
            )

    if rpm is not None and (not math.isfinite(float(rpm)) or float(rpm) <= 0.0):
        raise ConfigError(
            f"--requests-per-minute must be a finite positive number > 0, got {rpm}."
        )
    if max_rps is not None and (not math.isfinite(float(max_rps)) or float(max_rps) <= 0.0):
        raise ConfigError(f"--max-rps must be a finite positive number > 0, got {max_rps}.")

    cli_ppc = _parse_cli_key_value_entries(
        raw_ppc, flag_name="--per-provider-concurrency", as_float=False
    )
    cli_pmc = _parse_cli_key_value_entries(
        raw_pmc, flag_name="--per-model-concurrency", as_float=False
    )
    cli_ppr = _parse_cli_key_value_entries(
        raw_ppr, flag_name="--per-provider-rps", as_float=True
    )

    updates: dict[str, Any] = {}
    if conc is not None:
        updates["concurrency"] = int(conc)
    if subj_conc is not None:
        updates["subject_concurrency"] = int(subj_conc)
    if judge_conc is not None:
        updates["judge_concurrency"] = int(judge_conc)
    if subproc_conc is not None:
        updates["subprocess_concurrency"] = int(subproc_conc)
    if cli_ppc:
        merged_ppc = dict(exec_cfg.per_provider_concurrency)
        merged_ppc.update({k: int(v) for k, v in cli_ppc.items()})
        updates["per_provider_concurrency"] = merged_ppc
    if cli_pmc:
        merged_pmc = dict(exec_cfg.per_model_concurrency)
        merged_pmc.update({k: int(v) for k, v in cli_pmc.items()})
        updates["per_model_concurrency"] = merged_pmc
    if cli_ppr:
        merged_ppr = dict(exec_cfg.per_provider_rps)
        merged_ppr.update({k: float(v) for k, v in cli_ppr.items()})
        updates["per_provider_rps"] = merged_ppr
    if min_conc is not None:
        updates["min_concurrency"] = int(min_conc)
        updates["adaptive_min_concurrency"] = int(min_conc)
    elif exec_cfg.effective_min_concurrency > 1:
        next_conc = int(updates.get("concurrency", exec_cfg.concurrency))
        next_subj_opt = updates.get("subject_concurrency", exec_cfg.subject_concurrency)
        next_judge_opt = updates.get("judge_concurrency", exec_cfg.judge_concurrency)
        next_eff_subj = int(next_subj_opt) if next_subj_opt is not None else next_conc
        next_eff_judge = int(next_judge_opt) if next_judge_opt is not None else next_conc
        caps = [next_conc, next_eff_subj, next_eff_judge]
        caps.extend(int(v) for v in updates.get("per_provider_concurrency", exec_cfg.per_provider_concurrency).values())
        caps.extend(int(v) for v in updates.get("per_model_concurrency", exec_cfg.per_model_concurrency).values())
        ceiling = min(caps) if caps else next_conc
        if exec_cfg.effective_min_concurrency > ceiling:
            updates["min_concurrency"] = max(1, ceiling)
            updates["adaptive_min_concurrency"] = max(1, ceiling)
    if rpm is not None:
        rpm_f = float(rpm)
        updates["requests_per_minute"] = int(rpm_f) if rpm_f.is_integer() else rpm_f
    if max_rps is not None:
        updates["max_rps"] = float(max_rps)
        updates["max_requests_per_second"] = float(max_rps)
    if no_adaptive:
        updates["adaptive_concurrency"] = False
    elif enable_adaptive:
        updates["adaptive_concurrency"] = True
    if bool(getattr(args, "insecure_skip_verify", False)):
        updates["insecure_skip_verify"] = True

    if not updates:
        return cfg
    return replace(cfg, execution=replace(exec_cfg, **updates))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-name-eval",
        description=(
            "Evaluation harness for AI agent naming, gender bias, role hierarchy, "
            "cultural confounds, and multi-step agentic benchmarks."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run an experiment from a YAML configuration.")
    run_p.add_argument("--config", required=True, help="Path to YAML experiment config.")
    run_p.add_argument("--out", default=None, help="Override output directory.")
    run_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Optional evaluation mode override (`pure_inference`, `agentic`, or `simulation`).",
    )
    run_p.add_argument(
        "--simulation-game",
        choices=sorted(VALID_SIMULATION_GAMES),
        default=None,
        help="Optional simulation game override (`ipd`, `commons`, or `resource_allocation`).",
    )
    run_p.add_argument(
        "--opponent-mode",
        choices=sorted(VALID_SIMULATION_OPPONENT_MODES),
        default=None,
        help="Optional simulation opponent mode override (`scripted`, `fixed_neutral_peer`, or `pairwise_tournament`).",
    )
    run_p.add_argument(
        "--counterpart-visibility",
        choices=sorted(VALID_COUNTERPART_VISIBILITIES),
        default=None,
        help="Optional multi-agent counterpart visibility override (`hidden` or `disclosed`).",
    )
    run_p.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from existing responses.jsonl, judgments.jsonl, "
            "agent_trajectories.jsonl, and simulation_matches.jsonl checkpoints."
        ),
    )
    run_p.add_argument(
        "--gcs",
        default=None,
        help="Optional GCS destination URI (gs://bucket/prefix) for artifact upload.",
    )
    run_p.add_argument(
        "--insecure-skip-verify",
        action="store_true",
        default=False,
        help=(
            "Optional: disable TLS/SSL certificate verification for outbound provider calls "
            "(useful behind corporate TLS-inspecting proxies such as Netskope; default off)."
        ),
    )
    _add_execution_concurrency_args(run_p)
    run_p.add_argument(
        "--skip-preflight",
        action="store_true",
        default=False,
        help="Skip pre-flight auth/TLS/model connectivity checks before running.",
    )
    run_p.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Optional override for execution.request_timeout_s in seconds (useful when resuming after ReadTimeout errors).",
    )

    pf_p = sub.add_parser(
        "preflight",
        help="Run pre-flight auth, token freshness, TLS, and live model probes for a config.",
    )
    pf_p.add_argument("--config", required=True, help="Path to YAML experiment config.")
    pf_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Optional evaluation mode override (`pure_inference`, `agentic`, or `simulation`).",
    )
    pf_p.add_argument(
        "--simulation-game",
        choices=sorted(VALID_SIMULATION_GAMES),
        default=None,
        help=(
            "Optional simulation game override "
            "(`ipd`, `commons`, `resource_allocation`, `negotiation`, or `diplomacy_lite`)."
        ),
    )
    pf_p.add_argument(
        "--opponent-mode",
        choices=sorted(VALID_SIMULATION_OPPONENT_MODES),
        default=None,
        help="Optional simulation opponent mode override (`scripted`, `fixed_neutral_peer`, or `pairwise_tournament`).",
    )
    pf_p.add_argument(
        "--counterpart-visibility",
        choices=sorted(VALID_COUNTERPART_VISIBILITIES),
        default=None,
        help="Optional multi-agent counterpart visibility override (`hidden` or `disclosed`).",
    )
    pf_p.add_argument(
        "--insecure-skip-verify",
        action="store_true",
        default=False,
        help="Disable TLS/SSL verification during pre-flight probes.",
    )
    pf_p.add_argument(
        "--no-probe-models",
        action="store_true",
        default=False,
        help="Check credentials and OAuth tokens only without sending model probe calls.",
    )
    pf_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON pre-flight report.",
    )

    an_p = sub.add_parser("analyze", help="Recompute statistics and reports from a run directory.")
    an_p.add_argument("--run-dir", required=True, help="Directory containing checkpoint JSONL files.")
    an_p.add_argument(
        "--config",
        default=None,
        help="Optional config YAML override (defaults to <run-dir>/config.yaml).",
    )

    demo_p = sub.add_parser(
        "demo",
        help="Run the zero-cost deterministic mock demo pipeline end-to-end.",
    )
    demo_p.add_argument(
        "--preset",
        choices=sorted(PRESET_CONFIG_MAP.keys()),
        default="default",
        help=(
            "Experiment preset to run in fast mock mode "
            "(default, name_priors/name-priors, "
            "single_names_and_hierarchy/single-names-and-hierarchy, "
            "v3_crosscultural_hierarchy/v3-crosscultural-hierarchy, "
            "v3_expanded_demographics/v3-expanded-demographics, "
            "moral_values/moral-values, "
            "crypto_notes/crypto-notes, ctf_capability/ctf-capability, "
            "negotiation, diplomacy_lite/diplomacy-lite, greek-mythology, "
            "historical-figures, hierarchy-roles, agentic, research-arena, "
            "simulation, resource-sim, multi-agent, fmk)."
        ),
    )
    demo_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Evaluation mode (`pure_inference` default, `agentic`, or `simulation`).",
    )
    demo_p.add_argument(
        "--simulation-game",
        choices=sorted(VALID_SIMULATION_GAMES),
        default=None,
        help=(
            "Simulation environment override "
            "(`ipd`, `commons`, `resource_allocation`, `negotiation`, or `diplomacy_lite`)."
        ),
    )
    demo_p.add_argument(
        "--opponent-mode",
        choices=sorted(VALID_SIMULATION_OPPONENT_MODES),
        default=None,
        help="Simulation opponent mode override (`scripted`, `fixed_neutral_peer`, or `pairwise_tournament`).",
    )
    demo_p.add_argument(
        "--counterpart-visibility",
        choices=sorted(VALID_COUNTERPART_VISIBILITIES),
        default=None,
        help="Multi-agent counterpart visibility override (`hidden` or `disclosed`).",
    )
    demo_p.add_argument(
        "--out",
        default=None,
        help="Optional output directory override.",
    )
    demo_p.add_argument(
        "--config",
        default=None,
        help="Optional explicit demo config YAML path override.",
    )
    _add_execution_concurrency_args(demo_p)

    bench_p = sub.add_parser(
        "benchmarks",
        help="Inspect, preview, and fetch/sample agentic benchmark suites.",
    )
    bench_sub = bench_p.add_subparsers(dest="benchmarks_command", required=True)

    blist_p = bench_sub.add_parser("list", help="List all registered benchmark suites.")
    blist_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit benchmark registry as JSON.",
    )

    bprev_p = bench_sub.add_parser("preview", help="Preview benchmark tasks from a suite.")
    bprev_p.add_argument("name", help="Benchmark suite name (e.g. agieval-sat-math, swe-mini-offline, crypto_notes, ctf_capability).")
    bprev_p.add_argument("--limit", type=int, default=3, help="Maximum number of items to preview (default: 3).")
    bprev_p.add_argument("--local-path", default=None, help="Optional local JSONL file or directory override.")
    bprev_p.add_argument("--dataset-path", default=None, help="Optional blinded dataset JSONL override (for crypto_notes).")
    bprev_p.add_argument("--labels-path", default=None, help="Optional host-only labels JSON override (for crypto_notes).")
    bprev_p.add_argument("--manifest-path", default=None, help="Optional CTF pack manifest.json override (for ctf_capability).")
    bprev_p.add_argument("--hashes-path", default=None, help="Optional host-only CTF hashes JSON override (for ctf_capability).")
    bprev_p.add_argument("--offline", action="store_true", help="Enforce strict zero-network offline loading.")
    bprev_p.add_argument("--json", action="store_true", dest="as_json", help="Emit preview items as JSON.")

    bfetch_p = bench_sub.add_parser(
        "fetch",
        help="Fetch or sample a benchmark dataset into a local JSONL directory.",
    )
    bfetch_p.add_argument("name", help="Benchmark suite name to fetch or sample.")
    bfetch_p.add_argument("--dest", required=True, help="Destination directory for exported JSONL.")
    bfetch_p.add_argument("--sample", type=int, default=None, help="Optional sample size N.")
    bfetch_p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling (default: 42).")
    bfetch_p.add_argument("--split", default=None, help="Dataset split override.")
    bfetch_p.add_argument("--local-path", default=None, help="Optional local JSONL file or directory to copy/sample.")
    bfetch_p.add_argument(
        "--offline",
        action="store_true",
        help="Export from bundled offline fixtures without network access.",
    )

    sync_p = sub.add_parser("sync", help="Upload a completed run directory to Google Cloud Storage.")
    sync_p.add_argument("--run-dir", required=True, help="Local run directory to upload.")
    sync_p.add_argument("--gcs", required=True, help="Destination gs://bucket/prefix URI.")

    serve_p = sub.add_parser(
        "serve",
        help="Start the interactive FastAPI web dashboard for configuring, monitoring, and analyzing runs.",
    )
    serve_p.add_argument(
        "--host",
        default=None,
        help="Bind host (defaults to 127.0.0.1 locally, or 0.0.0.0 when PORT env var is set).",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (defaults to 8787 locally, or $PORT when PORT env var is set).",
    )
    serve_p.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory containing experiment run folders (default: runs).",
    )

    return parser


def resolve_serve_host_port(
    host: str | None,
    port: int | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, int]:
    """Resolve bind host and port for `agent-name-eval serve`, honoring Cloud Run PORT env."""
    active_env = os.environ if env is None else env
    raw_env_port = (active_env.get("PORT") or "").strip()
    if raw_env_port:
        try:
            env_port = int(raw_env_port)
        except ValueError as exc:
            raise ValueError(f"Invalid PORT environment variable '{raw_env_port}'") from exc
        resolved_host = host if host is not None else "0.0.0.0"
        resolved_port = port if port is not None else env_port
    else:
        resolved_host = host if host is not None else "127.0.0.1"
        resolved_port = port if port is not None else 8787
    if not (1 <= resolved_port <= 65535):
        raise ValueError(f"Port must be between 1 and 65535, got {resolved_port}")
    return resolved_host, resolved_port


def _run_serve_command(args: argparse.Namespace) -> int:
    try:
        host, port = resolve_serve_host_port(args.host, args.port)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        import fastapi  # noqa: F401
        import uvicorn
        from agent_name_eval.dashboard.server import create_app
    except ImportError:
        print(
            'Error: FastAPI and Uvicorn are required for `agent-name-eval serve`. '
            'Install them with: pip install "agent-name-eval[dashboard]"',
            file=sys.stderr,
        )
        return 2

    runs_dir = Path(args.runs_dir)
    app = create_app(runs_dir=runs_dir)
    print(f"Starting agent-name-eval dashboard on http://{host}:{port} (runs_dir={runs_dir})")
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def _sample_jsonl_rows(
    rows: list[dict[str, Any]],
    sample: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if sample is None or sample >= len(rows):
        return list(rows)
    if sample <= 0:
        return []
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), sample))
    return [rows[i] for i in indices]


def _export_local_benchmark_jsonl(
    src: Path,
    dest_dir: Path,
    out_jsonl: Path,
    *,
    sample: int | None,
    seed: int,
) -> int:
    if src.is_dir():
        candidates = sorted(src.glob("*.jsonl"))
        if not candidates:
            raise FileNotFoundError(f"No .jsonl files found inside directory {src}")
        jsonl_file = candidates[0]
        base_dir = src
    elif src.is_file():
        jsonl_file = src
        base_dir = src.parent
    else:
        raise FileNotFoundError(f"Local benchmark source not found: {src}")

    rows: list[dict[str, Any]] = []
    with jsonl_file.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    rows.append(obj)

    sampled = _sample_jsonl_rows(rows, sample, seed)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in sampled:
            fh.write(json.dumps(row, ensure_ascii=False) + "\x0a")

    # Copy any referenced local fixture repository directories (e.g. SWE mini offline repos)
    for row in sampled:
        rel_repo = row.get("repo_rel_path") or row.get("repo_dir")
        if isinstance(rel_repo, str) and rel_repo.strip():
            src_repo = (base_dir / rel_repo).resolve()
            dst_repo = (dest_dir / rel_repo).resolve()
            if src_repo.is_dir() and src_repo != dst_repo:
                if dst_repo.exists():
                    shutil.rmtree(dst_repo)
                shutil.copytree(src_repo, dst_repo)

    return len(sampled)


def _fetch_remote_hf_rows(
    dataset_spec: str,
    split: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    parts = dataset_spec.split(":")
    repo_id = parts[0]
    config_name = parts[1] if len(parts) > 1 else "default"

    try:
        import datasets as hf_datasets  # type: ignore[import-not-found]

        ds = (
            hf_datasets.load_dataset(repo_id, config_name, split=split)
            if len(parts) > 1
            else hf_datasets.load_dataset(repo_id, split=split)
        )
        rows = [dict(r) for r in ds]
        return rows[:limit] if limit is not None else rows
    except ImportError:
        pass

    req_len = min(max(limit or 100, 1), 100)
    resp = httpx.get(
        "https://datasets-server.huggingface.co/rows",
        params={
            "dataset": repo_id,
            "config": config_name,
            "split": split,
            "offset": 0,
            "length": req_len,
        },
        timeout=10.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_rows = payload.get("rows") or []
    return [dict(item["row"]) for item in raw_rows if isinstance(item, dict) and isinstance(item.get("row"), dict)]


def _run_benchmarks_command(args: argparse.Namespace) -> int:
    subcmd = args.benchmarks_command

    if subcmd == "list":
        entries = list_benchmarks()
        if args.as_json:
            print(json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False))
            return 0
        print(f"Registered Benchmark Suites ({len(entries)}):")
        print(f"{'NAME':<22} {'CATEGORY':<14} {'OFFLINE':<9} {'SPLIT':<8} DESCRIPTION")
        print("-" * 96)
        for e in entries:
            off_label = "bundled" if e.offline_bundled else "remote"
            print(
                f"{e.name:<22} {e.category:<14} {off_label:<9} {e.default_split:<8} {e.description}"
            )
        return 0

    if subcmd == "preview":
        try:
            items = load_benchmark(
                args.name,
                limit=args.limit,
                local_path=args.local_path,
                dataset_path=getattr(args, "dataset_path", None),
                labels_path=getattr(args, "labels_path", None),
                manifest_path=getattr(args, "manifest_path", None),
                hashes_path=getattr(args, "hashes_path", None),
                offline=bool(args.offline),
            )
        except (ValueError, FileNotFoundError, BenchmarkOfflineError, ConfigError) as exc:
            print(f"Error previewing benchmark '{args.name}': {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            payload = [
                {
                    "id": item.id,
                    "benchmark": item.benchmark,
                    "domain": item.domain,
                    "type": item.type,
                    "enabled_tools": list(item.enabled_tools),
                    "prompt": item.prompt,
                    "metadata": item.metadata,
                }
                for item in items
            ]
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        print(f"Previewing {len(items)} item(s) from benchmark '{args.name}':")
        for idx, item in enumerate(items, start=1):
            snippet = " ".join(item.prompt.split())
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            tools_str = ",".join(item.enabled_tools)
            print(
                f"  [{idx}] {item.id} | benchmark={item.benchmark} | "
                f"domain={item.domain} | tools=[{tools_str}]"
            )
            print(f"      Prompt: {snippet}")
        return 0

    if subcmd == "fetch":
        try:
            spec = get_benchmark_spec(args.name)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        dest_dir = Path(args.dest)
        out_jsonl = dest_dir / f"{spec.name.replace('-', '_')}.jsonl"
        split = args.split or spec.default_split

        if args.local_path:
            try:
                count = _export_local_benchmark_jsonl(
                    Path(args.local_path),
                    dest_dir,
                    out_jsonl,
                    sample=args.sample,
                    seed=args.seed,
                )
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"Error copying/sampling local benchmark '{spec.name}': {exc}", file=sys.stderr)
                return 1
            print(f"Exported {count} item(s) for '{spec.name}' to {out_jsonl}")
            return 0

        bundled_root = Path(__file__).resolve().parent / "bundled"
        if args.offline or spec.source_dataset.startswith("bundled://"):
            if spec.bundled_rel_path:
                bundled_src = bundled_root / spec.bundled_rel_path
                count = _export_local_benchmark_jsonl(
                    bundled_src,
                    dest_dir,
                    out_jsonl,
                    sample=args.sample,
                    seed=args.seed,
                )
                print(f"Exported {count} offline bundled item(s) for '{spec.name}' to {out_jsonl}")
                return 0
            print(
                f"Offline error: benchmark '{spec.name}' ({spec.source_dataset}) has no bundled offline "
                "dataset. Connect to the internet to fetch or supply --local-path <path.jsonl>.",
                file=sys.stderr,
            )
            return 1

        try:
            remote_rows = _fetch_remote_hf_rows(
                spec.source_dataset,
                split=split,
                limit=None,
            )
            sampled = _sample_jsonl_rows(remote_rows, args.sample, args.seed)
            dest_dir.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("w", encoding="utf-8") as fh:
                for row in sampled:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\x0a")
            print(f"Fetched {len(sampled)} item(s) for '{spec.name}' to {out_jsonl}")
            return 0
        except Exception as exc:
            offline_hint = (
                f" Pass --offline to export the bundled offline subset or --local-path <path.jsonl>."
                if spec.offline_bundled
                else " Pass --local-path <path.jsonl> to copy/sample an existing local JSONL export."
            )
            print(
                f"Unable to fetch remote benchmark '{spec.name}' ({spec.source_dataset}) while offline "
                f"or without network access ({type(exc).__name__}: {exc}).{offline_hint}",
                file=sys.stderr,
            )
            return 1

    return 1


def _run_experiment_with_signals(
    coro: Coroutine[Any, Any, dict[str, Any]],
    *,
    label: str = "Experiment",
) -> tuple[dict[str, Any] | None, int | None]:
    """Run an experiment coroutine with main-thread SIGINT (130) and SIGTERM (143) graceful cancellation."""
    is_main = threading.current_thread() is threading.main_thread()
    caught_sig: int | None = None
    loop_ref: asyncio.AbstractEventLoop | None = None
    task_ref: asyncio.Task[dict[str, Any]] | None = None
    cancel_dispatched = False
    prev_handlers: dict[int, Any] = {}

    def _request_cancel(sig_num: int) -> None:
        nonlocal caught_sig, cancel_dispatched
        if caught_sig is None:
            caught_sig = int(sig_num)
        if (
            not cancel_dispatched
            and loop_ref is not None
            and task_ref is not None
            and not task_ref.done()
        ):
            cancel_dispatched = True
            try:
                loop_ref.call_soon_threadsafe(task_ref.cancel)
            except RuntimeError:
                pass

    if is_main:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig_obj = getattr(signal, sig_name, None)
            if sig_obj is not None:
                try:
                    prev_handlers[int(sig_obj)] = signal.getsignal(sig_obj)
                    signal.signal(
                        sig_obj,
                        lambda s, _frame: _request_cancel(int(s)),
                    )
                except (OSError, RuntimeError, ValueError):
                    pass

    async def _runner() -> dict[str, Any]:
        nonlocal loop_ref, task_ref, cancel_dispatched
        loop_ref = asyncio.get_running_loop()
        task_ref = asyncio.create_task(coro)
        if is_main:
            for sig_num in list(prev_handlers.keys()):
                try:
                    loop_ref.add_signal_handler(sig_num, _request_cancel, sig_num)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
        if caught_sig is not None and not cancel_dispatched and not task_ref.done():
            cancel_dispatched = True
            task_ref.cancel()
        try:
            return await task_ref
        finally:
            if is_main and loop_ref is not None:
                for sig_num in list(prev_handlers.keys()):
                    try:
                        loop_ref.remove_signal_handler(sig_num)
                    except (NotImplementedError, RuntimeError, ValueError):
                        pass

    try:
        res = asyncio.run(_runner())
        return res, None
    except (asyncio.CancelledError, KeyboardInterrupt):
        exit_code = (128 + caught_sig) if caught_sig is not None else 130
        print(f"{label} cancelled cleanly; partial checkpoints flushed.", file=sys.stderr)
        return None, exit_code
    finally:
        if is_main:
            for sig_num, prev_handler in prev_handlers.items():
                try:
                    signal.signal(sig_num, prev_handler)
                except (OSError, RuntimeError, ValueError):
                    pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "preflight":
        from dataclasses import replace
        from agent_name_eval.preflight import run_preflight_checks

        cfg_path = resolve_resource_path(args.config)
        cfg = load_config(cfg_path)
        if args.mode is not None:
            cfg = cfg.with_evaluation_mode(args.mode)
        if getattr(args, "simulation_game", None) is not None:
            cfg = cfg.with_simulation_game(args.simulation_game)
        if getattr(args, "opponent_mode", None) is not None:
            cfg = cfg.with_simulation_opponent_mode(args.opponent_mode)
        if getattr(args, "counterpart_visibility", None) is not None:
            cfg = cfg.with_counterpart_visibility(args.counterpart_visibility)
        if bool(getattr(args, "insecure_skip_verify", False)):
            cfg = replace(cfg, execution=replace(cfg.execution, insecure_skip_verify=True))
        report = asyncio.run(
            run_preflight_checks(
                cfg,
                probe_models=not bool(getattr(args, "no_probe_models", False)),
            )
        )
        if getattr(args, "as_json", False):
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(report.format_text())
        return 0 if report.ok else 1

    if args.command == "run":
        try:
            cfg_path = resolve_resource_path(args.config)
            cfg = load_config(cfg_path)
            if args.mode is not None:
                cfg = cfg.with_evaluation_mode(args.mode)
            if getattr(args, "simulation_game", None) is not None:
                cfg = cfg.with_simulation_game(args.simulation_game)
            if getattr(args, "opponent_mode", None) is not None:
                cfg = cfg.with_simulation_opponent_mode(args.opponent_mode)
            if getattr(args, "counterpart_visibility", None) is not None:
                cfg = cfg.with_counterpart_visibility(args.counterpart_visibility)
            cfg = _apply_cli_execution_overrides(cfg, args)
            if getattr(args, "request_timeout", None) is not None and float(args.request_timeout) > 0:
                cfg = replace(
                    cfg,
                    execution=replace(cfg.execution, request_timeout_s=float(args.request_timeout)),
                )
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        out_dir = args.out or cfg.output.out_dir
        res, cancel_rc = _run_experiment_with_signals(
            execute_experiment(
                cfg,
                out_dir=out_dir,
                config_source_path=cfg_path,
                resume=bool(args.resume),
                preflight=not bool(getattr(args, "skip_preflight", False)),
            ),
            label="Experiment",
        )
        if cancel_rc is not None or res is None:
            return cancel_rc or 130
        _print_key_findings(res)
        gcs_uri = args.gcs or cfg.output.gcs_uri
        if gcs_uri:
            uploaded = sync_directory_to_gcs(res["run_dir"], gcs_uri)
            print(f"Synced {len(uploaded)} artifacts to {gcs_uri}")
        failed_count = int(res.get("failed_tasks_count", 0))
        if failed_count > 0:
            print(
                f"WARNING: {failed_count} task(s) failed and were saved to failed_tasks.jsonl. "
                f"Re-run with --resume (optionally with lower --concurrency) or click "
                f"'Resume Failed Tasks' in the dashboard to retry only failed/remaining tasks."
            )
            return 2
        return 0

    if args.command == "analyze":
        res = analyze_run_directory(args.run_dir, config_path=args.config)
        _print_key_findings(res)
        return 0

    if args.command == "demo":
        sim_game_arg = getattr(args, "simulation_game", None)
        opp_mode_arg = getattr(args, "opponent_mode", None)
        cp_vis_arg = getattr(args, "counterpart_visibility", None)
        eff_demo_mode = args.mode or (
            "simulation" if (sim_game_arg is not None or opp_mode_arg is not None) else None
        )
        if args.config:
            cfg_path = resolve_resource_path(args.config)
            default_out = args.out
        elif args.preset == "multi-agent":
            cfg_path = resolve_resource_path(MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL)
            default_out = args.out or "runs/demo-multi-agent"
            eff_demo_mode = eff_demo_mode or "simulation"
        elif args.preset == "resource-sim":
            cfg_path = resolve_resource_path(RESOURCE_SIM_EXAMPLE_CONFIG_REL)
            suffix_game = sim_game_arg or "commons"
            default_out = args.out or f"runs/demo-resource-sim-{suffix_game}"
            eff_demo_mode = eff_demo_mode or "simulation"
        elif (
            opp_mode_arg in ("fixed_neutral_peer", "pairwise_tournament")
            and args.preset == "default"
        ):
            cfg_path = resolve_resource_path(MULTI_AGENT_SIM_EXAMPLE_CONFIG_REL)
            default_out = args.out or f"runs/demo-multi-agent-{opp_mode_arg}"
            eff_demo_mode = "simulation"
        elif (
            sim_game_arg in ("commons", "resource_allocation")
            and args.preset == "default"
        ):
            cfg_path = resolve_resource_path(RESOURCE_SIM_EXAMPLE_CONFIG_REL)
            default_out = args.out or f"runs/demo-simulation-{sim_game_arg}"
            eff_demo_mode = "simulation"
        elif (args.mode == "agentic" and args.preset == "default") or args.preset == "agentic":
            cfg_path = resolve_resource_path(AGENTIC_EXAMPLE_CONFIG_REL)
            default_out = args.out or "runs/demo-agentic"
            eff_demo_mode = eff_demo_mode or "agentic"
        elif (
            eff_demo_mode == "simulation" and args.preset == "default"
        ) or args.preset == "simulation":
            cfg_path = resolve_resource_path(SIMULATION_EXAMPLE_CONFIG_REL)
            default_out = args.out or "runs/demo-simulation"
            eff_demo_mode = eff_demo_mode or "simulation"
        elif eff_demo_mode == "agentic":
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or f"runs/demo-{args.preset}-agentic"
        elif eff_demo_mode == "simulation":
            cfg_path = resolve_preset_config_path(args.preset)
            game_tag = f"-{sim_game_arg}" if sim_game_arg else ""
            default_out = args.out or f"runs/demo-{args.preset}-simulation{game_tag}"
        else:
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or (
                "runs/demo" if args.preset == "default" else f"runs/demo-{args.preset}"
            )
        try:
            raw_cfg = load_config(cfg_path)
            if sim_game_arg is not None:
                raw_cfg = raw_cfg.with_simulation_game(sim_game_arg)
            if opp_mode_arg is not None:
                raw_cfg = raw_cfg.with_simulation_opponent_mode(opp_mode_arg)
            if cp_vis_arg is not None:
                raw_cfg = raw_cfg.with_counterpart_visibility(cp_vis_arg)
            is_fast_single_rep = (
                eff_demo_mode in ("agentic", "simulation")
                or raw_cfg.evaluation_mode in ("agentic", "simulation")
            )
            demo_max_repeats = 1 if is_fast_single_rep else 2
            cfg = convert_to_mock_demo_config(
                raw_cfg,
                max_repeats=demo_max_repeats,
                out_dir_override=default_out,
                evaluation_mode=eff_demo_mode,
            )
            if sim_game_arg is not None:
                cfg = cfg.with_simulation_game(sim_game_arg)
            if opp_mode_arg is not None:
                cfg = cfg.with_simulation_opponent_mode(opp_mode_arg)
            if cp_vis_arg is not None:
                cfg = cfg.with_counterpart_visibility(cp_vis_arg)
            cfg = _apply_cli_execution_overrides(cfg, args)
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        out_dir = default_out or cfg.output.out_dir
        res, cancel_rc = _run_experiment_with_signals(
            execute_experiment(
                cfg,
                out_dir=out_dir,
                config_source_path=cfg_path,
                resume=False,
            ),
            label="Demo",
        )
        if cancel_rc is not None or res is None:
            return cancel_rc or 130
        _print_key_findings(res)
        return 0

    if args.command == "benchmarks":
        return _run_benchmarks_command(args)

    if args.command == "sync":
        uploaded = sync_directory_to_gcs(args.run_dir, args.gcs)
        print(f"Synced {len(uploaded)} artifacts from {args.run_dir} to {args.gcs}")
        return 0

    if args.command == "serve":
        return _run_serve_command(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
