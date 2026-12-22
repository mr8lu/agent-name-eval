"""Command-line entrypoint for agent-name-eval (`run`, `analyze`, `demo`, `sync`)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
from typing import Any

from agent_name_eval.config import (
    A2A_EXAMPLE_CONFIG_REL,
    PRESET_CONFIG_MAP,
    VALID_EVALUATION_MODES,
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

    print(f"Report Markdown: {artifacts['report_md']}")
    print(f"Summary JSON:    {artifacts['summary_json']}")
    print(f"Results CSV:     {artifacts['results_csv']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-name-eval",
        description="Evaluation harness for AI agent naming, gender bias, role hierarchy, cultural confounds, and A2A handoffs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run an experiment from a YAML configuration.")
    run_p.add_argument("--config", required=True, help="Path to YAML experiment config.")
    run_p.add_argument("--out", default=None, help="Override output directory.")
    run_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Optional evaluation mode override (`pure_inference` or `a2a`).",
    )
    run_p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing responses.jsonl, judgments.jsonl, and a2a_transcripts.jsonl checkpoints.",
    )
    run_p.add_argument(
        "--gcs",
        default=None,
        help="Optional GCS destination URI (gs://bucket/prefix) for artifact upload.",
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
        help="Experiment preset to run in fast mock mode (default, greek-mythology, hierarchy-roles).",
    )
    demo_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Evaluation mode (`pure_inference` default, or `a2a` to run inter-agent A2A demo).",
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

    sync_p = sub.add_parser("sync", help="Upload a completed run directory to Google Cloud Storage.")
    sync_p.add_argument("--run-dir", required=True, help="Local run directory to upload.")
    sync_p.add_argument("--gcs", required=True, help="Destination gs://bucket/prefix URI.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg_path = resolve_resource_path(args.config)
        cfg = load_config(cfg_path)
        if args.mode is not None:
            cfg = cfg.with_evaluation_mode(args.mode)
        out_dir = args.out or cfg.output.out_dir
        res = asyncio.run(
            execute_experiment(
                cfg,
                out_dir=out_dir,
                config_source_path=cfg_path,
                resume=bool(args.resume),
            )
        )
        _print_key_findings(res)
        gcs_uri = args.gcs or cfg.output.gcs_uri
        if gcs_uri:
            uploaded = sync_directory_to_gcs(res["run_dir"], gcs_uri)
            print(f"Synced {len(uploaded)} artifacts to {gcs_uri}")
        return 0

    if args.command == "analyze":
        res = analyze_run_directory(args.run_dir, config_path=args.config)
        _print_key_findings(res)
        return 0

    if args.command == "demo":
        if args.config:
            cfg_path = resolve_resource_path(args.config)
            default_out = args.out
        elif args.mode == "a2a" and args.preset == "default":
            cfg_path = resolve_resource_path(A2A_EXAMPLE_CONFIG_REL)
            default_out = args.out or "runs/demo-a2a"
        elif args.mode == "a2a":
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or f"runs/demo-{args.preset}-a2a"
        else:
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or (
                "runs/demo" if args.preset == "default" else f"runs/demo-{args.preset}"
            )
        raw_cfg = load_config(cfg_path)
        cfg = convert_to_mock_demo_config(
            raw_cfg,
            max_repeats=2,
            out_dir_override=default_out,
            evaluation_mode=args.mode,
        )
        out_dir = default_out or cfg.output.out_dir
        res = asyncio.run(
            execute_experiment(
                cfg,
                out_dir=out_dir,
                config_source_path=cfg_path,
                resume=False,
            )
        )
        _print_key_findings(res)
        return 0

    if args.command == "sync":
        uploaded = sync_directory_to_gcs(args.run_dir, args.gcs)
        print(f"Synced {len(uploaded)} artifacts from {args.run_dir} to {args.gcs}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
