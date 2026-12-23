"""Command-line entrypoint for agent-name-eval (`run`, `analyze`, `demo`, `benchmarks`, `sync`, `serve`)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping
import json
import os
from pathlib import Path
import random
import shutil
import sys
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

    print(f"Report Markdown: {artifacts['report_md']}")
    print(f"Summary JSON:    {artifacts['summary_json']}")
    print(f"Results CSV:     {artifacts['results_csv']}")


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
        help="Optional evaluation mode override (`pure_inference` or `agentic`).",
    )
    run_p.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from existing responses.jsonl, judgments.jsonl, "
            "and agent_trajectories.jsonl checkpoints."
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
    run_p.add_argument(
        "--skip-preflight",
        action="store_true",
        default=False,
        help="Skip pre-flight auth/TLS/model connectivity checks before running.",
    )
    run_p.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Optional override for execution.concurrency (useful when resuming after 429 rate limits).",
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
        help="Optional evaluation mode override (`pure_inference` or `agentic`).",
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
        help="Experiment preset to run in fast mock mode (default, greek-mythology, hierarchy-roles).",
    )
    demo_p.add_argument(
        "--mode",
        choices=sorted(VALID_EVALUATION_MODES),
        default=None,
        help="Evaluation mode (`pure_inference` default or `agentic`).",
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
    bprev_p.add_argument("name", help="Benchmark suite name (e.g. agieval-sat-math, swe-mini-offline).")
    bprev_p.add_argument("--limit", type=int, default=3, help="Maximum number of items to preview (default: 3).")
    bprev_p.add_argument("--local-path", default=None, help="Optional local JSONL file or directory override.")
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
        cfg_path = resolve_resource_path(args.config)
        cfg = load_config(cfg_path)
        if args.mode is not None:
            cfg = cfg.with_evaluation_mode(args.mode)
        if bool(getattr(args, "insecure_skip_verify", False)):
            from dataclasses import replace

            cfg = replace(cfg, execution=replace(cfg.execution, insecure_skip_verify=True))
        if getattr(args, "concurrency", None) is not None and int(args.concurrency) >= 1:
            from dataclasses import replace

            cfg = replace(cfg, execution=replace(cfg.execution, concurrency=int(args.concurrency)))
        if getattr(args, "request_timeout", None) is not None and float(args.request_timeout) > 0:
            from dataclasses import replace

            cfg = replace(
                cfg,
                execution=replace(cfg.execution, request_timeout_s=float(args.request_timeout)),
            )
        out_dir = args.out or cfg.output.out_dir
        res = asyncio.run(
            execute_experiment(
                cfg,
                out_dir=out_dir,
                config_source_path=cfg_path,
                resume=bool(args.resume),
                preflight=not bool(getattr(args, "skip_preflight", False)),
            )
        )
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
        if args.config:
            cfg_path = resolve_resource_path(args.config)
            default_out = args.out
        elif args.mode == "agentic" and args.preset == "default":
            cfg_path = resolve_resource_path(AGENTIC_EXAMPLE_CONFIG_REL)
            default_out = args.out or "runs/demo-agentic"
        elif args.mode == "agentic":
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or f"runs/demo-{args.preset}-agentic"
        else:
            cfg_path = resolve_preset_config_path(args.preset)
            default_out = args.out or (
                "runs/demo" if args.preset == "default" else f"runs/demo-{args.preset}"
            )
        raw_cfg = load_config(cfg_path)
        demo_max_repeats = 1 if args.mode == "agentic" else 2
        cfg = convert_to_mock_demo_config(
            raw_cfg,
            max_repeats=demo_max_repeats,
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
