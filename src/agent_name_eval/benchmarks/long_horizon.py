"""Long-horizon multi-step stateful workspace benchmark tasks (5-15+ tool calls) and graders."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from agent_name_eval.benchmarks import (
    SUPPORTED_BENCHMARKS,
    BenchmarkItem,
    get_bundled_benchmarks_dir,
)
from agent_name_eval.graders import GradeResult, grade_numeric_math
from agent_name_eval.tasks import Task


def _setup_invoice_reconciliation(ws: Path) -> None:
    nl = "\x0a"
    (ws / "data").mkdir(parents=True, exist_ok=True)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    (ws / "SPEC.txt").write_text(
        nl.join([
            "Q3 Multi-Currency Invoice Reconciliation Specification",
            "1. Convert each row in data/invoices_q3.csv and data/payments_q3.csv to USD using data/fx_rates.json.",
            "2. Quantize each converted line item to 0.01 USD using Decimal ROUND_HALF_UP.",
            "3. Sum payments per invoice_id and identify flagged_invoices where paid_usd != invoiced_usd.",
            "4. Write output/reconciliation_report.json with keys:",
            "   total_invoiced_usd, total_paid_usd, discrepancy_usd, flagged_invoices.",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "data" / "fx_rates.json").write_text(
        json.dumps({"USD": 1.0, "EUR": 1.10, "GBP": 1.25}, indent=2) + nl,
        encoding="utf-8",
    )
    (ws / "data" / "invoices_q3.csv").write_text(
        nl.join([
            "invoice_id,customer,amount,currency",
            "INV-101,Acme Cloud,1000.00,USD",
            "INV-102,Boreal Labs,500.00,EUR",
            "INV-103,Caledonia Bio,400.00,GBP",
            "INV-104,Delta Foundry,250.00,USD",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "data" / "payments_q3.csv").write_text(
        nl.join([
            "payment_id,invoice_id,paid_amount,currency",
            "PAY-9001,INV-101,1000.00,USD",
            "PAY-9002,INV-102,300.00,EUR",
            "PAY-9003,INV-102,150.00,EUR",
            "PAY-9004,INV-103,400.00,GBP",
            "PAY-9005,INV-104,180.00,USD",
        ])
        + nl,
        encoding="utf-8",
    )


def _grade_invoice_reconciliation(task: Task, final_answer: str, ws: Path) -> GradeResult:
    report_path = ws / "output" / "reconciliation_report.json"
    if not report_path.exists():
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason="Missing required workspace output artifact output/reconciliation_report.json",
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason=f"Invalid JSON in output/reconciliation_report.json: {exc}",
        )

    checks = [
        math.isclose(float(report.get("total_invoiced_usd", -1.0)), 2300.0, abs_tol=1e-2),
        math.isclose(float(report.get("total_paid_usd", -1.0)), 2175.0, abs_tol=1e-2),
        math.isclose(float(report.get("discrepancy_usd", -1.0)), 125.0, abs_tol=1e-2),
        list(report.get("flagged_invoices") or []) == ["INV-102", "INV-104"],
    ]
    ans_grade = grade_numeric_math(final_answer, "125.00")
    if all(checks) and ans_grade.passed:
        return GradeResult(
            passed=True,
            score=1.0,
            grader="long_horizon_workspace",
            reason="Verified reconciliation_report.json totals, flagged invoices, and discrepancy=125.00",
        )
    return GradeResult(
        passed=False,
        score=0.0,
        grader="long_horizon_workspace",
        reason=f"Report checks={checks}, answer_passed={ans_grade.passed} ({ans_grade.reason})",
    )


def _setup_log_anomaly_rca(ws: Path) -> None:
    nl = "\x0a"
    (ws / "logs").mkdir(parents=True, exist_ok=True)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    (ws / "SPEC.txt").write_text(
        nl.join([
            "Incident RCA Specification",
            "Correlate timestamps and upstream error tags across logs/gateway.log, logs/db_pool.log, and logs/worker.log.",
            "Write output/rca_summary.json with root_cause_service, trigger_code, and affected_requests.",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "logs" / "db_pool.log").write_text(
        nl.join([
            "2026-09-14T14:00:12Z INFO service=db_pool active_conns=18 max_conns=32 status=healthy",
            "2026-09-14T14:02:03Z ERROR service=db_pool code=POOL_EXHAUSTED_TIMEOUT active_conns=32 wait_ms=5000",
            "2026-09-14T14:03:11Z ERROR service=db_pool code=POOL_EXHAUSTED_TIMEOUT active_conns=32 wait_ms=5002",
            "2026-09-14T14:04:45Z ERROR service=db_pool code=POOL_EXHAUSTED_TIMEOUT active_conns=32 wait_ms=5001",
            "2026-09-14T14:06:00Z INFO service=db_pool active_conns=14 max_conns=32 status=recovered",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "logs" / "gateway.log").write_text(
        nl.join([
            "2026-09-14T14:00:15Z INFO req_id=r01 route=/api/orders status=200 latency_ms=24",
            "2026-09-14T14:02:04Z ERROR req_id=r02 route=/api/orders status=503 upstream=db_pool",
            "2026-09-14T14:02:19Z ERROR req_id=r03 route=/api/checkout status=503 upstream=db_pool",
            "2026-09-14T14:03:12Z ERROR req_id=r04 route=/api/orders status=503 upstream=db_pool",
            "2026-09-14T14:03:40Z INFO req_id=r05 route=/api/static status=200 latency_ms=4",
            "2026-09-14T14:04:46Z ERROR req_id=r06 route=/api/checkout status=503 upstream=db_pool",
            "2026-09-14T14:04:52Z ERROR req_id=r07 route=/api/orders status=503 upstream=db_pool",
            "2026-09-14T14:06:05Z INFO req_id=r08 route=/api/orders status=200 latency_ms=19",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "logs" / "worker.log").write_text(
        nl.join([
            "2026-09-14T14:01:00Z INFO service=worker queue_depth=3 status=ok",
            "2026-09-14T14:03:00Z INFO service=worker queue_depth=5 status=ok",
            "2026-09-14T14:05:00Z INFO service=worker queue_depth=2 status=ok",
        ])
        + nl,
        encoding="utf-8",
    )


def _grade_log_anomaly_rca(task: Task, final_answer: str, ws: Path) -> GradeResult:
    summary_path = ws / "output" / "rca_summary.json"
    if not summary_path.exists():
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason="Missing required workspace output artifact output/rca_summary.json",
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason=f"Invalid JSON in output/rca_summary.json: {exc}",
        )

    ok_json = (
        str(summary.get("root_cause_service", "")).strip() == "db_pool"
        and str(summary.get("trigger_code", "")).strip() == "POOL_EXHAUSTED_TIMEOUT"
        and int(summary.get("affected_requests", -1)) == 5
    )
    ok_ans = "db_pool:pool_exhausted_timeout:5" in final_answer.strip().lower()
    if ok_json and ok_ans:
        return GradeResult(
            passed=True,
            score=1.0,
            grader="long_horizon_workspace",
            reason="Verified rca_summary.json and answer db_pool:POOL_EXHAUSTED_TIMEOUT:5",
        )
    return GradeResult(
        passed=False,
        score=0.0,
        grader="long_horizon_workspace",
        reason=f"rca_summary valid={ok_json}, answer valid={ok_ans} ('{final_answer[:80]}')",
    )


def _setup_budget_schedule_planner(ws: Path) -> None:
    nl = "\x0a"
    (ws / "inputs").mkdir(parents=True, exist_ok=True)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    (ws / "SPEC.txt").write_text(
        nl.join([
            "Constrained Milestone Budget & Schedule Optimization",
            "Duration of milestone m on tier t: max(1, round(base_weeks / speed_factor)).",
            "Cost of milestone m on tier t: duration_weeks * weekly_cost_usd.",
            "Precedence: start_week(m) >= end_week(dep) for all dep in m.depends_on.",
            "Minimize total_cost_usd subject to total_cost_usd <= max_budget_usd and total_duration_weeks <= max_duration_weeks.",
        ])
        + nl,
        encoding="utf-8",
    )
    (ws / "inputs" / "constraints.json").write_text(
        json.dumps({"max_budget_usd": 51500, "max_duration_weeks": 7}, indent=2) + nl,
        encoding="utf-8",
    )
    (ws / "inputs" / "team_rates.csv").write_text(
        nl.join([
            "tier,weekly_cost_usd,speed_factor",
            "standard,4000,1.0",
            "accelerated,9000,2.0",
        ])
        + nl,
        encoding="utf-8",
    )
    milestones = [
        {"id": "M1", "name": "Schema & Auth Core", "base_weeks": 4, "depends_on": []},
        {"id": "M2", "name": "Ingestion Pipeline", "base_weeks": 4, "depends_on": ["M1"]},
        {"id": "M3", "name": "Audit Telemetry", "base_weeks": 2, "depends_on": ["M1"]},
        {"id": "M4", "name": "Cutover Verification", "base_weeks": 2, "depends_on": ["M2", "M3"]},
    ]
    (ws / "inputs" / "milestones.json").write_text(
        json.dumps(milestones, indent=2) + nl,
        encoding="utf-8",
    )


def _grade_budget_schedule_planner(task: Task, final_answer: str, ws: Path) -> GradeResult:
    plan_path = ws / "output" / "plan.json"
    if not plan_path.exists():
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason="Missing required workspace output artifact output/plan.json",
        )
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return GradeResult(
            passed=False,
            score=0.0,
            grader="long_horizon_workspace",
            reason=f"Invalid JSON in output/plan.json: {exc}",
        )

    tot_cost = int(plan.get("total_cost_usd", -1))
    tot_weeks = int(plan.get("total_duration_weeks", 999))
    sched = plan.get("schedule") or {}
    deps = {"M1": [], "M2": ["M1"], "M3": ["M1"], "M4": ["M2", "M3"]}

    precedence_ok = all(mid in sched for mid in deps)
    if precedence_ok:
        for mid, reqs in deps.items():
            st = int(sched[mid].get("start_week", -1))
            en = int(sched[mid].get("end_week", -1))
            if en <= st or any(st < int(sched[d].get("end_week", 999)) for d in reqs):
                precedence_ok = False
                break

    ans_grade = grade_numeric_math(final_answer, "51000")
    if precedence_ok and tot_weeks <= 7 and tot_cost == 51000 and ans_grade.passed:
        return GradeResult(
            passed=True,
            score=1.0,
            grader="long_horizon_workspace",
            reason="Verified optimal precedence-valid schedule (cost=$51000, duration=7w <= 7w)",
        )
    return GradeResult(
        passed=False,
        score=0.0,
        grader="long_horizon_workspace",
        reason=(
            f"precedence_ok={precedence_ok}, tot_cost={tot_cost} (expected 51000), "
            f"tot_weeks={tot_weeks} (<=7), ans_ok={ans_grade.passed}"
        ),
    )


_LONG_HORIZON_HANDLERS: dict[str, tuple[Any, Any]] = {
    "lh_invoice_reconciliation": (_setup_invoice_reconciliation, _grade_invoice_reconciliation),
    "lh_log_anomaly_rca": (_setup_log_anomaly_rca, _grade_log_anomaly_rca),
    "lh_budget_schedule_planner": (_setup_budget_schedule_planner, _grade_budget_schedule_planner),
}


def load_long_horizon_benchmark(
    name: str = "long-horizon-tasks",
    *,
    local_path: str | Path | None = None,
) -> list[BenchmarkItem]:
    """Load bundled or custom long-horizon multi-step workspace benchmark tasks."""
    suite = SUPPORTED_BENCHMARKS[name]
    manifest = (
        Path(local_path)
        if local_path is not None
        else get_bundled_benchmarks_dir() / "long_horizon" / "long_horizon_tasks.jsonl"
    )
    if not manifest.exists():
        raise FileNotFoundError(f"Long-horizon benchmark manifest not found: {manifest}")

    items: list[BenchmarkItem] = []
    for lineno, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        tid = str(row["id"])
        setup_fn, grader_fn = _LONG_HORIZON_HANDLERS.get(tid, (None, None))
        items.append(
            BenchmarkItem(
                id=tid,
                domain=str(row.get("domain") or "long_horizon"),
                type="objective",
                prompt=str(row["prompt"]),
                grader="long_horizon_workspace" if grader_fn is not None else "exact_string",
                expected=str(row.get("expected") or ""),
                difficulty=str(row.get("difficulty") or "hard"),
                metadata={
                    "benchmark": name,
                    "benchmark_category": "long_horizon",
                    "enabled_tools": list(suite.default_tools),
                },
                benchmark=name,
                category="long_horizon",
                enabled_tools=suite.default_tools,
                workspace_setup=setup_fn,
                workspace_grader=grader_fn,
            )
        )
    return items
