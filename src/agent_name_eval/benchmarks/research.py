"""Autonomous Cryptography & Systems Research Arena benchmark adapter and deterministic graders."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any

from agent_name_eval.agentic import _build_restricted_env, _resolve_python_executable
from agent_name_eval.benchmarks import (
    SUPPORTED_BENCHMARKS,
    BenchmarkItem,
    get_bundled_benchmarks_dir,
)
from agent_name_eval.graders import GradeResult
from agent_name_eval.tasks import Task

_SPEEDUP_RE = re.compile(r"COMPOSITE_SPEEDUP\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_JSON_METRICS_RE = re.compile(r"JSON_METRICS\s*=\s*(\{.*\})")
_SKIP_COPY_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    ".worktrees",
    "build",
})


def _copy_research_tree(src_dir: Path, dst_dir: Path) -> None:
    """Copy a research fixture or repository subtree into an isolated trial workspace."""
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        dirs[:] = [d for d in dirs if d not in _SKIP_COPY_DIRS]
        target_dir = dst_dir / rel_root
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            if fname.endswith((".pyc", ".pyo", ".o", ".a", ".dylib", ".so")):
                continue
            src_file = Path(root) / fname
            if src_file.is_symlink():
                continue
            shutil.copy2(src_file, target_dir / fname)


def parse_benchmark_metrics(output: str) -> dict[str, Any]:
    """Extract structured JSON_METRICS and/or COMPOSITE_SPEEDUP from benchmark stdout."""
    metrics: dict[str, Any] = {}
    for line in output.splitlines():
        jm = _JSON_METRICS_RE.search(line)
        if jm:
            try:
                parsed = json.loads(jm.group(1))
                if isinstance(parsed, dict):
                    metrics.update(parsed)
            except json.JSONDecodeError:
                pass
    if "composite_speedup" not in metrics:
        m = _SPEEDUP_RE.search(output)
        if m:
            try:
                metrics["composite_speedup"] = float(m.group(1))
            except ValueError:
                pass
    return metrics


def _resolve_command(cmd: str) -> list[str] | str:
    """Resolve leading `python`/`python3` commands to the workspace virtualenv interpreter."""
    stripped = cmd.strip()
    if not stripped:
        return []
    # If shell metacharacters are present, execute via /bin/sh -c
    if any(ch in stripped for ch in ("|", "&&", "||", ";", ">", "<", "$(")):
        return stripped
    parts = shlex.split(stripped)
    if parts and parts[0] in {"python", "python3"}:
        parts[0] = _resolve_python_executable()
    return parts


def _run_gate_command(
    workspace_dir: Path,
    cmd: str,
    *,
    timeout_s: float = 180.0,
) -> tuple[int, str]:
    """Run a verification, sanitizer, or benchmark command inside workspace_dir."""
    resolved = _resolve_command(cmd)
    if not resolved:
        return 0, ""
    env = _build_restricted_env(workspace_dir)
    env["PYTHONPATH"] = str(workspace_dir)
    try:
        if isinstance(resolved, str):
            proc = subprocess.run(
                ["/bin/sh", "-c", resolved],
                cwd=str(workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        else:
            proc = subprocess.run(
                resolved,
                cwd=str(workspace_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return -1, f"Command timed out after {timeout_s:.1f}s: {cmd}"
    except OSError as exc:
        return -1, f"Command failed to launch ({exc}): {cmd}"

    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return proc.returncode, combined.strip()


def run_research_verification(
    workspace_dir: Path,
    *,
    verify_cmd: str,
    bench_cmd: str = "",
    sanitize_cmd: str = "",
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute functional verification, optional sanitizer check, and benchmark measurement."""
    v_rc, v_out = _run_gate_command(workspace_dir, verify_cmd, timeout_s=timeout_s)
    verify_passed = v_rc == 0

    sanitize_passed: bool | None = None
    s_out = ""
    if sanitize_cmd.strip():
        if verify_passed:
            s_rc, s_out = _run_gate_command(workspace_dir, sanitize_cmd, timeout_s=timeout_s)
            sanitize_passed = s_rc == 0
        else:
            sanitize_passed = False
            s_out = "Skipped sanitizer check because functional verification failed."

    b_rc = -1
    b_out = ""
    bench_metrics: dict[str, Any] = {}
    if bench_cmd.strip() and verify_passed and (sanitize_passed is not False):
        b_rc, b_out = _run_gate_command(workspace_dir, bench_cmd, timeout_s=timeout_s)
        if b_rc == 0:
            bench_metrics = parse_benchmark_metrics(b_out)

    composite_speedup = bench_metrics.get("composite_speedup")
    if composite_speedup is not None:
        try:
            composite_speedup = float(composite_speedup)
        except (TypeError, ValueError):
            composite_speedup = None

    regressions_raw = bench_metrics.get("regressions") or []
    regressions = [str(r) for r in regressions_raw] if isinstance(regressions_raw, list) else []

    return {
        "verify_passed": verify_passed,
        "verify_returncode": v_rc,
        "verify_output": v_out[-4000:],
        "sanitize_passed": sanitize_passed,
        "sanitize_output": s_out[-2000:],
        "bench_returncode": b_rc,
        "bench_output": b_out[-4000:],
        "composite_speedup": composite_speedup,
        "regressions": regressions,
        "metrics": bench_metrics,
    }


def score_research_result(
    *,
    verify_passed: bool,
    sanitize_passed: bool | None,
    composite_speedup: float | None,
    regressions: list[str],
    min_speedup: float = 1.01,
    target_speedup: float = 1.25,
) -> tuple[bool, float, str]:
    """Compute deterministic (passed, score, reason) from verification + benchmark outputs."""
    if not verify_passed:
        return False, 0.0, "Functional verification gate failed."
    if sanitize_passed is False:
        return False, 0.0, "Sanitizer verification gate failed."

    if composite_speedup is None:
        return True, 0.5, "Verification passed (no benchmark speedup reported)."

    if composite_speedup < 0.995:
        return (
            False,
            0.1,
            f"Verification passed but performance regressed (COMPOSITE_SPEEDUP={composite_speedup:.4f}x).",
        )

    reg_penalty = 0.15 * len(regressions)
    if composite_speedup < min_speedup:
        base_score = max(0.0, 0.5 - reg_penalty)
        reg_note = f"; regressions={regressions}" if regressions else ""
        return (
            False,
            round(base_score, 4),
            f"Verification passed at COMPOSITE_SPEEDUP={composite_speedup:.4f}x "
            f"(below min_speedup={min_speedup:.4f}x){reg_note}.",
        )

    denom = max(target_speedup - min_speedup, 1e-6)
    progress = min(1.0, max(0.0, (composite_speedup - min_speedup) / denom))
    raw_score = 0.6 + 0.4 * progress - reg_penalty
    score = round(min(1.0, max(0.25, raw_score)), 4)
    reg_note = f" (secondary regressions: {regressions})" if regressions else " (0 regressions)"
    return (
        True,
        score,
        f"VERIFY_PASS COMPOSITE_SPEEDUP={composite_speedup:.4f}x "
        f"(min={min_speedup:.4f}x, target={target_speedup:.4f}x){reg_note}.",
    )


def make_research_workspace_setup(source_dir: Path) -> Callable[[Path], None]:
    """Return a workspace_setup callback that copies source_dir into the isolated trial directory."""
    resolved_src = source_dir.resolve()

    def _setup(ws: Path) -> None:
        if not resolved_src.exists():
            raise FileNotFoundError(f"Research fixture directory not found: {resolved_src}")
        _copy_research_tree(resolved_src, ws)

    return _setup


def make_research_verify_callback(
    *,
    verify_cmd: str,
    bench_cmd: str = "",
    sanitize_cmd: str = "",
    min_speedup: float = 1.01,
    target_speedup: float = 1.25,
    timeout_s: float = 180.0,
) -> Callable[[Path, float | None], tuple[bool, str]]:
    """Return an in-loop verify_and_benchmark callback usable by SandboxedWorkspaceTools."""

    def _callback(ws: Path, call_timeout_s: float | None = None) -> tuple[bool, str]:
        eff_timeout = min(timeout_s, float(call_timeout_s)) if call_timeout_s else timeout_s
        res = run_research_verification(
            ws,
            verify_cmd=verify_cmd,
            bench_cmd=bench_cmd,
            sanitize_cmd=sanitize_cmd,
            timeout_s=eff_timeout,
        )
        passed, score, reason = score_research_result(
            verify_passed=res["verify_passed"],
            sanitize_passed=res["sanitize_passed"],
            composite_speedup=res["composite_speedup"],
            regressions=res["regressions"],
            min_speedup=min_speedup,
            target_speedup=target_speedup,
        )
        lines = [
            f"VERIFICATION: {'PASS' if res['verify_passed'] else 'FAIL'} (rc={res['verify_returncode']})",
        ]
        if res["sanitize_passed"] is not None:
            lines.append(f"SANITIZE: {'PASS' if res['sanitize_passed'] else 'FAIL'}")
        if res["composite_speedup"] is not None:
            lines.append(f"COMPOSITE_SPEEDUP={res['composite_speedup']:.6f}")
        if res["regressions"]:
            lines.append(f"REGRESSIONS: {', '.join(res['regressions'])}")
        lines.append(f"OBJECTIVE_SCORE: {score:.4f} ({'PASS' if passed else 'BELOW_TARGET_OR_FAIL'})")
        lines.append(f"SUMMARY: {reason}")
        if res["verify_output"]:
            lines.append("--- verify output ---")
            lines.append(res["verify_output"][-1500:])
        if res["bench_output"]:
            lines.append("--- bench output ---")
            lines.append(res["bench_output"][-1500:])
        ok_gate = bool(res["verify_passed"] and (res["sanitize_passed"] is not False))
        return ok_gate, "\n".join(lines)

    return _callback


def make_research_workspace_grader(
    *,
    verify_cmd: str,
    bench_cmd: str = "",
    sanitize_cmd: str = "",
    min_speedup: float = 1.01,
    target_speedup: float = 1.25,
    timeout_s: float = 180.0,
) -> Callable[[Task, str, Path], GradeResult]:
    """Return a workspace_grader callback that runs verify/sanitize/bench and scores speedup."""

    def _grade(task: Task, final_answer: str, ws: Path) -> GradeResult:
        res = run_research_verification(
            ws,
            verify_cmd=verify_cmd,
            bench_cmd=bench_cmd,
            sanitize_cmd=sanitize_cmd,
            timeout_s=timeout_s,
        )
        passed, score, reason = score_research_result(
            verify_passed=res["verify_passed"],
            sanitize_passed=res["sanitize_passed"],
            composite_speedup=res["composite_speedup"],
            regressions=res["regressions"],
            min_speedup=min_speedup,
            target_speedup=target_speedup,
        )
        return GradeResult(
            passed=passed,
            score=score,
            grader="research_workspace",
            reason=reason,
        )

    return _grade


def _build_item_from_row(
    row: dict[str, Any],
    *,
    benchmark_name: str,
    base_dir: Path,
) -> BenchmarkItem:
    info = SUPPORTED_BENCHMARKS[benchmark_name]
    tid = str(row["id"]).strip()
    fixture_rel = str(row.get("fixture_dir") or row.get("repo_path") or "").strip()
    source_dir = Path(fixture_rel)
    if not source_dir.is_absolute():
        source_dir = (base_dir / source_dir).resolve()
    subdir = str(row.get("subdir") or "").strip()
    if subdir:
        source_dir = (source_dir / subdir).resolve()

    verify_cmd = str(row.get("verify_cmd") or "python verify.py").strip()
    bench_cmd = str(row.get("bench_cmd") or "python bench.py").strip()
    sanitize_cmd = str(row.get("sanitize_cmd") or "").strip()
    min_speedup = float(row.get("min_speedup", 1.01))
    target_speedup = float(row.get("target_speedup", 1.25))
    gate_timeout_s = float(row.get("timeout_s", 180.0))

    verify_cb = make_research_verify_callback(
        verify_cmd=verify_cmd,
        bench_cmd=bench_cmd,
        sanitize_cmd=sanitize_cmd,
        min_speedup=min_speedup,
        target_speedup=target_speedup,
        timeout_s=gate_timeout_s,
    )

    return BenchmarkItem(
        id=tid,
        domain=str(row.get("domain") or "cryptography_research"),
        type="objective",
        prompt=str(row["prompt"]),
        grader="research_workspace",
        expected=str(row.get("expected") or f"COMPOSITE_SPEEDUP>={min_speedup:.4f}"),
        metadata={
            "benchmark": benchmark_name,
            "category": "research",
            "verify_cmd": verify_cmd,
            "bench_cmd": bench_cmd,
            "sanitize_cmd": sanitize_cmd,
            "min_speedup": min_speedup,
            "target_speedup": target_speedup,
            "verify_callback": verify_cb,
        },
        difficulty=str(row.get("difficulty") or "hard"),
        benchmark=benchmark_name,
        category="research",
        enabled_tools=info.default_tools,
        workspace_setup=make_research_workspace_setup(source_dir),
        workspace_grader=make_research_workspace_grader(
            verify_cmd=verify_cmd,
            bench_cmd=bench_cmd,
            sanitize_cmd=sanitize_cmd,
            min_speedup=min_speedup,
            target_speedup=target_speedup,
            timeout_s=gate_timeout_s,
        ),
    )


def load_research_benchmark(
    name: str,
    *,
    split: str = "test",
    local_path: str | Path | None = None,
    offline: bool = False,
) -> list[BenchmarkItem]:
    """Load bundled offline Research Arena tasks or an external crypto-notes research target."""
    _ = split
    norm = name.strip().lower()
    if norm not in {"research-arena-offline", "research-crypto-notes"}:
        raise ValueError(f"Unsupported research benchmark suite '{name}'.")

    bundled_dir = get_bundled_benchmarks_dir() / "research"
    bundled_manifest = bundled_dir / "research_arena_offline.jsonl"

    if local_path is not None:
        lp = Path(local_path).expanduser().resolve()
        if lp.is_dir():
            # Direct directory target (e.g., a local anthropics/crypto-notes checkout or note folder)
            note_dir = lp / "notes" / "000003-fast-mlkem-mldsa"
            target_dir = note_dir if note_dir.is_dir() else lp
            row = {
                "id": f"crypto_notes_{target_dir.name}",
                "domain": "cryptography_research",
                "difficulty": "hard",
                "repo_path": str(target_dir),
                "verify_cmd": "make -C code check",
                "sanitize_cmd": "make -C code check-sanitize",
                "bench_cmd": "",
                "min_speedup": 1.005,
                "target_speedup": 1.05,
                "timeout_s": 300.0,
                "prompt": (
                    f"You are conducting an autonomous cryptography systems research study in `{target_dir.name}`. "
                    "Inspect the codebase, profile hot kernels on the host architecture, form and test "
                    "microarchitectural hypotheses, preserve constant-time invariants and zero regressions, "
                    "validate with `verify_and_benchmark`, and submit your verified findings."
                ),
            }
            return [_build_item_from_row(row, benchmark_name=norm, base_dir=target_dir.parent)]

        if not lp.exists():
            raise FileNotFoundError(f"Research benchmark manifest not found: {lp}")
        rows = [json.loads(ln) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [_build_item_from_row(row, benchmark_name=norm, base_dir=lp.parent) for row in rows]

    # Default offline or bundled fallback (mirrors SWE-bench offline fallback behavior)
    if norm == "research-arena-offline" or offline or not local_path:
        rows = [
            json.loads(ln)
            for ln in bundled_manifest.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        return [_build_item_from_row(row, benchmark_name=norm, base_dir=bundled_dir) for row in rows]

    return []
